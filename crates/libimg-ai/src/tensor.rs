//! Core tensor shapes, dtypes, owned `f32` tensors, color encodings, and
//! SHA-256-verified [`ModelManifest`] metadata.

use libimg_core::{ImgError, ImgResult, ResourceBudget, TransferFn};
pub use libimg_io::container::{f16_to_f32, f32_to_f16_bits};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Maximum supported tensor rank (number of dimensions).
pub const MAX_TENSOR_RANK: usize = 8;

/// Expected byte length of a lowercase hexadecimal SHA-256 digest.
pub const SHA256_HEX_LEN: usize = 64;

/// Exclusive upper bound (`2^24 = 16,777,216`) on non-negative integer row
/// indices decoded from IEEE-754 `f32` tensors by `EmbeddingLookup` (every
/// integer in `0..=MAX_EXACT_F32_INDEX` is exactly representable in `f32`, and
/// `EmbeddingLookup` accepts table row counts in `1..=MAX_EXACT_F32_INDEX` so
/// valid indices lie strictly in `0..MAX_EXACT_F32_INDEX`).
pub const MAX_EXACT_F32_INDEX: u32 = 1 << 24;

/// Decode an IEEE-754 `f32` as an exact integer index in `0..table_rows`
/// (`table_rows <= MAX_EXACT_F32_INDEX`) using pure bit inspection.
///
/// Accepts `-0.0` as `0` and rejects negative, fractional, subnormal,
/// non-finite (`NaN`/`±Inf`), `>= 2^24`, and `>= table_rows` values.
#[inline]
pub(crate) fn decode_exact_f32_index(value: f32, table_rows: usize) -> Option<usize> {
    let bits = value.to_bits();
    let idx = if bits == 0 || bits == 0x8000_0000 {
        0u32
    } else if (bits & 0x8000_0000) != 0 {
        return None;
    } else {
        let exp = bits >> 23;
        if !(127..=150).contains(&exp) {
            return None;
        }
        let shift = 150 - exp;
        let frac_mask = (1u32 << shift) - 1;
        let mant = bits & 0x007f_ffff;
        if (mant & frac_mask) != 0 {
            return None;
        }
        (0x0080_0000 | mant) >> shift
    };
    let idx_usize = idx as usize;
    (idx_usize < table_rows).then_some(idx_usize)
}

/// Convert a 16-bit bfloat16 bit pattern to IEEE-754 `f32`, preserving sign,
/// exponent, `-0.0`, `±Inf`, and `NaN` payload bits.
#[inline]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert an IEEE-754 `f32` to a 16-bit bfloat16 bit pattern using
/// round-to-nearest-ties-to-even, quieting `NaN` so it never rounds into `Inf`.
#[inline]
pub const fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        // Preserve sign and upper payload bits while forcing quiet-NaN bit 6.
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Compute the lowercase 64-character hexadecimal SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Constant-time equality comparison for two fixed-size 32-byte digests.
#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn decode_sha256_hex(digest: &str, label: &str) -> ImgResult<[u8; 32]> {
    if digest.len() != SHA256_HEX_LEN
        || !digest
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(ImgError::malformed(
            format!("{label} must be {SHA256_HEX_LEN} lowercase hexadecimal characters"),
            None,
        ));
    }
    let mut out = [0u8; 32];
    hex::decode_to_slice(digest, &mut out).map_err(|e| {
        ImgError::malformed(format!("invalid {label} hexadecimal digest: {e}"), None)
    })?;
    Ok(out)
}

/// Element data type supported by SafeTensors containers and [`TensorSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorDType {
    /// IEEE-754 little-endian 32-bit float (`"F32"`).
    F32,
    /// IEEE-754 little-endian 16-bit binary16 float (`"F16"`).
    F16,
    /// Little-endian 16-bit bfloat16 (`"BF16"`).
    BF16,
    /// Signed 8-bit integer (`"I8"`).
    I8,
    /// Unsigned 8-bit integer (`"U8"`).
    U8,
}

impl TensorDType {
    /// Element width in bytes.
    #[inline]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::I8 | Self::U8 => 1,
        }
    }

    /// Required byte alignment of `data_offsets[0]` inside a SafeTensors data buffer.
    #[inline]
    pub const fn alignment(self) -> usize {
        self.byte_size()
    }

    /// Canonical SafeTensors JSON `dtype` tag.
    #[inline]
    pub const fn safetensors_name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::I8 => "I8",
            Self::U8 => "U8",
        }
    }

    /// Parse a SafeTensors JSON `dtype` tag, failing closed with
    /// [`ImgError::UnsupportedFeature`] for unrecognized or unsupported types.
    pub fn from_safetensors_name(name: &str) -> ImgResult<Self> {
        match name {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "I8" => Ok(Self::I8),
            "U8" => Ok(Self::U8),
            other => Err(ImgError::unsupported(
                format!("unsupported safetensors dtype '{other}'"),
                None,
            )),
        }
    }
}

/// Validated contiguous row-major tensor shape with rank `0..=MAX_TENSOR_RANK`
/// and overflow-checked element count.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct TensorShape {
    dims: Vec<usize>,
}

/// Bounded `u64` dimension list deserializer that fails closed as soon as a
/// JSON/serde sequence exceeds [`MAX_TENSOR_RANK`], without allocating a large
/// temporary `Vec`.
pub(crate) struct BoundedDims(pub(crate) Vec<u64>);

impl<'de> Deserialize<'de> for BoundedDims {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct DimsVisitor;
        impl<'de> serde::de::Visitor<'de> for DimsVisitor {
            type Value = BoundedDims;

            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(
                    f,
                    "a sequence of at most {MAX_TENSOR_RANK} non-negative tensor dimensions"
                )
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut dims =
                    Vec::with_capacity(seq.size_hint().unwrap_or(0).min(MAX_TENSOR_RANK));
                while let Some(d) = seq.next_element::<u64>()? {
                    if dims.len() >= MAX_TENSOR_RANK {
                        return Err(serde::de::Error::custom(format!(
                            "tensor rank exceeds MAX_TENSOR_RANK ({MAX_TENSOR_RANK})"
                        )));
                    }
                    dims.push(d);
                }
                Ok(BoundedDims(dims))
            }
        }
        deserializer.deserialize_seq(DimsVisitor)
    }
}

impl<'de> Deserialize<'de> for TensorShape {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = BoundedDims::deserialize(deserializer)?;
        Self::from_u64_slice(&raw.0).map_err(serde::de::Error::custom)
    }
}

impl TensorShape {
    /// Construct a validated [`TensorShape`] from `usize` dimensions.
    ///
    /// Rank `0` represents a scalar (1 element). Any rank exceeding
    /// [`MAX_TENSOR_RANK`] or overflowing element product returns an error.
    pub fn new(dims: impl Into<Vec<usize>>) -> ImgResult<Self> {
        let dims = dims.into();
        if dims.len() > MAX_TENSOR_RANK {
            return Err(ImgError::malformed_bounds(
                "tensor rank exceeds MAX_TENSOR_RANK",
                None,
                MAX_TENSOR_RANK as u64,
                dims.len() as u64,
            ));
        }
        let mut prod = 1u64;
        for &d in &dims {
            let du = d as u64;
            prod = prod
                .checked_mul(du)
                .ok_or_else(|| ImgError::overflow("tensor_shape_numel", Some(prod), Some(du)))?;
            if usize::try_from(prod).is_err() {
                return Err(ImgError::overflow("tensor_shape_usize", Some(prod), None));
            }
        }
        Ok(Self { dims })
    }

    /// Construct a validated [`TensorShape`] from raw `u64` dimensions (e.g.
    /// parsed from JSON), rejecting overflow and values exceeding `usize::MAX`.
    pub fn from_u64_slice(raw: &[u64]) -> ImgResult<Self> {
        if raw.len() > MAX_TENSOR_RANK {
            return Err(ImgError::malformed_bounds(
                "tensor rank exceeds MAX_TENSOR_RANK",
                None,
                MAX_TENSOR_RANK as u64,
                raw.len() as u64,
            ));
        }
        let mut dims = Vec::with_capacity(raw.len());
        let mut prod = 1u64;
        for &d in raw {
            prod = prod
                .checked_mul(d)
                .ok_or_else(|| ImgError::overflow("tensor_shape_numel", Some(prod), Some(d)))?;
            if usize::try_from(prod).is_err() {
                return Err(ImgError::overflow("tensor_shape_usize", Some(prod), None));
            }
            let du = usize::try_from(d)
                .map_err(|_| ImgError::overflow("tensor_dim_usize", Some(d), None))?;
            dims.push(du);
        }
        Ok(Self { dims })
    }

    /// Slice of dimension extents in row-major order.
    #[inline]
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Number of dimensions (`0` for a scalar).
    #[inline]
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Total element count (guaranteed not to overflow `usize` by construction).
    #[inline]
    pub fn numel(&self) -> usize {
        if self.is_empty() {
            return 0;
        }
        self.dims.iter().copied().product()
    }

    /// Total element count as `u64`.
    #[inline]
    pub fn numel_u64(&self) -> u64 {
        self.numel() as u64
    }

    /// Returns `true` when any dimension is `0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.dims.contains(&0)
    }

    /// Checked total byte length for elements of `dtype`.
    pub fn byte_len(&self, dtype: TensorDType) -> ImgResult<u64> {
        let n = self.numel_u64();
        let elem = dtype.byte_size() as u64;
        n.checked_mul(elem)
            .ok_or_else(|| ImgError::overflow("tensor_byte_len", Some(n), Some(elem)))
    }

    /// Validate that `self` with `dtype` fits inside `budget`'s chunk, live,
    /// total, and platform `usize` limits, returning the byte count.
    pub fn check_budget(&self, dtype: TensorDType, budget: &ResourceBudget) -> ImgResult<u64> {
        let bytes = self.byte_len(dtype)?;
        budget.check_chunk_bytes(bytes)?;
        budget.check_alloc_bytes(bytes)?;
        Ok(bytes)
    }

    /// Unpack a rank-4 `[N, C, H, W]` shape, failing closed on other ranks.
    pub fn as_nchw(&self, context: &str) -> ImgResult<[usize; 4]> {
        match self.dims.as_slice() {
            &[n, c, h, w] => Ok([n, c, h, w]),
            other => Err(ImgError::malformed(
                format!("{context} expects rank-4 [N, C, H, W] shape, got {other:?}"),
                None,
            )),
        }
    }

    /// Unpack a rank-2 `[rows, cols]` shape, failing closed on other ranks.
    pub fn as_2d(&self, context: &str) -> ImgResult<[usize; 2]> {
        match self.dims.as_slice() {
            &[r, c] => Ok([r, c]),
            other => Err(ImgError::malformed(
                format!("{context} expects rank-2 shape, got {other:?}"),
                None,
            )),
        }
    }

    /// Unpack a rank-1 `[len]` shape, failing closed on other ranks.
    pub fn as_1d(&self, context: &str) -> ImgResult<usize> {
        match self.dims.as_slice() {
            &[len] => Ok(len),
            other => Err(ImgError::malformed(
                format!("{context} expects rank-1 shape, got {other:?}"),
                None,
            )),
        }
    }
}

/// Owned contiguous row-major `f32` tensor used across `libimg-ai`
/// pre/post-processing and CPU graph execution.
#[derive(Debug, Clone, PartialEq)]
pub struct AiTensor {
    shape: TensorShape,
    data: Vec<f32>,
}

impl AiTensor {
    /// Construct an [`AiTensor`] from a validated shape and matching `f32` buffer.
    pub fn from_vec(shape: TensorShape, data: Vec<f32>) -> ImgResult<Self> {
        let expected = shape.numel();
        if data.len() != expected {
            return Err(ImgError::malformed_bounds(
                "tensor data length does not match shape element count",
                None,
                expected as u64,
                data.len() as u64,
            ));
        }
        Ok(Self { shape, data })
    }

    /// Construct an [`AiTensor`] after verifying its `f32` byte size against `budget`.
    pub fn from_vec_budgeted(
        shape: TensorShape,
        data: Vec<f32>,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        shape.check_budget(TensorDType::F32, budget)?;
        Self::from_vec(shape, data)
    }

    /// Allocate a zero-filled [`AiTensor`] after checking `budget` (chunk, live,
    /// and total byte caps) before allocation.
    pub fn zeros_budgeted(shape: TensorShape, budget: &ResourceBudget) -> ImgResult<Self> {
        shape.check_budget(TensorDType::F32, budget)?;
        let n = shape.numel();
        Ok(Self {
            shape,
            data: vec![0.0; n],
        })
    }

    /// Tensor shape.
    #[inline]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Dimension extents shortcut.
    #[inline]
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    /// Number of `f32` elements.
    #[inline]
    pub fn numel(&self) -> usize {
        self.data.len()
    }

    /// Storage size in bytes (`numel * 4`).
    #[inline]
    pub fn byte_len(&self) -> u64 {
        (self.data.len() as u64) * 4
    }

    /// Immutable view of contiguous row-major `f32` elements.
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Mutable view of contiguous row-major `f32` elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Consume the tensor and return its underlying `f32` storage.
    #[inline]
    pub fn into_vec(self) -> Vec<f32> {
        self.data
    }

    /// Reinterpret this tensor with a new shape having the exact same element count.
    pub fn reshape(self, new_shape: TensorShape) -> ImgResult<Self> {
        let expected = self.data.len();
        let observed = new_shape.numel();
        if observed != expected {
            return Err(ImgError::malformed_bounds(
                "reshape element count mismatch",
                None,
                expected as u64,
                observed as u64,
            ));
        }
        Ok(Self {
            shape: new_shape,
            data: self.data,
        })
    }

    /// Returns `true` when every element is finite (neither `NaN` nor `±Inf`).
    pub fn is_all_finite(&self) -> bool {
        self.data.iter().all(|v| v.is_finite())
    }

    /// Fail closed if any element is `NaN` or `±Inf`.
    pub fn check_finite(&self, label: &str) -> ImgResult<()> {
        if let Some((idx, &val)) = self.data.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(ImgError::malformed(
                format!("tensor '{label}' contains non-finite value {val} at index {idx}"),
                Some(idx as u64),
            ));
        }
        Ok(())
    }
}

/// Transfer function and 3-channel ordering expected by a vision model or
/// carried by an input raster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorEncoding {
    /// sRGB-encoded `[R, G, B]` in nominal `[0, 1]`.
    #[default]
    SrgbRgb,
    /// Linear-light sRGB/Rec.709 `[R, G, B]`.
    LinearRgb,
    /// sRGB-encoded `[B, G, R]` in nominal `[0, 1]`.
    SrgbBgr,
    /// Linear-light sRGB/Rec.709 `[B, G, R]`.
    LinearBgr,
}

impl ColorEncoding {
    /// Returns `true` when samples are encoded in linear light.
    #[inline]
    pub const fn is_linear(self) -> bool {
        matches!(self, Self::LinearRgb | Self::LinearBgr)
    }

    /// Returns `true` when channel order is `[B, G, R]` instead of `[R, G, B]`.
    #[inline]
    pub const fn is_bgr(self) -> bool {
        matches!(self, Self::SrgbBgr | Self::LinearBgr)
    }

    /// Map a `libimg_core::TransferFn` to an RGB [`ColorEncoding`], failing
    /// closed on unsupported HDR/custom transfer functions.
    pub fn from_transfer_fn(transfer: TransferFn) -> ImgResult<Self> {
        match transfer {
            TransferFn::Srgb | TransferFn::Unspecified => Ok(Self::SrgbRgb),
            TransferFn::Linear => Ok(Self::LinearRgb),
            other => Err(ImgError::unsupported(
                format!("unsupported input transfer function {other:?} for ColorEncoding"),
                None,
            )),
        }
    }
}

/// Named tensor signature entry inside a [`ModelManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorSpec {
    /// Non-empty tensor port name.
    pub name: String,
    /// Expected tensor shape.
    pub shape: TensorShape,
    /// Expected element dtype.
    pub dtype: TensorDType,
}

impl TensorSpec {
    /// Construct a [`TensorSpec`].
    pub fn new(name: impl Into<String>, shape: TensorShape, dtype: TensorDType) -> Self {
        Self {
            name: name.into(),
            shape,
            dtype,
        }
    }
}

/// Stateless model identity and I/O contract (no URLs, paths, or download state).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelManifest {
    /// Human/machine-readable model identifier (non-empty).
    pub name: String,
    /// Lowercase 64-hex SHA-256 digest of the exact `.safetensors` byte buffer.
    pub weights_sha256: String,
    /// Expected input pixel color encoding and channel order.
    pub color_encoding: ColorEncoding,
    /// Expected ordered input tensor specs (non-empty, unique names).
    pub inputs: Vec<TensorSpec>,
    /// Expected ordered output tensor specs (non-empty, unique names).
    pub outputs: Vec<TensorSpec>,
}

impl ModelManifest {
    /// Construct and validate a [`ModelManifest`].
    pub fn new(
        name: impl Into<String>,
        weights_sha256: impl Into<String>,
        color_encoding: ColorEncoding,
        inputs: Vec<TensorSpec>,
        outputs: Vec<TensorSpec>,
    ) -> ImgResult<Self> {
        let manifest = Self {
            name: name.into(),
            weights_sha256: weights_sha256.into(),
            color_encoding,
            inputs,
            outputs,
        };
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validate manifest fields, SHA-256 hex syntax, and unique non-empty port names.
    pub fn validate(&self) -> ImgResult<()> {
        if self.name.trim().is_empty() {
            return Err(ImgError::malformed(
                "model manifest name must be non-empty",
                None,
            ));
        }
        let _ = decode_sha256_hex(&self.weights_sha256, "manifest weights_sha256")?;
        validate_port_specs(&self.inputs, "input")?;
        validate_port_specs(&self.outputs, "output")?;
        Ok(())
    }

    /// Verify a precomputed lowercase 64-hex SHA-256 digest against
    /// `self.weights_sha256` using constant-time byte comparison.
    pub fn verify_digest_hex(&self, observed_hex: &str) -> ImgResult<()> {
        let expected = decode_sha256_hex(&self.weights_sha256, "manifest weights_sha256")?;
        let observed = decode_sha256_hex(observed_hex, "observed weights_sha256")?;
        if !ct_eq_32(&expected, &observed) {
            return Err(ImgError::malformed(
                format!(
                    "model '{}' SHA-256 mismatch: expected {}, observed {}",
                    self.name, self.weights_sha256, observed_hex
                ),
                None,
            ));
        }
        Ok(())
    }

    /// Hash `weights_bytes` with SHA-256 and verify against `self.weights_sha256`.
    pub fn verify_weights(&self, weights_bytes: &[u8]) -> ImgResult<()> {
        self.validate()?;
        let observed = sha256_hex(weights_bytes);
        self.verify_digest_hex(&observed)
    }

    /// Check `budget.max_bytes_read`, hash `weights_bytes` with SHA-256, and
    /// verify against `self.weights_sha256`.
    pub fn verify_weights_budgeted(
        &self,
        weights_bytes: &[u8],
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        budget.validate()?;
        budget.check_bytes_read(weights_bytes.len() as u64)?;
        self.verify_weights(weights_bytes)
    }

    /// Validate this manifest and verify that `input_shapes` and `output_shapes`
    /// match the declared `inputs` and `outputs` port counts and shapes in order.
    pub fn validate_io_shapes(
        &self,
        input_shapes: &[TensorShape],
        output_shapes: &[TensorShape],
    ) -> ImgResult<()> {
        self.validate()?;
        check_manifest_shapes(&self.name, "input", &self.inputs, input_shapes)?;
        check_manifest_shapes(&self.name, "output", &self.outputs, output_shapes)?;
        Ok(())
    }

    /// Compute the checked `(total_f32_bytes, max_single_f32_bytes)` required
    /// to materialize all declared input and output ports as `f32` tensors.
    pub(crate) fn io_f32_footprint(&self) -> ImgResult<(u64, u64)> {
        let mut total = 0u64;
        let mut max_single = 0u64;
        for spec in self.inputs.iter().chain(self.outputs.iter()) {
            let bytes = spec.shape.byte_len(TensorDType::F32)?;
            total = total.checked_add(bytes).ok_or_else(|| {
                ImgError::overflow("manifest_io_f32_bytes", Some(total), Some(bytes))
            })?;
            max_single = max_single.max(bytes);
        }
        Ok((total, max_single))
    }
}

fn check_manifest_shapes(
    manifest_name: &str,
    role: &str,
    specs: &[TensorSpec],
    observed: &[TensorShape],
) -> ImgResult<()> {
    if specs.len() != observed.len() {
        return Err(ImgError::malformed_bounds(
            format!("model manifest '{manifest_name}' {role} port count mismatch"),
            None,
            specs.len() as u64,
            observed.len() as u64,
        ));
    }
    for (idx, (spec, got)) in specs.iter().zip(observed.iter()).enumerate() {
        if &spec.shape != got {
            return Err(ImgError::malformed(
                format!(
                    "model manifest '{manifest_name}' {role}[{idx}] ('{}') expects shape {:?}, got {:?}",
                    spec.name,
                    spec.shape.dims(),
                    got.dims()
                ),
                None,
            ));
        }
    }
    Ok(())
}

fn validate_port_specs(specs: &[TensorSpec], role: &str) -> ImgResult<()> {
    if specs.is_empty() {
        return Err(ImgError::malformed(
            format!("model manifest must declare at least one {role} tensor"),
            None,
        ));
    }
    let mut seen = std::collections::BTreeSet::new();
    for spec in specs {
        if spec.name.trim().is_empty() {
            return Err(ImgError::malformed(
                format!("model manifest {role} tensor name must be non-empty"),
                None,
            ));
        }
        if !seen.insert(spec.name.as_str()) {
            return Err(ImgError::malformed(
                format!(
                    "duplicate model manifest {role} tensor name '{}'",
                    spec.name
                ),
                None,
            ));
        }
        let _ = spec.shape.byte_len(spec.dtype)?;
    }
    Ok(())
}
