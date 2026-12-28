use crate::canonical::{canonical_sha256_hex, check_finite, check_opt_finite};
use crate::error::{Result, SchemaError};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SCHEMA_VERSION_V1: &str = "libimg.bench.v1";

fn require_schema_version(found: &str) -> Result<()> {
    if found == SCHEMA_VERSION_V1 {
        Ok(())
    } else {
        Err(SchemaError::UnsupportedSchemaVersion {
            expected: SCHEMA_VERSION_V1.to_string(),
            found: found.to_string(),
        })
    }
}

fn require_non_empty(val: &str, field: &str) -> Result<()> {
    if val.trim().is_empty() {
        Err(SchemaError::Validation {
            field: field.to_string(),
            message: "must not be empty".to_string(),
        })
    } else {
        Ok(())
    }
}

fn require_sha256_hex(val: &str, field: &str) -> Result<()> {
    if val.len() == 64 && val.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        Ok(())
    } else {
        Err(SchemaError::Validation {
            field: field.to_string(),
            message: "must be a 64-character lowercase hex SHA-256 digest".to_string(),
        })
    }
}

fn require_opt_sha256_hex(val: Option<&str>, field: &str) -> Result<()> {
    if let Some(s) = val {
        require_sha256_hex(s, field)?;
    }
    Ok(())
}

// ============================================================================
// Closed Domain Enums
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UnsafeTier {
    ForbidUnsafe,
    IsolatedSimdAsm,
    IpcSandboxed,
    NativeCCpp,
}

impl UnsafeTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ForbidUnsafe => "forbid_unsafe",
            Self::IsolatedSimdAsm => "isolated_simd_asm",
            Self::IpcSandboxed => "ipc_sandboxed",
            Self::NativeCCpp => "native_c_cpp",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FairnessTier {
    MatchedLlvm,
    UpstreamDefault,
    PureSafe,
    WasmSimd128,
    WasmScalar,
    BrowserWebgpu,
}

impl FairnessTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MatchedLlvm => "matched_llvm",
            Self::UpstreamDefault => "upstream_default",
            Self::PureSafe => "pure_safe",
            Self::WasmSimd128 => "wasm_simd128",
            Self::WasmScalar => "wasm_scalar",
            Self::BrowserWebgpu => "browser_webgpu",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CorpusSlice {
    CiFast,
    Full,
    Adversarial,
}

impl CorpusSlice {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CiFast => "ci_fast",
            Self::Full => "full",
            Self::Adversarial => "adversarial",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AdversarialBombClass {
    B1PngDeflate,
    B2ExtremeAspectOverflow,
    B3JpegScanBomb,
    B4CyclicIfdChain,
    B5MetadataChunkBomb,
    B6AnimatedFrameBomb,
    B7IsobmffGridBoxLoop,
    B8JxlModularAmp,
    B9ExrCorruptChunk,
    B10TruncatedOrOpcodeOverflow,
    OssFuzz,
    DamagedCorpus,
}

impl AdversarialBombClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::B1PngDeflate => "b1_png_deflate",
            Self::B2ExtremeAspectOverflow => "b2_extreme_aspect_overflow",
            Self::B3JpegScanBomb => "b3_jpeg_scan_bomb",
            Self::B4CyclicIfdChain => "b4_cyclic_ifd_chain",
            Self::B5MetadataChunkBomb => "b5_metadata_chunk_bomb",
            Self::B6AnimatedFrameBomb => "b6_animated_frame_bomb",
            Self::B7IsobmffGridBoxLoop => "b7_isobmff_grid_box_loop",
            Self::B8JxlModularAmp => "b8_jxl_modular_amp",
            Self::B9ExrCorruptChunk => "b9_exr_corrupt_chunk",
            Self::B10TruncatedOrOpcodeOverflow => "b10_truncated_or_opcode_overflow",
            Self::OssFuzz => "oss_fuzz",
            Self::DamagedCorpus => "damaged_corpus",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum SizeClass {
    S0,
    S1,
    S2,
    S3,
    S4,
    #[serde(rename = "strip")]
    Strip,
}

impl SizeClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::S0 => "S0",
            Self::S1 => "S1",
            Self::S2 => "S2",
            Self::S3 => "S3",
            Self::S4 => "S4",
            Self::Strip => "strip",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum BitstreamTier {
    A,
    #[serde(rename = "A-")]
    AMinus,
    B,
    #[serde(rename = "C+")]
    CPlus,
    C,
    #[serde(rename = "C-")]
    CMinus,
}

impl BitstreamTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::AMinus => "A-",
            Self::B => "B",
            Self::CPlus => "C+",
            Self::C => "C",
            Self::CMinus => "C-",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum TransportProfile {
    #[serde(rename = "T_mem")]
    TMem,
    #[serde(rename = "T_warm_fs")]
    TWarmFs,
    #[serde(rename = "T_cold_ooc")]
    TColdOoc,
    #[serde(rename = "T_stream")]
    TStream,
    #[serde(rename = "T_range_http")]
    TRangeHttp,
}

impl TransportProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TMem => "T_mem",
            Self::TWarmFs => "T_warm_fs",
            Self::TColdOoc => "T_cold_ooc",
            Self::TStream => "T_stream",
            Self::TRangeHttp => "T_range_http",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum MaskTopology {
    T1,
    T2,
    T3,
    T4,
    T5,
}

impl MaskTopology {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::T1 => "T1",
            Self::T2 => "T2",
            Self::T3 => "T3",
            Self::T4 => "T4",
            Self::T5 => "T5",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MaskKind {
    Binary,
    AlphaU8,
    AlphaU16,
    Mixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BenchTier {
    MicroKernel,
    Pipeline,
    E2eServing,
}

impl BenchTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MicroKernel => "micro_kernel",
            Self::Pipeline => "pipeline",
            Self::E2eServing => "e2e_serving",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ComparisonMode {
    BitExact,
    KernelEquivalent,
    TaskEquivalent,
}

impl ComparisonMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BitExact => "bit_exact",
            Self::KernelEquivalent => "kernel_equivalent",
            Self::TaskEquivalent => "task_equivalent",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OperationKind {
    BuiltinDag,
    CompiledKernel,
}

impl OperationKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BuiltinDag => "builtin_dag",
            Self::CompiledKernel => "compiled_kernel",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum MultiRepRegime {
    R0,
    R1,
    R2,
    R3,
    R4,
    R5,
}

impl MultiRepRegime {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::R0 => "R0",
            Self::R1 => "R1",
            Self::R2 => "R2",
            Self::R3 => "R3",
            Self::R4 => "R4",
            Self::R5 => "R5",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum OracleClass {
    Class1,
    Class2,
    Class3,
    Class4,
    Class5,
}

impl OracleClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Class1 => "Class1",
            Self::Class2 => "Class2",
            Self::Class3 => "Class3",
            Self::Class4 => "Class4",
            Self::Class5 => "Class5",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SanitizerMode {
    None,
    Asan,
    Msan,
    Ubsan,
    AsanUbsan,
    WasmSan,
}

impl SanitizerMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Asan => "asan",
            Self::Msan => "msan",
            Self::Ubsan => "ubsan",
            Self::AsanUbsan => "asan_ubsan",
            Self::WasmSan => "wasm_san",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WasmFeaturesProfile {
    Minimal,
    WebDefault,
    FullRawHdr,
}

impl WasmFeaturesProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::WebDefault => "web_default",
            Self::FullRawHdr => "full_raw_hdr",
        }
    }
}

// ============================================================================
// 1. HostEnvSpec (Machine)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GpuDeviceSpec {
    pub vendor: String,
    pub adapter: String,
    pub backend: String,
    pub driver_version: String,
    pub unified_memory: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WasmHostSpec {
    pub kind: String,
    pub version: String,
    pub simd128: bool,
    pub threads_sab: bool,
    pub coop_coep: bool,
    pub webgpu_adapter: Option<String>,
}

/// Optional runtime-probed hardware capability snapshot (including Apple Silicon
/// P/E-core topology, ISA flags, and unified-memory GPU attributes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TargetCapabilitiesSpec {
    pub simd_level: String,
    pub vector_lanes_f32: u32,
    pub performance_cores: u32,
    pub efficiency_cores: u32,
    pub cacheline_bytes: u32,
    pub unified_memory: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unified_memory_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_architecture: Option<String>,
    pub is_apple_gpu: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_core_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_dynamic_caching: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_mappable_primary_buffers: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_max_buffer_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_max_workgroup_storage_bytes: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub isa_flags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HostEnvSpec {
    pub schema_version: String,
    pub machine_id: String,
    pub os: String,
    pub arch: String,
    pub cpu_model: String,
    pub cpu_features: Vec<String>,
    pub physical_cores: u32,
    pub logical_cores: u32,
    pub l1d_bytes: u64,
    pub l2_bytes: u64,
    pub l3_bytes: u64,
    pub ram_bytes: u64,
    pub allocator: String,
    pub governor: String,
    pub gpu: Option<GpuDeviceSpec>,
    pub wasm_host: Option<WasmHostSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub os_kernel: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numa_nodes: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turbo_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smt_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_triad_gb_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rapl_available: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_capabilities: Option<TargetCapabilitiesSpec>,
}

impl HostEnvSpec {
    pub fn validate(&self) -> Result<()> {
        require_schema_version(&self.schema_version)?;
        require_non_empty(&self.machine_id, "host_env.machine_id")?;
        require_non_empty(&self.os, "host_env.os")?;
        require_non_empty(&self.arch, "host_env.arch")?;
        require_non_empty(&self.cpu_model, "host_env.cpu_model")?;
        check_opt_finite(self.stream_triad_gb_s, "host_env.stream_triad_gb_s")?;
        if self.physical_cores == 0 || self.logical_cores == 0 || self.ram_bytes == 0 {
            return Err(SchemaError::Validation {
                field: "host_env".to_string(),
                message: "core counts and ram_bytes must be > 0".to_string(),
            });
        }
        if let Some(tc) = &self.target_capabilities {
            require_non_empty(&tc.simd_level, "host_env.target_capabilities.simd_level")?;
            if tc.vector_lanes_f32 == 0 || tc.cacheline_bytes == 0 {
                return Err(SchemaError::Validation {
                    field: "host_env.target_capabilities".to_string(),
                    message: "vector_lanes_f32 and cacheline_bytes must be > 0".to_string(),
                });
            }
        }
        Ok(())
    }

    pub fn canonical_sha256(&self) -> Result<String> {
        self.validate()?;
        canonical_sha256_hex(self)
    }
}

// ============================================================================
// 2. BinarySpec (with Paired Unsafe / RAW Tiers & BuildProvenance)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LinkedDepSpec {
    pub name: String,
    pub version_or_commit: String,
    pub sha256: Option<String>,
    pub license: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WasmArtifactSpec {
    pub toolchain: String,
    pub wasm_opt_flags: String,
    pub raw_bytes: u64,
    pub gzip_bytes: u64,
    pub brotli_bytes: u64,
    pub features_profile: WasmFeaturesProfile,
    pub shared_memory: bool,
    pub max_memory_pages_64k: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BuildProvenance {
    pub compiler: String,
    pub opt_level: String,
    pub lto: String,
    pub codegen_units: Option<u32>,
    pub target_cpu: String,
    pub pgo: Option<String>,
    pub allocator: String,
    #[serde(default)]
    pub linked_deps: Vec<LinkedDepSpec>,
    pub wasm_artifact: Option<WasmArtifactSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_dirty: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_triple: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rustflags: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cflags: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cxxflags: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub features: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_timestamp_utc: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BinarySpec {
    pub schema_version: String,
    pub binary_id: String,
    pub library_name: String,
    pub version_or_commit: String,
    pub license: String,
    pub unsafe_tier: UnsafeTier,
    pub fairness_tier: FairnessTier,
    pub build: BuildProvenance,
    pub runtime_tuning: BTreeMap<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub invocation_args: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env_overrides: BTreeMap<String, String>,
}

impl BinarySpec {
    pub fn validate(&self) -> Result<()> {
        require_schema_version(&self.schema_version)?;
        require_non_empty(&self.binary_id, "binary.binary_id")?;
        require_non_empty(&self.library_name, "binary.library_name")?;
        require_non_empty(&self.version_or_commit, "binary.version_or_commit")?;
        require_non_empty(&self.license, "binary.license")?;
        require_non_empty(&self.build.compiler, "binary.build.compiler")?;
        require_opt_sha256_hex(
            self.build.binary_sha256.as_deref(),
            "binary.build.binary_sha256",
        )?;
        for (idx, dep) in self.build.linked_deps.iter().enumerate() {
            require_opt_sha256_hex(
                dep.sha256.as_deref(),
                &format!("binary.build.linked_deps[{idx}].sha256"),
            )?;
        }
        Ok(())
    }

    pub fn canonical_sha256(&self) -> Result<String> {
        self.validate()?;
        canonical_sha256_hex(self)
    }
}

/// Collection of pinned `BinarySpec` baselines loaded from `configs/bench/baselines/*.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BaselineManifest {
    pub schema_version: String,
    pub bundle_id: String,
    pub binaries: Vec<BinarySpec>,
}

impl BaselineManifest {
    pub fn from_toml_str(input: &str) -> Result<Self> {
        let parsed: Self = toml::from_str(input)?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn validate(&self) -> Result<()> {
        require_schema_version(&self.schema_version)?;
        require_non_empty(&self.bundle_id, "baseline_manifest.bundle_id")?;
        if self.binaries.is_empty() {
            return Err(SchemaError::Validation {
                field: "baseline_manifest.binaries".to_string(),
                message: "must contain at least one BinarySpec".to_string(),
            });
        }
        for b in &self.binaries {
            b.validate()?;
        }
        Ok(())
    }
}

// ============================================================================
// 3. InputSpec (Assets + Transport + Sparse Mask)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ColorMetadata {
    pub primaries: String,
    pub transfer: String,
    pub cicp: Option<[u8; 4]>,
    pub icc_sha256: Option<String>,
    pub has_gain_map: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AssetSpec {
    pub asset_id: String,
    pub sha256: String,
    pub byte_len: u64,
    pub format_family: String,
    pub format_variant: String,
    pub bitstream_tier: BitstreamTier,
    pub tile_grid: Option<[u32; 2]>,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub channels: u32,
    pub sample_type: String,
    pub layout: String,
    pub alpha_mode: String,
    pub color: ColorMetadata,
    pub cfa_pattern: Option<String>,
    pub theoretical_min_bytes_for_op: u64,
    pub derived_from: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TransportSpec {
    pub profile: TransportProfile,
    pub api: String,
    pub chunk_bytes: Option<u64>,
    pub rtt_ms: f64,
    pub bandwidth_mbps: Option<f64>,
    pub coalesce_max_gap_bytes: u64,
    pub cold_evict: bool,
    pub verify_mincore_zero: bool,
    pub cgroup_memory_max_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MaskSpec {
    pub topology: MaskTopology,
    pub alpha: f64,
    pub kind: MaskKind,
    pub tile_count_k: Option<u32>,
    pub halo_radius_px: u32,
    pub stencil_mode: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputSpec {
    pub schema_version: String,
    pub input_id: String,
    pub corpus_slice: CorpusSlice,
    pub bomb_class: Option<AdversarialBombClass>,
    pub size_class: SizeClass,
    pub assets: Vec<AssetSpec>,
    pub transport: TransportSpec,
    pub mask: Option<MaskSpec>,
}

impl InputSpec {
    pub fn validate(&self) -> Result<()> {
        require_schema_version(&self.schema_version)?;
        require_non_empty(&self.input_id, "input.input_id")?;
        if self.corpus_slice == CorpusSlice::Adversarial && self.bomb_class.is_none() {
            return Err(SchemaError::Validation {
                field: "input.bomb_class".to_string(),
                message: "adversarial corpus inputs must classify bomb_class".to_string(),
            });
        }
        if self.assets.is_empty() {
            return Err(SchemaError::Validation {
                field: "input.assets".to_string(),
                message: "must contain at least one asset".to_string(),
            });
        }
        for (idx, a) in self.assets.iter().enumerate() {
            require_non_empty(&a.asset_id, &format!("input.assets[{idx}].asset_id"))?;
            require_sha256_hex(&a.sha256, &format!("input.assets[{idx}].sha256"))?;
            require_opt_sha256_hex(
                a.color.icc_sha256.as_deref(),
                &format!("input.assets[{idx}].color.icc_sha256"),
            )?;
            if a.width == 0 || a.height == 0 || a.frames == 0 || a.channels == 0 {
                return Err(SchemaError::Validation {
                    field: format!("input.assets[{idx}]"),
                    message: "width, height, frames, and channels must be >= 1".to_string(),
                });
            }
        }
        check_finite(self.transport.rtt_ms, "input.transport.rtt_ms")?;
        check_opt_finite(
            self.transport.bandwidth_mbps,
            "input.transport.bandwidth_mbps",
        )?;
        if self.transport.rtt_ms < 0.0 {
            return Err(SchemaError::Validation {
                field: "input.transport.rtt_ms".to_string(),
                message: "must be >= 0.0".to_string(),
            });
        }
        if let Some(m) = &self.mask {
            check_finite(m.alpha, "input.mask.alpha")?;
            if !(0.0..=1.0).contains(&m.alpha) {
                return Err(SchemaError::Validation {
                    field: "input.mask.alpha".to_string(),
                    message: "must be in [0.0, 1.0]".to_string(),
                });
            }
        }
        Ok(())
    }

    pub fn canonical_sha256(&self) -> Result<String> {
        self.validate()?;
        canonical_sha256_hex(self)
    }
}

// ============================================================================
// 4. TestSpec (Math Contract, Operation DAG / Compiled Kernel, Budgets)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FilterContract {
    pub name: String,
    pub scale: f64,
    pub antialiased: bool,
    pub pre_shrink_gap: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MathContract {
    pub working_precision: String,
    pub transfer_space: String,
    pub alpha_mode: String,
    pub filter: Option<FilterContract>,
    pub allow_shrink_on_load: bool,
    pub allow_fast_dct_or_upsample: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DagNodeSpec {
    pub id: String,
    pub op: String,
    pub params: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CompiledKernelRef {
    pub abi: String,
    pub symbol_or_entry: String,
    pub artifact_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OperationSpec {
    pub kind: OperationKind,
    pub nodes: Vec<DagNodeSpec>,
    pub edges: Vec<[String; 2]>,
    pub compiled_kernel: Option<CompiledKernelRef>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MultiRepSpec {
    pub regime: MultiRepRegime,
    pub idle_gap_ms: Option<u64>,
    pub dirty_frac: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OracleSpec {
    pub class: OracleClass,
    pub metrics: Vec<String>,
    pub thresholds: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResourceBudget {
    pub max_live_bytes: u64,
    pub max_total_bytes: u64,
    pub max_bytes_read: Option<u64>,
    pub max_wall_ms: u64,
    pub max_scans: Option<u32>,
    pub max_frames: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TestSpec {
    pub schema_version: String,
    pub test_id: String,
    pub tier: BenchTier,
    pub comparison_mode: ComparisonMode,
    pub math_contract: MathContract,
    pub operation: OperationSpec,
    pub multi_rep: Option<MultiRepSpec>,
    pub oracle: OracleSpec,
    pub budget: ResourceBudget,
}

impl TestSpec {
    pub fn validate(&self) -> Result<()> {
        require_schema_version(&self.schema_version)?;
        require_non_empty(&self.test_id, "test.test_id")?;
        if let Some(f) = &self.math_contract.filter {
            check_finite(f.scale, "test.math_contract.filter.scale")?;
            check_finite(f.pre_shrink_gap, "test.math_contract.filter.pre_shrink_gap")?;
        }
        if let Some(mr) = &self.multi_rep {
            check_opt_finite(mr.dirty_frac, "test.multi_rep.dirty_frac")?;
        }
        for (k, v) in &self.oracle.thresholds {
            check_finite(*v, &format!("test.oracle.thresholds.{k}"))?;
        }
        if self.operation.kind == OperationKind::BuiltinDag && self.operation.nodes.is_empty() {
            return Err(SchemaError::Validation {
                field: "test.operation.nodes".to_string(),
                message: "builtin_dag requires at least one node".to_string(),
            });
        }
        if self.operation.kind == OperationKind::CompiledKernel {
            let ck =
                self.operation
                    .compiled_kernel
                    .as_ref()
                    .ok_or_else(|| SchemaError::Validation {
                        field: "test.operation.compiled_kernel".to_string(),
                        message: "compiled_kernel requires compiled_kernel metadata".to_string(),
                    })?;
            require_opt_sha256_hex(
                ck.artifact_sha256.as_deref(),
                "test.operation.compiled_kernel.artifact_sha256",
            )?;
        }
        if self.budget.max_live_bytes == 0
            || self.budget.max_total_bytes == 0
            || self.budget.max_wall_ms == 0
        {
            return Err(SchemaError::Validation {
                field: "test.budget".to_string(),
                message: "max_live_bytes, max_total_bytes, and max_wall_ms must be > 0".to_string(),
            });
        }
        Ok(())
    }

    pub fn canonical_sha256(&self) -> Result<String> {
        self.validate()?;
        canonical_sha256_hex(self)
    }
}

// ============================================================================
// 5. TrialSpec (Content-Addressed Composition)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CachePolicy {
    pub op_cache_bytes: u64,
    pub tile_cache_bytes: u64,
    pub rep_cache_multiple: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExecutionConfig {
    pub threads: u32,
    pub worker_pool_m: u32,
    pub inner_threads_n: u32,
    pub warmup_iters: u32,
    pub min_samples: u32,
    pub target_rel_ci_pct: f64,
    pub max_wall_s: f64,
    pub cpu_pinning: String,
    pub interleave_order: String,
    pub cache_policy: CachePolicy,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrialSpec {
    pub schema_version: String,
    pub trial_id: String,
    pub trial_spec_sha256: String,
    pub binary_spec_sha256: String,
    pub input_spec_sha256: String,
    pub test_spec_sha256: String,
    pub host_env_sha256: String,
    pub binary: BinarySpec,
    pub input: InputSpec,
    pub test: TestSpec,
    pub host_env: HostEnvSpec,
    pub execution: ExecutionConfig,
}

#[derive(Serialize)]
struct TrialDigestPayload<'a> {
    schema_version: &'a str,
    trial_id: &'a str,
    binary_spec_sha256: &'a str,
    input_spec_sha256: &'a str,
    test_spec_sha256: &'a str,
    host_env_sha256: &'a str,
    execution: &'a ExecutionConfig,
}

impl TrialSpec {
    /// Construct a `TrialSpec` and compute all five canonical SHA-256 digests automatically.
    pub fn build(
        trial_id: impl Into<String>,
        binary: BinarySpec,
        input: InputSpec,
        test: TestSpec,
        host_env: HostEnvSpec,
        execution: ExecutionConfig,
    ) -> Result<Self> {
        let trial_id = trial_id.into();
        let binary_spec_sha256 = binary.canonical_sha256()?;
        let input_spec_sha256 = input.canonical_sha256()?;
        let test_spec_sha256 = test.canonical_sha256()?;
        let host_env_sha256 = host_env.canonical_sha256()?;

        let mut spec = Self {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            trial_id,
            trial_spec_sha256: String::new(),
            binary_spec_sha256,
            input_spec_sha256,
            test_spec_sha256,
            host_env_sha256,
            binary,
            input,
            test,
            host_env,
            execution,
        };
        spec.trial_spec_sha256 = spec.compute_trial_digest()?;
        spec.validate()?;
        Ok(spec)
    }

    pub fn compute_trial_digest(&self) -> Result<String> {
        canonical_sha256_hex(&TrialDigestPayload {
            schema_version: &self.schema_version,
            trial_id: &self.trial_id,
            binary_spec_sha256: &self.binary_spec_sha256,
            input_spec_sha256: &self.input_spec_sha256,
            test_spec_sha256: &self.test_spec_sha256,
            host_env_sha256: &self.host_env_sha256,
            execution: &self.execution,
        })
    }

    pub fn validate(&self) -> Result<()> {
        require_schema_version(&self.schema_version)?;
        require_non_empty(&self.trial_id, "trial.trial_id")?;
        if self.execution.threads == 0
            || self.execution.worker_pool_m == 0
            || self.execution.inner_threads_n == 0
            || self.execution.min_samples == 0
        {
            return Err(SchemaError::Validation {
                field: "trial.execution".to_string(),
                message: "threads, worker_pool_m, inner_threads_n, and min_samples must be >= 1"
                    .to_string(),
            });
        }
        check_finite(
            self.execution.target_rel_ci_pct,
            "trial.execution.target_rel_ci_pct",
        )?;
        check_finite(self.execution.max_wall_s, "trial.execution.max_wall_s")?;
        check_opt_finite(
            self.execution.cache_policy.rep_cache_multiple,
            "trial.execution.cache_policy.rep_cache_multiple",
        )?;

        let bin_sha = self.binary.canonical_sha256()?;
        if bin_sha != self.binary_spec_sha256 {
            return Err(SchemaError::DigestMismatch {
                field: "binary_spec_sha256".to_string(),
                expected: bin_sha,
                found: self.binary_spec_sha256.clone(),
            });
        }
        let inp_sha = self.input.canonical_sha256()?;
        if inp_sha != self.input_spec_sha256 {
            return Err(SchemaError::DigestMismatch {
                field: "input_spec_sha256".to_string(),
                expected: inp_sha,
                found: self.input_spec_sha256.clone(),
            });
        }
        let tst_sha = self.test.canonical_sha256()?;
        if tst_sha != self.test_spec_sha256 {
            return Err(SchemaError::DigestMismatch {
                field: "test_spec_sha256".to_string(),
                expected: tst_sha,
                found: self.test_spec_sha256.clone(),
            });
        }
        let hst_sha = self.host_env.canonical_sha256()?;
        if hst_sha != self.host_env_sha256 {
            return Err(SchemaError::DigestMismatch {
                field: "host_env_sha256".to_string(),
                expected: hst_sha,
                found: self.host_env_sha256.clone(),
            });
        }
        let trl_sha = self.compute_trial_digest()?;
        if trl_sha != self.trial_spec_sha256 {
            return Err(SchemaError::DigestMismatch {
                field: "trial_spec_sha256".to_string(),
                expected: trl_sha,
                found: self.trial_spec_sha256.clone(),
            });
        }
        Ok(())
    }
}

// ============================================================================
// 6. RunMetadata & ResultsSpec (JSONL Record + Adversarial Safety Gates)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RunMetadata {
    pub schema_version: String,
    pub run_id: String,
    pub started_at_utc: String,
    pub finished_at_utc: Option<String>,
    pub git_sha: String,
    pub suite_id: String,
    pub corpus_slice: CorpusSlice,
    pub notes: Option<String>,
}

impl RunMetadata {
    pub fn validate(&self) -> Result<()> {
        require_schema_version(&self.schema_version)?;
        require_non_empty(&self.run_id, "run.run_id")?;
        require_non_empty(&self.started_at_utc, "run.started_at_utc")?;
        require_non_empty(&self.git_sha, "run.git_sha")?;
        require_non_empty(&self.suite_id, "run.suite_id")?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GpuTimingMetrics {
    pub t_cold_init_ns: u64,
    pub t_kernel_pipelined_ns: u64,
    pub t_e2e_host_pageable_ns: u64,
    pub t_e2e_host_pinned_ns: u64,
    pub t_e2e_unified_shared_ns: Option<u64>,
    pub t_chain_k_ns: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WasmTimingMetrics {
    pub fetch_compile_ms: f64,
    pub instantiate_ms: f64,
    pub first_op_ms: f64,
    pub js_bridge_copy_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ServingTimingMetrics {
    pub req_per_s: f64,
    pub goodput_mp_s: f64,
    pub error_rate: f64,
    pub lock_wait_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TimingMetrics {
    pub runs: u32,
    pub iters_per_run: u32,
    pub median_ns: u64,
    pub mad_ns: u64,
    pub iqr_ns: u64,
    pub ci95_low_ns: u64,
    pub ci95_high_ns: u64,
    pub p95_ns: u64,
    pub p99_ns: u64,
    pub min_ns: u64,
    pub cpu_time_ns: u64,
    pub cpu_over_wall: f64,
    pub ttff_ns: Option<u64>,
    pub cold_init_ns: Option<u64>,
    pub strong_scaling_s: Option<f64>,
    pub parallel_eff_e: Option<f64>,
    pub gpu: Option<GpuTimingMetrics>,
    pub wasm: Option<WasmTimingMetrics>,
    pub serving: Option<ServingTimingMetrics>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub samples_ns: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ThroughputMetrics {
    pub src_mp_s: f64,
    pub dst_mp_s: f64,
    pub src_mb_s: f64,
    pub dst_mb_s: f64,
    pub arithmetic_intensity: Option<f64>,
    pub dram_amplification: Option<f64>,
    pub fusion_speedup: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MemoryMetrics {
    pub vm_hwm_bytes: u64,
    pub rss_baseline_bytes: u64,
    pub peak_live_bytes: u64,
    pub total_alloc_bytes: u64,
    pub alloc_count: u64,
    pub wsa: f64,
    pub temp_disk_bytes: u64,
    pub major_page_faults: u64,
    pub minor_page_faults: u64,
    pub vram_peak_bytes: Option<u64>,
    pub h2d_bytes: Option<u64>,
    pub d2h_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MultiRepMetrics {
    pub regime: MultiRepRegime,
    pub t_conv_ns: u64,
    pub tiles_converted: u64,
    pub bytes_converted: u64,
    pub retained_cache_ratio: f64,
    pub cache_hit_rate: f64,
    pub eviction_count: u64,
    pub redundant_conversion_bytes: u64,
    pub breakeven_k_star: Option<u32>,
    pub dirty_sync_ratio: Option<f64>,
    pub fg_gain_vs_r1: Option<f64>,
    pub fg_delta_p50_ns: Option<i64>,
    pub fg_delta_p99_ns: Option<i64>,
    pub cancel_latency_ns: Option<u64>,
    pub wasted_sync_ratio: Option<f64>,
    pub total_all_threads_cpu_ns: u64,
    pub total_all_threads_dram_bytes: u64,
    pub total_all_threads_joules: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SparseMaskMetrics {
    pub alpha: f64,
    pub topology: MaskTopology,
    pub halo_radius_px: u32,
    pub mask_build_ns: u64,
    pub mask_bytes: u64,
    pub mask_bytes_per_frame_px: f64,
    pub speedup_vs_dense: Option<f64>,
    pub overhead_at_full: Option<f64>,
    pub active_mp_s: f64,
    pub tiles_empty_frac: f64,
    pub tiles_full_frac: f64,
    pub tiles_partial_bin_frac: f64,
    pub tiles_partial_alpha_frac: f64,
    pub halo_dilated_frac: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TransportMetrics {
    pub profile: TransportProfile,
    pub file_size_bytes: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub file_fraction_read: f64,
    pub theoretical_min_bytes: u64,
    pub read_amplification: Option<f64>,
    pub range_requests: u64,
    pub coalesced_ranges: u64,
    pub header_ingest_bytes: u64,
    pub seek_count: u64,
    pub backward_seeks: u64,
    pub redundant_tiles: u64,
    pub redundant_bytes: u64,
    pub fileopen_ns: u64,
    pub fileio_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FidelityMetrics {
    pub passed: bool,
    pub oracle_class: OracleClass,
    pub exact_bit_mismatches: Option<u64>,
    pub max_abs_err: Option<f64>,
    pub rmse: Option<f64>,
    pub de00_p95: Option<f64>,
    pub de00_max: Option<f64>,
    pub ssimulacra2: Option<f64>,
    pub butteraugli: Option<f64>,
    pub hdr_flip_mean: Option<f64>,
    pub bpp: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psnr_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stripe_psnr_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fc_rms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub de00_mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hl_rmse: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EnergyMetrics {
    pub pkg_uj: u64,
    pub dram_uj: Option<u64>,
    pub gpu_uj: Option<u64>,
    pub total_energy_uj: u64,
    pub edp_j_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cycles: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llc_misses: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_misses: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResultsSpec {
    pub schema_version: String,
    pub run_id: String,
    pub trial_id: String,
    pub trial_date_utc: String,
    pub started_at_utc: String,
    pub finished_at_utc: String,
    pub trial_spec_sha256: String,
    pub binary_spec_sha256: String,
    pub input_spec_sha256: String,
    pub test_spec_sha256: String,
    pub host_env_sha256: String,
    pub pre_temp_c: Option<f64>,
    pub post_temp_c: Option<f64>,
    pub pre_freq_mhz: Option<f64>,
    pub post_freq_mhz: Option<f64>,
    pub temp_drift_ok: bool,
    pub pitfall_guards_passed: Vec<String>,
    pub valid_for_ranking: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalid_reason: Option<String>,
    // First-class adversarial & parser-safety fields (§2.3 & §4.3.3)
    pub budget_honored: bool,
    pub leaked_bytes: u64,
    pub crash_or_ub: bool,
    pub abort_latency_ns: Option<u64>,
    pub abort_peak_bytes: Option<u64>,
    pub sanitizer_mode: SanitizerMode,
    // Eight mandatory measurement groups
    pub timing: TimingMetrics,
    pub throughput: ThroughputMetrics,
    pub memory: MemoryMetrics,
    pub multi_rep: Option<MultiRepMetrics>,
    pub sparse_mask: Option<SparseMaskMetrics>,
    pub transport: TransportMetrics,
    pub fidelity: FidelityMetrics,
    pub energy: Option<EnergyMetrics>,
}

impl ResultsSpec {
    pub fn validate(&self) -> Result<()> {
        require_schema_version(&self.schema_version)?;
        require_non_empty(&self.run_id, "results.run_id")?;
        require_non_empty(&self.trial_id, "results.trial_id")?;
        require_non_empty(&self.trial_date_utc, "results.trial_date_utc")?;
        require_non_empty(&self.started_at_utc, "results.started_at_utc")?;
        require_non_empty(&self.finished_at_utc, "results.finished_at_utc")?;
        require_sha256_hex(&self.trial_spec_sha256, "results.trial_spec_sha256")?;
        require_sha256_hex(&self.binary_spec_sha256, "results.binary_spec_sha256")?;
        require_sha256_hex(&self.input_spec_sha256, "results.input_spec_sha256")?;
        require_sha256_hex(&self.test_spec_sha256, "results.test_spec_sha256")?;
        require_sha256_hex(&self.host_env_sha256, "results.host_env_sha256")?;

        check_opt_finite(self.pre_temp_c, "results.pre_temp_c")?;
        check_opt_finite(self.post_temp_c, "results.post_temp_c")?;
        check_opt_finite(self.pre_freq_mhz, "results.pre_freq_mhz")?;
        check_opt_finite(self.post_freq_mhz, "results.post_freq_mhz")?;
        check_finite(self.timing.cpu_over_wall, "results.timing.cpu_over_wall")?;
        check_opt_finite(
            self.timing.strong_scaling_s,
            "results.timing.strong_scaling_s",
        )?;
        check_opt_finite(self.timing.parallel_eff_e, "results.timing.parallel_eff_e")?;
        if let Some(w) = &self.timing.wasm {
            check_finite(w.fetch_compile_ms, "results.timing.wasm.fetch_compile_ms")?;
            check_finite(w.instantiate_ms, "results.timing.wasm.instantiate_ms")?;
            check_finite(w.first_op_ms, "results.timing.wasm.first_op_ms")?;
        }
        if let Some(s) = &self.timing.serving {
            check_finite(s.req_per_s, "results.timing.serving.req_per_s")?;
            check_finite(s.goodput_mp_s, "results.timing.serving.goodput_mp_s")?;
            check_finite(s.error_rate, "results.timing.serving.error_rate")?;
        }

        check_finite(self.throughput.src_mp_s, "results.throughput.src_mp_s")?;
        check_finite(self.throughput.dst_mp_s, "results.throughput.dst_mp_s")?;
        check_finite(self.throughput.src_mb_s, "results.throughput.src_mb_s")?;
        check_finite(self.throughput.dst_mb_s, "results.throughput.dst_mb_s")?;
        check_opt_finite(
            self.throughput.arithmetic_intensity,
            "results.throughput.arithmetic_intensity",
        )?;
        check_opt_finite(
            self.throughput.dram_amplification,
            "results.throughput.dram_amplification",
        )?;
        check_opt_finite(
            self.throughput.fusion_speedup,
            "results.throughput.fusion_speedup",
        )?;
        check_finite(self.memory.wsa, "results.memory.wsa")?;
        check_finite(
            self.transport.file_fraction_read,
            "results.transport.file_fraction_read",
        )?;
        check_opt_finite(
            self.transport.read_amplification,
            "results.transport.read_amplification",
        )?;

        check_opt_finite(self.fidelity.max_abs_err, "results.fidelity.max_abs_err")?;
        check_opt_finite(self.fidelity.rmse, "results.fidelity.rmse")?;
        check_opt_finite(self.fidelity.de00_p95, "results.fidelity.de00_p95")?;
        check_opt_finite(self.fidelity.de00_max, "results.fidelity.de00_max")?;
        check_opt_finite(self.fidelity.ssimulacra2, "results.fidelity.ssimulacra2")?;
        check_opt_finite(self.fidelity.butteraugli, "results.fidelity.butteraugli")?;
        check_opt_finite(
            self.fidelity.hdr_flip_mean,
            "results.fidelity.hdr_flip_mean",
        )?;
        check_opt_finite(self.fidelity.bpp, "results.fidelity.bpp")?;
        check_opt_finite(self.fidelity.psnr_db, "results.fidelity.psnr_db")?;
        check_opt_finite(
            self.fidelity.stripe_psnr_db,
            "results.fidelity.stripe_psnr_db",
        )?;
        check_opt_finite(self.fidelity.fc_rms, "results.fidelity.fc_rms")?;
        check_opt_finite(self.fidelity.de00_mean, "results.fidelity.de00_mean")?;
        check_opt_finite(self.fidelity.hl_rmse, "results.fidelity.hl_rmse")?;
        if let Some(sha) = &self.fidelity.output_sha256 {
            require_sha256_hex(sha, "results.fidelity.output_sha256")?;
        }
        if let Some(e) = &self.energy {
            check_finite(e.edp_j_s, "results.energy.edp_j_s")?;
        }
        if let Some(mr) = &self.multi_rep {
            check_finite(
                mr.retained_cache_ratio,
                "results.multi_rep.retained_cache_ratio",
            )?;
            check_finite(mr.cache_hit_rate, "results.multi_rep.cache_hit_rate")?;
            check_opt_finite(mr.dirty_sync_ratio, "results.multi_rep.dirty_sync_ratio")?;
            check_opt_finite(mr.fg_gain_vs_r1, "results.multi_rep.fg_gain_vs_r1")?;
            check_opt_finite(mr.wasted_sync_ratio, "results.multi_rep.wasted_sync_ratio")?;
            check_opt_finite(
                mr.total_all_threads_joules,
                "results.multi_rep.total_all_threads_joules",
            )?;
        }
        if let Some(sm) = &self.sparse_mask {
            check_finite(sm.alpha, "results.sparse_mask.alpha")?;
            check_finite(
                sm.mask_bytes_per_frame_px,
                "results.sparse_mask.mask_bytes_per_frame_px",
            )?;
            check_opt_finite(sm.speedup_vs_dense, "results.sparse_mask.speedup_vs_dense")?;
            check_opt_finite(sm.overhead_at_full, "results.sparse_mask.overhead_at_full")?;
            check_finite(sm.active_mp_s, "results.sparse_mask.active_mp_s")?;
            check_finite(sm.tiles_empty_frac, "results.sparse_mask.tiles_empty_frac")?;
            check_finite(sm.tiles_full_frac, "results.sparse_mask.tiles_full_frac")?;
            check_finite(
                sm.tiles_partial_bin_frac,
                "results.sparse_mask.tiles_partial_bin_frac",
            )?;
            check_finite(
                sm.tiles_partial_alpha_frac,
                "results.sparse_mask.tiles_partial_alpha_frac",
            )?;
            check_finite(
                sm.halo_dilated_frac,
                "results.sparse_mask.halo_dilated_frac",
            )?;
        }

        // Enforce ranking invariant: unsafe / failed / budget-violating results cannot rank.
        if self.valid_for_ranking {
            if self.crash_or_ub {
                return Err(SchemaError::InvalidRankingFlag {
                    trial_id: self.trial_id.clone(),
                    reason: "crash_or_ub is true".to_string(),
                });
            }
            if !self.budget_honored {
                return Err(SchemaError::InvalidRankingFlag {
                    trial_id: self.trial_id.clone(),
                    reason: "budget_honored is false".to_string(),
                });
            }
            if self.leaked_bytes > 0 {
                return Err(SchemaError::InvalidRankingFlag {
                    trial_id: self.trial_id.clone(),
                    reason: format!("leaked_bytes={} > 0", self.leaked_bytes),
                });
            }
            if !self.fidelity.passed {
                return Err(SchemaError::InvalidRankingFlag {
                    trial_id: self.trial_id.clone(),
                    reason: "fidelity.passed is false".to_string(),
                });
            }
            if !self.temp_drift_ok {
                return Err(SchemaError::InvalidRankingFlag {
                    trial_id: self.trial_id.clone(),
                    reason: "temp_drift_ok is false".to_string(),
                });
            }
        }
        Ok(())
    }
}

// ============================================================================
// 9. Unified SOTA Benchmark Record (sota_results)
// ============================================================================

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SotaCategory {
    Codecs,
    Jxl,
    Raw,
    ColorScience,
    WgpuTiled,
    BurstHdr,
    WasmBundle,
    WasmSimd128,
}

impl SotaCategory {
    pub const ALL: [Self; 8] = [
        Self::Codecs,
        Self::Jxl,
        Self::Raw,
        Self::ColorScience,
        Self::WgpuTiled,
        Self::BurstHdr,
        Self::WasmBundle,
        Self::WasmSimd128,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Codecs => "codecs",
            Self::Jxl => "jxl",
            Self::Raw => "raw",
            Self::ColorScience => "color_science",
            Self::WgpuTiled => "wgpu_tiled",
            Self::BurstHdr => "burst_hdr",
            Self::WasmBundle => "wasm_bundle",
            Self::WasmSimd128 => "wasm_simd128",
        }
    }

    pub fn from_id(s: &str) -> Option<Self> {
        match s {
            "codecs" => Some(Self::Codecs),
            "jxl" => Some(Self::Jxl),
            "raw" => Some(Self::Raw),
            "color_science" => Some(Self::ColorScience),
            "wgpu_tiled" => Some(Self::WgpuTiled),
            "burst_hdr" => Some(Self::BurstHdr),
            "wasm_bundle" => Some(Self::WasmBundle),
            "wasm_simd128" => Some(Self::WasmSimd128),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SotaParityStatus {
    BitExact,
    WithinTol,
    Verified,
    Reference,
    Unsupported,
}

impl SotaParityStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BitExact => "bit_exact",
            Self::WithinTol => "within_tol",
            Self::Verified => "verified",
            Self::Reference => "reference",
            Self::Unsupported => "unsupported",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SotaMethodology {
    InProcess,
    CliSubprocess,
    WgpuCompute,
    V8Wasm,
    ArtifactSize,
}

impl SotaMethodology {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InProcess => "in_process",
            Self::CliSubprocess => "cli_subprocess",
            Self::WgpuCompute => "wgpu_compute",
            Self::V8Wasm => "v8_wasm",
            Self::ArtifactSize => "artifact_size",
        }
    }
}

/// Compact, normalized comparative SOTA benchmark observation stored in
/// `sota_results` and keyed to a real `runs(run_id)` and `machines(host_env_sha256)`.
///
/// Kept separate from `results` so external black-box CLI/C-library baselines,
/// unsupported-format rows, tiled GPU `auto_lateral_ca` stats readbacks, and
/// WASM kernel/bundle metrics never distort the declarative H1–H11 gates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SotaResultSpec {
    pub schema_version: String,
    pub run_id: String,
    pub host_env_sha256: String,
    pub recorded_at_utc: String,
    pub category: SotaCategory,
    pub workload_id: String,
    pub input_id: String,
    pub format_family: String,
    pub format_variant: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vendor: Option<String>,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub input_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_sha256: Option<String>,
    pub engine_id: String,
    pub engine_label: String,
    pub engine_version: String,
    pub is_libimg: bool,
    pub unsafe_tier: UnsafeTier,
    pub methodology: SotaMethodology,
    pub threads: u32,
    pub runs: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mad_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_time_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub src_mp_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_rss_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_vram_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_cap_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub h2d_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d2h_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_inner_px: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_halo_px: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seam_max_err: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm_raw_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm_brotli_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm_cap_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cases_passed: Option<u32>,
    pub parity_status: SotaParityStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_mismatches: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_abs_err: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rmse: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psnr_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stripe_psnr_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fc_rms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub de00_mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub de00_max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hl_rmse: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

impl SotaResultSpec {
    pub fn validate(&self) -> Result<()> {
        require_schema_version(&self.schema_version)?;
        require_non_empty(&self.run_id, "sota.run_id")?;
        require_sha256_hex(&self.host_env_sha256, "sota.host_env_sha256")?;
        require_non_empty(&self.recorded_at_utc, "sota.recorded_at_utc")?;
        require_non_empty(&self.workload_id, "sota.workload_id")?;
        require_non_empty(&self.input_id, "sota.input_id")?;
        require_non_empty(&self.format_family, "sota.format_family")?;
        require_non_empty(&self.format_variant, "sota.format_variant")?;
        require_non_empty(&self.engine_id, "sota.engine_id")?;
        require_non_empty(&self.engine_label, "sota.engine_label")?;
        require_non_empty(&self.engine_version, "sota.engine_version")?;
        if self.frames == 0 || self.threads == 0 {
            return Err(SchemaError::Validation {
                field: "sota".to_string(),
                message: "frames and threads must be >= 1".to_string(),
            });
        }
        if let Some(sha) = &self.input_sha256 {
            require_sha256_hex(sha, "sota.input_sha256")?;
        }
        if let Some(sha) = &self.output_sha256 {
            require_sha256_hex(sha, "sota.output_sha256")?;
        }
        for (val, field) in [
            (self.src_mp_s, "sota.src_mp_s"),
            (self.seam_max_err, "sota.seam_max_err"),
            (self.max_abs_err, "sota.max_abs_err"),
            (self.rmse, "sota.rmse"),
            (self.psnr_db, "sota.psnr_db"),
            (self.stripe_psnr_db, "sota.stripe_psnr_db"),
            (self.fc_rms, "sota.fc_rms"),
            (self.de00_mean, "sota.de00_mean"),
            (self.de00_max, "sota.de00_max"),
            (self.hl_rmse, "sota.hl_rmse"),
        ] {
            check_opt_finite(val, field)?;
        }
        for (val, field) in [
            (self.src_mp_s, "sota.src_mp_s"),
            (self.seam_max_err, "sota.seam_max_err"),
            (self.max_abs_err, "sota.max_abs_err"),
            (self.rmse, "sota.rmse"),
            (self.fc_rms, "sota.fc_rms"),
            (self.de00_mean, "sota.de00_mean"),
            (self.de00_max, "sota.de00_max"),
            (self.hl_rmse, "sota.hl_rmse"),
        ] {
            if val.is_some_and(|v| v < 0.0) {
                return Err(SchemaError::Validation {
                    field: field.to_string(),
                    message: "must be >= 0.0".to_string(),
                });
            }
        }
        if self.parity_status == SotaParityStatus::Unsupported {
            if self.median_ns.is_some() {
                return Err(SchemaError::Validation {
                    field: "sota.median_ns".to_string(),
                    message: "unsupported rows must omit median_ns".to_string(),
                });
            }
        } else if self.methodology == SotaMethodology::ArtifactSize {
            if self.wasm_raw_bytes.is_none() || self.wasm_brotli_bytes.is_none() {
                return Err(SchemaError::Validation {
                    field: "sota.wasm_brotli_bytes".to_string(),
                    message: "artifact_size rows require wasm_raw_bytes and wasm_brotli_bytes"
                        .to_string(),
                });
            }
        } else if self.median_ns.is_none() || self.runs == 0 {
            return Err(SchemaError::Validation {
                field: "sota.median_ns".to_string(),
                message: "timed SOTA rows require runs >= 1 and median_ns".to_string(),
            });
        }
        Ok(())
    }
}
