//! Modular runtime backend negotiation ([`BackendSelector`]) and pluggable
//! FFI-free [`ExecutionProvider`] / [`ExternalBackendRegistry`] seam driven by
//! [`libimg_hal::TargetCapabilities`] and [`ModelManifest`] validation.
//!
//! Core `libimg-ai` stays strictly pure-Rust and `#![forbid(unsafe_code)]` with
//! zero platform-runtime or FFI dependencies. Downstream callers can register
//! external [`VisionModelBackend`] implementations (for example CoreML, ONNX
//! Runtime, or custom Metal backends) via [`ExternalBackendRegistry`], while
//! built-in negotiation falls back cleanly along
//! `Wgpu -> CpuSimd -> CpuScalar`.

use core::cmp::Reverse;
use core::fmt;
use std::collections::BTreeMap;
use std::sync::Arc;

use libimg_core::{ImgError, ImgResult, ResourceBudget};
use libimg_hal::{
    CpuWorkloadKind, GpuCapabilities, MemoryArchitecture, SimdLevel, TargetCapabilities,
};
use serde::{Deserialize, Serialize};

use crate::MAX_AI_WORKERS;
use crate::graph::{CpuVisionBackend, GraphRunStats, VisionGraph, VisionModelBackend, WeightStore};
use crate::parallel::resolve_workers;
use crate::tensor::{AiTensor, ModelManifest};
use crate::vector::simd_compiled;

/// Maximum number of external providers stored in one
/// [`ExternalBackendRegistry`].
pub const MAX_EXTERNAL_PROVIDERS: usize = 64;

/// Minimum `max_workgroup_size[0]` required by `libimg-wgpu` 1D tensor kernels.
const MIN_WGPU_WORKGROUP_X: u32 = 256;
/// Minimum `max_workgroup_size[1]` required by `libimg-wgpu` `16×16` tiled kernels.
const MIN_WGPU_WORKGROUP_Y: u32 = 16;
/// Minimum `max_workgroup_invocations` required by `libimg-wgpu` tensor kernels.
const MIN_WGPU_WORKGROUP_INVOCATIONS: u32 = 256;
/// Minimum `var<workgroup>` storage bytes required by `libimg-wgpu` tensor kernels.
const MIN_WGPU_WORKGROUP_STORAGE_BYTES: u32 = 2_048;

#[cfg(feature = "wgpu")]
const _: () = {
    assert!(MIN_WGPU_WORKGROUP_X == libimg_wgpu::TENSOR_WORKGROUP_1D);
    assert!(MIN_WGPU_WORKGROUP_Y == libimg_wgpu::TENSOR_TILE_EDGE);
    assert!(MIN_WGPU_WORKGROUP_STORAGE_BYTES == libimg_wgpu::TENSOR_MAX_WORKGROUP_STORAGE_BYTES);
    assert!(crate::tensor::MAX_EXACT_F32_INDEX == libimg_wgpu::TENSOR_MAX_EXACT_F32_INDEX);
};

/// Reserved built-in provider names rejected by
/// [`ExternalBackendRegistry::register`].
const RESERVED_PROVIDER_NAMES: [&str; 5] = ["auto", "cpu", "cpu_scalar", "cpu_simd", "wgpu"];

/// Execution-provider selector or concrete resolved backend kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    /// Automatically negotiate the best eligible provider (registered external
    /// providers ordered by descending priority, then
    /// `Wgpu -> CpuSimd -> CpuScalar`).
    #[default]
    Auto,
    /// Portable safe scalar CPU backend ([`CpuVisionBackend::new_safe`]).
    CpuScalar,
    /// SIMD-accelerated CPU backend ([`CpuVisionBackend::new_simd`], 0-ULP
    /// identical to [`Self::CpuScalar`]).
    CpuSimd,
    /// Portable `wgpu` WGSL GPU backend (requires `feature = "wgpu"` on
    /// non-`wasm32` targets).
    Wgpu,
    /// Caller-registered external provider identified by static name (e.g.
    /// `"coreml"`, `"ort"`, `"metal-custom"`).
    External(&'static str),
}

impl ProviderKind {
    /// Short canonical identifier string for this provider kind.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::CpuScalar => "cpu_scalar",
            Self::CpuSimd => "cpu_simd",
            Self::Wgpu => "wgpu",
            Self::External(name) => name,
        }
    }
}

impl fmt::Display for ProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Throughput vs low-power preference used during [`BackendSelector`]
/// negotiation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PowerPreference {
    /// Prefer GPU/accelerator execution when available and size CPU workers for
    /// [`CpuWorkloadKind::LatencyBarrier`].
    #[default]
    PreferGpu,
    /// Skip GPU/accelerator candidates during automatic/fallback selection and
    /// size CPU workers for [`CpuWorkloadKind::Background`].
    LowPowerCpu,
}

/// Runtime negotiation policy passed to [`BackendSelector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ProviderPolicy {
    /// Requested provider ([`ProviderKind::Auto`] by default).
    pub preferred: ProviderKind,
    /// GPU/accelerator vs low-power CPU preference.
    pub power_preference: PowerPreference,
    /// Optional upper bound on GPU/accelerator VRAM in bytes (`Some(0)` fails
    /// closed in [`Self::validate`]). Forwarded to `GpuTuning::memory_budget_bytes`
    /// when instantiating `WgpuVisionBackend`.
    pub max_vram_bytes: Option<u64>,
    /// Require 0-ULP deterministic parity with [`ProviderKind::CpuScalar`].
    /// Excludes [`ProviderKind::Wgpu`] and external providers whose
    /// [`ProviderDescriptor::deterministic_parity`] is `false`;
    /// [`ProviderKind::CpuSimd`] remains eligible because `libimg-simd` is
    /// FMA-free and 0-ULP identical to scalar.
    pub deterministic_parity: bool,
    /// Allow CPU-emulated software GPU adapters
    /// ([`MemoryArchitecture::Software`], e.g. Mesa Lavapipe) when selecting
    /// [`ProviderKind::Wgpu`]. Defaults to `false` so headless hosts prefer
    /// native SIMD CPU unless software GPU is explicitly opted in.
    pub allow_software_gpu: bool,
    /// Allow falling back along the ranked candidate chain when a preferred or
    /// higher-ranked provider is ineligible or fails runtime initialization.
    pub allow_fallback: bool,
    /// Optional CPU worker cap (`Some(0)` fails closed; values above
    /// [`MAX_AI_WORKERS`] are clamped to `12`). When `None`, derived from
    /// [`TargetCapabilities::preferred_threads_for`].
    pub max_cpu_workers: Option<usize>,
}

impl Default for ProviderPolicy {
    fn default() -> Self {
        Self::prefer_gpu()
    }
}

impl ProviderPolicy {
    /// Default policy preferring GPU/accelerators with clean fallback
    /// (`Wgpu -> CpuSimd -> CpuScalar`).
    #[inline]
    pub const fn prefer_gpu() -> Self {
        Self {
            preferred: ProviderKind::Auto,
            power_preference: PowerPreference::PreferGpu,
            max_vram_bytes: None,
            deterministic_parity: false,
            allow_software_gpu: false,
            allow_fallback: true,
            max_cpu_workers: None,
        }
    }

    /// Low-power CPU policy skipping GPU/accelerators under automatic selection.
    #[inline]
    pub const fn low_power_cpu() -> Self {
        Self {
            power_preference: PowerPreference::LowPowerCpu,
            ..Self::prefer_gpu()
        }
    }

    /// Strict 0-ULP deterministic parity policy (permits `CpuSimd`,
    /// `CpuScalar`, and external providers declaring `deterministic_parity`).
    #[inline]
    pub const fn deterministic() -> Self {
        Self {
            deterministic_parity: true,
            ..Self::prefer_gpu()
        }
    }

    /// Set the preferred [`ProviderKind`].
    #[must_use]
    #[inline]
    pub const fn with_preferred(mut self, preferred: ProviderKind) -> Self {
        self.preferred = preferred;
        self
    }

    /// Set the [`PowerPreference`].
    #[must_use]
    #[inline]
    pub const fn with_power_preference(mut self, power_preference: PowerPreference) -> Self {
        self.power_preference = power_preference;
        self
    }

    /// Set the optional GPU/accelerator VRAM cap in bytes.
    #[must_use]
    #[inline]
    pub const fn with_max_vram_bytes(mut self, max_vram_bytes: Option<u64>) -> Self {
        self.max_vram_bytes = max_vram_bytes;
        self
    }

    /// Require or relax 0-ULP deterministic parity.
    #[must_use]
    #[inline]
    pub const fn with_deterministic_parity(mut self, deterministic_parity: bool) -> Self {
        self.deterministic_parity = deterministic_parity;
        self
    }

    /// Allow or disallow software GPU adapters (e.g. Mesa Lavapipe).
    #[must_use]
    #[inline]
    pub const fn with_allow_software_gpu(mut self, allow_software_gpu: bool) -> Self {
        self.allow_software_gpu = allow_software_gpu;
        self
    }

    /// Enable or disable fallback when the preferred provider is unavailable.
    #[must_use]
    #[inline]
    pub const fn with_allow_fallback(mut self, allow_fallback: bool) -> Self {
        self.allow_fallback = allow_fallback;
        self
    }

    /// Set an optional CPU worker cap (`1..=MAX_AI_WORKERS`).
    #[must_use]
    #[inline]
    pub const fn with_max_cpu_workers(mut self, max_cpu_workers: Option<usize>) -> Self {
        self.max_cpu_workers = max_cpu_workers;
        self
    }

    /// Validate policy fields, failing closed on `max_vram_bytes = Some(0)`,
    /// `max_cpu_workers = Some(0)`, or an empty/reserved external provider name.
    pub fn validate(&self) -> ImgResult<()> {
        if self.max_vram_bytes == Some(0) {
            return Err(ImgError::malformed(
                "ProviderPolicy max_vram_bytes must be >= 1 when specified",
                None,
            ));
        }
        let _ = resolve_workers(self.max_cpu_workers)?;
        if let ProviderKind::External(name) = self.preferred {
            validate_external_name(name)?;
        }
        Ok(())
    }
}

/// Static metadata advertised by a registered [`ExecutionProvider`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ProviderDescriptor {
    /// Unique non-empty, non-reserved static provider name.
    pub name: &'static str,
    /// Relative priority among registered external providers (higher runs
    /// first; ties break by ascending `name`).
    pub priority: i32,
    /// True when outputs are guaranteed 0-ULP identical to
    /// [`ProviderKind::CpuScalar`].
    pub deterministic_parity: bool,
    /// True when the provider targets a GPU/NPU/accelerator (skipped under
    /// [`PowerPreference::LowPowerCpu`] unless explicitly requested via
    /// [`ProviderPolicy::preferred`]).
    pub is_accelerator: bool,
}

/// Pluggable downstream execution-provider seam allowing callers to supply
/// custom [`VisionModelBackend`] implementations without adding FFI crates to
/// `libimg-ai`.
pub trait ExecutionProvider: Send + Sync {
    /// Static descriptor identifying this provider and its capabilities.
    fn descriptor(&self) -> ProviderDescriptor;

    /// Return `true` when this provider supports `caps`, `policy`, and the
    /// optional already-validated `manifest`.
    fn is_available(
        &self,
        caps: &TargetCapabilities,
        policy: &ProviderPolicy,
        manifest: Option<&ModelManifest>,
    ) -> bool;

    /// Instantiate a stateless [`VisionModelBackend`] for `caps` and `policy`.
    fn create_backend(
        &self,
        caps: &TargetCapabilities,
        policy: &ProviderPolicy,
    ) -> ImgResult<Arc<dyn VisionModelBackend>>;
}

/// Deterministic registry of caller-supplied [`ExecutionProvider`] instances.
#[derive(Clone, Default)]
pub struct ExternalBackendRegistry {
    providers: BTreeMap<&'static str, Arc<dyn ExecutionProvider>>,
}

impl fmt::Debug for ExternalBackendRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalBackendRegistry")
            .field("providers", &self.descriptors())
            .finish()
    }
}

impl ExternalBackendRegistry {
    /// Create an empty registry.
    pub const fn new() -> Self {
        Self {
            providers: BTreeMap::new(),
        }
    }

    /// Register an [`ExecutionProvider`], rejecting empty/whitespace, reserved
    /// built-in, or duplicate names and enforcing [`MAX_EXTERNAL_PROVIDERS`].
    pub fn register(&mut self, provider: Arc<dyn ExecutionProvider>) -> ImgResult<()> {
        let name = provider.descriptor().name;
        validate_external_name(name)?;
        if self.providers.contains_key(name) {
            return Err(ImgError::malformed(
                format!("duplicate external execution provider '{name}'"),
                None,
            ));
        }
        if self.providers.len() >= MAX_EXTERNAL_PROVIDERS {
            return Err(ImgError::malformed_bounds(
                "ExternalBackendRegistry exceeds MAX_EXTERNAL_PROVIDERS",
                None,
                MAX_EXTERNAL_PROVIDERS as u64,
                (self.providers.len() + 1) as u64,
            ));
        }
        self.providers.insert(name, provider);
        Ok(())
    }

    /// Remove a registered provider by name, returning `true` if it existed.
    pub fn unregister(&mut self, name: &str) -> bool {
        self.providers.remove(name).is_some()
    }

    /// Borrow a registered provider by name.
    pub fn get(&self, name: &str) -> Option<&Arc<dyn ExecutionProvider>> {
        self.providers.get(name)
    }

    /// Return `true` when `name` is registered.
    pub fn contains(&self, name: &str) -> bool {
        self.providers.contains_key(name)
    }

    /// Number of registered external providers.
    #[inline]
    pub fn len(&self) -> usize {
        self.providers.len()
    }

    /// Return `true` when no external providers are registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }

    /// Return all registered descriptors sorted by `(priority desc, name asc)`.
    pub fn descriptors(&self) -> Vec<ProviderDescriptor> {
        let mut out: Vec<ProviderDescriptor> =
            self.providers.values().map(|p| p.descriptor()).collect();
        out.sort_by_key(|d| (Reverse(d.priority), d.name));
        out
    }
}

/// Typed reason explaining why a candidate provider was skipped during
/// [`BackendSelector`] negotiation or runtime initialization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderRejection {
    /// Required Cargo feature (`simd` or `wgpu`) was not compiled in.
    FeatureNotCompiled,
    /// Provider is unsupported as a `Send + Sync` [`VisionModelBackend`] on the
    /// current target architecture (e.g. `wgpu` on `wasm32`).
    UnsupportedTarget,
    /// Requested external provider is not present in
    /// [`ExternalBackendRegistry`].
    NotRegistered,
    /// External provider's [`ExecutionProvider::is_available`] returned `false`.
    ProviderUnavailable,
    /// [`TargetCapabilities::gpu`] is `None`.
    NoGpuCapabilities,
    /// GPU adapter is a software fallback and `allow_software_gpu` is `false`.
    SoftwareGpuDisallowed,
    /// Skipped because [`ProviderPolicy::power_preference`] is
    /// [`PowerPreference::LowPowerCpu`].
    LowPowerCpuPreferred,
    /// Skipped because [`ProviderPolicy::deterministic_parity`] is `true`.
    DeterministicParityRequired,
    /// CPU ISA in [`TargetCapabilities`] lacks an accelerated `libimg-simd`
    /// vector kernel (AVX2, NEON, or WASM `simd128`).
    SimdIsaUnavailable,
    /// GPU workgroup size, invocation count, or shared-memory limit is below
    /// `libimg-wgpu` tensor-shader requirements.
    InsufficientGpuLimits,
    /// Required model + I/O footprint exceeds `max_vram_bytes` or reported GPU
    /// unified memory.
    ExceedsVramBudget {
        /// Effective VRAM limit in bytes.
        limit_bytes: u64,
        /// Required `f32` bytes (weights + declared manifest I/O, or peak live
        /// graph activations for [`BackendSelector::build_for_graph`]).
        required_bytes: u64,
    },
    /// Largest single tensor exceeds the GPU adapter's effective single-buffer
    /// limit (`min(max_buffer_bytes, max_storage_buffer_binding_size)`).
    ExceedsMaxBufferBytes {
        /// Effective adapter single-buffer / storage-binding limit in bytes.
        limit_bytes: u64,
        /// Required single-tensor `f32` bytes.
        required_bytes: u64,
    },
    /// Runtime backend construction failed (e.g. no live GPU adapter or
    /// external `create_backend` error).
    InitFailed(String),
}

impl fmt::Display for ProviderRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FeatureNotCompiled => f.write_str("required Cargo feature not compiled"),
            Self::UnsupportedTarget => f.write_str("unsupported on current target architecture"),
            Self::NotRegistered => f.write_str("external provider not registered"),
            Self::ProviderUnavailable => f.write_str("external provider reported unavailable"),
            Self::NoGpuCapabilities => f.write_str("no GPU capabilities reported"),
            Self::SoftwareGpuDisallowed => f.write_str("software GPU adapter disallowed by policy"),
            Self::LowPowerCpuPreferred => f.write_str("skipped for low-power CPU preference"),
            Self::DeterministicParityRequired => {
                f.write_str("does not guarantee 0-ULP deterministic parity")
            }
            Self::SimdIsaUnavailable => f.write_str("target CPU lacks AVX2, NEON, or WASM simd128"),
            Self::InsufficientGpuLimits => {
                f.write_str("GPU workgroup or shared-memory limits below tensor-kernel minimum")
            }
            Self::ExceedsVramBudget {
                limit_bytes,
                required_bytes,
            } => write!(
                f,
                "required {required_bytes} B exceeds VRAM limit {limit_bytes} B"
            ),
            Self::ExceedsMaxBufferBytes {
                limit_bytes,
                required_bytes,
            } => write!(
                f,
                "single tensor {required_bytes} B exceeds GPU max_buffer_bytes {limit_bytes} B"
            ),
            Self::InitFailed(msg) => write!(f, "runtime initialization failed: {msg}"),
        }
    }
}

/// One evaluated entry in a [`ProviderSelection`] negotiation trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProviderCandidate {
    /// Evaluated provider kind.
    pub kind: ProviderKind,
    /// Whether the candidate satisfied capability and policy checks (and did
    /// not fail runtime initialization during `build`).
    pub eligible: bool,
    /// Rejection reason when `eligible` is `false`.
    pub reason: Option<ProviderRejection>,
}

/// Deterministic outcome of [`BackendSelector::probe`] or
/// [`BackendSelector::select`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProviderSelection {
    /// Chosen concrete provider kind (never [`ProviderKind::Auto`]).
    pub selected: ProviderKind,
    /// Explicitly requested provider when fallback selected a different one
    /// (`None` when `preferred` was `Auto` or matched `selected`).
    pub fallback_from: Option<ProviderKind>,
    /// Resolved CPU worker count (`1..=MAX_AI_WORKERS`) derived from policy and
    /// [`TargetCapabilities::preferred_threads_for`].
    pub cpu_workers: usize,
    /// Effective GPU VRAM cap in bytes when bounded by policy.
    pub effective_max_vram_bytes: Option<u64>,
    /// Ordered evaluation trace of every considered candidate.
    pub candidates: Vec<ProviderCandidate>,
}

/// Instantiated [`VisionModelBackend`] paired with its resolved
/// [`ProviderKind`] and negotiation trace.
///
/// Implements [`VisionModelBackend`] and [`Clone`], so it can be passed
/// directly into `GraphTextEmbedder`, `GraphImageEmbedder`,
/// `GraphFaceDetector`, `GraphFaceEmbedder`, or `GraphSegmenter`.
#[derive(Clone)]
pub struct SelectedBackend {
    kind: ProviderKind,
    backend: Arc<dyn VisionModelBackend>,
    fallback_from: Option<ProviderKind>,
    cpu_workers: usize,
    candidates: Vec<ProviderCandidate>,
}

impl fmt::Debug for SelectedBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SelectedBackend")
            .field("kind", &self.kind)
            .field("backend_name", &self.backend.backend_name())
            .field("fallback_from", &self.fallback_from)
            .field("cpu_workers", &self.cpu_workers)
            .field("candidates", &self.candidates)
            .finish()
    }
}

impl SelectedBackend {
    /// Resolved concrete [`ProviderKind`].
    #[inline]
    pub const fn kind(&self) -> ProviderKind {
        self.kind
    }

    /// Explicitly requested (or first failed) provider when fallback occurred.
    #[inline]
    pub const fn fallback_from(&self) -> Option<ProviderKind> {
        self.fallback_from
    }

    /// Resolved CPU worker count (`1..=MAX_AI_WORKERS`).
    #[inline]
    pub const fn cpu_workers(&self) -> usize {
        self.cpu_workers
    }

    /// Ordered candidate evaluation and runtime-init trace.
    #[inline]
    pub fn candidates(&self) -> &[ProviderCandidate] {
        &self.candidates
    }

    /// Borrow the underlying shared [`VisionModelBackend`].
    #[inline]
    pub fn backend(&self) -> &Arc<dyn VisionModelBackend> {
        &self.backend
    }
}

impl VisionModelBackend for SelectedBackend {
    fn backend_name(&self) -> &'static str {
        self.backend.backend_name()
    }

    fn execute(
        &self,
        graph: &VisionGraph,
        weights: &WeightStore,
        inputs: &[AiTensor],
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<AiTensor>, GraphRunStats)> {
        self.backend.execute(graph, weights, inputs, budget)
    }
}

#[derive(Clone, Copy, Default)]
struct ModelRequirements<'a> {
    manifest: Option<&'a ModelManifest>,
    required_total_bytes: u64,
    max_single_bytes: u64,
}

/// Stateless runtime backend selector combining a [`ProviderPolicy`] and an
/// optional [`ExternalBackendRegistry`].
///
/// Populate [`TargetCapabilities::gpu`] (for example via
/// `libimg::gpu_capabilities_from_adapter` when using the top-level facade with
/// `feature = "wgpu"`) to make [`ProviderKind::Wgpu`] eligible during probing.
#[derive(Debug, Clone, Default)]
pub struct BackendSelector {
    policy: ProviderPolicy,
    registry: ExternalBackendRegistry,
}

impl BackendSelector {
    /// Create a selector with default [`ProviderPolicy::prefer_gpu`] and an
    /// empty [`ExternalBackendRegistry`].
    pub const fn new() -> Self {
        Self {
            policy: ProviderPolicy::prefer_gpu(),
            registry: ExternalBackendRegistry::new(),
        }
    }

    /// Configure the negotiation policy.
    #[must_use]
    pub const fn with_policy(mut self, policy: ProviderPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Attach a registry of downstream [`ExecutionProvider`]s.
    #[must_use]
    pub fn with_registry(mut self, registry: ExternalBackendRegistry) -> Self {
        self.registry = registry;
        self
    }

    /// Borrow the configured [`ProviderPolicy`].
    #[inline]
    pub const fn policy(&self) -> &ProviderPolicy {
        &self.policy
    }

    /// Borrow the configured [`ExternalBackendRegistry`].
    #[inline]
    pub const fn registry(&self) -> &ExternalBackendRegistry {
        &self.registry
    }

    /// Deterministically probe the best available compiled/runtime built-in
    /// provider (`Wgpu -> CpuSimd -> CpuScalar`) for `caps` under the default
    /// [`ProviderPolicy::prefer_gpu`], without initializing a GPU device.
    pub fn probe(caps: &TargetCapabilities) -> ProviderSelection {
        let selector = Self::new();
        let cpu_workers = resolve_cpu_workers(caps, &selector.policy);
        let candidates = selector.evaluate_candidates(caps, ModelRequirements::default());
        let selected = candidates
            .iter()
            .find(|c| c.eligible)
            .map_or(ProviderKind::CpuScalar, |c| c.kind);
        ProviderSelection {
            selected,
            fallback_from: None,
            cpu_workers,
            effective_max_vram_bytes: selector.policy.max_vram_bytes,
            candidates,
        }
    }

    /// Select the best eligible provider for `caps` under `self.policy` and
    /// `self.registry` without instantiating a backend.
    pub fn select(&self, caps: &TargetCapabilities) -> ImgResult<ProviderSelection> {
        self.select_inner(caps, ModelRequirements::default())
    }

    /// Validate `manifest` and select the best eligible provider whose VRAM
    /// and single-buffer limits accommodate `manifest`'s `f32` I/O footprint
    /// plus `weight_bytes`.
    pub fn select_for_manifest(
        &self,
        caps: &TargetCapabilities,
        manifest: &ModelManifest,
        weight_bytes: u64,
    ) -> ImgResult<ProviderSelection> {
        let reqs = build_requirements(manifest, weight_bytes, 0)?;
        self.select_inner(caps, reqs)
    }

    /// Select and instantiate a [`SelectedBackend`] for `caps`, falling back
    /// along remaining eligible candidates if runtime initialization fails and
    /// `policy.allow_fallback` is `true`.
    pub fn build(&self, caps: &TargetCapabilities) -> ImgResult<SelectedBackend> {
        self.build_inner(caps, ModelRequirements::default())
    }

    /// Validate `manifest`, verify `weights`'s recorded `.safetensors` SHA-256
    /// digest, and build a [`SelectedBackend`] honoring VRAM and single-buffer
    /// limits.
    pub fn build_for_manifest(
        &self,
        caps: &TargetCapabilities,
        manifest: &ModelManifest,
        weights: &WeightStore,
    ) -> ImgResult<SelectedBackend> {
        weights.verify_manifest(manifest)?;
        let reqs = build_requirements(manifest, weights.total_bytes(), weights.max_tensor_bytes())?;
        self.build_inner(caps, reqs)
    }

    /// Validate `graph`, `weights` (SHA-256 digest), and `manifest` (including
    /// statically inferred input/output shapes), then build a
    /// [`SelectedBackend`] honoring VRAM and single-buffer / storage-binding
    /// limits including peak live intermediate activation bytes.
    pub fn build_for_graph(
        &self,
        caps: &TargetCapabilities,
        graph: &VisionGraph,
        weights: &WeightStore,
        manifest: &ModelManifest,
    ) -> ImgResult<SelectedBackend> {
        let (peak_act_bytes, max_act_bytes) =
            graph.validate_and_estimate_f32_footprint(weights, manifest)?;
        let reqs = build_requirements_with_activations(
            manifest,
            weights.total_bytes(),
            weights.max_tensor_bytes(),
            peak_act_bytes,
            max_act_bytes,
        )?;
        self.build_inner(caps, reqs)
    }

    fn select_inner(
        &self,
        caps: &TargetCapabilities,
        reqs: ModelRequirements<'_>,
    ) -> ImgResult<ProviderSelection> {
        self.policy.validate()?;
        let cpu_workers = resolve_cpu_workers(caps, &self.policy);
        let candidates = self.evaluate_candidates(caps, reqs);
        let Some(chosen) = candidates.iter().find(|c| c.eligible).map(|c| c.kind) else {
            return Err(no_eligible_error(self.policy.preferred, &candidates));
        };
        let fallback_from =
            if self.policy.preferred != ProviderKind::Auto && chosen != self.policy.preferred {
                Some(self.policy.preferred)
            } else {
                None
            };
        Ok(ProviderSelection {
            selected: chosen,
            fallback_from,
            cpu_workers,
            effective_max_vram_bytes: self.policy.max_vram_bytes,
            candidates,
        })
    }

    fn build_inner(
        &self,
        caps: &TargetCapabilities,
        reqs: ModelRequirements<'_>,
    ) -> ImgResult<SelectedBackend> {
        let mut selection = self.select_inner(caps, reqs)?;
        let mut first_failed: Option<ProviderKind> = None;
        for idx in 0..selection.candidates.len() {
            if !selection.candidates[idx].eligible {
                continue;
            }
            let kind = selection.candidates[idx].kind;
            match self.instantiate(kind, caps, selection.cpu_workers, reqs) {
                Ok(backend) => {
                    let fallback_from = if self.policy.preferred != ProviderKind::Auto
                        && kind != self.policy.preferred
                    {
                        Some(self.policy.preferred)
                    } else {
                        first_failed
                    };
                    return Ok(SelectedBackend {
                        kind,
                        backend,
                        fallback_from,
                        cpu_workers: selection.cpu_workers,
                        candidates: selection.candidates,
                    });
                }
                Err(reason) => {
                    if first_failed.is_none() {
                        first_failed = Some(kind);
                    }
                    selection.candidates[idx].eligible = false;
                    selection.candidates[idx].reason = Some(reason);
                    if !self.policy.allow_fallback {
                        break;
                    }
                }
            }
        }
        Err(no_eligible_error(
            self.policy.preferred,
            &selection.candidates,
        ))
    }

    fn evaluate_candidates(
        &self,
        caps: &TargetCapabilities,
        reqs: ModelRequirements<'_>,
    ) -> Vec<ProviderCandidate> {
        let mut order: Vec<(ProviderKind, bool)> = Vec::new(); // (kind, is_explicit_preferred)
        match self.policy.preferred {
            ProviderKind::Auto => {
                for desc in self.registry.descriptors() {
                    order.push((ProviderKind::External(desc.name), false));
                }
                order.push((ProviderKind::Wgpu, false));
                order.push((ProviderKind::CpuSimd, false));
                order.push((ProviderKind::CpuScalar, false));
            }
            ProviderKind::External(name) => {
                order.push((ProviderKind::External(name), true));
                if self.policy.allow_fallback {
                    order.push((ProviderKind::Wgpu, false));
                    order.push((ProviderKind::CpuSimd, false));
                    order.push((ProviderKind::CpuScalar, false));
                }
            }
            ProviderKind::Wgpu => {
                order.push((ProviderKind::Wgpu, true));
                if self.policy.allow_fallback {
                    order.push((ProviderKind::CpuSimd, false));
                    order.push((ProviderKind::CpuScalar, false));
                }
            }
            ProviderKind::CpuSimd => {
                order.push((ProviderKind::CpuSimd, true));
                if self.policy.allow_fallback {
                    order.push((ProviderKind::CpuScalar, false));
                }
            }
            ProviderKind::CpuScalar => {
                order.push((ProviderKind::CpuScalar, true));
            }
        }

        order
            .into_iter()
            .map(|(kind, explicit)| {
                let reason = self.check_candidate(kind, explicit, caps, reqs);
                ProviderCandidate {
                    kind,
                    eligible: reason.is_none(),
                    reason,
                }
            })
            .collect()
    }

    fn check_candidate(
        &self,
        kind: ProviderKind,
        explicit: bool,
        caps: &TargetCapabilities,
        reqs: ModelRequirements<'_>,
    ) -> Option<ProviderRejection> {
        match kind {
            ProviderKind::Auto => Some(ProviderRejection::ProviderUnavailable),
            ProviderKind::CpuScalar => None,
            ProviderKind::CpuSimd => {
                if !simd_compiled() {
                    return Some(ProviderRejection::FeatureNotCompiled);
                }
                if !caps_supports_ai_simd(caps) {
                    return Some(ProviderRejection::SimdIsaUnavailable);
                }
                None
            }
            ProviderKind::Wgpu => check_wgpu_candidate(explicit, caps, &self.policy, reqs),
            ProviderKind::External(name) => {
                let Some(provider) = self.registry.get(name) else {
                    return Some(ProviderRejection::NotRegistered);
                };
                let desc = provider.descriptor();
                if self.policy.deterministic_parity && !desc.deterministic_parity {
                    return Some(ProviderRejection::DeterministicParityRequired);
                }
                if !explicit
                    && desc.is_accelerator
                    && self.policy.power_preference == PowerPreference::LowPowerCpu
                {
                    return Some(ProviderRejection::LowPowerCpuPreferred);
                }
                if desc.is_accelerator
                    && let Some(limit) = self.policy.max_vram_bytes
                    && reqs.required_total_bytes > limit
                {
                    return Some(ProviderRejection::ExceedsVramBudget {
                        limit_bytes: limit,
                        required_bytes: reqs.required_total_bytes,
                    });
                }
                if !provider.is_available(caps, &self.policy, reqs.manifest) {
                    return Some(ProviderRejection::ProviderUnavailable);
                }
                None
            }
        }
    }

    fn instantiate(
        &self,
        kind: ProviderKind,
        caps: &TargetCapabilities,
        cpu_workers: usize,
        reqs: ModelRequirements<'_>,
    ) -> Result<Arc<dyn VisionModelBackend>, ProviderRejection> {
        match kind {
            ProviderKind::Auto => Err(ProviderRejection::ProviderUnavailable),
            ProviderKind::CpuScalar => CpuVisionBackend::new_safe()
                .with_max_workers(Some(cpu_workers))
                .map(|b| Arc::new(b) as Arc<dyn VisionModelBackend>)
                .map_err(|e| ProviderRejection::InitFailed(e.to_string())),
            ProviderKind::CpuSimd => CpuVisionBackend::new_simd()
                .with_max_workers(Some(cpu_workers))
                .map(|b| Arc::new(b) as Arc<dyn VisionModelBackend>)
                .map_err(|e| ProviderRejection::InitFailed(e.to_string())),
            ProviderKind::External(name) => {
                let Some(provider) = self.registry.get(name) else {
                    return Err(ProviderRejection::NotRegistered);
                };
                provider
                    .create_backend(caps, &self.policy)
                    .map_err(|e| ProviderRejection::InitFailed(e.to_string()))
            }
            ProviderKind::Wgpu => instantiate_wgpu(&self.policy, reqs),
        }
    }
}

fn validate_external_name(name: &str) -> ImgResult<()> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(ImgError::malformed(
            "external execution provider name must be non-empty",
            None,
        ));
    }
    if trimmed != name {
        return Err(ImgError::malformed(
            format!(
                "external execution provider name '{name}' must not have leading or trailing whitespace"
            ),
            None,
        ));
    }
    if RESERVED_PROVIDER_NAMES
        .iter()
        .any(|r| r.eq_ignore_ascii_case(name))
    {
        return Err(ImgError::malformed(
            format!("external execution provider name '{name}' is reserved"),
            None,
        ));
    }
    Ok(())
}

fn build_requirements(
    manifest: &ModelManifest,
    weight_bytes: u64,
    max_weight_tensor_bytes: u64,
) -> ImgResult<ModelRequirements<'_>> {
    build_requirements_with_activations(manifest, weight_bytes, max_weight_tensor_bytes, 0, 0)
}

fn build_requirements_with_activations(
    manifest: &ModelManifest,
    weight_bytes: u64,
    max_weight_tensor_bytes: u64,
    peak_activation_bytes: u64,
    max_activation_tensor_bytes: u64,
) -> ImgResult<ModelRequirements<'_>> {
    manifest.validate()?;
    let (io_total, io_max) = manifest.io_f32_footprint()?;
    let active_bytes = io_total.max(peak_activation_bytes);
    let required_total_bytes = active_bytes.checked_add(weight_bytes).ok_or_else(|| {
        ImgError::overflow(
            "provider_required_bytes",
            Some(active_bytes),
            Some(weight_bytes),
        )
    })?;
    Ok(ModelRequirements {
        manifest: Some(manifest),
        required_total_bytes,
        max_single_bytes: io_max
            .max(max_weight_tensor_bytes)
            .max(max_activation_tensor_bytes),
    })
}

/// Returns `true` when `caps` reports an ISA actually accelerated by
/// `libimg_simd::cosine_dot_f32_batch` (AVX2 on `x86_64`, NEON on `aarch64`,
/// or `simd128` on `wasm32`).
fn caps_supports_ai_simd(caps: &TargetCapabilities) -> bool {
    caps.isa.avx2
        || caps.isa.avx512f
        || caps.isa.neon
        || caps.isa.sve2
        || caps.isa.wasm_simd128
        || matches!(
            caps.cpu.level,
            SimdLevel::Avx2Fma
                | SimdLevel::Avx512
                | SimdLevel::Neon
                | SimdLevel::Sve2
                | SimdLevel::WasmSimd128
        )
}

fn resolve_cpu_workers(caps: &TargetCapabilities, policy: &ProviderPolicy) -> usize {
    if cfg!(target_arch = "wasm32") {
        return 1;
    }
    if let Some(n) = policy.max_cpu_workers {
        return n.clamp(1, MAX_AI_WORKERS);
    }
    let workload = match policy.power_preference {
        PowerPreference::PreferGpu => CpuWorkloadKind::LatencyBarrier,
        PowerPreference::LowPowerCpu => CpuWorkloadKind::Background,
    };
    caps.preferred_threads_for(workload)
        .clamp(1, MAX_AI_WORKERS)
}

fn check_wgpu_candidate(
    explicit: bool,
    caps: &TargetCapabilities,
    policy: &ProviderPolicy,
    reqs: ModelRequirements<'_>,
) -> Option<ProviderRejection> {
    if !crate::wgpu_compiled() {
        return Some(ProviderRejection::FeatureNotCompiled);
    }
    if cfg!(target_arch = "wasm32") {
        return Some(ProviderRejection::UnsupportedTarget);
    }
    if policy.deterministic_parity {
        return Some(ProviderRejection::DeterministicParityRequired);
    }
    if !explicit && policy.power_preference == PowerPreference::LowPowerCpu {
        return Some(ProviderRejection::LowPowerCpuPreferred);
    }
    let Some(gpu) = caps.gpu else {
        return Some(ProviderRejection::NoGpuCapabilities);
    };
    check_gpu_caps(&gpu, policy, reqs)
}

fn check_gpu_caps(
    gpu: &GpuCapabilities,
    policy: &ProviderPolicy,
    reqs: ModelRequirements<'_>,
) -> Option<ProviderRejection> {
    if gpu.memory_architecture == MemoryArchitecture::Software && !policy.allow_software_gpu {
        return Some(ProviderRejection::SoftwareGpuDisallowed);
    }
    if gpu.max_workgroup_size[0] < MIN_WGPU_WORKGROUP_X
        || gpu.max_workgroup_size[1] < MIN_WGPU_WORKGROUP_Y
        || gpu.max_workgroup_size[2] < 1
        || gpu.max_workgroup_invocations < MIN_WGPU_WORKGROUP_INVOCATIONS
        || gpu.max_workgroup_storage_bytes < MIN_WGPU_WORKGROUP_STORAGE_BYTES
    {
        return Some(ProviderRejection::InsufficientGpuLimits);
    }
    if let Some(limit) = policy.max_vram_bytes
        && reqs.required_total_bytes > limit
    {
        return Some(ProviderRejection::ExceedsVramBudget {
            limit_bytes: limit,
            required_bytes: reqs.required_total_bytes,
        });
    }
    if let Some(um) = gpu.unified_memory_bytes
        && reqs.required_total_bytes > um
    {
        return Some(ProviderRejection::ExceedsVramBudget {
            limit_bytes: um,
            required_bytes: reqs.required_total_bytes,
        });
    }
    let effective_max_buf = match (gpu.max_buffer_bytes, gpu.max_storage_buffer_binding_size) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    if let Some(max_buf) = effective_max_buf
        && reqs.max_single_bytes > max_buf
    {
        return Some(ProviderRejection::ExceedsMaxBufferBytes {
            limit_bytes: max_buf,
            required_bytes: reqs.max_single_bytes,
        });
    }
    None
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
fn instantiate_wgpu(
    policy: &ProviderPolicy,
    reqs: ModelRequirements<'_>,
) -> Result<Arc<dyn VisionModelBackend>, ProviderRejection> {
    use libimg_wgpu::{GpuMemoryArchitecture, GpuTuning, WgpuBackend, WgpuConfig};

    let cfg = WgpuConfig {
        allow_fallback_adapter: policy.allow_software_gpu,
        ..WgpuConfig::default()
    };
    let raw =
        WgpuBackend::with_config(cfg).map_err(|e| ProviderRejection::InitFailed(e.to_string()))?;
    let info = raw.adapter_info();
    let is_sw =
        info.is_software_fallback || info.memory_architecture == GpuMemoryArchitecture::Software;
    let live_caps = GpuCapabilities {
        memory_architecture: if is_sw {
            MemoryArchitecture::Software
        } else {
            match info.memory_architecture {
                GpuMemoryArchitecture::Unified => MemoryArchitecture::Unified,
                GpuMemoryArchitecture::Discrete => MemoryArchitecture::Discrete,
                GpuMemoryArchitecture::Software => MemoryArchitecture::Software,
            }
        },
        is_apple_gpu: info.is_apple_gpu,
        supports_dynamic_caching: false,
        supports_mappable_primary_buffers: info.supports_mappable_primary_buffers,
        supports_timestamp_query: info.supports_timestamp_query,
        max_workgroup_size: info.max_workgroup_size,
        max_workgroup_invocations: info.max_workgroup_invocations,
        max_workgroup_storage_bytes: info.max_workgroup_storage_bytes,
        core_count: None,
        unified_memory_bytes: None,
        max_buffer_bytes: (info.max_buffer_bytes > 0).then_some(info.max_buffer_bytes),
        max_storage_buffer_binding_size: {
            let binding = (info.max_storage_buffer_binding_size > 0)
                .then_some(info.max_storage_buffer_binding_size);
            let dev_eff =
                (raw.max_storage_buffer_bytes() > 0).then_some(raw.max_storage_buffer_bytes());
            match (binding, dev_eff) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            }
        },
    };
    if let Some(reason) = check_gpu_caps(&live_caps, policy, reqs) {
        return Err(reason);
    }
    let mut tuning = GpuTuning::for_adapter(info);
    if let Some(cap) = policy.max_vram_bytes {
        tuning.memory_budget_bytes =
            Some(tuning.memory_budget_bytes.map_or(cap, |cur| cur.min(cap)));
    }
    crate::wgpu_backend::WgpuVisionBackend::with_tuning(Arc::new(raw), tuning)
        .map(|b| Arc::new(b) as Arc<dyn VisionModelBackend>)
        .map_err(|e| ProviderRejection::InitFailed(e.to_string()))
}

#[cfg(not(all(feature = "wgpu", not(target_arch = "wasm32"))))]
fn instantiate_wgpu(
    _policy: &ProviderPolicy,
    _reqs: ModelRequirements<'_>,
) -> Result<Arc<dyn VisionModelBackend>, ProviderRejection> {
    if !crate::wgpu_compiled() {
        Err(ProviderRejection::FeatureNotCompiled)
    } else {
        Err(ProviderRejection::UnsupportedTarget)
    }
}

fn no_eligible_error(preferred: ProviderKind, candidates: &[ProviderCandidate]) -> ImgError {
    let detail = candidates
        .iter()
        .filter_map(|c| c.reason.as_ref().map(|r| format!("{}: {r}", c.kind)))
        .collect::<Vec<_>>()
        .join("; ");
    ImgError::unsupported(
        format!("no eligible execution provider for preferred '{preferred}' ({detail})"),
        None,
    )
}
