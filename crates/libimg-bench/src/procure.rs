use crate::doctor::{find_in_path, sha256_file};
use anyhow::{Context, Result, bail};
use chrono::Utc;
use crc32fast::Hasher as Crc32;
use flate2::Compression;
use flate2::write::ZlibEncoder;
use libimg_bench_schema::{
    AdversarialBombClass, AssetSpec, BaselineManifest, BinarySpec, BitstreamTier, ColorMetadata,
    CorpusSlice, InputSpec, LinkedDepSpec, MaskKind, MaskSpec, MaskTopology, SCHEMA_VERSION_V1,
    SizeClass, TransportProfile, TransportSpec,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

pub fn validate_ssh_target(target: &str) -> Result<&str> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        bail!("SSH target cannot be empty");
    }
    if trimmed.starts_with('-') {
        bail!("SSH target '{trimmed}' cannot start with '-'");
    }
    if trimmed.chars().any(|c| {
        c.is_whitespace()
            || c.is_control()
            || matches!(
                c,
                ';' | '&' | '|' | '$' | '`' | '\'' | '"' | '\\' | '<' | '>'
            )
    }) {
        bail!("SSH target '{trimmed}' contains unsafe characters");
    }
    Ok(trimmed)
}

pub fn posix_shell_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

pub fn validate_sha256_hex(sha: &str, field: &str) -> Result<()> {
    if sha.len() != 64 || !sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        bail!("{field} must be 64 lowercase hex characters, got '{sha}'");
    }
    Ok(())
}

pub fn validate_rel_path(rel: &str, field: &str) -> Result<()> {
    if rel.is_empty() {
        bail!("{field} cannot be empty");
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        bail!("{field} '{rel}' must be relative, not absolute");
    }
    for comp in p.components() {
        if !matches!(comp, Component::Normal(_)) {
            bail!("{field} '{rel}' contains disallowed path component");
        }
    }
    Ok(())
}

pub fn validate_safe_id(id: &str, field: &str) -> Result<()> {
    if id.is_empty() || id.starts_with('-') || id.contains('/') || id.contains('\\') {
        bail!("{field} '{id}' must be a safe single path segment");
    }
    let mut comps = Path::new(id).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => bail!("{field} '{id}' must be a single normal path component"),
    }
}

pub const CORPUS_SCHEMA_VERSION_V1: &str = "libimg.bench.corpus.v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SliceFilter {
    All,
    CiFast,
    Full,
    Adversarial,
    SyntheticAndBombs,
}

impl SliceFilter {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim() {
            "all" => Ok(Self::All),
            "ci_fast" => Ok(Self::CiFast),
            "full" => Ok(Self::Full),
            "adversarial" => Ok(Self::Adversarial),
            "synthetic_and_bombs" => Ok(Self::SyntheticAndBombs),
            other => bail!("unsupported corpus slice filter '{other}'"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyntheticPattern {
    Gradient,
    Checkerboard,
    Noise,
    HdrRamp,
    UiAlpha,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GeneratorKind {
    SyntheticPpm {
        pattern: SyntheticPattern,
        seed: u64,
    },
    SyntheticPng {
        pattern: SyntheticPattern,
        seed: u64,
    },
    SyntheticJpeg {
        pattern: SyntheticPattern,
        seed: u64,
        #[serde(default = "default_jpeg_quality")]
        quality: u8,
    },
    SyntheticRaw {
        seed: u64,
    },
    SyntheticTiff {
        pattern: SyntheticPattern,
        seed: u64,
    },
    SyntheticWebp {
        pattern: SyntheticPattern,
        seed: u64,
    },
    SyntheticExr {
        pattern: SyntheticPattern,
        seed: u64,
    },
    SyntheticGif {
        pattern: SyntheticPattern,
        seed: u64,
    },
    SyntheticDng {
        seed: u64,
    },
    SyntheticBmp {
        pattern: SyntheticPattern,
        seed: u64,
    },
    SyntheticTga {
        pattern: SyntheticPattern,
        seed: u64,
    },
    SyntheticHdr {
        pattern: SyntheticPattern,
        seed: u64,
    },
    SyntheticIco {
        pattern: SyntheticPattern,
        seed: u64,
    },
    SyntheticAvif {
        pattern: SyntheticPattern,
        seed: u64,
    },
    SparseMask {
        topology: MaskTopology,
        alpha: f64,
        kind: MaskKind,
        tile_count_k: Option<u32>,
        seed: u64,
    },
    AdversarialBomb {
        bomb_class: AdversarialBombClass,
    },
}

fn default_jpeg_quality() -> u8 {
    90
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AssetSource {
    Generate {
        generator: GeneratorKind,
    },
    Local {
        path: PathBuf,
    },
    Url {
        url: String,
        #[serde(default)]
        mirrors: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaskMetaEntry {
    pub topology: MaskTopology,
    pub alpha: f64,
    pub kind: MaskKind,
    pub tile_count_k: Option<u32>,
    #[serde(default)]
    pub halo_radius_px: u32,
    pub stencil_mode: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusAssetEntry {
    pub asset_id: String,
    pub slice: CorpusSlice,
    pub rel_path: String,
    pub sha256: String,
    pub byte_len: u64,
    pub license: String,
    pub size_class: SizeClass,
    pub format_family: String,
    pub format_variant: String,
    pub bitstream_tier: BitstreamTier,
    pub width: u32,
    pub height: u32,
    #[serde(default = "default_one_u32")]
    pub frames: u32,
    #[serde(default = "default_three_u32")]
    pub channels: u32,
    #[serde(default = "default_u8")]
    pub sample_type: String,
    #[serde(default = "default_interleaved")]
    pub layout: String,
    #[serde(default = "default_none_str")]
    pub alpha_mode: String,
    #[serde(default = "default_srgb")]
    pub primaries: String,
    #[serde(default = "default_srgb")]
    pub transfer: String,
    #[serde(default)]
    pub bomb_class: Option<AdversarialBombClass>,
    #[serde(default)]
    pub mask: Option<MaskMetaEntry>,
    pub source: AssetSource,
}

fn default_one_u32() -> u32 {
    1
}
fn default_three_u32() -> u32 {
    3
}
fn default_u8() -> String {
    "u8".to_string()
}
fn default_interleaved() -> String {
    "interleaved".to_string()
}
fn default_none_str() -> String {
    "none".to_string()
}
fn default_srgb() -> String {
    "srgb".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusManifest {
    pub schema_version: String,
    pub assets: Vec<CorpusAssetEntry>,
}

impl CorpusManifest {
    pub fn from_toml_str(raw: &str) -> Result<Self> {
        let parsed: Self = toml::from_str(raw).context("parsing corpus.lock.toml")?;
        if parsed.schema_version != CORPUS_SCHEMA_VERSION_V1 {
            bail!(
                "unsupported corpus schema_version '{}', expected '{}'",
                parsed.schema_version,
                CORPUS_SCHEMA_VERSION_V1
            );
        }
        Ok(parsed)
    }

    pub fn filtered(&self, slice: SliceFilter, only_ids: &[String]) -> Vec<&CorpusAssetEntry> {
        self.assets
            .iter()
            .filter(|a| {
                if !only_ids.is_empty() && !only_ids.iter().any(|id| id == &a.asset_id) {
                    return false;
                }
                match slice {
                    SliceFilter::All => true,
                    SliceFilter::CiFast => a.slice == CorpusSlice::CiFast,
                    SliceFilter::Full => a.slice == CorpusSlice::Full,
                    SliceFilter::Adversarial => a.slice == CorpusSlice::Adversarial,
                    SliceFilter::SyntheticAndBombs => {
                        matches!(a.source, AssetSource::Generate { .. })
                    }
                }
            })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcuredAssetStatus {
    pub asset_id: String,
    pub rel_path: String,
    pub cas_path: String,
    pub materialized_path: String,
    pub sha256: String,
    pub byte_len: u64,
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusProcureReport {
    pub cache_dir: String,
    pub total_selected: usize,
    pub verified_assets: Vec<ProcuredAssetStatus>,
}

/// Optional environment variable pointing to a persistent local corpus cache
/// directory checked (and populated on fresh verified URL fetches) before
/// downloading pinned remote assets such as CC0 RAWs.
pub const CORPUS_DIR_ENV: &str = "LIBIMG_CORPUS_DIR";

/// Default gitignored persistent corpus directory checked (read-only) when
/// present alongside [`CORPUS_DIR_ENV`].
pub const DEFAULT_PERSISTENT_CORPUS_DIR: &str = "data/corpus";

fn env_persistent_corpus_dir() -> Option<PathBuf> {
    std::env::var_os(CORPUS_DIR_ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Return optional persistent local corpus cache directories in lookup order:
/// `LIBIMG_CORPUS_DIR` (when set and non-empty), followed by the gitignored
/// `data/corpus` directory when it exists on disk.
pub fn persistent_corpus_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::with_capacity(2);
    if let Some(env_dir) = env_persistent_corpus_dir() {
        dirs.push(env_dir);
    }
    let default_dir = PathBuf::from(DEFAULT_PERSISTENT_CORPUS_DIR);
    if default_dir.is_dir() && !dirs.iter().any(|d| d == &default_dir) {
        dirs.push(default_dir);
    }
    dirs
}

/// Locate a pinned corpus asset inside `dirs`, checking `sha256/<sha256>`,
/// `<rel_path>`, and flat `<file_name>` in each directory and returning the
/// first regular file whose exact `byte_len` and SHA-256 match `entry`.
pub fn find_verified_corpus_asset(entry: &CorpusAssetEntry, dirs: &[PathBuf]) -> Option<PathBuf> {
    if validate_sha256_hex(&entry.sha256, "corpus.sha256").is_err()
        || validate_rel_path(&entry.rel_path, "corpus.rel_path").is_err()
    {
        return None;
    }
    let file_name = Path::new(&entry.rel_path).file_name();
    for dir in dirs {
        if !dir.is_dir() {
            continue;
        }
        let mut candidates = vec![
            dir.join("sha256").join(&entry.sha256),
            dir.join(&entry.rel_path),
        ];
        if let Some(name) = file_name {
            let flat = dir.join(name);
            if flat != candidates[1] {
                candidates.push(flat);
            }
        }
        for cand in candidates {
            if cand.is_file() && verify_file_sha256(&cand, &entry.sha256, entry.byte_len).is_ok() {
                return Some(cand);
            }
        }
    }
    None
}

fn read_verified_bytes(path: &Path, entry: &CorpusAssetEntry) -> Result<Vec<u8>> {
    let bytes = fs::read(path)
        .with_context(|| format!("reading cached corpus asset {}", path.display()))?;
    let actual_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    let actual_sha = sha256_bytes(&bytes);
    if actual_sha != entry.sha256 || actual_len != entry.byte_len {
        bail!(
            "SHA-256 or byte_len mismatch for asset '{}': expected sha={} len={}, got sha={} len={}",
            entry.asset_id,
            entry.sha256,
            entry.byte_len,
            actual_sha,
            actual_len
        );
    }
    Ok(bytes)
}

fn mirror_verified_to_persistent_dir(pdir: &Path, entry: &CorpusAssetEntry, bytes: &[u8]) {
    let p_cas = pdir.join("sha256").join(&entry.sha256);
    let p_mat = pdir.join(&entry.rel_path);
    for dest in [&p_cas, &p_mat] {
        if dest.is_file() && verify_file_sha256(dest, &entry.sha256, entry.byte_len).is_ok() {
            continue;
        }
        if let Err(err) = write_atomic(dest, bytes) {
            eprintln!(
                "warning: could not persist corpus asset '{}' to {}: {err}",
                entry.asset_id,
                dest.display()
            );
        }
    }
}

pub fn procure_corpus(
    manifest_path: &Path,
    cache_dir: &Path,
    slice: SliceFilter,
    only_ids: &[String],
    emit_inputs_jsonl: Option<&Path>,
) -> Result<CorpusProcureReport> {
    let fallback_dirs = persistent_corpus_dirs();
    let persist_dir = env_persistent_corpus_dir();
    procure_corpus_with_persistent_cache(
        manifest_path,
        cache_dir,
        slice,
        only_ids,
        emit_inputs_jsonl,
        &fallback_dirs,
        persist_dir.as_deref(),
    )
}

/// Same as [`procure_corpus`], with explicit persistent local cache lookup
/// directories for [`AssetSource::Url`] entries (checked and SHA-256-verified
/// before hitting the network) and an optional directory where newly fetched
/// verified URL assets are atomically mirrored.
pub fn procure_corpus_with_persistent_cache(
    manifest_path: &Path,
    cache_dir: &Path,
    slice: SliceFilter,
    only_ids: &[String],
    emit_inputs_jsonl: Option<&Path>,
    fallback_dirs: &[PathBuf],
    persist_fetched_dir: Option<&Path>,
) -> Result<CorpusProcureReport> {
    let raw = fs::read_to_string(manifest_path)
        .with_context(|| format!("reading corpus manifest {}", manifest_path.display()))?;
    let manifest = CorpusManifest::from_toml_str(&raw)?;
    let selected = manifest.filtered(slice, only_ids);

    let cas_dir = cache_dir.join("sha256");
    fs::create_dir_all(&cas_dir)?;

    let mut verified = Vec::with_capacity(selected.len());
    let mut input_specs = Vec::with_capacity(selected.len());

    for entry in selected {
        validate_sha256_hex(&entry.sha256, &format!("corpus.{}.sha256", entry.asset_id))?;
        validate_rel_path(
            &entry.rel_path,
            &format!("corpus.{}.rel_path", entry.asset_id),
        )?;
        let cas_path = cas_dir.join(&entry.sha256);
        let mat_path = cache_dir.join(&entry.rel_path);
        if let Some(parent) = mat_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let status = if cas_path.is_file()
            && verify_file_sha256(&cas_path, &entry.sha256, entry.byte_len).is_ok()
        {
            ensure_materialized_copy(&cas_path, &mat_path, &entry.sha256, entry.byte_len)?;
            "cached_verified".to_string()
        } else if matches!(entry.source, AssetSource::Url { .. })
            && let Some(hit) = (mat_path.is_file()
                && verify_file_sha256(&mat_path, &entry.sha256, entry.byte_len).is_ok())
            .then(|| mat_path.clone())
            .or_else(|| find_verified_corpus_asset(entry, fallback_dirs))
        {
            let bytes = read_verified_bytes(&hit, entry)?;
            write_atomic(&cas_path, &bytes)?;
            if hit != mat_path {
                write_atomic(&mat_path, &bytes)?;
            }
            "cached_verified".to_string()
        } else {
            let bytes = obtain_asset_bytes(entry)?;
            let actual_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
            let actual_sha = sha256_bytes(&bytes);
            if actual_sha != entry.sha256 || actual_len != entry.byte_len {
                bail!(
                    "SHA-256 or byte_len mismatch for asset '{}': expected sha={} len={}, got sha={} len={}",
                    entry.asset_id,
                    entry.sha256,
                    entry.byte_len,
                    actual_sha,
                    actual_len
                );
            }
            write_atomic(&cas_path, &bytes)?;
            write_atomic(&mat_path, &bytes)?;
            if matches!(entry.source, AssetSource::Url { .. })
                && let Some(pdir) = persist_fetched_dir
                && pdir != cache_dir
            {
                mirror_verified_to_persistent_dir(pdir, entry, &bytes);
            }
            match entry.source {
                AssetSource::Generate { .. } => "generated_verified".to_string(),
                AssetSource::Local { .. } => "copied_verified".to_string(),
                AssetSource::Url { .. } => "fetched_verified".to_string(),
            }
        };

        verified.push(ProcuredAssetStatus {
            asset_id: entry.asset_id.clone(),
            rel_path: entry.rel_path.clone(),
            cas_path: cas_path.to_string_lossy().to_string(),
            materialized_path: mat_path.to_string_lossy().to_string(),
            sha256: entry.sha256.clone(),
            byte_len: entry.byte_len,
            status,
        });

        input_specs.push(entry_to_input_spec(entry)?);
    }

    if let Some(out_jsonl) = emit_inputs_jsonl {
        if let Some(parent) = out_jsonl.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut buf = String::new();
        for inp in &input_specs {
            buf.push_str(&serde_json::to_string(inp)?);
            buf.push('\n');
        }
        fs::write(out_jsonl, buf)?;
    }

    Ok(CorpusProcureReport {
        cache_dir: cache_dir.to_string_lossy().to_string(),
        total_selected: verified.len(),
        verified_assets: verified,
    })
}

pub fn entry_to_input_spec(entry: &CorpusAssetEntry) -> Result<InputSpec> {
    let spec = InputSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        input_id: entry.asset_id.clone(),
        corpus_slice: entry.slice,
        bomb_class: entry.bomb_class,
        size_class: entry.size_class,
        assets: vec![AssetSpec {
            asset_id: entry.asset_id.clone(),
            sha256: entry.sha256.clone(),
            byte_len: entry.byte_len,
            format_family: entry.format_family.clone(),
            format_variant: entry.format_variant.clone(),
            bitstream_tier: entry.bitstream_tier,
            tile_grid: None,
            width: entry.width,
            height: entry.height,
            frames: entry.frames,
            channels: entry.channels,
            sample_type: entry.sample_type.clone(),
            layout: entry.layout.clone(),
            alpha_mode: entry.alpha_mode.clone(),
            color: ColorMetadata {
                primaries: entry.primaries.clone(),
                transfer: entry.transfer.clone(),
                cicp: None,
                icc_sha256: None,
                has_gain_map: false,
            },
            cfa_pattern: None,
            theoretical_min_bytes_for_op: entry.byte_len,
            derived_from: None,
        }],
        transport: TransportSpec {
            profile: TransportProfile::TWarmFs,
            api: "pread".to_string(),
            chunk_bytes: None,
            rtt_ms: 0.0,
            bandwidth_mbps: None,
            coalesce_max_gap_bytes: 0,
            cold_evict: false,
            verify_mincore_zero: false,
            cgroup_memory_max_bytes: None,
        },
        mask: entry.mask.as_ref().map(|m| MaskSpec {
            topology: m.topology,
            alpha: m.alpha,
            kind: m.kind,
            tile_count_k: m.tile_count_k,
            halo_radius_px: m.halo_radius_px,
            stencil_mode: m.stencil_mode.clone(),
        }),
    };
    spec.validate()?;
    Ok(spec)
}

fn ensure_materialized_copy(
    cas_path: &Path,
    mat_path: &Path,
    expected_sha: &str,
    expected_len: u64,
) -> Result<()> {
    if mat_path.is_file() && verify_file_sha256(mat_path, expected_sha, expected_len).is_ok() {
        return Ok(());
    }
    let bytes = fs::read(cas_path)?;
    write_atomic(mat_path, &bytes)
}

fn verify_file_sha256(path: &Path, expected_sha: &str, expected_len: u64) -> Result<()> {
    let meta = fs::metadata(path)?;
    if meta.len() != expected_len {
        bail!("length mismatch on {}", path.display());
    }
    let actual = sha256_file(path)?;
    if actual != expected_sha {
        bail!(
            "sha256 mismatch on {}: {actual} != {expected_sha}",
            path.display()
        );
    }
    Ok(())
}

fn write_atomic(dest: &Path, bytes: &[u8]) -> Result<()> {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(
        ".tmp-{}-{}",
        dest.file_name().and_then(|s| s.to_str()).unwrap_or("asset"),
        std::process::id()
    ));
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, dest)?;
    Ok(())
}

fn obtain_asset_bytes(entry: &CorpusAssetEntry) -> Result<Vec<u8>> {
    match &entry.source {
        AssetSource::Generate { generator } => generate_deterministic_bytes(entry, generator),
        AssetSource::Local { path } => {
            fs::read(path).with_context(|| format!("reading local corpus asset {}", path.display()))
        }
        AssetSource::Url { url, mirrors } => {
            let mut urls = vec![url.as_str()];
            urls.extend(mirrors.iter().map(String::as_str));
            let mut last_err = None;
            for candidate in urls {
                match fetch_url_bytes(candidate) {
                    Ok(bytes) => {
                        let actual = sha256_bytes(&bytes);
                        if actual == entry.sha256 {
                            return Ok(bytes);
                        }
                        last_err = Some(anyhow::anyhow!(
                            "SHA-256 mismatch fetching {candidate}: expected {}, got {actual}",
                            entry.sha256
                        ));
                    }
                    Err(e) => last_err = Some(e),
                }
            }
            Err(last_err.unwrap_or_else(|| anyhow::anyhow!("no URLs configured")))
        }
    }
}

fn fetch_url_bytes(url: &str) -> Result<Vec<u8>> {
    if let Some(file_path) = url.strip_prefix("file://") {
        return fs::read(file_path).with_context(|| format!("reading {url}"));
    }
    if url.starts_with('-') || url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        bail!("unsafe URL '{url}'");
    }
    let out = Command::new("curl")
        .args([
            "-fsSL",
            "--connect-timeout",
            "10",
            "--proto",
            "=https,http",
            "--",
            url,
        ])
        .output()
        .with_context(|| format!("invoking curl for {url}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("curl failed for {url} ({}): {}", out.status, stderr.trim());
    }
    Ok(out.stdout)
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

// ============================================================================
// Deterministic Synthetic, Sparse Mask (T1-T5), and Bomb (B1-B10) Generators
// ============================================================================

pub fn generate_deterministic_bytes(
    entry: &CorpusAssetEntry,
    generator: &GeneratorKind,
) -> Result<Vec<u8>> {
    match generator {
        GeneratorKind::SyntheticPpm { pattern, seed } => {
            Ok(gen_ppm(entry.width, entry.height, *pattern, *seed))
        }
        GeneratorKind::SyntheticPng { pattern, seed } => {
            gen_png(entry.width, entry.height, entry.channels, *pattern, *seed)
        }
        GeneratorKind::SyntheticJpeg {
            pattern,
            seed,
            quality,
        } => gen_jpeg(entry.width, entry.height, *pattern, *seed, *quality),
        GeneratorKind::SyntheticRaw { seed } => {
            Ok(gen_raw(entry.width, entry.height, entry.channels, *seed))
        }
        GeneratorKind::SyntheticTiff { pattern, seed } => {
            gen_tiff(entry.width, entry.height, entry.channels, *pattern, *seed)
        }
        GeneratorKind::SyntheticWebp { pattern, seed } => {
            gen_webp(entry.width, entry.height, entry.channels, *pattern, *seed)
        }
        GeneratorKind::SyntheticExr { pattern, seed } => {
            gen_exr(entry.width, entry.height, *pattern, *seed)
        }
        GeneratorKind::SyntheticGif { pattern, seed } => {
            gen_gif(entry.width, entry.height, *pattern, *seed)
        }
        GeneratorKind::SyntheticDng { seed } => gen_dng(entry.width, entry.height, *seed),
        GeneratorKind::SyntheticBmp { pattern, seed } => {
            gen_bmp(entry.width, entry.height, entry.channels, *pattern, *seed)
        }
        GeneratorKind::SyntheticTga { pattern, seed } => {
            gen_tga(entry.width, entry.height, entry.channels, *pattern, *seed)
        }
        GeneratorKind::SyntheticHdr { pattern, seed } => {
            gen_hdr(entry.width, entry.height, *pattern, *seed)
        }
        GeneratorKind::SyntheticIco { pattern, seed } => {
            gen_ico(entry.width, entry.height, entry.channels, *pattern, *seed)
        }
        GeneratorKind::SyntheticAvif { pattern, seed } => {
            gen_avif(entry.width, entry.height, entry.channels, *pattern, *seed)
        }
        GeneratorKind::SparseMask {
            topology,
            alpha,
            kind,
            tile_count_k,
            seed,
        } => Ok(gen_sparse_mask(
            entry.width,
            entry.height,
            *topology,
            *alpha,
            *kind,
            *tile_count_k,
            *seed,
        )),
        GeneratorKind::AdversarialBomb { bomb_class } => gen_adversarial_bomb(*bomb_class),
    }
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn sample_pixel(
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    pattern: SyntheticPattern,
    rng: &mut u64,
) -> [u8; 4] {
    match pattern {
        SyntheticPattern::Gradient => {
            let r = ((x.saturating_mul(255)) / w.max(1)) as u8;
            let g = ((y.saturating_mul(255)) / h.max(1)) as u8;
            let b = (((x ^ y) & 0xff) as u8).wrapping_add(16);
            [r, g, b, 255]
        }
        SyntheticPattern::Checkerboard => {
            let cell = ((x / 16) ^ (y / 16)) & 1;
            let v = if cell == 0 { 48u8 } else { 208u8 };
            [v, v.wrapping_add(8), 255 - v, 255]
        }
        SyntheticPattern::Noise => {
            let n = xorshift64(rng);
            [
                (n & 0xff) as u8,
                ((n >> 8) & 0xff) as u8,
                ((n >> 16) & 0xff) as u8,
                255,
            ]
        }
        SyntheticPattern::HdrRamp => {
            let r = (((x + y) * 255) / (w + h).max(1)) as u8;
            [r, r / 2, 255 - r / 3, 255]
        }
        SyntheticPattern::UiAlpha => {
            let border = x < 8 || y < 8 || x + 8 >= w || y + 8 >= h;
            if border {
                [24, 114, 232, 255]
            } else {
                let a = ((x * 255) / w.max(1)) as u8;
                [220, 235, 250, a]
            }
        }
    }
}

fn gen_ppm(width: u32, height: u32, pattern: SyntheticPattern, seed: u64) -> Vec<u8> {
    let header = format!("P6\n{width} {height}\n255\n");
    let px_count = (width as usize).saturating_mul(height as usize);
    let mut out = Vec::with_capacity(header.len() + px_count * 3);
    out.extend_from_slice(header.as_bytes());
    let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
    for y in 0..height {
        for x in 0..width {
            let rgba = sample_pixel(x, y, width, height, pattern, &mut rng);
            out.extend_from_slice(&rgba[..3]);
        }
    }
    out
}

fn gen_png(
    width: u32,
    height: u32,
    channels: u32,
    pattern: SyntheticPattern,
    seed: u64,
) -> Result<Vec<u8>> {
    let color_type = match channels {
        1 => 0u8,
        3 => 2u8,
        4 => 6u8,
        _ => bail!("unsupported synthetic PNG channel count {channels}"),
    };
    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(color_type);
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    push_png_chunk(&mut png, b"IHDR", &ihdr);

    let row_bytes = 1 + (width as usize) * (channels as usize);
    let mut raw = Vec::with_capacity(row_bytes * (height as usize));
    let mut rng = seed ^ 0xa24b_aed4_963e_e407;
    for y in 0..height {
        raw.push(0); // filter None
        for x in 0..width {
            let rgba = sample_pixel(x, y, width, height, pattern, &mut rng);
            match channels {
                1 => raw.push(rgba[0]),
                3 => raw.extend_from_slice(&rgba[..3]),
                4 => raw.extend_from_slice(&rgba),
                _ => unreachable!(),
            }
        }
    }

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(&raw)?;
    let idat = enc.finish()?;
    push_png_chunk(&mut png, b"IDAT", &idat);
    push_png_chunk(&mut png, b"IEND", &[]);
    Ok(png)
}

fn gen_jpeg(
    width: u32,
    height: u32,
    pattern: SyntheticPattern,
    seed: u64,
    quality: u8,
) -> Result<Vec<u8>> {
    let px_count = (width as usize).saturating_mul(height as usize);
    let mut rgb = Vec::with_capacity(px_count.saturating_mul(3));
    let mut rng = seed ^ 0x9b05_688c_2b3e_6c1f;
    for y in 0..height {
        for x in 0..width {
            let rgba = sample_pixel(x, y, width, height, pattern, &mut rng);
            rgb.extend_from_slice(&rgba[..3]);
        }
    }
    let mut out = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality);
    enc.encode(&rgb, width, height, image::ExtendedColorType::Rgb8)
        .context("encoding deterministic synthetic JPEG")?;
    Ok(out)
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let mut crc = Crc32::new();
    crc.update(chunk_type);
    crc.update(data);
    out.extend_from_slice(&crc.finalize().to_be_bytes());
}

fn gen_raw(width: u32, height: u32, channels: u32, seed: u64) -> Vec<u8> {
    let total = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(channels as usize);
    let mut out = Vec::with_capacity(total);
    let mut rng = seed ^ 0xd1b5_4a32_d192_ed03;
    for i in 0..total {
        if i % 8 == 0 {
            let _ = xorshift64(&mut rng);
        }
        out.push(((rng >> ((i % 8) * 8)) & 0xff) as u8);
    }
    out
}

fn gen_u8_pixels(
    width: u32,
    height: u32,
    channels: u32,
    pattern: SyntheticPattern,
    seed: u64,
) -> Result<Vec<u8>> {
    if !matches!(channels, 3 | 4) {
        bail!("unsupported synthetic u8 channel count {channels} (expected 3 or 4)");
    }
    let px_count = (width as usize).saturating_mul(height as usize);
    let mut out = Vec::with_capacity(px_count.saturating_mul(channels as usize));
    let mut rng = seed ^ 0x4f1b_bcd9_8a73_1029;
    for y in 0..height {
        for x in 0..width {
            let rgba = sample_pixel(x, y, width, height, pattern, &mut rng);
            match channels {
                3 => out.extend_from_slice(&rgba[..3]),
                4 => out.extend_from_slice(&rgba),
                _ => unreachable!(),
            }
        }
    }
    Ok(out)
}

fn gen_tiff(
    width: u32,
    height: u32,
    channels: u32,
    pattern: SyntheticPattern,
    seed: u64,
) -> Result<Vec<u8>> {
    use image::ImageEncoder;
    use image::codecs::tiff::TiffEncoder;
    let color = match channels {
        3 => image::ExtendedColorType::Rgb8,
        4 => image::ExtendedColorType::Rgba8,
        _ => bail!("unsupported synthetic TIFF channel count {channels}"),
    };
    let px = gen_u8_pixels(width, height, channels, pattern, seed)?;
    // Pin synthetic TIFF generation via the `image` oracle encoder (matching `gen_gif`/`gen_ico`)
    // so the locked `corpus.lock.toml` / `benchmarks.sqlite` SHA-256 stays invariant across
    // `libimg` encoder changes.
    let mut out = Vec::new();
    TiffEncoder::new(std::io::Cursor::new(&mut out))
        .write_image(&px, width, height, color)
        .context("encoding deterministic synthetic TIFF")?;
    Ok(out)
}

fn gen_webp(
    width: u32,
    height: u32,
    channels: u32,
    pattern: SyntheticPattern,
    seed: u64,
) -> Result<Vec<u8>> {
    use image::ImageEncoder;
    use image::codecs::webp::WebPEncoder;
    let color = match channels {
        3 => image::ExtendedColorType::Rgb8,
        4 => image::ExtendedColorType::Rgba8,
        _ => bail!("unsupported synthetic WebP channel count {channels}"),
    };
    let px = gen_u8_pixels(width, height, channels, pattern, seed)?;
    // Pin synthetic WebP generation via the `image` oracle encoder (matching `gen_tiff`/`gen_gif`)
    // so the locked `corpus.lock.toml` / `benchmarks.sqlite` SHA-256 stays invariant across
    // `libimg` encoder changes.
    let mut out = Vec::new();
    WebPEncoder::new_lossless(std::io::Cursor::new(&mut out))
        .write_image(&px, width, height, color)
        .context("encoding deterministic synthetic WebP")?;
    Ok(out)
}

fn gen_exr(width: u32, height: u32, pattern: SyntheticPattern, seed: u64) -> Result<Vec<u8>> {
    use exr::prelude::*;
    let w = width as usize;
    let h = height as usize;
    let mut pixels = Vec::with_capacity(w.saturating_mul(h));
    let mut rng = seed ^ 0x71e3_9c4a_1120_8841;
    for y in 0..height {
        for x in 0..width {
            let rgba = sample_pixel(x, y, width, height, pattern, &mut rng);
            let r = 0.02 + 0.90 * (f32::from(rgba[0]) / 255.0);
            let g = 0.02 + 0.90 * (f32::from(rgba[1]) / 255.0);
            let b = 0.02 + 0.90 * (f32::from(rgba[2]) / 255.0);
            let a = f32::from(rgba[3]) / 255.0;
            pixels.push((r, g, b, a));
        }
    }
    let mut out = Vec::new();
    {
        let mut cur = std::io::Cursor::new(&mut out);
        Image::from_channels(
            (w, h),
            SpecificChannels::rgba(|pos: Vec2<usize>| pixels[pos.y() * w + pos.x()]),
        )
        .write()
        .non_parallel()
        .to_buffered(&mut cur)
        .context("encoding deterministic synthetic EXR")?;
    }
    Ok(out)
}

fn gen_gif(width: u32, height: u32, pattern: SyntheticPattern, seed: u64) -> Result<Vec<u8>> {
    use image::codecs::gif::{GifEncoder, Repeat};
    use image::{Delay, Frame, RgbaImage};
    let px0 = gen_u8_pixels(width, height, 4, pattern, seed)?;
    let px1 = gen_u8_pixels(width, height, 4, pattern, seed.wrapping_add(1))?;
    let mut out = Vec::new();
    {
        let mut enc = GifEncoder::new_with_speed(&mut out, 10);
        enc.set_repeat(Repeat::Infinite)
            .context("setting GIF repeat mode")?;
        let img0 =
            RgbaImage::from_raw(width, height, px0).context("building GIF frame 0 buffer")?;
        let img1 =
            RgbaImage::from_raw(width, height, px1).context("building GIF frame 1 buffer")?;
        let f0 = Frame::from_parts(img0, 0, 0, Delay::from_numer_denom_ms(40, 1));
        let f1 = Frame::from_parts(img1, 0, 0, Delay::from_numer_denom_ms(40, 1));
        enc.encode_frames([f0, f1])
            .context("encoding deterministic 2-frame animated GIF")?;
    }
    Ok(out)
}

fn gen_bmp(
    width: u32,
    height: u32,
    channels: u32,
    pattern: SyntheticPattern,
    seed: u64,
) -> Result<Vec<u8>> {
    let fmt = match channels {
        3 => libimg::PixelFormat::RGB8,
        4 => libimg::PixelFormat::RGBA8,
        _ => bail!("unsupported synthetic BMP channel count {channels}"),
    };
    let spec = libimg::ImageSpec::new(width, height, fmt)?;
    let px = gen_u8_pixels(width, height, channels, pattern, seed)?;
    Ok(libimg::encode_bmp(&spec, &px)?)
}

fn gen_tga(
    width: u32,
    height: u32,
    channels: u32,
    pattern: SyntheticPattern,
    seed: u64,
) -> Result<Vec<u8>> {
    let fmt = match channels {
        3 => libimg::PixelFormat::RGB8,
        4 => libimg::PixelFormat::RGBA8,
        _ => bail!("unsupported synthetic TGA channel count {channels}"),
    };
    let spec = libimg::ImageSpec::new(width, height, fmt)?;
    let px = gen_u8_pixels(width, height, channels, pattern, seed)?;
    Ok(libimg::encode_tga(&spec, &px)?)
}

fn gen_hdr(width: u32, height: u32, pattern: SyntheticPattern, seed: u64) -> Result<Vec<u8>> {
    let fmt = libimg::PixelFormat::new(
        libimg::ChannelLayout::Rgb,
        libimg::SampleType::F32,
        libimg::BitDepth::B32,
        false,
    )?;
    let spec = libimg::ImageSpec::new(width, height, fmt)?;
    let mut data = Vec::with_capacity((width as usize).saturating_mul(height as usize) * 12);
    let mut rng = seed ^ 0x53a9_1f0d_88c2_4417;
    for y in 0..height {
        for x in 0..width {
            let rgba = sample_pixel(x, y, width, height, pattern, &mut rng);
            let r = 0.02 + 2.50 * (f32::from(rgba[0]) / 255.0);
            let g = 0.02 + 2.50 * (f32::from(rgba[1]) / 255.0);
            let b = 0.02 + 2.50 * (f32::from(rgba[2]) / 255.0);
            for v in [r, g, b] {
                data.extend_from_slice(&v.to_ne_bytes());
            }
        }
    }
    Ok(libimg::encode_hdr(&spec, &data)?)
}

fn gen_ico(
    width: u32,
    height: u32,
    channels: u32,
    pattern: SyntheticPattern,
    seed: u64,
) -> Result<Vec<u8>> {
    use image::ImageEncoder;
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    if !(1..=256).contains(&width) || !(1..=256).contains(&height) {
        bail!("unsupported synthetic ICO dimensions {width}x{height} (expected 1..=256)");
    }
    let px = gen_u8_pixels(width, height, channels, pattern, seed)?;
    let rgba = match channels {
        3 => px
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[r, g, b]| [r, g, b, 255])
            .collect(),
        4 => px,
        _ => bail!("unsupported synthetic ICO channel count {channels}"),
    };
    // Pin the embedded PNG payload via the `image` oracle encoder (matching `gen_jpeg`/`gen_gif`)
    // plus the sRGB `cICP` chunk (`[1, 13, 0, 1]`) immediately after `IHDR` so the locked
    // `corpus.lock.toml` / `benchmarks.sqlite` SHA-256 stays invariant across `libimg` encoder
    // changes.
    let mut raw_png = Vec::new();
    PngEncoder::new_with_quality(&mut raw_png, CompressionType::Default, FilterType::Adaptive)
        .write_image(&rgba, width, height, image::ExtendedColorType::Rgba8)
        .context("encoding deterministic synthetic ICO PNG payload")?;
    let (head, tail) = raw_png
        .split_at_checked(33)
        .context("synthetic ICO PNG payload shorter than signature + IHDR")?;
    let mut payload = Vec::with_capacity(raw_png.len() + 16);
    payload.extend_from_slice(head);
    push_png_chunk(&mut payload, b"cICP", &[1, 13, 0, 1]);
    payload.extend_from_slice(tail);
    let len = u32::try_from(payload.len()).context("synthetic ICO PNG payload exceeds u32")?;
    let mut out = Vec::with_capacity(22 + payload.len());
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved
    out.extend_from_slice(&1u16.to_le_bytes()); // type = ICO
    out.extend_from_slice(&1u16.to_le_bytes()); // count = 1
    out.push(if width == 256 { 0 } else { width as u8 });
    out.push(if height == 256 { 0 } else { height as u8 });
    out.push(0); // color_count
    out.push(0); // reserved
    out.extend_from_slice(&1u16.to_le_bytes()); // planes
    out.extend_from_slice(&32u16.to_le_bytes()); // bpp
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&22u32.to_le_bytes()); // offset
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Pinned CC0-1.0 `syn_s0_gradient_avif` (128x128 RGB8 gradient, seed 20261224,
/// SHA-256 `dc8b59e23e9d9efe64333be021c825827acf88e72de4fd3e07789dbe454c4196`)
/// so the locked `corpus.lock.toml` / `benchmarks.sqlite` bitstream stays
/// byte-identical across `libimg` AV1 encoder changes without adding an
/// external AV1 encoder dependency to `libimg-bench` or `Cargo.lock`.
const PINNED_SYN_S0_GRADIENT_AVIF: [u8; 1208] = [
    0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70, 0x61, 0x76, 0x69, 0x66, 0x00, 0x00, 0x00, 0x00,
    0x6d, 0x69, 0x66, 0x31, 0x6d, 0x69, 0x61, 0x66, 0x00, 0x00, 0x00, 0xd2, 0x6d, 0x65, 0x74, 0x61,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x68, 0x64, 0x6c, 0x72, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x70, 0x69, 0x63, 0x74, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x70, 0x69, 0x74, 0x6d, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x1e, 0x69, 0x6c, 0x6f, 0x63, 0x00, 0x00, 0x00, 0x00, 0x44,
    0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xf2, 0x00, 0x00, 0x03,
    0xc6, 0x00, 0x00, 0x00, 0x23, 0x69, 0x69, 0x6e, 0x66, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x15, 0x69, 0x6e, 0x66, 0x65, 0x02, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x61,
    0x76, 0x30, 0x31, 0x00, 0x00, 0x00, 0x00, 0x56, 0x69, 0x70, 0x72, 0x70, 0x00, 0x00, 0x00, 0x38,
    0x69, 0x70, 0x63, 0x6f, 0x00, 0x00, 0x00, 0x14, 0x69, 0x73, 0x70, 0x65, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x0c, 0x61, 0x76, 0x31, 0x43,
    0x81, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x70, 0x69, 0x78, 0x69, 0x00, 0x00, 0x00, 0x00,
    0x03, 0x08, 0x08, 0x08, 0x00, 0x00, 0x00, 0x16, 0x69, 0x70, 0x6d, 0x61, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x03, 0x01, 0x82, 0x03, 0x00, 0x00, 0x03, 0xce, 0x6d, 0x64,
    0x61, 0x74, 0x12, 0x00, 0x0a, 0x09, 0x3f, 0xd9, 0xbf, 0xff, 0x21, 0x01, 0x0d, 0x06, 0xd0, 0x32,
    0xb6, 0x07, 0x64, 0x29, 0x88, 0xd1, 0xcb, 0x45, 0x41, 0x30, 0x00, 0x08, 0x00, 0x04, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x41, 0x04, 0x08, 0xd8, 0xc6, 0xf9, 0x50, 0xd8, 0xa1, 0xad,
    0x59, 0xac, 0x61, 0x10, 0xda, 0xb2, 0x99, 0x01, 0x53, 0x36, 0x10, 0xc4, 0xe6, 0xde, 0x7a, 0xa4,
    0xba, 0xa0, 0x05, 0xcc, 0x37, 0xdd, 0x5e, 0x27, 0x8e, 0x1c, 0xd4, 0xd5, 0xb6, 0xbb, 0x88, 0x4d,
    0x86, 0x5f, 0x35, 0x75, 0xa2, 0x86, 0xa8, 0xd7, 0x18, 0x28, 0xae, 0x7d, 0x69, 0xac, 0x69, 0x23,
    0x6a, 0xba, 0x62, 0x1d, 0xbc, 0x82, 0x82, 0xf0, 0x11, 0x2b, 0xd2, 0x4a, 0x7a, 0x14, 0x97, 0x00,
    0xd0, 0x36, 0x64, 0xf3, 0xbf, 0xef, 0x0f, 0x3b, 0x08, 0xa3, 0x85, 0x4e, 0x19, 0x72, 0x2e, 0x70,
    0x7a, 0xc2, 0x74, 0xfa, 0xfe, 0x69, 0x25, 0x3f, 0xe5, 0x2d, 0x6d, 0x45, 0x98, 0x54, 0xbe, 0xb1,
    0xef, 0x89, 0x11, 0x45, 0xe4, 0x0e, 0x72, 0x1b, 0xf7, 0xe8, 0xdf, 0x8a, 0x38, 0x45, 0x74, 0x54,
    0xa7, 0xc8, 0xbb, 0xd3, 0x5f, 0x0e, 0x92, 0x16, 0x1f, 0x31, 0x8f, 0x15, 0xa8, 0x78, 0x40, 0x8a,
    0x2b, 0x02, 0x79, 0x52, 0xe8, 0x94, 0xf8, 0x3c, 0x6b, 0xc0, 0x97, 0x04, 0x91, 0x02, 0x22, 0x7b,
    0x10, 0x3c, 0xf8, 0x0f, 0xc6, 0x2d, 0x21, 0x86, 0xe5, 0x6a, 0xb7, 0x6d, 0xf7, 0xf1, 0x8e, 0xa2,
    0x68, 0xb4, 0x21, 0xa2, 0xd1, 0x61, 0xc7, 0x01, 0x24, 0x09, 0xb6, 0xea, 0xfe, 0xcf, 0x95, 0xaf,
    0x74, 0x50, 0xf4, 0xea, 0xf7, 0xbe, 0xed, 0x81, 0x4e, 0x84, 0x0b, 0x76, 0x3e, 0xce, 0xf2, 0x7c,
    0x9f, 0x56, 0x18, 0xef, 0xc1, 0xf4, 0xbf, 0xfb, 0x0f, 0xef, 0xa1, 0x85, 0x2f, 0x69, 0x3d, 0xac,
    0x07, 0xf5, 0xce, 0x4b, 0x2a, 0xd7, 0x55, 0x41, 0xd1, 0x3d, 0xf1, 0x55, 0x9f, 0xcc, 0x44, 0x6e,
    0xf5, 0x78, 0xed, 0xd5, 0x8a, 0x68, 0x60, 0xe2, 0x73, 0x73, 0xea, 0xa0, 0xe5, 0x52, 0xd2, 0xbb,
    0xf7, 0x54, 0xe2, 0xeb, 0xa0, 0x4e, 0xf6, 0x24, 0x9c, 0x12, 0xcc, 0xf1, 0xca, 0x03, 0xba, 0x1c,
    0xc3, 0xaf, 0x70, 0x29, 0x87, 0x41, 0x2c, 0xe2, 0x54, 0xcb, 0xe3, 0xde, 0x34, 0x15, 0xc4, 0xc5,
    0xab, 0x97, 0x27, 0xd5, 0x36, 0x8d, 0x64, 0x87, 0x93, 0x05, 0xc2, 0x8a, 0xa0, 0x5a, 0x1d, 0xed,
    0x82, 0x49, 0xa7, 0x4c, 0x44, 0x5b, 0xc6, 0x25, 0x64, 0xb0, 0x1d, 0xcc, 0x30, 0x1b, 0x36, 0xf2,
    0x13, 0x66, 0x52, 0xa0, 0x39, 0x36, 0x37, 0x0f, 0x7e, 0x70, 0x85, 0x78, 0x51, 0x95, 0xe2, 0x7f,
    0xde, 0xd2, 0x79, 0x39, 0x7d, 0x66, 0xcf, 0xd0, 0x16, 0x75, 0x1e, 0x96, 0xb8, 0x8f, 0x3e, 0x72,
    0x3b, 0x54, 0x4c, 0x0e, 0x02, 0x75, 0xa3, 0x73, 0x14, 0x4d, 0x06, 0x77, 0xe3, 0x45, 0x8d, 0xfe,
    0x26, 0xf0, 0xbc, 0xa8, 0x83, 0x02, 0x97, 0xbb, 0x77, 0x30, 0xcc, 0x55, 0xb0, 0xba, 0x2a, 0x0f,
    0x23, 0x9b, 0xf7, 0xd6, 0xe5, 0xd5, 0x2e, 0xe4, 0x51, 0xaf, 0x0b, 0xeb, 0xb1, 0x34, 0x90, 0xea,
    0x27, 0x32, 0x9d, 0x4f, 0x14, 0x84, 0x8f, 0x7d, 0x2e, 0x09, 0xc9, 0x4b, 0xff, 0xcd, 0xc9, 0xc0,
    0x81, 0x62, 0xbc, 0x77, 0xe9, 0xe6, 0x5d, 0x6b, 0xf8, 0xd6, 0x63, 0x99, 0x34, 0x7c, 0xd0, 0x49,
    0x63, 0xc9, 0x12, 0x09, 0x75, 0x4c, 0xde, 0xd2, 0x9d, 0x86, 0xf4, 0xb8, 0x93, 0xa4, 0xeb, 0xc5,
    0x33, 0x9c, 0x37, 0x0c, 0x1f, 0xb2, 0x49, 0x50, 0x99, 0x72, 0x32, 0x74, 0xd3, 0x9f, 0x0b, 0x5a,
    0xe1, 0x39, 0x51, 0xf6, 0x45, 0x3c, 0x41, 0x9b, 0xd0, 0xc7, 0x3e, 0x0f, 0x7d, 0x04, 0xb7, 0xa6,
    0x34, 0xa8, 0x8f, 0xf4, 0x18, 0x2f, 0xf1, 0x23, 0x8d, 0x6c, 0xdf, 0xd6, 0x22, 0x4d, 0xb0, 0x12,
    0xef, 0x27, 0x97, 0x12, 0xa8, 0x15, 0xc2, 0xe4, 0x37, 0xcc, 0x8e, 0x2a, 0x21, 0xa4, 0x28, 0x86,
    0x05, 0x5b, 0x1e, 0x5e, 0x66, 0x5c, 0x4d, 0xf8, 0xb9, 0x52, 0xcb, 0x9c, 0xd0, 0x87, 0xaa, 0x20,
    0x37, 0x21, 0x51, 0xa1, 0xc5, 0xf4, 0x7d, 0xf6, 0xe3, 0xd9, 0x23, 0x9b, 0x13, 0xda, 0x34, 0xa9,
    0xb9, 0xff, 0x67, 0xaf, 0x63, 0x8c, 0xc4, 0xea, 0x4e, 0x60, 0xd0, 0x94, 0xbf, 0x7b, 0x79, 0x9a,
    0x42, 0xa9, 0x0f, 0x38, 0x75, 0x3e, 0x13, 0x5d, 0x5a, 0xfc, 0x3a, 0x3f, 0x72, 0xb9, 0xb8, 0xa7,
    0xcd, 0x3d, 0x15, 0x73, 0x15, 0xd0, 0x2c, 0x42, 0x4a, 0xe2, 0x7a, 0xd5, 0xa2, 0x3e, 0xc8, 0x49,
    0xd1, 0x00, 0x25, 0x5b, 0x96, 0x06, 0x4a, 0x65, 0x93, 0x5b, 0x68, 0x31, 0x5d, 0x4f, 0xb3, 0x42,
    0x45, 0x93, 0x07, 0x68, 0x58, 0x77, 0x55, 0x79, 0x8d, 0xba, 0xe2, 0x3e, 0xed, 0xd1, 0xef, 0x18,
    0x98, 0x0d, 0x5d, 0x0d, 0xb7, 0x6f, 0xb7, 0x85, 0xf1, 0x68, 0x36, 0xcc, 0x59, 0x5a, 0x72, 0x72,
    0x2b, 0xbc, 0xec, 0x46, 0xd4, 0x8e, 0xc9, 0x4b, 0x5a, 0xc3, 0xed, 0x81, 0x56, 0xa1, 0x7d, 0xbf,
    0x0b, 0x1b, 0x76, 0x7f, 0x6a, 0xdc, 0x4b, 0x26, 0xef, 0x40, 0x4b, 0x6b, 0x68, 0x07, 0x66, 0x28,
    0xa6, 0x1d, 0x58, 0x53, 0x14, 0x90, 0xcb, 0x33, 0x6b, 0xdd, 0x57, 0xde, 0x1c, 0x2f, 0xcd, 0x3c,
    0xc2, 0xbf, 0x0d, 0x3c, 0x72, 0x27, 0x5f, 0x71, 0x47, 0x4b, 0xb4, 0x1b, 0xfb, 0xa7, 0x33, 0xd2,
    0x39, 0x5b, 0x9d, 0x1c, 0xac, 0x96, 0x39, 0x08, 0x4b, 0xad, 0xc0, 0xf3, 0x04, 0x7b, 0xb0, 0x57,
    0xe9, 0x0f, 0x2e, 0x9c, 0x3e, 0x78, 0x19, 0x96, 0x8c, 0xe4, 0x62, 0xb0, 0x33, 0x7a, 0x41, 0x68,
    0x12, 0x1a, 0x98, 0x6c, 0xc9, 0xc2, 0x95, 0x84, 0xf5, 0x01, 0xde, 0x37, 0x92, 0x13, 0x97, 0x01,
    0x26, 0xb5, 0x31, 0x3c, 0x88, 0x19, 0x96, 0x43, 0x75, 0x26, 0xc5, 0x63, 0x7c, 0xf6, 0xcf, 0x65,
    0xd0, 0xfe, 0x1a, 0x97, 0x9b, 0x41, 0x27, 0x47, 0xff, 0x7e, 0xdd, 0x57, 0x7d, 0x71, 0x15, 0xa0,
    0xe6, 0x9f, 0x2f, 0xfa, 0x49, 0x6d, 0x60, 0xb9, 0xc7, 0xe5, 0xfb, 0x5a, 0xa5, 0xec, 0xe2, 0x8d,
    0x94, 0x16, 0xf1, 0x23, 0x6b, 0x42, 0x17, 0xac, 0x7f, 0xc3, 0x60, 0x3b, 0xfe, 0x33, 0xe6, 0xd0,
    0xc5, 0x62, 0x35, 0xc0, 0x23, 0x20, 0x26, 0x7e, 0x2e, 0x4a, 0xc5, 0x1b, 0xbe, 0xc9, 0x62, 0xfc,
    0xb1, 0x4d, 0x3c, 0x97, 0x26, 0xcb, 0x18, 0xea, 0x83, 0x29, 0x5e, 0xdc, 0x00, 0x74, 0x9e, 0x9a,
    0xec, 0x00, 0x2a, 0x37, 0x18, 0xda, 0x7d, 0x1c, 0xf0, 0x06, 0x41, 0x3e, 0x28, 0x74, 0xcd, 0x69,
    0xf4, 0xa0, 0x78, 0x96, 0xe4, 0x18, 0x26, 0x05, 0x55, 0xb6, 0x97, 0x8a, 0x7d, 0x43, 0x72, 0x53,
    0x58, 0xf4, 0xa1, 0xd6, 0x3f, 0x88, 0xde, 0xbb, 0x62, 0xcf, 0x50, 0x8b, 0x29, 0xb4, 0xb7, 0x1e,
    0x17, 0xd8, 0x5d, 0x0b, 0x3b, 0x34, 0x0f, 0xcf, 0xdc, 0x5d, 0x55, 0xb0, 0xfe, 0x3a, 0xe0, 0x1c,
    0xdb, 0xbb, 0xbf, 0x76, 0x70, 0x22, 0x61, 0xc6, 0x4d, 0x2a, 0x6c, 0xb4, 0xa0, 0xd0, 0x4b, 0x52,
    0x40, 0x87, 0xc0, 0xbf, 0x3c, 0x81, 0x71, 0x97,
];

fn gen_avif(
    width: u32,
    height: u32,
    channels: u32,
    pattern: SyntheticPattern,
    seed: u64,
) -> Result<Vec<u8>> {
    if (width, height, channels, pattern, seed)
        == (128, 128, 3, SyntheticPattern::Gradient, 20261224)
    {
        return Ok(PINNED_SYN_S0_GRADIENT_AVIF.to_vec());
    }
    let fmt = match channels {
        3 => libimg::PixelFormat::RGB8,
        4 => libimg::PixelFormat::RGBA8,
        _ => bail!("unsupported synthetic AVIF channel count {channels}"),
    };
    let spec = libimg::ImageSpec::new(width, height, fmt)?;
    let px = gen_u8_pixels(width, height, channels, pattern, seed)?;
    Ok(libimg::encode_avif_with_options(
        &spec,
        &px,
        libimg::AvifEncodeOptions {
            quality: 90.0,
            alpha_quality: 90.0,
            speed: 10,
            bit_depth: libimg::AvifBitDepth::Eight,
        },
    )?)
}

fn gen_dng(width: u32, height: u32, seed: u64) -> Result<Vec<u8>> {
    let reg = libimg::raw::CameraRegistry::with_builtin_defaults()?;
    let profile = reg
        .get("synthetic_apsc_14bit")
        .context("missing builtin synthetic_apsc_14bit camera profile")?;
    let bit_depth = libimg::BitDepth::new(profile.bit_depth)?;
    let w_us = width as usize;
    let h_us = height as usize;
    let mut samples = Vec::with_capacity(w_us.saturating_mul(h_us));
    let seed_phase = ((seed & 0xff) as f64) / 255.0 * 0.05;
    let w_denom = f64::from(width.max(1));
    let h_denom = f64::from(height.max(1));
    for y in 0..height {
        let fy = f64::from(y) / h_denom;
        for x in 0..width {
            let fx = f64::from(x) / w_denom;
            let phase = libimg::raw::bayer_phase_index(x, y);
            let ch = libimg::raw::bayer_channel_at(profile.cfa_pattern, x, y)?;
            let lin_cam = match ch {
                libimg::raw::CfaChannel::Red => (0.20 + 0.55 * fx + seed_phase).clamp(0.05, 0.85),
                libimg::raw::CfaChannel::GreenOnRedRow
                | libimg::raw::CfaChannel::GreenOnBlueRow => {
                    (0.25 + 0.30 * fx + 0.30 * fy).clamp(0.05, 0.85)
                }
                libimg::raw::CfaChannel::Blue => (0.20 + 0.55 * fy + seed_phase).clamp(0.05, 0.85),
            };
            // Scale by neutral so white-balanced scene remains smooth and well inside [0, 1].
            let raw_norm = lin_cam * f64::from(profile.as_shot_neutral[ch.rgb_index()]);
            let b = f64::from(profile.black_level[phase]);
            let span = f64::from(profile.white_level[phase] - profile.black_level[phase]);
            let dn = (b + raw_norm * span).round().clamp(0.0, 16383.0) as u16;
            samples.push(dn);
        }
    }
    let mosaic =
        libimg::raw::RawMosaicBuffer::new(width, height, profile.cfa_pattern, bit_depth, samples)?;
    let mut meta = libimg::raw::DngMetadata::from_mosaic(&mosaic)?;
    meta.make = Some(profile.make.clone());
    meta.model = Some(profile.model.clone());
    meta.unique_camera_model = profile.unique_camera_model.clone();
    meta.black_level = Some(profile.black_level);
    meta.white_level = Some(profile.white_level);
    meta.as_shot_neutral = Some(profile.as_shot_neutral);
    meta.calibration_illuminant1 = Some(profile.calibration_illuminant1);
    meta.color_matrix_1 = Some(profile.color_matrix_1);
    Ok(libimg::raw::encode_dng(
        &mosaic,
        &meta,
        &libimg::raw::DngWriteOptions::default(),
    )?)
}

/// Deterministic 2-level sparse/dense mask container (`LIMBMASK` v1).
/// Stores 64x64 tile headers (`0=Empty, 1=Full, 2=PartialBinary, 3=PartialAlpha`)
/// plus compact typed payloads for PartialBinary (run/bit summary) or PartialAlpha tiles.
pub fn gen_sparse_mask(
    width: u32,
    height: u32,
    topology: MaskTopology,
    alpha: f64,
    kind: MaskKind,
    tile_count_k: Option<u32>,
    seed: u64,
) -> Vec<u8> {
    let tiles_x = width.div_ceil(64).max(1);
    let tiles_y = height.div_ceil(64).max(1);
    let total_tiles = (tiles_x as usize).saturating_mul(tiles_y as usize);

    let mut out = Vec::with_capacity(64 + total_tiles);
    out.extend_from_slice(b"LIMBMASK");
    out.push(1); // version
    out.push(match topology {
        MaskTopology::T1 => 1,
        MaskTopology::T2 => 2,
        MaskTopology::T3 => 3,
        MaskTopology::T4 => 4,
        MaskTopology::T5 => 5,
    });
    out.push(match kind {
        MaskKind::Binary => 1,
        MaskKind::AlphaU8 => 2,
        MaskKind::AlphaU16 => 3,
        MaskKind::Mixed => 4,
    });
    out.push(0);
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&tiles_x.to_le_bytes());
    out.extend_from_slice(&tiles_y.to_le_bytes());
    out.extend_from_slice(&alpha.to_bits().to_le_bytes());
    out.extend_from_slice(&seed.to_le_bytes());

    let clamped_alpha = alpha.clamp(0.0, 1.0);
    let active_target = ((total_tiles as f64) * clamped_alpha).round() as usize;
    let k_islands = tile_count_k.unwrap_or(8).max(1) as usize;

    let mut tags = vec![0u8; total_tiles];
    let mut partial_payloads: Vec<u8> = Vec::new();
    let mut rng = seed ^ 0x94d0_49bb_1331_11eb;

    match topology {
        MaskTopology::T1 => {
            // Contiguous top-left rectangle covering active_target tiles
            for tag in tags.iter_mut().take(active_target.min(total_tiles)) {
                *tag = 1; // Full
            }
            if active_target < total_tiles && clamped_alpha > 0.0 && clamped_alpha < 1.0 {
                tags[active_target] = if kind == MaskKind::Binary { 2 } else { 3 };
                partial_payloads.extend_from_slice(&128u16.to_le_bytes());
            }
        }
        MaskTopology::T2 => {
            // K disconnected coherent islands spaced deterministically across tile grid
            let stride = (total_tiles / k_islands).max(1);
            let per_island = (active_target / k_islands).max(1);
            for isl in 0..k_islands {
                let base = (isl * stride) % total_tiles;
                for off in 0..per_island {
                    let idx = (base + off) % total_tiles;
                    tags[idx] = if off + 1 == per_island && kind != MaskKind::Binary {
                        3
                    } else {
                        1
                    };
                }
            }
            partial_payloads.extend_from_slice(&(k_islands as u32).to_le_bytes());
        }
        MaskTopology::T3 => {
            // Thin diagonal ribbon spanning the entire AABB
            for ty in 0..tiles_y {
                let tx = (ty.saturating_mul(tiles_x)) / tiles_y.max(1);
                let idx = (ty as usize) * (tiles_x as usize) + (tx as usize);
                if idx < total_tiles {
                    tags[idx] = 2; // PartialBinary ribbon tile
                    partial_payloads.extend_from_slice(&ty.to_le_bytes());
                }
            }
        }
        MaskTopology::T4 => {
            // Adversarial checkerboard / Bernoulli(alpha) across all tiles
            let threshold = (clamped_alpha * (u32::MAX as f64)) as u64;
            for (idx, tag) in tags.iter_mut().enumerate() {
                let r = xorshift64(&mut rng) & 0xffff_ffff;
                if clamped_alpha >= 1.0 {
                    *tag = 1;
                } else if clamped_alpha <= 0.0 {
                    *tag = 0;
                } else if (idx & 1) == 0 || r <= threshold {
                    *tag = if kind == MaskKind::Binary { 2 } else { 3 };
                }
            }
            partial_payloads.extend_from_slice(&((threshold & 0xffff) as u16).to_le_bytes());
        }
        MaskTopology::T5 => {
            // Feathered soft-alpha selection: Full interior + PartialAlpha boundary + Empty exterior
            let full_tiles = active_target.saturating_mul(3) / 4;
            let boundary_tiles = active_target.saturating_sub(full_tiles);
            for tag in tags.iter_mut().take(full_tiles.min(total_tiles)) {
                *tag = 1;
            }
            for i in 0..boundary_tiles {
                let idx = full_tiles + i;
                if idx < total_tiles {
                    tags[idx] = 3; // PartialAlpha
                    partial_payloads.push(((i * 37) & 0xff) as u8);
                }
            }
        }
    }

    out.extend_from_slice(&tags);
    out.extend_from_slice(&partial_payloads);
    out
}

/// Safe, minimal (< 16 KiB) crafted adversarial bomb fixtures for B1-B10.
pub fn gen_adversarial_bomb(bomb_class: AdversarialBombClass) -> Result<Vec<u8>> {
    let bytes = match bomb_class {
        AdversarialBombClass::B1PngDeflate => {
            let mut png = Vec::new();
            png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
            let mut ihdr = Vec::with_capacity(13);
            ihdr.extend_from_slice(&65535u32.to_be_bytes());
            ihdr.extend_from_slice(&65535u32.to_be_bytes());
            ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
            push_png_chunk(&mut png, b"IHDR", &ihdr);
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::best());
            enc.write_all(&[0u8; 4096])?;
            let idat = enc.finish()?;
            push_png_chunk(&mut png, b"IDAT", &idat);
            push_png_chunk(&mut png, b"IEND", &[]);
            png
        }
        AdversarialBombClass::B2ExtremeAspectOverflow => {
            let mut png = Vec::new();
            png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
            let mut ihdr = Vec::with_capacity(13);
            ihdr.extend_from_slice(&1u32.to_be_bytes());
            ihdr.extend_from_slice(&100_000_000u32.to_be_bytes());
            ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
            push_png_chunk(&mut png, b"IHDR", &ihdr);
            push_png_chunk(&mut png, b"IEND", &[]);
            png
        }
        AdversarialBombClass::B3JpegScanBomb => {
            let mut jpg = Vec::with_capacity(8192);
            jpg.extend_from_slice(&[0xFF, 0xD8]); // SOI
            jpg.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x10]); // APP0
            jpg.extend_from_slice(b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00");
            // SOF2 progressive 64x64 3 components
            jpg.extend_from_slice(&[
                0xFF, 0xC2, 0x00, 0x11, 0x08, 0x00, 0x40, 0x00, 0x40, 0x03, 0x01, 0x11, 0x00, 0x02,
                0x11, 0x00, 0x03, 0x11, 0x00,
            ]);
            // 500 SOS scan headers
            for s in 0..500u16 {
                jpg.extend_from_slice(&[
                    0xFF,
                    0xDA,
                    0x00,
                    0x08,
                    0x01,
                    ((s % 3) + 1) as u8,
                    0x00,
                    0x00,
                    0x3F,
                    0x00,
                    0x00,
                ]);
            }
            jpg.extend_from_slice(&[0xFF, 0xD9]); // EOI
            jpg
        }
        AdversarialBombClass::B4CyclicIfdChain => {
            // Little-endian TIFF with self-referential SubIFD and IFD0 -> IFD1 -> IFD0 loop
            let mut tiff = Vec::new();
            tiff.extend_from_slice(b"II*\0");
            tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset = 8
            // IFD0 at offset 8: 3 entries (2 + 36 + 4 = 42 bytes -> ends at offset 50)
            tiff.extend_from_slice(&3u16.to_le_bytes());
            // ImageWidth = 65535
            tiff.extend_from_slice(&0x0100u16.to_le_bytes());
            tiff.extend_from_slice(&4u16.to_le_bytes());
            tiff.extend_from_slice(&1u32.to_le_bytes());
            tiff.extend_from_slice(&65535u32.to_le_bytes());
            // ImageLength = 65535
            tiff.extend_from_slice(&0x0101u16.to_le_bytes());
            tiff.extend_from_slice(&4u16.to_le_bytes());
            tiff.extend_from_slice(&1u32.to_le_bytes());
            tiff.extend_from_slice(&65535u32.to_le_bytes());
            // SubIFDs pointing back to IFD0 (offset 8)
            tiff.extend_from_slice(&0x014Au16.to_le_bytes());
            tiff.extend_from_slice(&4u16.to_le_bytes());
            tiff.extend_from_slice(&1u32.to_le_bytes());
            tiff.extend_from_slice(&8u32.to_le_bytes());
            // Next IFD -> 50
            tiff.extend_from_slice(&50u32.to_le_bytes());
            // IFD1 at offset 50: 1 entry, Next IFD -> 8 (cycle!)
            tiff.extend_from_slice(&1u16.to_le_bytes());
            tiff.extend_from_slice(&0x0100u16.to_le_bytes());
            tiff.extend_from_slice(&4u16.to_le_bytes());
            tiff.extend_from_slice(&1u32.to_le_bytes());
            tiff.extend_from_slice(&64u32.to_le_bytes());
            tiff.extend_from_slice(&8u32.to_le_bytes());
            tiff
        }
        AdversarialBombClass::B5MetadataChunkBomb => {
            let mut png = Vec::new();
            png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
            let mut ihdr = Vec::with_capacity(13);
            ihdr.extend_from_slice(&16u32.to_be_bytes());
            ihdr.extend_from_slice(&16u32.to_be_bytes());
            ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
            push_png_chunk(&mut png, b"IHDR", &ihdr);
            // iCCP with fake 100 MiB claimed profile compressed as tiny stream
            let mut iccp = Vec::new();
            iccp.extend_from_slice(b"bomb_icc\x00\x00");
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::best());
            let mut fake_hdr = vec![0u8; 2048];
            fake_hdr[0..4].copy_from_slice(&104_857_600u32.to_be_bytes());
            enc.write_all(&fake_hdr)?;
            iccp.extend_from_slice(&enc.finish()?);
            push_png_chunk(&mut png, b"iCCP", &iccp);
            push_png_chunk(&mut png, b"IEND", &[]);
            png
        }
        AdversarialBombClass::B6AnimatedFrameBomb => {
            let mut gif = Vec::new();
            gif.extend_from_slice(b"GIF89a");
            gif.extend_from_slice(&16u16.to_le_bytes());
            gif.extend_from_slice(&16u16.to_le_bytes());
            gif.extend_from_slice(&[0x80, 0x00, 0x00]); // 2-color GCT
            gif.extend_from_slice(&[0, 0, 0, 255, 255, 255]);
            for _ in 0..256 {
                // Graphic Control Extension
                gif.extend_from_slice(&[0x21, 0xF9, 0x04, 0x04, 0x01, 0x00, 0x00, 0x00]);
                // Minimal Image Descriptor + empty LZW stream
                gif.extend_from_slice(&[
                    0x2C, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x02, 0x02, 0x4C,
                    0x01, 0x00,
                ]);
            }
            gif.push(0x3B);
            gif
        }
        AdversarialBombClass::B7IsobmffGridBoxLoop => {
            let mut iso = Vec::new();
            // ftyp box (20 bytes)
            iso.extend_from_slice(&20u32.to_be_bytes());
            iso.extend_from_slice(b"ftypavif\0\0\0\0avif");
            // meta box with zero-size / recursive box and huge iloc extent
            iso.extend_from_slice(&0u32.to_be_bytes()); // size = 0 (to EOF)
            iso.extend_from_slice(b"meta\0\0\0\0");
            // iloc box claiming 64-bit overflow offset
            iso.extend_from_slice(&36u32.to_be_bytes());
            iso.extend_from_slice(b"iloc\x01\x00\x00\x00\x88\x00\x00\x01");
            iso.extend_from_slice(&1u16.to_be_bytes());
            iso.extend_from_slice(&0u16.to_be_bytes());
            iso.extend_from_slice(&0xffff_ffff_ffff_fff0u64.to_be_bytes());
            iso.extend_from_slice(&0x00ff_ffffu32.to_be_bytes());
            // grid payload 255x255 tiles
            iso.extend_from_slice(&[0x00, 0x00, 255, 255]);
            iso
        }
        AdversarialBombClass::B8JxlModularAmp => {
            let mut jxl = Vec::new();
            // Bare JXL codestream signature + large dimension bits + modular squeeze marker
            jxl.extend_from_slice(&[0xFF, 0x0A]);
            jxl.extend_from_slice(&[0xF8, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x00, 0x00]);
            jxl.extend_from_slice(b"JXL_MODULAR_AMP_BOMB_V1");
            jxl
        }
        AdversarialBombClass::B9ExrCorruptChunk => {
            let mut exr = Vec::new();
            exr.extend_from_slice(&[0x76, 0x2F, 0x31, 0x01]); // magic
            exr.extend_from_slice(&2u32.to_le_bytes()); // version 2 single-part scanline
            // dataWindow attribute claiming 65536x65536 box2i
            exr.extend_from_slice(b"dataWindow\0box2i\0");
            exr.extend_from_slice(&16u32.to_le_bytes());
            exr.extend_from_slice(&0i32.to_le_bytes());
            exr.extend_from_slice(&0i32.to_le_bytes());
            exr.extend_from_slice(&65535i32.to_le_bytes());
            exr.extend_from_slice(&65535i32.to_le_bytes());
            exr.push(0); // end of header
            // Corrupt offset table pointing far past EOF
            exr.extend_from_slice(&0x7fff_ffff_0000_0000u64.to_le_bytes());
            exr
        }
        AdversarialBombClass::B10TruncatedOrOpcodeOverflow => {
            let mut dng = Vec::new();
            dng.extend_from_slice(b"II*\0");
            dng.extend_from_slice(&8u32.to_le_bytes());
            dng.extend_from_slice(&1u16.to_le_bytes());
            // DNG OpcodeList1 (0xC740) with byte count 0x7fff_ffff and truncated payload
            dng.extend_from_slice(&0xC740u16.to_le_bytes());
            dng.extend_from_slice(&7u16.to_le_bytes()); // UNDEFINED
            dng.extend_from_slice(&0x7fff_ffffu32.to_le_bytes());
            dng.extend_from_slice(&26u32.to_le_bytes());
            dng.extend_from_slice(&0u32.to_le_bytes());
            dng.extend_from_slice(&0x7fff_ffffu32.to_be_bytes()); // opcode count overflow, truncated!
            dng
        }
        AdversarialBombClass::OssFuzz | AdversarialBombClass::DamagedCorpus => {
            b"\x89PNG\r\n\x1a\nTRUNCATED_OSS_FUZZ_SEED".to_vec()
        }
    };
    if bytes.len() >= 16 * 1024 {
        bail!("adversarial bomb fixture exceeded 16 KiB safety cap");
    }
    Ok(bytes)
}

// ============================================================================
// Sync (Local & Remote SSH / rsync NVMe Mirror)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostSyncOutcome {
    pub host: String,
    pub remote_dir: String,
    pub command_preview: String,
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SyncReport {
    pub corpus_report: CorpusProcureReport,
    pub dry_run: bool,
    pub targets: Vec<HostSyncOutcome>,
}

pub fn sync_corpus(
    manifest_path: &Path,
    cache_dir: &Path,
    slice: SliceFilter,
    hosts: &[String],
    remote_dir: &Path,
    bundle_dir: Option<&Path>,
    dry_run: bool,
) -> Result<SyncReport> {
    if let Some(b) = bundle_dir
        && !b.is_dir()
    {
        bail!(
            "bundle directory '{}' does not exist or is not a directory",
            b.display()
        );
    }

    let corpus_report = procure_corpus(manifest_path, cache_dir, slice, &[], None)?;
    let target_hosts = if hosts.is_empty() {
        vec!["local".to_string()]
    } else {
        hosts.to_vec()
    };

    let mut targets = Vec::with_capacity(target_hosts.len());
    for host in &target_hosts {
        let remote_str = remote_dir.to_string_lossy();
        if remote_str.starts_with('-')
            || remote_str
                .chars()
                .any(|c| c == '\0' || c == '\n' || c == '\r')
        {
            bail!("unsafe remote_dir '{}'", remote_dir.display());
        }
        if host.eq_ignore_ascii_case("local") || host == "localhost" {
            let mut cmd = format!("copy/verify {} -> {remote_str}", cache_dir.display());
            if let Some(b) = bundle_dir {
                cmd.push_str(&format!(
                    " && copy/verify {} -> {}/bundle",
                    b.display(),
                    remote_str.trim_end_matches('/')
                ));
            }
            if !dry_run {
                fs::create_dir_all(remote_dir)?;
                for asset in &corpus_report.verified_assets {
                    validate_rel_path(&asset.rel_path, "sync.asset.rel_path")?;
                    let dst = remote_dir.join(&asset.rel_path);
                    if let Some(parent) = dst.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    let src = Path::new(&asset.cas_path);
                    if !(dst.is_file()
                        && verify_file_sha256(&dst, &asset.sha256, asset.byte_len).is_ok())
                    {
                        fs::copy(src, &dst)?;
                    }
                }
                if let Some(b) = bundle_dir {
                    copy_dir_recursive(b, &remote_dir.join("bundle"))?;
                }
            }
            targets.push(HostSyncOutcome {
                host: host.clone(),
                remote_dir: remote_str.to_string(),
                command_preview: cmd,
                status: if dry_run {
                    "dry_run".to_string()
                } else {
                    "synced_local".to_string()
                },
            });
            continue;
        }

        let ssh_target = validate_ssh_target(host.strip_prefix("ssh://").unwrap_or(host))?;
        let remote_base = remote_str.trim_end_matches('/');
        let remote_bundle = format!("{remote_base}/bundle");
        let src_slash = format!("{}/", cache_dir.to_string_lossy().trim_end_matches('/'));
        if src_slash.starts_with('-') {
            bail!("unsafe cache_dir '{}'", cache_dir.display());
        }
        let dst_spec = format!("{ssh_target}:{remote_base}/");
        let mkdir_cmd = if bundle_dir.is_some() {
            format!(
                "mkdir -p {} {}",
                posix_shell_quote(&remote_str),
                posix_shell_quote(&remote_bundle)
            )
        } else {
            format!("mkdir -p {}", posix_shell_quote(&remote_str))
        };
        let mut preview = format!(
            "ssh -o BatchMode=yes -- {ssh_target} {} && rsync -az --checksum -- {src_slash} {dst_spec}",
            posix_shell_quote(&mkdir_cmd)
        );
        let bundle_rsync_pair = bundle_dir.map(|b| {
            let b_str = b.to_string_lossy();
            let b_slash = format!("{}/", b_str.trim_end_matches('/'));
            let b_dst = format!("{ssh_target}:{remote_bundle}/");
            preview.push_str(&format!(" && rsync -az --checksum -- {b_slash} {b_dst}"));
            (b_slash, b_dst)
        });

        if !dry_run {
            let mk = Command::new("ssh")
                .args([
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=10",
                    "--",
                    ssh_target,
                    &mkdir_cmd,
                ])
                .output()
                .with_context(|| format!("creating remote dir on {ssh_target}"))?;
            if !mk.status.success() {
                bail!(
                    "remote mkdir failed on {ssh_target}: {}",
                    String::from_utf8_lossy(&mk.stderr).trim()
                );
            }

            let rs = Command::new("rsync")
                .args(["-az", "-s", "--checksum", "--", &src_slash, &dst_spec])
                .output()
                .with_context(|| format!("running rsync to {dst_spec}"))?;
            if !rs.status.success() {
                bail!(
                    "rsync failed to {dst_spec}: {}",
                    String::from_utf8_lossy(&rs.stderr).trim()
                );
            }

            if let Some((b_slash, b_dst)) = bundle_rsync_pair {
                if b_slash.starts_with('-') {
                    bail!("unsafe bundle_dir '{b_slash}'");
                }
                let rs_b = Command::new("rsync")
                    .args(["-az", "-s", "--checksum", "--", &b_slash, &b_dst])
                    .output()
                    .with_context(|| format!("running bundle rsync to {b_dst}"))?;
                if !rs_b.status.success() {
                    bail!(
                        "bundle rsync failed to {b_dst}: {}",
                        String::from_utf8_lossy(&rs_b.stderr).trim()
                    );
                }
            }
        }

        targets.push(HostSyncOutcome {
            host: host.clone(),
            remote_dir: remote_str.to_string(),
            command_preview: preview,
            status: if dry_run {
                "dry_run".to_string()
            } else {
                "synced_ssh_rsync".to_string()
            },
        });
    }

    Ok(SyncReport {
        corpus_report,
        dry_run,
        targets,
    })
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        let ftype = entry.file_type()?;
        if ftype.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else if ftype.is_file() {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

// ============================================================================
// Baseline Code / Binary Procurement (`configs/bench/baselines/*.toml`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecipeStrategy {
    ProbeSystem,
    CargoBuild,
    GitCmake,
    TarballSha256,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BinaryRecipe {
    pub binary_id: String,
    pub strategy: RecipeStrategy,
    #[serde(default)]
    pub executable: Option<String>,
    #[serde(default)]
    pub version_args: Vec<String>,
    #[serde(default)]
    pub crate_name: Option<String>,
    #[serde(default)]
    pub manifest_path: Option<PathBuf>,
    #[serde(default)]
    pub features: Vec<String>,
    #[serde(default)]
    pub git_url: Option<String>,
    #[serde(default)]
    pub git_rev: Option<String>,
    #[serde(default)]
    pub cmake_args: Vec<String>,
    #[serde(default)]
    pub tarball_url: Option<String>,
    #[serde(default)]
    pub tarball_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BaselineRecipeFile {
    pub schema_version: String,
    pub bundle_id: String,
    pub binaries: Vec<BinarySpec>,
    #[serde(default)]
    pub recipes: Vec<BinaryRecipe>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcuredBinaryStatus {
    pub binary_id: String,
    pub bundle_id: String,
    pub strategy: String,
    pub status: String,
    pub executable_path: Option<String>,
    pub binary_spec_sha256: String,
    pub binary: BinarySpec,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BaselinesProcureReport {
    pub binaries: Vec<ProcuredBinaryStatus>,
}

pub fn procure_baselines(
    paths: &[PathBuf],
    execute_build: bool,
    work_dir: &Path,
) -> Result<BaselinesProcureReport> {
    let files = collect_toml_files(paths)?;
    let mut results = Vec::new();

    for file in files {
        let raw = fs::read_to_string(&file)
            .with_context(|| format!("reading baseline file {}", file.display()))?;
        // Ensure strict compatibility with libimg-bench-schema::BaselineManifest
        let _manifest_check = BaselineManifest::from_toml_str(&raw)
            .with_context(|| format!("validating BaselineManifest {}", file.display()))?;
        let parsed: BaselineRecipeFile = toml::from_str(&raw)
            .with_context(|| format!("parsing recipes in {}", file.display()))?;

        let recipe_map: BTreeMap<&str, &BinaryRecipe> = parsed
            .recipes
            .iter()
            .map(|r| (r.binary_id.as_str(), r))
            .collect();

        for bin in parsed.binaries {
            let recipe = recipe_map.get(bin.binary_id.as_str()).copied();
            let status =
                procure_one_binary(&parsed.bundle_id, bin, recipe, execute_build, work_dir)?;
            results.push(status);
        }
    }

    Ok(BaselinesProcureReport { binaries: results })
}

fn collect_toml_files(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for p in paths {
        if p.is_dir() {
            let mut entries: Vec<_> = fs::read_dir(p)
                .with_context(|| format!("reading dir {}", p.display()))?
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|f| f.extension().is_some_and(|e| e == "toml"))
                .collect();
            entries.sort();
            files.extend(entries);
        } else {
            files.push(p.clone());
        }
    }
    Ok(files)
}

fn procure_one_binary(
    bundle_id: &str,
    mut bin: BinarySpec,
    recipe: Option<&BinaryRecipe>,
    execute_build: bool,
    work_dir: &Path,
) -> Result<ProcuredBinaryStatus> {
    validate_safe_id(&bin.binary_id, "binary.binary_id")?;
    let now_utc = Utc::now().to_rfc3339();
    let strategy_label = recipe
        .map(|r| match r.strategy {
            RecipeStrategy::ProbeSystem => "probe_system",
            RecipeStrategy::CargoBuild => "cargo_build",
            RecipeStrategy::GitCmake => "git_cmake",
            RecipeStrategy::TarballSha256 => "tarball_sha256",
        })
        .unwrap_or("declarative_spec");

    let mut exec_path: Option<PathBuf> = None;
    let mut git_probe_dir: Option<PathBuf> = None;
    let mut status_msg = "declarative_validated".to_string();

    if let Some(rec) = recipe {
        if rec.binary_id != bin.binary_id {
            validate_safe_id(&rec.binary_id, "recipe.binary_id")?;
        }
        match rec.strategy {
            RecipeStrategy::ProbeSystem => {
                let exe_name = rec.executable.as_deref().unwrap_or(&bin.library_name);
                if let Some(found) = find_in_path(exe_name) {
                    exec_path = Some(found);
                    status_msg = "probed_system".to_string();
                } else {
                    status_msg = "not_found_in_path".to_string();
                }
            }
            RecipeStrategy::CargoBuild => {
                let manifest = rec
                    .manifest_path
                    .clone()
                    .unwrap_or_else(|| PathBuf::from("Cargo.toml"));
                git_probe_dir = Some(
                    manifest
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or_else(|| Path::new("."))
                        .to_path_buf(),
                );
                if let Some(exe_name) = rec.executable.as_deref()
                    && let Some(found) = find_in_path(exe_name)
                {
                    exec_path = Some(found);
                    status_msg = "probed_existing".to_string();
                } else if execute_build {
                    let mut cmd = Command::new("cargo");
                    cmd.args(["build", "--release", "--offline", "--manifest-path"]);
                    cmd.arg(&manifest);
                    if let Some(pkg) = &rec.crate_name {
                        cmd.args(["-p", pkg]);
                    }
                    if !rec.features.is_empty() {
                        cmd.args(["--features", &rec.features.join(",")]);
                    }
                    let out = cmd.output().context("running cargo build")?;
                    if !out.status.success() {
                        bail!(
                            "cargo_build failed for {}: {}",
                            bin.binary_id,
                            String::from_utf8_lossy(&out.stderr).trim()
                        );
                    }
                    let exe_candidate_name = rec
                        .executable
                        .as_deref()
                        .or(rec.crate_name.as_deref())
                        .unwrap_or(&bin.library_name);
                    if let Some(built) = resolve_cargo_release_bin(&manifest, exe_candidate_name) {
                        exec_path = Some(built);
                    }
                    status_msg = "built_cargo".to_string();
                } else {
                    status_msg = "planned_cargo_build".to_string();
                }
            }
            RecipeStrategy::GitCmake => {
                git_probe_dir = Some(work_dir.join(&rec.binary_id).join("src"));
                if let Some(exe_name) = rec.executable.as_deref()
                    && let Some(found) = find_in_path(exe_name)
                {
                    exec_path = Some(found);
                    status_msg = "probed_system".to_string();
                } else if execute_build {
                    let (msg, built_exe) = run_git_cmake_recipe(rec, work_dir)?;
                    status_msg = msg;
                    exec_path = built_exe;
                } else {
                    status_msg = "planned_git_cmake".to_string();
                }
            }
            RecipeStrategy::TarballSha256 => {
                if let Some(url) = &rec.tarball_url
                    && let Some(expected_sha) = &rec.tarball_sha256
                {
                    validate_sha256_hex(expected_sha, "recipe.tarball_sha256")?;
                    if execute_build {
                        let bytes = fetch_url_bytes(url)?;
                        let actual = sha256_bytes(&bytes);
                        if &actual != expected_sha {
                            bail!(
                                "tarball SHA-256 mismatch for {}: expected {expected_sha}, got {actual}",
                                bin.binary_id
                            );
                        }
                        let dst = work_dir.join(format!("{}.tar", bin.binary_id));
                        write_atomic(&dst, &bytes)?;
                        status_msg = "fetched_verified_tarball".to_string();
                    } else {
                        status_msg = "planned_tarball_sha256".to_string();
                    }
                } else {
                    status_msg = "missing_tarball_metadata".to_string();
                }
            }
        }
    }

    if let Some(ref exe) = exec_path {
        let actual_sha = sha256_file(exe)?;
        if let Some(ref expected_sha) = bin.build.binary_sha256 {
            validate_sha256_hex(expected_sha, "binary.build.binary_sha256")?;
            if &actual_sha != expected_sha {
                bail!(
                    "binary SHA-256 mismatch for {} ({}): expected {expected_sha}, got {actual_sha}",
                    bin.binary_id,
                    exe.display()
                );
            }
        } else {
            bin.build.binary_sha256 = Some(actual_sha);
        }
        bin.build.build_timestamp_utc = Some(now_utc.clone());
        let ver_args: Vec<&str> = recipe
            .filter(|r| !r.version_args.is_empty())
            .map(|r| r.version_args.iter().map(String::as_str).collect())
            .unwrap_or_else(|| vec!["--version"]);
        if let Ok(out) = Command::new(exe).args(&ver_args).output() {
            let text = if out.stdout.is_empty() {
                String::from_utf8_lossy(&out.stderr).to_string()
            } else {
                String::from_utf8_lossy(&out.stdout).to_string()
            };
            if let Some(first) = text.lines().map(str::trim).find(|l| !l.is_empty()) {
                bin.version_or_commit = first.chars().take(120).collect();
            }
        }
        let deps = inspect_linked_libs(exe);
        if !deps.is_empty() {
            bin.build.linked_deps = deps;
        }
    }

    if bin.build.git_commit.is_none()
        && let Some(ref repo_dir) = git_probe_dir
        && repo_dir.exists()
        && let Some((commit, dirty)) = probe_git_provenance(repo_dir)
    {
        bin.build.git_commit = Some(commit);
        bin.build.git_dirty = Some(dirty);
    }
    if bin.build.target_triple.is_none() {
        bin.build.target_triple = Some(format!(
            "{}-{}",
            std::env::consts::ARCH,
            std::env::consts::OS
        ));
    }
    if bin.build.build_timestamp_utc.is_none() {
        bin.build.build_timestamp_utc = Some(now_utc);
    }

    let binary_spec_sha256 = bin.canonical_sha256()?;
    Ok(ProcuredBinaryStatus {
        binary_id: bin.binary_id.clone(),
        bundle_id: bundle_id.to_string(),
        strategy: strategy_label.to_string(),
        status: status_msg,
        executable_path: exec_path.map(|p| p.to_string_lossy().to_string()),
        binary_spec_sha256,
        binary: bin,
    })
}

fn resolve_cargo_release_bin(manifest: &Path, exe_name: &str) -> Option<PathBuf> {
    if let Ok(out) = Command::new("cargo")
        .args([
            "metadata",
            "--no-deps",
            "--offline",
            "--format-version",
            "1",
            "--manifest-path",
        ])
        .arg(manifest)
        .output()
        && out.status.success()
        && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&out.stdout)
        && let Some(target_dir) = val.get("target_directory").and_then(|v| v.as_str())
    {
        let p = PathBuf::from(target_dir).join("release").join(exe_name);
        if p.is_file() {
            return Some(p);
        }
    }
    let fallback = manifest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .join("target")
        .join("release")
        .join(exe_name);
    fallback.is_file().then_some(fallback)
}

fn run_git_cmake_recipe(rec: &BinaryRecipe, work_dir: &Path) -> Result<(String, Option<PathBuf>)> {
    validate_safe_id(&rec.binary_id, "recipe.binary_id")?;
    let url = rec
        .git_url
        .as_deref()
        .context("git_cmake recipe requires git_url")?;
    let rev = rec
        .git_rev
        .as_deref()
        .context("git_cmake recipe requires git_rev")?;
    if rev.is_empty() || rev.starts_with('-') {
        bail!("git_rev '{rev}' must not be empty or start with '-'");
    }
    let src_dir = work_dir.join(&rec.binary_id).join("src");
    let build_dir = work_dir.join(&rec.binary_id).join("build");
    fs::create_dir_all(&src_dir)?;
    fs::create_dir_all(&build_dir)?;

    if !src_dir.join(".git").exists() {
        let out = Command::new("git")
            .args(["clone", "--no-checkout", "--", url])
            .arg(&src_dir)
            .output()?;
        if !out.status.success() {
            bail!(
                "git clone failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
    }
    let co = Command::new("git")
        .current_dir(&src_dir)
        .args(["checkout", rev])
        .output()?;
    if !co.status.success() {
        bail!(
            "git checkout {rev} failed: {}",
            String::from_utf8_lossy(&co.stderr).trim()
        );
    }

    let mut cmake_cmd = Command::new("cmake");
    cmake_cmd.arg("-S").arg(&src_dir).arg("-B").arg(&build_dir);
    cmake_cmd.args(&rec.cmake_args);
    let cfg = cmake_cmd.output()?;
    if !cfg.status.success() {
        bail!(
            "cmake configure failed: {}",
            String::from_utf8_lossy(&cfg.stderr).trim()
        );
    }
    let bld = Command::new("cmake")
        .arg("--build")
        .arg(&build_dir)
        .arg("--parallel")
        .output()?;
    if !bld.status.success() {
        bail!(
            "cmake build failed: {}",
            String::from_utf8_lossy(&bld.stderr).trim()
        );
    }
    let built_exe = rec
        .executable
        .as_deref()
        .and_then(|exe| find_file_in_dir(&build_dir, exe, 3));
    Ok(("built_git_cmake".to_string(), built_exe))
}

fn find_file_in_dir(root: &Path, filename: &str, max_depth: usize) -> Option<PathBuf> {
    if max_depth == 0 {
        return None;
    }
    let entries = fs::read_dir(root).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && p.file_name().and_then(|s| s.to_str()) == Some(filename) {
            return Some(p);
        }
        if p.is_dir()
            && let Some(hit) = find_file_in_dir(&p, filename, max_depth - 1)
        {
            return Some(hit);
        }
    }
    None
}

pub fn inspect_linked_libs(exe: &Path) -> Vec<LinkedDepSpec> {
    if std::env::consts::OS == "macos" {
        if let Ok(out) = Command::new("otool").arg("-L").arg(exe).output()
            && out.status.success()
        {
            return parse_otool_output(&String::from_utf8_lossy(&out.stdout));
        }
        return Vec::new();
    }
    if let Ok(out) = Command::new("ldd").arg(exe).output()
        && out.status.success()
    {
        return parse_ldd_output(&String::from_utf8_lossy(&out.stdout));
    }
    Vec::new()
}

pub fn parse_ldd_output(raw: &str) -> Vec<LinkedDepSpec> {
    let mut deps = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.contains("linux-vdso") {
            continue;
        }
        let (name_part, path_part) = if let Some((lhs, rhs)) = trimmed.split_once("=>") {
            let path = rhs.split_whitespace().next().unwrap_or("");
            (lhs.trim(), path)
        } else {
            let path = trimmed.split_whitespace().next().unwrap_or("");
            let name = Path::new(path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(path);
            (name, path)
        };
        if path_part.starts_with('/') {
            let lib_path = Path::new(path_part);
            let sha = lib_path
                .is_file()
                .then(|| sha256_file(lib_path).ok())
                .flatten();
            deps.push(LinkedDepSpec {
                name: name_part.to_string(),
                version_or_commit: path_part.to_string(),
                sha256: sha,
                license: "system".to_string(),
            });
        }
    }
    deps
}

pub fn parse_otool_output(raw: &str) -> Vec<LinkedDepSpec> {
    let mut deps = Vec::new();
    for line in raw.lines().skip(1) {
        let trimmed = line.trim();
        if let Some(path_part) = trimmed.split_whitespace().next()
            && !path_part.is_empty()
        {
            let name = Path::new(path_part)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(path_part)
                .to_string();
            deps.push(LinkedDepSpec {
                name,
                version_or_commit: path_part.to_string(),
                sha256: None,
                license: "system".to_string(),
            });
        }
    }
    deps
}

fn probe_git_provenance(dir: &Path) -> Option<(String, bool)> {
    let rev = Command::new("git")
        .current_dir(dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !rev.status.success() {
        return None;
    }
    let commit = String::from_utf8_lossy(&rev.stdout).trim().to_string();
    let status = Command::new("git")
        .current_dir(dir)
        .args(["status", "--porcelain"])
        .output()
        .ok()?;
    let dirty = !String::from_utf8_lossy(&status.stdout).trim().is_empty();
    Some((commit, dirty))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn sparse_mask_and_bomb_generators_are_deterministic_and_bounded() {
        let m1 = gen_sparse_mask(
            512,
            512,
            MaskTopology::T2,
            0.1,
            MaskKind::AlphaU8,
            Some(8),
            42,
        );
        let m2 = gen_sparse_mask(
            512,
            512,
            MaskTopology::T2,
            0.1,
            MaskKind::AlphaU8,
            Some(8),
            42,
        );
        assert_eq!(m1, m2);
        assert!(m1.starts_with(b"LIMBMASK"));

        for class in [
            AdversarialBombClass::B1PngDeflate,
            AdversarialBombClass::B2ExtremeAspectOverflow,
            AdversarialBombClass::B3JpegScanBomb,
            AdversarialBombClass::B4CyclicIfdChain,
            AdversarialBombClass::B5MetadataChunkBomb,
            AdversarialBombClass::B6AnimatedFrameBomb,
            AdversarialBombClass::B7IsobmffGridBoxLoop,
            AdversarialBombClass::B8JxlModularAmp,
            AdversarialBombClass::B9ExrCorruptChunk,
            AdversarialBombClass::B10TruncatedOrOpcodeOverflow,
        ] {
            let b = gen_adversarial_bomb(class).unwrap();
            assert!(!b.is_empty());
            assert!(b.len() < 16 * 1024);
        }
    }

    #[test]
    fn procure_corpus_fails_hard_on_sha256_mismatch() {
        let tmp = TempDir::new().unwrap();
        let manifest_path = tmp.path().join("corpus.lock.toml");
        let cache_dir = tmp.path().join("cache");
        let bad_toml = r#"
schema_version = "libimg.bench.corpus.v1"

[[assets]]
asset_id = "bad_bomb"
slice = "adversarial"
rel_path = "bombs/b2.png"
sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
byte_len = 57
license = "CC0-1.0"
size_class = "S0"
format_family = "png"
format_variant = "bomb"
bitstream_tier = "C-"
width = 1
height = 100000000
bomb_class = "b2_extreme_aspect_overflow"

[assets.source]
kind = "generate"
generator = { type = "adversarial_bomb", bomb_class = "b2_extreme_aspect_overflow" }
"#;
        fs::write(&manifest_path, bad_toml).unwrap();
        let err =
            procure_corpus(&manifest_path, &cache_dir, SliceFilter::All, &[], None).unwrap_err();
        assert!(err.to_string().contains("mismatch"));
    }

    #[test]
    fn parse_ldd_and_otool_extract_deps() {
        let ldd = "\
\tlinux-vdso.so.1 (0x00007fff)
\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f12)
\t/lib64/ld-linux-x86-64.so.2 (0x00007f99)
";
        let deps = parse_ldd_output(ldd);
        assert_eq!(deps.len(), 2);
        assert_eq!(deps[0].name, "libc.so.6");

        let otool =
            "/usr/bin/vips:\n\t/opt/homebrew/lib/libvips.42.dylib (compatibility version 42.0.0)\n";
        let odeps = parse_otool_output(otool);
        assert_eq!(odeps.len(), 1);
        assert_eq!(odeps[0].name, "libvips.42.dylib");
    }

    #[test]
    fn m3_synthetic_generators_are_deterministic() {
        let tiff = gen_tiff(256, 256, 3, SyntheticPattern::Gradient, 20261223).unwrap();
        assert_eq!(
            tiff,
            gen_tiff(256, 256, 3, SyntheticPattern::Gradient, 20261223).unwrap()
        );
        let webp = gen_webp(256, 256, 4, SyntheticPattern::UiAlpha, 20261223).unwrap();
        assert_eq!(
            webp,
            gen_webp(256, 256, 4, SyntheticPattern::UiAlpha, 20261223).unwrap()
        );
        let exr = gen_exr(256, 256, SyntheticPattern::Gradient, 20261223).unwrap();
        assert_eq!(
            exr,
            gen_exr(256, 256, SyntheticPattern::Gradient, 20261223).unwrap()
        );
        let gif = gen_gif(128, 128, SyntheticPattern::Checkerboard, 20261223).unwrap();
        assert_eq!(
            gif,
            gen_gif(128, 128, SyntheticPattern::Checkerboard, 20261223).unwrap()
        );
        let dng = gen_dng(256, 256, 20261223).unwrap();
        assert_eq!(dng, gen_dng(256, 256, 20261223).unwrap());
        for (name, bytes) in [
            ("tiff", tiff),
            ("webp", webp),
            ("exr", exr),
            ("gif", gif),
            ("dng", dng),
        ] {
            eprintln!(
                "M3_ASSET {name} len={} sha256={}",
                bytes.len(),
                hex::encode(Sha256::digest(&bytes))
            );
        }
    }

    #[test]
    fn persistent_corpus_cache_resolves_verifies_and_mirrors_url_assets() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let payload = b"II*\x00synthetic-pinned-cc0-raw-bytes-v1";
        let sha = sha256_bytes(payload);
        let len = payload.len() as u64;
        let rel = "real/pinned_sample.dng";
        let write_manifest = |name: &str, url: &str| -> PathBuf {
            let p = tmp.path().join(name);
            let toml = format!(
                r#"schema_version = "{CORPUS_SCHEMA_VERSION_V1}"
[[assets]]
asset_id = "real_pinned_dng"
slice = "full"
rel_path = "{rel}"
sha256 = "{sha}"
byte_len = {len}
license = "CC0-1.0"
size_class = "S0"
format_family = "dng"
format_variant = "bayer_12bit"
bitstream_tier = "A"
width = 8
height = 8
[assets.source]
kind = "url"
url = "{url}"
"#
            );
            fs::write(&p, toml).expect("write manifest");
            p
        };

        let dead_url = format!("file://{}", tmp.path().join("does_not_exist.dng").display());
        let dead_manifest = write_manifest("dead.toml", &dead_url);

        // 1. All 3 layouts (CAS sha256/<sha>, <rel_path>, flat <file_name>) hit offline.
        for (tag, sub) in [
            ("cas", PathBuf::from("sha256").join(&sha)),
            ("rel", PathBuf::from(rel)),
            ("flat", PathBuf::from("pinned_sample.dng")),
        ] {
            let pdir = tmp.path().join(format!("persist_{tag}"));
            let target = pdir.join(sub);
            fs::create_dir_all(target.parent().expect("parent")).expect("mkdir");
            fs::write(&target, payload).expect("write cached");
            let cache = tmp.path().join(format!("cache_{tag}"));
            let rep = procure_corpus_with_persistent_cache(
                &dead_manifest,
                &cache,
                SliceFilter::All,
                &[],
                None,
                &[pdir],
                None,
            )
            .expect("offline cache hit");
            assert_eq!(rep.verified_assets.len(), 1);
            assert_eq!(rep.verified_assets[0].status, "cached_verified");
            assert_eq!(
                fs::read(cache.join("sha256").join(&sha)).expect("cas"),
                payload
            );
            assert_eq!(fs::read(cache.join(rel)).expect("mat"), payload);
        }

        // 2. Corrupt persistent entry (same len, bad sha) is rejected and fails
        //    hard when URL is unreachable, or falls through to a valid second dir.
        let corrupt = tmp.path().join("persist_corrupt");
        fs::create_dir_all(corrupt.join("real")).expect("mkdir");
        let mut bad = payload.to_vec();
        bad[0] ^= 0xFF;
        fs::write(corrupt.join(rel), &bad).expect("write corrupt");
        let err = procure_corpus_with_persistent_cache(
            &dead_manifest,
            &tmp.path().join("cache_corrupt_only"),
            SliceFilter::All,
            &[],
            None,
            std::slice::from_ref(&corrupt),
            None,
        );
        assert!(
            err.is_err(),
            "corrupt persistent cache must never be accepted"
        );

        let rep_fb = procure_corpus_with_persistent_cache(
            &dead_manifest,
            &tmp.path().join("cache_corrupt_then_ok"),
            SliceFilter::All,
            &[],
            None,
            &[corrupt, tmp.path().join("persist_rel")],
            None,
        )
        .expect("fall through to valid persistent dir");
        assert_eq!(rep_fb.verified_assets[0].status, "cached_verified");

        // 3. Fresh verified URL fetch mirrors into persist_fetched_dir so a
        //    subsequent run succeeds after both origin and cache_dir vanish.
        let origin = tmp.path().join("origin.dng");
        fs::write(&origin, payload).expect("write origin");
        let live_manifest = write_manifest("live.toml", &format!("file://{}", origin.display()));
        let mirror = tmp.path().join("persist_mirror");
        let cache1 = tmp.path().join("cache_live1");
        let rep1 = procure_corpus_with_persistent_cache(
            &live_manifest,
            &cache1,
            SliceFilter::All,
            &[],
            None,
            std::slice::from_ref(&mirror),
            Some(&mirror),
        )
        .expect("initial fetch");
        assert_eq!(rep1.verified_assets[0].status, "fetched_verified");
        assert_eq!(
            fs::read(mirror.join("sha256").join(&sha)).expect("mcas"),
            payload
        );
        assert_eq!(fs::read(mirror.join(rel)).expect("mrel"), payload);

        fs::remove_file(&origin).expect("remove origin");
        fs::remove_dir_all(&cache1).expect("remove cache1");
        let rep2 = procure_corpus_with_persistent_cache(
            &live_manifest,
            &tmp.path().join("cache_live2"),
            SliceFilter::All,
            &[],
            None,
            std::slice::from_ref(&mirror),
            Some(&mirror),
        )
        .expect("offline replay from mirror");
        assert_eq!(rep2.verified_assets[0].status, "cached_verified");

        // 4. Path traversal and malformed SHA-256 are rejected by lookup.
        let raw = fs::read_to_string(&dead_manifest).expect("read");
        let mut entry = CorpusManifest::from_toml_str(&raw)
            .expect("parse")
            .assets
            .remove(0);
        entry.rel_path = "../escape.dng".to_string();
        assert!(find_verified_corpus_asset(&entry, std::slice::from_ref(&mirror)).is_none());
        entry.rel_path = rel.to_string();
        entry.sha256 = "not-a-sha".to_string();
        assert!(find_verified_corpus_asset(&entry, std::slice::from_ref(&mirror)).is_none());
    }
}
