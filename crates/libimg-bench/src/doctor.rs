use crate::procure::{BaselineRecipeFile, validate_ssh_target};
use anyhow::{Context, Result, bail};
use libimg_bench_schema::{
    BaselineManifest, GpuDeviceSpec, HostEnvSpec, SCHEMA_VERSION_V1, TargetCapabilitiesSpec,
    WasmHostSpec,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::hint::black_box;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

pub const DEFAULT_BUNDLE_PREFIX: &str = "/opt/libimg-bench";
pub const HOST_MAP_ENV_VAR: &str = "LIBIMG_HOST_MAP";

/// Convert runtime-probed [`libimg::TargetCapabilities`] (plus optional probed
/// GPU device info) into a serializable [`TargetCapabilitiesSpec`] for SQLite
/// telemetry (including Apple Silicon P/E-core topology and unified memory).
pub fn target_capabilities_to_spec(
    caps: &libimg::TargetCapabilities,
    gpu_hint: Option<&GpuDeviceSpec>,
    ram_bytes: u64,
) -> TargetCapabilitiesSpec {
    let mut isa_flags = Vec::new();
    for (flag, name) in [
        (caps.isa.sse42, "sse4.2"),
        (caps.isa.avx2, "avx2"),
        (caps.isa.fma, "fma"),
        (caps.isa.f16c, "f16c"),
        (caps.isa.avx512f, "avx512f"),
        (caps.isa.neon, "neon"),
        (caps.isa.fp16, "fp16"),
        (caps.isa.dotprod, "dotprod"),
        (caps.isa.i8mm, "i8mm"),
        (caps.isa.sme, "sme"),
        (caps.isa.crc, "crc"),
        (caps.isa.sve2, "sve2"),
        (caps.isa.wasm_simd128, "wasm_simd128"),
    ] {
        if flag {
            isa_flags.push(name.to_string());
        }
    }
    let simd_level = match caps.cpu.level {
        libimg::SimdLevel::Scalar => "scalar",
        libimg::SimdLevel::Sse42 => "sse42",
        libimg::SimdLevel::Avx2Fma => "avx2_fma",
        libimg::SimdLevel::Avx512 => "avx512",
        libimg::SimdLevel::Neon => "neon",
        libimg::SimdLevel::Sve2 => "sve2",
        libimg::SimdLevel::WasmSimd128 => "wasm_simd128",
        libimg::SimdLevel::Rvv => "rvv",
    }
    .to_string();

    let (unified_memory, unified_memory_bytes, memory_architecture, is_apple_gpu) =
        if let Some(g) = &caps.gpu {
            let arch_str = match g.memory_architecture {
                libimg::MemoryArchitecture::Unified => "unified",
                libimg::MemoryArchitecture::Discrete => "discrete",
                libimg::MemoryArchitecture::Software => "software",
            };
            let is_unified = g.memory_architecture == libimg::MemoryArchitecture::Unified;
            let um_bytes = g.unified_memory_bytes.or_else(|| {
                is_unified.then(|| caps.topology.system_memory_bytes.unwrap_or(ram_bytes))
            });
            (
                is_unified,
                um_bytes,
                Some(arch_str.to_string()),
                g.is_apple_gpu,
            )
        } else if let Some(h) = gpu_hint {
            let is_apple =
                h.vendor.eq_ignore_ascii_case("apple") || h.backend.eq_ignore_ascii_case("metal");
            let is_sw = h.adapter.to_ascii_lowercase().contains("llvmpipe")
                || h.adapter.to_ascii_lowercase().contains("lavapipe");
            let arch_str = if h.unified_memory {
                "unified"
            } else if is_sw {
                "software"
            } else {
                "discrete"
            };
            (
                h.unified_memory,
                h.unified_memory.then_some(ram_bytes),
                Some(arch_str.to_string()),
                is_apple,
            )
        } else {
            let is_apple_silicon = cfg!(all(target_os = "macos", target_arch = "aarch64"));
            (
                is_apple_silicon,
                is_apple_silicon.then_some(ram_bytes),
                is_apple_silicon.then(|| "unified".to_string()),
                is_apple_silicon,
            )
        };

    TargetCapabilitiesSpec {
        simd_level,
        vector_lanes_f32: u32::try_from(caps.cpu.vector_lanes_f32).unwrap_or(1).max(1),
        performance_cores: u32::try_from(caps.topology.performance_cores).unwrap_or(u32::MAX),
        efficiency_cores: u32::try_from(caps.topology.efficiency_cores).unwrap_or(u32::MAX),
        cacheline_bytes: u32::try_from(caps.topology.cacheline_bytes)
            .unwrap_or(64)
            .max(1),
        unified_memory,
        unified_memory_bytes,
        memory_architecture,
        is_apple_gpu,
        gpu_core_count: caps.gpu.and_then(|g| g.core_count),
        gpu_dynamic_caching: caps.gpu.map(|g| g.supports_dynamic_caching),
        gpu_mappable_primary_buffers: caps.gpu.map(|g| g.supports_mappable_primary_buffers),
        gpu_max_buffer_bytes: caps.gpu.and_then(|g| g.max_buffer_bytes),
        gpu_max_workgroup_storage_bytes: caps.gpu.map(|g| g.max_workgroup_storage_bytes),
        isa_flags,
    }
}

pub fn probe_local_target_capabilities(
    gpu_hint: Option<&GpuDeviceSpec>,
    ram_bytes: u64,
) -> TargetCapabilitiesSpec {
    let caps = libimg::TargetCapabilities::detect();
    target_capabilities_to_spec(&caps, gpu_hint, ram_bytes)
}

pub fn sanitize_machine_id(raw_host: &str, os: &str, arch: &str) -> String {
    let os_tok = sanitize_label_token(os, "unknown");
    let arch_tok = sanitize_label_token(arch, "unknown");
    let host_tok = raw_host.trim();
    let mut hasher = Sha256::new();
    hasher.update(os_tok.as_bytes());
    hasher.update(b"\0");
    hasher.update(arch_tok.as_bytes());
    hasher.update(b"\0");
    hasher.update(host_tok.as_bytes());
    let digest = hex::encode(hasher.finalize());
    format!("{os_tok}-{arch_tok}-{}", &digest[..12])
}

fn sanitize_label_token(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('-');
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn default_host_map_path() -> Result<PathBuf> {
    if let Some(val) = std::env::var_os(HOST_MAP_ENV_VAR)
        && !val.is_empty()
    {
        return Ok(PathBuf::from(val));
    }
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Ok(PathBuf::from(xdg).join("libimg").join("host_map.json"));
    }
    if let Some(home) = std::env::var_os("HOME")
        && !home.is_empty()
    {
        return Ok(PathBuf::from(home)
            .join(".config")
            .join("libimg")
            .join("host_map.json"));
    }
    bail!(
        "cannot determine local host_map.json path (set HOME, XDG_CONFIG_HOME, or {HOST_MAP_ENV_VAR})"
    )
}

pub fn load_host_map_from(path: &Path) -> Result<BTreeMap<String, String>> {
    if !path.exists() {
        return Ok(BTreeMap::new());
    }
    let raw =
        fs::read_to_string(path).with_context(|| format!("reading host map {}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok(BTreeMap::new());
    }
    serde_json::from_str(&raw).with_context(|| format!("parsing host map {}", path.display()))
}

pub fn record_host_mapping_at(path: &Path, sanitized_id: &str, raw_host: &str) -> Result<()> {
    let sanitized_id = sanitized_id.trim();
    let raw_host = raw_host.trim();
    if sanitized_id.is_empty() || raw_host.is_empty() {
        bail!("host map entries require non-empty sanitized_id and raw_host");
    }

    let mut map = load_host_map_from(path)?;
    if let Some(existing) = map.get(sanitized_id) {
        if existing == raw_host {
            return Ok(());
        }
        bail!(
            "host map collision for '{sanitized_id}' in {} (existing entry differs)",
            path.display()
        );
    }
    map.insert(sanitized_id.to_string(), raw_host.to_string());

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .with_context(|| format!("creating host map directory {}", parent.display()))?;

    let mut payload = serde_json::to_string_pretty(&map)?;
    payload.push('\n');

    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("creating temp host map in {}", parent.display()))?;
    tmp.write_all(payload.as_bytes())?;
    tmp.flush()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(tmp.path(), fs::Permissions::from_mode(0o600))
            .with_context(|| format!("setting permissions on {}", tmp.path().display()))?;
    }
    tmp.persist(path)
        .map_err(|e| e.error)
        .with_context(|| format!("persisting host map {}", path.display()))?;
    Ok(())
}

pub fn record_default_host_mapping(sanitized_id: &str, raw_host: &str) -> Result<PathBuf> {
    let path = default_host_map_path()?;
    record_host_mapping_at(&path, sanitized_id, raw_host)?;
    Ok(path)
}

pub fn resolve_host_map_entry<'a>(
    map: &'a BTreeMap<String, String>,
    query: &str,
) -> Option<(&'a str, &'a str)> {
    let q = query.trim();
    if let Some((k, v)) = map.get_key_value(q) {
        return Some((k.as_str(), v.as_str()));
    }
    map.iter()
        .find(|(_, v)| v.as_str() == q)
        .map(|(k, v)| (k.as_str(), v.as_str()))
}

pub const DISCOVERY_TOOLS: &[&str] = &[
    "rustc",
    "gcc",
    "clang",
    "sqlite3",
    "vips",
    "ffmpeg",
    "magick",
    "oiiotool",
    "gdalinfo",
    "tjbench",
    "cjxl",
    "djxl",
    "heif-enc",
    "rawspeed",
    "dcraw_emu",
    "dnglab",
];

pub const BROWSER_TOOLS: &[&str] = &["google-chrome", "chromium", "chromium-browser", "firefox"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationMode {
    None,
    Quick,
    Full,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoctorOptions {
    pub hosts: Vec<String>,
    pub bundle_prefix: PathBuf,
    pub calibration: CalibrationMode,
    pub baseline_paths: Vec<PathBuf>,
}

impl Default for DoctorOptions {
    fn default() -> Self {
        Self {
            hosts: vec!["local".to_string()],
            bundle_prefix: PathBuf::from(DEFAULT_BUNDLE_PREFIX),
            calibration: CalibrationMode::Quick,
            baseline_paths: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockDeviceInfo {
    pub name: String,
    pub model: Option<String>,
    pub rotational: Option<bool>,
    pub size_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolProbe {
    pub name: String,
    pub found: bool,
    pub path: Option<String>,
    pub version: Option<String>,
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationMetrics {
    pub mode: CalibrationMode,
    pub timer_overhead_ns: Option<f64>,
    pub memcpy_1t_gb_s: Option<f64>,
    pub triad_1t_gb_s: Option<f64>,
    pub triad_mt_gb_s: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaselineCheckStatus {
    pub binary_id: String,
    pub library_name: String,
    pub expected_sha256: Option<String>,
    pub found_path: Option<String>,
    pub found_sha256: Option<String>,
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoctorReport {
    pub host_target: String,
    pub host_env: HostEnvSpec,
    pub host_env_sha256: String,
    pub cpu_stepping: Option<String>,
    pub cpu_microcode: Option<String>,
    pub nvme_devices: Vec<BlockDeviceInfo>,
    pub aslr_randomize_va_space: Option<i32>,
    pub perf_event_paranoid: Option<i32>,
    pub thp_enabled: Option<String>,
    pub rapl_detail: String,
    pub wasmtime: Option<ToolProbe>,
    pub browsers: Vec<ToolProbe>,
    pub calibration: CalibrationMetrics,
    pub discovered_tools: Vec<ToolProbe>,
    pub bundle_tools: Vec<ToolProbe>,
    pub baseline_checks: Vec<BaselineCheckStatus>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoctorSuiteReport {
    pub schema_version: String,
    pub hosts: Vec<DoctorReport>,
}

pub fn run_doctor(opts: &DoctorOptions) -> Result<DoctorSuiteReport> {
    let targets = if opts.hosts.is_empty() {
        vec!["local".to_string()]
    } else {
        opts.hosts.clone()
    };

    let baselines = load_baselines(&opts.baseline_paths)?;
    let mut reports = Vec::with_capacity(targets.len());
    for target in &targets {
        let mut rep = if is_local_target(target) {
            probe_local_host(opts)?
        } else {
            probe_remote_host(target, opts)?
        };
        rep.baseline_checks =
            check_baselines_against_tools(&baselines, &rep.discovered_tools, &rep.bundle_tools);
        reports.push(rep);
    }

    Ok(DoctorSuiteReport {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        hosts: reports,
    })
}

fn is_local_target(target: &str) -> bool {
    target.trim().is_empty() || target.eq_ignore_ascii_case("local") || target == "localhost"
}

fn load_baselines(paths: &[PathBuf]) -> Result<Vec<BaselineRecipeFile>> {
    let mut manifests = Vec::new();
    for path in paths {
        if path.is_dir() {
            let mut entries: Vec<_> = fs::read_dir(path)
                .with_context(|| format!("reading baselines dir {}", path.display()))?
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.extension().is_some_and(|ext| ext == "toml"))
                .collect();
            entries.sort();
            for p in entries {
                let raw = fs::read_to_string(&p)
                    .with_context(|| format!("reading baseline {}", p.display()))?;
                let _ = BaselineManifest::from_toml_str(&raw)
                    .with_context(|| format!("validating baseline {}", p.display()))?;
                manifests.push(
                    toml::from_str::<BaselineRecipeFile>(&raw)
                        .with_context(|| format!("parsing baseline {}", p.display()))?,
                );
            }
        } else {
            let raw = fs::read_to_string(path)
                .with_context(|| format!("reading baseline {}", path.display()))?;
            let _ = BaselineManifest::from_toml_str(&raw)
                .with_context(|| format!("validating baseline {}", path.display()))?;
            manifests.push(
                toml::from_str::<BaselineRecipeFile>(&raw)
                    .with_context(|| format!("parsing baseline {}", path.display()))?,
            );
        }
    }
    Ok(manifests)
}

fn find_matching_tool<'a>(
    probe_list: &'a [ToolProbe],
    recipe_exe: Option<&str>,
    library_name: &str,
    binary_id: &str,
) -> Option<&'a ToolProbe> {
    if let Some(exe) = recipe_exe
        && let Some(hit) = probe_list.iter().find(|t| t.found && t.name == exe)
    {
        return Some(hit);
    }
    probe_list
        .iter()
        .find(|t| t.found && (t.name == library_name || t.name == binary_id))
}

fn check_baselines_against_tools(
    manifests: &[BaselineRecipeFile],
    discovered_tools: &[ToolProbe],
    bundle_tools: &[ToolProbe],
) -> Vec<BaselineCheckStatus> {
    let mut out = Vec::new();
    for m in manifests {
        let exe_by_id: BTreeMap<&str, &str> = m
            .recipes
            .iter()
            .filter_map(|r| r.executable.as_deref().map(|e| (r.binary_id.as_str(), e)))
            .collect();
        for bin in &m.binaries {
            let recipe_exe = exe_by_id.get(bin.binary_id.as_str()).copied();
            let matched =
                find_matching_tool(bundle_tools, recipe_exe, &bin.library_name, &bin.binary_id)
                    .or_else(|| {
                        find_matching_tool(
                            discovered_tools,
                            recipe_exe,
                            &bin.library_name,
                            &bin.binary_id,
                        )
                    });
            let status = match (matched, bin.build.binary_sha256.as_deref()) {
                (Some(t), Some(expected)) => {
                    if t.sha256.as_deref() == Some(expected) {
                        "verified_sha256".to_string()
                    } else {
                        "sha256_mismatch".to_string()
                    }
                }
                (Some(_), None) => "found_unpinned".to_string(),
                (None, _) => "not_discovered_in_path".to_string(),
            };
            out.push(BaselineCheckStatus {
                binary_id: bin.binary_id.clone(),
                library_name: bin.library_name.clone(),
                expected_sha256: bin.build.binary_sha256.clone(),
                found_path: matched.and_then(|t| t.path.clone()),
                found_sha256: matched.and_then(|t| t.sha256.clone()),
                status,
            });
        }
    }
    out
}

pub fn probe_local_host(opts: &DoctorOptions) -> Result<DoctorReport> {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let raw_host = read_raw_machine_id();
    let machine_id = sanitize_machine_id(&raw_host, &os, &arch);
    let os_kernel = run_cmd_stdout("uname", &["-sr"])
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let cpuinfo = fs::read_to_string("/proc/cpuinfo").ok();
    let meminfo = fs::read_to_string("/proc/meminfo").ok();
    let lscpu_out = run_cmd_stdout("lscpu", &[]).ok();

    let cpu_parsed = parse_cpu_metadata(cpuinfo.as_deref(), lscpu_out.as_deref(), &os);

    let (l1d_bytes, l2_bytes, l3_bytes) = probe_local_caches(lscpu_out.as_deref());
    let ram_bytes = parse_ram_bytes(meminfo.as_deref(), &os);
    let numa_nodes = probe_local_numa(lscpu_out.as_deref());
    let governor = read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        .unwrap_or_else(|| "unknown".to_string());
    let turbo_enabled = read_trimmed("/sys/devices/system/cpu/intel_pstate/no_turbo")
        .and_then(|v| match v.as_str() {
            "0" => Some(true),
            "1" => Some(false),
            _ => None,
        })
        .or_else(|| {
            read_trimmed("/sys/devices/system/cpu/cpufreq/boost").and_then(|v| match v.as_str() {
                "1" => Some(true),
                "0" => Some(false),
                _ => None,
            })
        });
    let smt_enabled =
        read_trimmed("/sys/devices/system/cpu/smt/active").and_then(|v| match v.as_str() {
            "1" => Some(true),
            "0" => Some(false),
            _ => None,
        });
    let aslr_randomize_va_space =
        read_trimmed("/proc/sys/kernel/randomize_va_space").and_then(|v| v.parse::<i32>().ok());
    let perf_event_paranoid =
        read_trimmed("/proc/sys/kernel/perf_event_paranoid").and_then(|v| v.parse::<i32>().ok());
    let thp_enabled = read_trimmed("/sys/kernel/mm/transparent_hugepage/enabled")
        .map(|s| extract_bracketed_token(&s));
    let (rapl_available, rapl_detail) = probe_local_rapl();
    let nvme_devices = probe_local_block_devices();
    let gpu = probe_local_gpu();

    let wasmtime = Some(probe_local_tool("wasmtime", &["--version"]));
    let browsers: Vec<ToolProbe> = BROWSER_TOOLS
        .iter()
        .map(|name| probe_local_tool(name, &["--version"]))
        .collect();
    let wasm_host = select_wasm_host(wasmtime.as_ref(), &browsers);

    let discovered_tools: Vec<ToolProbe> = DISCOVERY_TOOLS
        .iter()
        .map(|name| probe_local_tool(name, &[version_flag_for(name)]))
        .collect();
    let bundle_tools = probe_bundle_prefix(&opts.bundle_prefix);

    let calibration = run_calibration(opts.calibration, cpu_parsed.logical_cores);
    let target_capabilities = Some(probe_local_target_capabilities(
        gpu.as_ref(),
        ram_bytes.max(1),
    ));

    let host_env = HostEnvSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        machine_id,
        os,
        arch,
        cpu_model: cpu_parsed.cpu_model,
        cpu_features: cpu_parsed.cpu_features,
        physical_cores: cpu_parsed.physical_cores.max(1),
        logical_cores: cpu_parsed.logical_cores.max(1),
        l1d_bytes,
        l2_bytes,
        l3_bytes,
        ram_bytes: ram_bytes.max(1),
        allocator: detect_allocator(),
        governor,
        gpu,
        wasm_host,
        os_kernel,
        numa_nodes,
        turbo_enabled,
        smt_enabled,
        stream_triad_gb_s: calibration.triad_mt_gb_s.or(calibration.triad_1t_gb_s),
        rapl_available,
        target_capabilities,
    };
    let host_env_sha256 = host_env.canonical_sha256()?;

    let mut warnings = build_warnings(
        &host_env,
        aslr_randomize_va_space,
        perf_event_paranoid,
        &rapl_detail,
    );
    if let Err(err) = record_default_host_mapping(&host_env.machine_id, &raw_host) {
        warnings.push(format!("failed to record local host map: {err:#}"));
    }

    Ok(DoctorReport {
        host_target: "local".to_string(),
        host_env,
        host_env_sha256,
        cpu_stepping: cpu_parsed.cpu_stepping,
        cpu_microcode: cpu_parsed.cpu_microcode,
        nvme_devices,
        aslr_randomize_va_space,
        perf_event_paranoid,
        thp_enabled,
        rapl_detail,
        wasmtime,
        browsers,
        calibration,
        discovered_tools,
        bundle_tools,
        baseline_checks: Vec::new(),
        warnings,
    })
}

fn probe_remote_host(target: &str, opts: &DoctorOptions) -> Result<DoctorReport> {
    let ssh_target = validate_ssh_target(target.strip_prefix("ssh://").unwrap_or(target))?;
    let bundle_dir = opts.bundle_prefix.to_string_lossy();
    let script = r#"set +e
BUNDLE_DIR="$1"
echo "===HOSTNAME==="
hostname 2>/dev/null || uname -n
echo "===UNAME==="
uname -s
uname -m
uname -sr
echo "===CPUINFO==="
cat /proc/cpuinfo 2>/dev/null || true
echo "===MEMINFO==="
cat /proc/meminfo 2>/dev/null || sysctl -n hw.memsize 2>/dev/null || true
echo "===LSCPU==="
lscpu 2>/dev/null || true
echo "===SYSFS==="
echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
echo "no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null)"
echo "boost=$(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null)"
echo "smt=$(cat /sys/devices/system/cpu/smt/active 2>/dev/null)"
echo "aslr=$(cat /proc/sys/kernel/randomize_va_space 2>/dev/null)"
echo "perf_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null)"
echo "thp=$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)"
echo "numa_online=$(cat /sys/devices/system/node/online 2>/dev/null)"
if [ -r /sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj ]; then
  echo "rapl=readable"
elif [ -e /sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj ]; then
  echo "rapl=permission_denied"
else
  echo "rapl=unavailable"
fi
for idx in /sys/devices/system/cpu/cpu0/cache/index*; do
  [ -d "$idx" ] && echo "cache:$(cat "$idx/level" 2>/dev/null):$(cat "$idx/type" 2>/dev/null):$(cat "$idx/size" 2>/dev/null)"
done
echo "===BLOCK==="
for blk in /sys/block/nvme* /sys/block/sd*; do
  [ -d "$blk" ] && echo "blk:$(basename "$blk"):$(cat "$blk/device/model" 2>/dev/null | tr '\n' ' '):$(cat "$blk/queue/rotational" 2>/dev/null):$(cat "$blk/size" 2>/dev/null)"
done
echo "===GPU==="
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true
vulkaninfo --summary 2>/dev/null | head -n 30 || true
echo "===TOOLS==="
for t in wasmtime google-chrome chromium chromium-browser firefox rustc gcc clang sqlite3 vips ffmpeg magick oiiotool gdalinfo tjbench cjxl djxl heif-enc rawspeed dcraw_emu dnglab; do
  p=$(command -v "$t" 2>/dev/null)
  if [ -n "$p" ]; then
    v=$("$p" --version 2>/dev/null | head -n 1)
    [ -z "$v" ] && v=$("$p" -version 2>/dev/null | head -n 1)
    h=$(sha256sum "$p" 2>/dev/null | awk '{print $1}')
    echo "tool:$t|$p|$v|$h"
  else
    echo "tool:$t|||"
  fi
done
echo "===BUNDLE==="
if [ -n "$BUNDLE_DIR" ] && [ -d "$BUNDLE_DIR" ]; then
  find "$BUNDLE_DIR" -maxdepth 3 -type f -executable 2>/dev/null | head -n 64 | while read -r bp; do
    bh=$(sha256sum "$bp" 2>/dev/null | awk '{print $1}')
    echo "bundle:$(basename "$bp")|$bp||$bh"
  done
fi
"#;

    let quoted_bundle = crate::procure::posix_shell_quote(bundle_dir.as_ref());
    let mut child = Command::new("ssh")
        .args([
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "--",
            ssh_target,
            "sh",
            "-s",
            "--",
            &quoted_bundle,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("spawning ssh probe for {ssh_target}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(script.as_bytes())?;
    }
    let out = child
        .wait_with_output()
        .with_context(|| format!("waiting for ssh probe on {ssh_target}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!(
            "ssh probe failed for {ssh_target} ({}): {}",
            out.status,
            stderr.trim()
        );
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let (mut report, raw_host) = parse_remote_probe_output_with_raw(target, &stdout)?;
    if let Err(err) = record_default_host_mapping(&report.host_env.machine_id, &raw_host) {
        report
            .warnings
            .push(format!("failed to record remote host map: {err:#}"));
    }
    Ok(report)
}

pub fn parse_remote_probe_output(target: &str, raw: &str) -> Result<DoctorReport> {
    let (report, _) = parse_remote_probe_output_with_raw(target, raw)?;
    Ok(report)
}

fn parse_remote_probe_output_with_raw(target: &str, raw: &str) -> Result<(DoctorReport, String)> {
    let sections = split_sections(raw);
    let raw_host = sections
        .get("HOSTNAME")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| target.to_string());

    let uname_lines: Vec<&str> = sections
        .get("UNAME")
        .map(|s| s.lines().map(str::trim).filter(|l| !l.is_empty()).collect())
        .unwrap_or_default();
    let os = uname_lines
        .first()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "linux".to_string());
    let arch = uname_lines
        .get(1)
        .map(|s| (*s).to_string())
        .unwrap_or_else(|| "x86_64".to_string());
    let machine_id = sanitize_machine_id(&raw_host, &os, &arch);
    let os_kernel = uname_lines.get(2).map(|s| (*s).to_string());

    let cpuinfo = sections.get("CPUINFO").map(String::as_str);
    let meminfo = sections.get("MEMINFO").map(String::as_str);
    let lscpu = sections.get("LSCPU").map(String::as_str);
    let cpu_parsed = parse_cpu_metadata(cpuinfo, lscpu, &os);
    let ram_bytes = parse_ram_bytes(meminfo, &os).max(1);

    let sysfs = sections.get("SYSFS").map(String::as_str).unwrap_or("");
    let mut kv = BTreeMap::<String, String>::new();
    let mut caches = (0u64, 0u64, 0u64);
    for line in sysfs.lines() {
        if let Some(rest) = line.strip_prefix("cache:") {
            let parts: Vec<&str> = rest.split(':').collect();
            if parts.len() == 3
                && let Some(sz) = parse_size_token(parts[2])
            {
                match (parts[0].trim(), parts[1].trim()) {
                    ("1", "Data") | ("1", "Unified") => caches.0 = sz,
                    ("2", _) => caches.1 = sz,
                    ("3", _) => caches.2 = sz,
                    _ => {}
                }
            }
        } else if let Some((k, v)) = line.split_once('=') {
            kv.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    if caches == (0, 0, 0) {
        caches = parse_lscpu_caches(lscpu);
    }

    let governor = kv
        .get("governor")
        .filter(|s| !s.is_empty())
        .cloned()
        .unwrap_or_else(|| "unknown".to_string());
    let turbo_enabled = kv
        .get("no_turbo")
        .and_then(|v| match v.as_str() {
            "0" => Some(true),
            "1" => Some(false),
            _ => None,
        })
        .or_else(|| {
            kv.get("boost").and_then(|v| match v.as_str() {
                "1" => Some(true),
                "0" => Some(false),
                _ => None,
            })
        });
    let smt_enabled = kv.get("smt").and_then(|v| match v.as_str() {
        "1" => Some(true),
        "0" => Some(false),
        _ => None,
    });
    let aslr_randomize_va_space = kv.get("aslr").and_then(|v| v.parse::<i32>().ok());
    let perf_event_paranoid = kv.get("perf_paranoid").and_then(|v| v.parse::<i32>().ok());
    let thp_enabled = kv
        .get("thp")
        .filter(|s| !s.is_empty())
        .map(|s| extract_bracketed_token(s));
    let rapl_detail = kv
        .get("rapl")
        .filter(|s| !s.is_empty())
        .cloned()
        .unwrap_or_else(|| "unavailable".to_string());
    let rapl_available = match rapl_detail.as_str() {
        "readable" => Some(true),
        "permission_denied" | "unavailable" => Some(false),
        _ => None,
    };
    let numa_nodes = kv
        .get("numa_online")
        .and_then(|s| parse_cpu_range_count(s))
        .or_else(|| parse_lscpu_numa(lscpu));

    let nvme_devices = sections
        .get("BLOCK")
        .map(|s| parse_remote_block_lines(s))
        .unwrap_or_default();
    let gpu = sections.get("GPU").and_then(|s| parse_gpu_probe_text(s));

    let mut wasmtime = None;
    let mut browsers = Vec::new();
    let mut discovered_tools = Vec::new();
    if let Some(tools_sec) = sections.get("TOOLS") {
        for line in tools_sec.lines() {
            if let Some(rest) = line.strip_prefix("tool:") {
                let parts: Vec<&str> = rest.splitn(4, '|').collect();
                if parts.len() == 4 {
                    let probe = ToolProbe {
                        name: parts[0].to_string(),
                        found: !parts[1].is_empty(),
                        path: (!parts[1].is_empty()).then(|| parts[1].to_string()),
                        version: (!parts[2].is_empty()).then(|| parts[2].to_string()),
                        sha256: (!parts[3].is_empty()).then(|| parts[3].to_string()),
                    };
                    if probe.name == "wasmtime" {
                        wasmtime = Some(probe);
                    } else if BROWSER_TOOLS.contains(&probe.name.as_str()) {
                        browsers.push(probe);
                    } else {
                        discovered_tools.push(probe);
                    }
                }
            }
        }
    }

    let mut bundle_tools = Vec::new();
    if let Some(bundle_sec) = sections.get("BUNDLE") {
        for line in bundle_sec.lines() {
            if let Some(rest) = line.strip_prefix("bundle:") {
                let parts: Vec<&str> = rest.splitn(4, '|').collect();
                if parts.len() == 4 && !parts[1].is_empty() {
                    bundle_tools.push(ToolProbe {
                        name: parts[0].to_string(),
                        found: true,
                        path: Some(parts[1].to_string()),
                        version: None,
                        sha256: (!parts[3].is_empty()).then(|| parts[3].to_string()),
                    });
                }
            }
        }
    }

    let wasm_host = select_wasm_host(wasmtime.as_ref(), &browsers);
    let host_env = HostEnvSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        machine_id,
        os,
        arch,
        cpu_model: cpu_parsed.cpu_model,
        cpu_features: cpu_parsed.cpu_features,
        physical_cores: cpu_parsed.physical_cores.max(1),
        logical_cores: cpu_parsed.logical_cores.max(1),
        l1d_bytes: caches.0,
        l2_bytes: caches.1,
        l3_bytes: caches.2,
        ram_bytes,
        allocator: "system".to_string(),
        governor,
        gpu,
        wasm_host,
        os_kernel,
        numa_nodes,
        turbo_enabled,
        smt_enabled,
        stream_triad_gb_s: None,
        rapl_available,
        target_capabilities: None,
    };
    let host_env_sha256 = host_env.canonical_sha256()?;
    let warnings = build_warnings(
        &host_env,
        aslr_randomize_va_space,
        perf_event_paranoid,
        &rapl_detail,
    );

    Ok((
        DoctorReport {
            host_target: target.to_string(),
            host_env,
            host_env_sha256,
            cpu_stepping: cpu_parsed.cpu_stepping,
            cpu_microcode: cpu_parsed.cpu_microcode,
            nvme_devices,
            aslr_randomize_va_space,
            perf_event_paranoid,
            thp_enabled,
            rapl_detail,
            wasmtime,
            browsers,
            calibration: CalibrationMetrics {
                mode: CalibrationMode::None,
                timer_overhead_ns: None,
                memcpy_1t_gb_s: None,
                triad_1t_gb_s: None,
                triad_mt_gb_s: None,
            },
            discovered_tools,
            bundle_tools,
            baseline_checks: Vec::new(),
            warnings,
        },
        raw_host,
    ))
}

fn split_sections(raw: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let mut cur_name: Option<String> = None;
    let mut cur_buf = String::new();

    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("===")
            && let Some(name) = rest.strip_suffix("===")
            && !name.is_empty()
        {
            if let Some(prev) = cur_name.take() {
                map.insert(prev, std::mem::take(&mut cur_buf));
            }
            cur_name = Some(name.to_string());
            continue;
        }
        if cur_name.is_some() {
            cur_buf.push_str(line);
            cur_buf.push('\n');
        }
    }
    if let Some(prev) = cur_name {
        map.insert(prev, cur_buf);
    }
    map
}

#[derive(Debug, Default)]
struct ParsedCpuMeta {
    cpu_model: String,
    cpu_stepping: Option<String>,
    cpu_microcode: Option<String>,
    cpu_features: Vec<String>,
    physical_cores: u32,
    logical_cores: u32,
}

fn parse_cpu_metadata(cpuinfo: Option<&str>, lscpu: Option<&str>, os: &str) -> ParsedCpuMeta {
    let mut meta = ParsedCpuMeta::default();

    if let Some(ci) = cpuinfo {
        let mut processors = 0u32;
        let mut core_pairs = BTreeSet::<(String, String)>::new();
        let mut cur_phys = String::from("0");
        let mut cur_core = None::<String>;
        let mut family = None::<String>;
        let mut model_num = None::<String>;
        let mut stepping = None::<String>;
        let mut features = BTreeSet::<String>::new();

        for line in ci.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                if let Some(cid) = cur_core.take() {
                    core_pairs.insert((cur_phys.clone(), cid));
                }
                continue;
            }
            let Some((k, v)) = trimmed.split_once(':') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            match key {
                "processor" => processors = processors.saturating_add(1),
                "model name" | "Processor" if meta.cpu_model.is_empty() => {
                    meta.cpu_model = val.to_string();
                }
                "physical id" => cur_phys = val.to_string(),
                "core id" => cur_core = Some(val.to_string()),
                "cpu family" if family.is_none() => family = Some(val.to_string()),
                "model" if model_num.is_none() => model_num = Some(val.to_string()),
                "stepping" if stepping.is_none() => stepping = Some(val.to_string()),
                "microcode" if meta.cpu_microcode.is_none() => {
                    meta.cpu_microcode = Some(val.to_string());
                }
                "flags" | "Features" if features.is_empty() => {
                    for flag in val.split_whitespace() {
                        features.insert(flag.to_string());
                    }
                }
                _ => {}
            }
        }
        if let Some(cid) = cur_core.take() {
            core_pairs.insert((cur_phys, cid));
        }

        if let (Some(f), Some(m), Some(s)) = (family, model_num, stepping) {
            meta.cpu_stepping = Some(format!("family={f},model={m},stepping={s}"));
        }
        meta.cpu_features = features.into_iter().collect();
        meta.logical_cores = processors;
        if !core_pairs.is_empty() {
            meta.physical_cores = u32::try_from(core_pairs.len()).unwrap_or(processors);
        }
    }

    if let Some(ls) = lscpu {
        let mut threads_per_core = 1u32;
        let mut cores_per_socket = 0u32;
        let mut sockets = 1u32;
        for line in ls.lines() {
            let Some((k, v)) = line.split_once(':') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            match key {
                "Model name" if meta.cpu_model.is_empty() => meta.cpu_model = val.to_string(),
                "Stepping" if meta.cpu_stepping.is_none() => {
                    meta.cpu_stepping = Some(format!("stepping={val}"));
                }
                "CPU(s)" if meta.logical_cores == 0 => {
                    meta.logical_cores = val.parse().unwrap_or(0);
                }
                "Thread(s) per core" => threads_per_core = val.parse().unwrap_or(1).max(1),
                "Core(s) per socket" => cores_per_socket = val.parse().unwrap_or(0),
                "Socket(s)" => sockets = val.parse().unwrap_or(1).max(1),
                "Flags" if meta.cpu_features.is_empty() => {
                    let set: BTreeSet<String> =
                        val.split_whitespace().map(str::to_string).collect();
                    meta.cpu_features = set.into_iter().collect();
                }
                _ => {}
            }
        }
        if meta.physical_cores == 0 && cores_per_socket > 0 {
            meta.physical_cores = cores_per_socket.saturating_mul(sockets);
        }
        if meta.physical_cores == 0 && meta.logical_cores > 0 {
            meta.physical_cores = (meta.logical_cores / threads_per_core).max(1);
        }
    }

    if meta.cpu_model.is_empty() && os == "macos" {
        meta.cpu_model = run_cmd_stdout("sysctl", &["-n", "machdep.cpu.brand_string"])
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "apple-silicon".to_string());
    }

    if meta.cpu_model.is_empty() {
        meta.cpu_model = "unknown-cpu".to_string();
    }
    if meta.logical_cores == 0 {
        meta.logical_cores = std::thread::available_parallelism()
            .map(|n| u32::try_from(n.get()).unwrap_or(1))
            .unwrap_or(1);
    }
    if meta.physical_cores == 0 {
        meta.physical_cores = meta.logical_cores;
    }

    meta
}

fn probe_local_caches(lscpu: Option<&str>) -> (u64, u64, u64) {
    let mut l1d = 0u64;
    let mut l2 = 0u64;
    let mut l3 = 0u64;
    let base = Path::new("/sys/devices/system/cpu/cpu0/cache");
    if let Ok(entries) = fs::read_dir(base) {
        for entry in entries.flatten() {
            let p = entry.path();
            let level = read_trimmed(p.join("level"));
            let ctype = read_trimmed(p.join("type"));
            let size = read_trimmed(p.join("size")).and_then(|s| parse_size_token(&s));
            if let (Some(lvl), Some(ct), Some(sz)) = (level, ctype, size) {
                match (lvl.as_str(), ct.as_str()) {
                    ("1", "Data") | ("1", "Unified") => l1d = sz,
                    ("2", _) => l2 = sz,
                    ("3", _) => l3 = sz,
                    _ => {}
                }
            }
        }
    }
    if (l1d, l2, l3) == (0, 0, 0) {
        return parse_lscpu_caches(lscpu);
    }
    (l1d, l2, l3)
}

fn parse_lscpu_caches(lscpu: Option<&str>) -> (u64, u64, u64) {
    let mut l1d = 0u64;
    let mut l2 = 0u64;
    let mut l3 = 0u64;
    if let Some(ls) = lscpu {
        for line in ls.lines() {
            let Some((k, v)) = line.split_once(':') else {
                continue;
            };
            let key = k.trim();
            let val = v.split_whitespace().next().unwrap_or("");
            match key {
                "L1d cache" | "L1d" => l1d = parse_size_token(val).unwrap_or(l1d),
                "L2 cache" | "L2" => l2 = parse_size_token(val).unwrap_or(l2),
                "L3 cache" | "L3" => l3 = parse_size_token(val).unwrap_or(l3),
                _ => {}
            }
        }
    }
    (l1d, l2, l3)
}

pub fn parse_size_token(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let s_upper = s.to_ascii_uppercase();
    let (num_str, mult) = if let Some(n) = s_upper
        .strip_suffix("GIB")
        .or_else(|| s_upper.strip_suffix('G'))
    {
        (n, 1024_u64 * 1024 * 1024)
    } else if let Some(n) = s_upper
        .strip_suffix("MIB")
        .or_else(|| s_upper.strip_suffix('M'))
    {
        (n, 1024_u64 * 1024)
    } else if let Some(n) = s_upper
        .strip_suffix("KIB")
        .or_else(|| s_upper.strip_suffix('K'))
    {
        (n, 1024_u64)
    } else if let Some(n) = s_upper.strip_suffix('B') {
        (n, 1_u64)
    } else {
        (s_upper.as_str(), 1_u64)
    };
    let num: f64 = num_str.trim().parse().ok()?;
    if !num.is_finite() || num < 0.0 {
        return None;
    }
    Some((num * (mult as f64)) as u64)
}

fn parse_ram_bytes(meminfo: Option<&str>, os: &str) -> u64 {
    if let Some(mi) = meminfo {
        for line in mi.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|n| n.parse::<u64>().ok())
                    .unwrap_or(0);
                if kb > 0 {
                    return kb.saturating_mul(1024);
                }
            }
        }
        if let Ok(direct) = mi.trim().parse::<u64>()
            && direct > 0
        {
            return direct;
        }
    }
    if os == "macos"
        && let Ok(out) = run_cmd_stdout("sysctl", &["-n", "hw.memsize"])
        && let Ok(val) = out.trim().parse::<u64>()
    {
        return val;
    }
    1
}

fn probe_local_numa(lscpu: Option<&str>) -> Option<u32> {
    if let Some(online) = read_trimmed("/sys/devices/system/node/online")
        && let Some(cnt) = parse_cpu_range_count(&online)
    {
        return Some(cnt);
    }
    parse_lscpu_numa(lscpu)
}

fn parse_lscpu_numa(lscpu: Option<&str>) -> Option<u32> {
    lscpu.and_then(|ls| {
        ls.lines().find_map(|line| {
            let (k, v) = line.split_once(':')?;
            if k.trim() == "NUMA node(s)" {
                v.trim().parse::<u32>().ok()
            } else {
                None
            }
        })
    })
}

fn parse_cpu_range_count(spec: &str) -> Option<u32> {
    let mut total = 0u32;
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            let start = a.trim().parse::<u32>().ok()?;
            let end = b.trim().parse::<u32>().ok()?;
            total = total.saturating_add(end.saturating_sub(start).saturating_add(1));
        } else {
            let _ = p.parse::<u32>().ok()?;
            total = total.saturating_add(1);
        }
    }
    (total > 0).then_some(total)
}

fn probe_local_rapl() -> (Option<bool>, String) {
    let p = Path::new("/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj");
    if !p.exists() {
        return (Some(false), "unavailable".to_string());
    }
    match fs::read_to_string(p) {
        Ok(_) => (Some(true), "readable".to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            (Some(false), "permission_denied".to_string())
        }
        Err(_) => (Some(false), "unreadable".to_string()),
    }
}

fn probe_local_block_devices() -> Vec<BlockDeviceInfo> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/block") else {
        return out;
    };
    let mut names: Vec<_> = entries
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("nvme") || n.starts_with("sd"))
        .collect();
    names.sort();
    for name in names {
        let base = Path::new("/sys/block").join(&name);
        let model = read_trimmed(base.join("device/model"));
        let rotational =
            read_trimmed(base.join("queue/rotational")).and_then(|v| match v.as_str() {
                "0" => Some(false),
                "1" => Some(true),
                _ => None,
            });
        let size_bytes = read_trimmed(base.join("size"))
            .and_then(|v| v.parse::<u64>().ok())
            .map(|sectors| sectors.saturating_mul(512));
        out.push(BlockDeviceInfo {
            name,
            model,
            rotational,
            size_bytes,
        });
    }
    out
}

fn parse_remote_block_lines(raw: &str) -> Vec<BlockDeviceInfo> {
    let mut out = Vec::new();
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("blk:") {
            let parts: Vec<&str> = rest.splitn(4, ':').collect();
            if parts.len() == 4 {
                let model = (!parts[1].trim().is_empty()).then(|| parts[1].trim().to_string());
                let rotational = match parts[2].trim() {
                    "0" => Some(false),
                    "1" => Some(true),
                    _ => None,
                };
                let size_bytes = parts[3]
                    .trim()
                    .parse::<u64>()
                    .ok()
                    .map(|s| s.saturating_mul(512));
                out.push(BlockDeviceInfo {
                    name: parts[0].trim().to_string(),
                    model,
                    rotational,
                    size_bytes,
                });
            }
        }
    }
    out
}

fn probe_local_gpu() -> Option<GpuDeviceSpec> {
    if let Ok(nv) = run_cmd_stdout(
        "nvidia-smi",
        &["--query-gpu=name,driver_version", "--format=csv,noheader"],
    ) && let Some(gpu) = parse_nvidia_smi(&nv)
    {
        return Some(gpu);
    }
    if let Ok(vk) = run_cmd_stdout("vulkaninfo", &["--summary"])
        && let Some(gpu) = parse_vulkaninfo(&vk)
    {
        return Some(gpu);
    }
    probe_wgpu_adapter()
}

#[cfg(feature = "wgpu")]
fn probe_wgpu_adapter() -> Option<GpuDeviceSpec> {
    let info = libimg::probe_default_adapter()?;
    Some(GpuDeviceSpec {
        vendor: info.vendor,
        adapter: info.adapter,
        backend: info.backend,
        driver_version: info.driver_version,
        unified_memory: info.unified_memory,
    })
}

#[cfg(not(feature = "wgpu"))]
fn probe_wgpu_adapter() -> Option<GpuDeviceSpec> {
    None
}

fn parse_gpu_probe_text(raw: &str) -> Option<GpuDeviceSpec> {
    parse_nvidia_smi(raw).or_else(|| parse_vulkaninfo(raw))
}

fn parse_nvidia_smi(raw: &str) -> Option<GpuDeviceSpec> {
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("===")
            || trimmed.contains("GPU")
            || trimmed.contains("deviceName")
        {
            continue;
        }
        if let Some((name, driver)) = trimmed.split_once(',') {
            let adapter = name.trim();
            let driver_version = driver.trim();
            if !adapter.is_empty() && !driver_version.is_empty() {
                return Some(GpuDeviceSpec {
                    vendor: "NVIDIA".to_string(),
                    adapter: adapter.to_string(),
                    backend: "cuda_vulkan".to_string(),
                    driver_version: driver_version.to_string(),
                    unified_memory: false,
                });
            }
        }
    }
    None
}

fn parse_vulkaninfo(raw: &str) -> Option<GpuDeviceSpec> {
    let mut device_name = None::<String>;
    let mut driver_version = None::<String>;
    for line in raw.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("deviceName")
            && let Some((_, v)) = rest.split_once('=')
        {
            device_name = Some(v.trim().to_string());
        } else if let Some(rest) = t.strip_prefix("driverVersion")
            && let Some((_, v)) = rest.split_once('=')
        {
            driver_version = Some(v.trim().to_string());
        }
    }
    device_name.map(|adapter| GpuDeviceSpec {
        vendor: infer_gpu_vendor(&adapter),
        adapter,
        backend: "vulkan".to_string(),
        driver_version: driver_version.unwrap_or_else(|| "unknown".to_string()),
        unified_memory: false,
    })
}

fn infer_gpu_vendor(adapter: &str) -> String {
    let lower = adapter.to_ascii_lowercase();
    if lower.contains("nvidia") {
        "NVIDIA".to_string()
    } else if lower.contains("amd") || lower.contains("radeon") {
        "AMD".to_string()
    } else if lower.contains("intel") {
        "Intel".to_string()
    } else if lower.contains("apple") {
        "Apple".to_string()
    } else {
        "Unknown".to_string()
    }
}

fn select_wasm_host(wasmtime: Option<&ToolProbe>, browsers: &[ToolProbe]) -> Option<WasmHostSpec> {
    if let Some(wt) = wasmtime
        && wt.found
    {
        return Some(WasmHostSpec {
            kind: "wasmtime".to_string(),
            version: wt.version.clone().unwrap_or_else(|| "unknown".to_string()),
            simd128: true,
            threads_sab: true,
            coop_coep: false,
            webgpu_adapter: None,
        });
    }
    if let Some(br) = browsers.iter().find(|b| b.found) {
        return Some(WasmHostSpec {
            kind: br.name.clone(),
            version: br.version.clone().unwrap_or_else(|| "unknown".to_string()),
            simd128: true,
            threads_sab: true,
            coop_coep: true,
            webgpu_adapter: None,
        });
    }
    None
}

fn probe_local_tool(name: &str, version_args: &[&str]) -> ToolProbe {
    let Some(path) = find_in_path(name) else {
        return ToolProbe {
            name: name.to_string(),
            found: false,
            path: None,
            version: None,
            sha256: None,
        };
    };
    let version = run_cmd_first_line(&path, version_args);
    let sha256 = sha256_file(&path).ok();
    ToolProbe {
        name: name.to_string(),
        found: true,
        path: Some(path.to_string_lossy().to_string()),
        version,
        sha256,
    }
}

fn probe_bundle_prefix(prefix: &Path) -> Vec<ToolProbe> {
    let mut out = Vec::new();
    if !prefix.is_dir() {
        return out;
    }
    let mut stack = vec![(prefix.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        if depth > 3 {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            if p.is_dir() {
                stack.push((p, depth + 1));
            } else if p.is_file() && is_executable_file(&p) {
                let name = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown")
                    .to_string();
                let sha256 = sha256_file(&p).ok();
                out.push(ToolProbe {
                    name,
                    found: true,
                    path: Some(p.to_string_lossy().to_string()),
                    version: None,
                    sha256,
                });
                if out.len() >= 64 {
                    return out;
                }
            }
        }
    }
    out
}

#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path)
        .map(|m| (m.permissions().mode() & 0o111) != 0)
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable_file(_path: &Path) -> bool {
    true
}

pub fn find_in_path(name: &str) -> Option<PathBuf> {
    let candidate = Path::new(name);
    if candidate.components().count() > 1 && candidate.is_file() {
        return Some(candidate.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let full = dir.join(name);
        if full.is_file() && is_executable_file(&full) {
            return Some(full);
        }
    }
    None
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file =
        fs::File::open(path).with_context(|| format!("opening {} for sha256", path.display()))?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher)?;
    Ok(hex::encode(hasher.finalize()))
}

pub fn run_calibration(mode: CalibrationMode, logical_cores: u32) -> CalibrationMetrics {
    if mode == CalibrationMode::None {
        return CalibrationMetrics {
            mode,
            timer_overhead_ns: None,
            memcpy_1t_gb_s: None,
            triad_1t_gb_s: None,
            triad_mt_gb_s: None,
        };
    }

    let timer_iters = match mode {
        CalibrationMode::Quick => 1_000usize,
        CalibrationMode::Full => 10_000usize,
        CalibrationMode::None => 0,
    };
    let t0 = Instant::now();
    for i in 0..timer_iters {
        black_box(Instant::now());
        black_box(i);
    }
    let timer_overhead_ns = (t0.elapsed().as_nanos() as f64) / (timer_iters.max(1) as f64);

    let len = match mode {
        CalibrationMode::Quick => 256 * 1024usize,
        CalibrationMode::Full => 4 * 1024 * 1024usize,
        CalibrationMode::None => 0,
    };
    let reps = match mode {
        CalibrationMode::Quick => 3usize,
        CalibrationMode::Full => 5usize,
        CalibrationMode::None => 0,
    };

    let mut a = vec![1.0_f64; len];
    let b = vec![2.0_f64; len];
    let c = vec![3.0_f64; len];
    let scalar = black_box(0.5_f64);

    let mut best_copy_ns = u128::MAX;
    for _ in 0..reps {
        let start = Instant::now();
        a.copy_from_slice(&b);
        black_box(&a);
        best_copy_ns = best_copy_ns.min(start.elapsed().as_nanos().max(1));
    }
    let copy_bytes = (len as f64) * 16.0;
    let memcpy_1t_gb_s = Some(copy_bytes / (best_copy_ns as f64));

    let mut best_triad_1t_ns = u128::MAX;
    for _ in 0..reps {
        let start = Instant::now();
        for ((dst, &vb), &vc) in a.iter_mut().zip(b.iter()).zip(c.iter()) {
            *dst = vb + scalar * vc;
        }
        black_box(&a);
        best_triad_1t_ns = best_triad_1t_ns.min(start.elapsed().as_nanos().max(1));
    }
    let triad_bytes = (len as f64) * 24.0;
    let triad_1t_gb_s = Some(triad_bytes / (best_triad_1t_ns as f64));

    let threads = (logical_cores as usize).clamp(1, 8);
    let triad_mt_gb_s = if threads > 1 {
        let chunk = len.div_ceil(threads);
        let mut best_mt_ns = u128::MAX;
        for _ in 0..reps {
            let start = Instant::now();
            std::thread::scope(|s| {
                for ((ca, cb), cc) in a
                    .chunks_mut(chunk)
                    .zip(b.chunks(chunk))
                    .zip(c.chunks(chunk))
                {
                    s.spawn(move || {
                        for ((dst, &vb), &vc) in ca.iter_mut().zip(cb.iter()).zip(cc.iter()) {
                            *dst = vb + scalar * vc;
                        }
                        black_box(ca);
                    });
                }
            });
            best_mt_ns = best_mt_ns.min(start.elapsed().as_nanos().max(1));
        }
        Some(triad_bytes / (best_mt_ns as f64))
    } else {
        triad_1t_gb_s
    };

    CalibrationMetrics {
        mode,
        timer_overhead_ns: Some(timer_overhead_ns),
        memcpy_1t_gb_s,
        triad_1t_gb_s,
        triad_mt_gb_s,
    }
}

fn build_warnings(
    host: &HostEnvSpec,
    aslr: Option<i32>,
    perf_paranoid: Option<i32>,
    rapl_detail: &str,
) -> Vec<String> {
    let mut warnings = Vec::new();
    if host.governor != "performance" {
        warnings.push(format!(
            "CPU governor is '{}' (expected 'performance' for low-noise Tier 1/2 runs)",
            host.governor
        ));
    }
    if host.turbo_enabled == Some(true) {
        warnings.push("CPU turbo boost is enabled (disable for Tier 1 A/B clock lock)".to_string());
    }
    if let Some(v) = aslr
        && v != 0
    {
        warnings.push(format!(
            "ASLR randomize_va_space={v} (use `setarch -R` for <5% layout sensitivity checks)"
        ));
    }
    if let Some(p) = perf_paranoid
        && p > 1
    {
        warnings.push(format!(
            "perf_event_paranoid={p} (>1 may restrict unprivileged hardware PMU counters)"
        ));
    }
    if rapl_detail != "readable" {
        warnings.push(format!(
            "RAPL energy counters {rapl_detail}; pmu_energy pass will omit PKG/DRAM joules"
        ));
    }
    warnings
}

fn read_raw_machine_id() -> String {
    if let Some(h) = read_trimmed("/etc/hostname")
        && !h.is_empty()
    {
        return h;
    }
    run_cmd_stdout("hostname", &[])
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "localhost".to_string())
}

fn detect_allocator() -> String {
    if let Ok(preload) = std::env::var("LD_PRELOAD") {
        let lower = preload.to_ascii_lowercase();
        if lower.contains("mimalloc") {
            return "mimalloc".to_string();
        }
        if lower.contains("jemalloc") {
            return "jemalloc".to_string();
        }
    }
    "system".to_string()
}

fn read_trimmed(path: impl AsRef<Path>) -> Option<String> {
    fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn extract_bracketed_token(s: &str) -> String {
    if let Some(start) = s.find('[')
        && let Some(end) = s[start + 1..].find(']')
    {
        return s[start + 1..start + 1 + end].to_string();
    }
    s.to_string()
}

fn version_flag_for(tool: &str) -> &'static str {
    match tool {
        "ffmpeg" => "-version",
        _ => "--version",
    }
}

fn run_cmd_stdout(cmd: &str, args: &[&str]) -> Result<String> {
    let out = Command::new(cmd).args(args).output()?;
    if !out.status.success() {
        bail!("{cmd} exited with {}", out.status);
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

fn run_cmd_first_line(path: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new(path).args(args).output().ok()?;
    let combined = if out.stdout.is_empty() {
        String::from_utf8_lossy(&out.stderr).to_string()
    } else {
        String::from_utf8_lossy(&out.stdout).to_string()
    };
    combined
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_size_tokens_and_cpu_ranges() {
        assert_eq!(parse_size_token("32K"), Some(32 * 1024));
        assert_eq!(parse_size_token("1024K"), Some(1024 * 1024));
        assert_eq!(parse_size_token("64M"), Some(64 * 1024 * 1024));
        assert_eq!(parse_size_token("2G"), Some(2 * 1024 * 1024 * 1024));
        assert_eq!(parse_cpu_range_count("0-1"), Some(2));
        assert_eq!(parse_cpu_range_count("0,2-3"), Some(3));
    }

    #[test]
    fn parse_remote_probe_handles_rootless_missing_gpu_and_rapl() {
        let sample = "\
===HOSTNAME===
zen4-worker-01
===UNAME===
Linux
x86_64
Linux 6.8.0-45-generic
===CPUINFO===
processor\t: 0
cpu family\t: 25
model\t\t: 97
model name\t: AMD Ryzen 9 7950X 16-Core Processor
stepping\t: 2
microcode\t: 0xa601206
physical id\t: 0
core id\t\t: 0
flags\t\t: fpu sse4_1 avx2 avx512f fma

processor\t: 1
cpu family\t: 25
model\t\t: 97
model name\t: AMD Ryzen 9 7950X 16-Core Processor
stepping\t: 2
microcode\t: 0xa601206
physical id\t: 0
core id\t\t: 1
flags\t\t: fpu sse4_1 avx2 avx512f fma
===MEMINFO===
MemTotal:       65536000 kB
===LSCPU===
NUMA node(s): 1
===SYSFS===
governor=powersave
no_turbo=0
smt=1
aslr=2
perf_paranoid=4
thp=always [madvise] never
numa_online=0
rapl=permission_denied
cache:1:Data:32K
cache:2:Unified:1024K
cache:3:Unified:65536K
===BLOCK===
blk:nvme0n1:Samsung SSD 990 PRO 2TB:0:3907029168
===GPU===
===TOOLS===
tool:wasmtime|/usr/local/bin/wasmtime|wasmtime-cli 27.0.0|aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
tool:rustc|/usr/bin/rustc|rustc 1.93.0|bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
===BUNDLE===
";
        let rep = parse_remote_probe_output("ssh://zen4-worker-01", sample).unwrap();
        let expected_id = sanitize_machine_id("zen4-worker-01", "linux", "x86_64");
        assert_eq!(rep.host_env.machine_id, expected_id);
        assert!(rep.host_env.machine_id.starts_with("linux-x86_64-"));
        assert_eq!(rep.host_env.machine_id.len(), "linux-x86_64-".len() + 12);
        assert!(!rep.host_env.machine_id.contains("zen4-worker-01"));
        assert_eq!(rep.host_env.physical_cores, 2);
        assert_eq!(rep.host_env.logical_cores, 2);
        assert_eq!(rep.host_env.l1d_bytes, 32 * 1024);
        assert_eq!(rep.host_env.l2_bytes, 1024 * 1024);
        assert_eq!(rep.host_env.l3_bytes, 65536 * 1024);
        assert_eq!(rep.host_env.governor, "powersave");
        assert_eq!(rep.host_env.turbo_enabled, Some(true));
        assert_eq!(rep.host_env.smt_enabled, Some(true));
        assert_eq!(rep.host_env.rapl_available, Some(false));
        assert_eq!(rep.rapl_detail, "permission_denied");
        assert!(rep.host_env.gpu.is_none());
        assert_eq!(rep.nvme_devices.len(), 1);
        assert_eq!(rep.thp_enabled.as_deref(), Some("madvise"));
        assert!(!rep.warnings.is_empty());
        assert_eq!(rep.host_env_sha256.len(), 64);
    }

    #[test]
    fn sanitize_machine_id_is_deterministic_unique_and_reversible() {
        let a1 = sanitize_machine_id("node-alpha.internal.example", "linux", "x86_64");
        let a2 = sanitize_machine_id("  node-alpha.internal.example\n", "Linux", "x86_64");
        let b = sanitize_machine_id("node-beta.internal.example", "linux", "x86_64");
        let c = sanitize_machine_id("node-alpha.internal.example", "macos", "aarch64");

        assert_eq!(a1, a2);
        assert_ne!(a1, b);
        assert_ne!(a1, c);
        assert!(a1.starts_with("linux-x86_64-"));
        assert_eq!(a1.len(), "linux-x86_64-".len() + 12);
        assert!(c.starts_with("macos-aarch64-"));
        assert!(!a1.contains("node-alpha"));
        assert!(!a1.contains("internal.example"));

        let tmp = tempfile::TempDir::new().unwrap();
        let map_path = tmp.path().join("cfg").join("host_map.json");
        record_host_mapping_at(&map_path, &a1, "node-alpha.internal.example").unwrap();
        record_host_mapping_at(&map_path, &b, "node-beta.internal.example").unwrap();
        // Idempotent repeat write preserves existing entries.
        record_host_mapping_at(&map_path, &a1, "node-alpha.internal.example").unwrap();

        let loaded = load_host_map_from(&map_path).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(
            resolve_host_map_entry(&loaded, &a1),
            Some((a1.as_str(), "node-alpha.internal.example"))
        );
        assert_eq!(
            resolve_host_map_entry(&loaded, "node-beta.internal.example"),
            Some((b.as_str(), "node-beta.internal.example"))
        );
        assert_eq!(resolve_host_map_entry(&loaded, "missing-host"), None);
    }
}
