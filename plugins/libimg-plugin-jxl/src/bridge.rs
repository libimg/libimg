// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded `djxl`/`cjxl` subprocess execution and RAII temporary directory management.

use std::collections::hash_map::RandomState;
use std::env;
use std::ffi::OsStr;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::jxl::{
    JXL_CONTAINER_MAGIC, JxlInspection, ScanMode, attach_exif_box, inspect_jxl, is_jxl_magic,
};
use crate::pnm::{
    DecodedPnm, MAX_PNM_HEADER_BYTES, PnmDecodeLimits, PnmWriteSpec, read_pnm, write_pnm,
};
use crate::{IMAGE_HEADER_LEN, MAX_GROW_STEP, PluginError, READ_CHUNK, WireBudget, check_deadline};

const MAX_TOOL_STDERR_BYTES: usize = 16 * 1024;
const STDERR_READ_CHUNK: usize = 4096;
const MAX_TEMP_DIR_ATTEMPTS: u32 = 64;
const MAX_TEMP_OUTPUT_ENTRIES: usize = 16;
const MIN_POLL_INTERVAL: Duration = Duration::from_millis(1);
const MAX_POLL_INTERVAL: Duration = Duration::from_millis(5);
/// Maximum safety margin reserved from `max_wall_ms` so the plugin kills `djxl`/`cjxl`, cleans
/// its RAII temp directory, and writes a structured `STATUS_ERR_BUDGET_EXCEEDED` frame before the
/// host `SubprocessCodecPlugin` terminates this process.
const MAX_CHILD_TIMEOUT_MARGIN_MS: u64 = 100;

const DECODE_INPUT_NAME: &str = "input.jxl";
const DECODE_OUTPUT_PAM: &str = "output.pam";
const DECODE_OUTPUT_PFM: &str = "output.pfm";
const DECODE_OUTPUT_ICC: &str = "output.icc";
const ENCODE_INPUT_ICC: &str = "input.icc";
const ENCODE_OUTPUT_NAME: &str = "output.jxl";

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Resolved external tool configuration for `libimg-plugin-jxl`.
pub struct ToolConfig {
    pub djxl: PathBuf,
    pub cjxl: PathBuf,
    pub container: bool,
}

/// Request-scoped wall-clock deadlines derived from `started` and `WireBudget::max_wall_ms`.
#[derive(Clone, Copy)]
pub struct Deadlines {
    pub overall: Instant,
    pub child: Instant,
}

impl Deadlines {
    pub fn from_budget(started: Instant, max_wall_ms: u64) -> Self {
        let fallback = started + Duration::from_secs(3600);
        let overall = started
            .checked_add(Duration::from_millis(max_wall_ms))
            .unwrap_or(fallback);
        let margin_ms = (max_wall_ms / 5).min(MAX_CHILD_TIMEOUT_MARGIN_MS);
        let child_ms = max_wall_ms.saturating_sub(margin_ms).max(1);
        let child = started
            .checked_add(Duration::from_millis(child_ms))
            .unwrap_or(overall)
            .min(overall);
        Self { overall, child }
    }
}

/// Decoded raster plus optional preserved ICC profile and EXIF TIFF payload.
pub struct DecodedJxl {
    pub raster: DecodedPnm,
    pub icc: Vec<u8>,
    pub exif: Vec<u8>,
}

/// Optional metadata carried alongside an `encode_with_cjxl` request.
pub struct EncodeMetadata {
    pub icc: Vec<u8>,
    pub exif: Vec<u8>,
}

/// Decode a pre-validated JXL payload using `djxl` and lossless PAM/PPM/PGM/PFM exchange.
///
/// Takes ownership of `src` so the compressed input buffer is freed once staged to disk, before
/// spawning `djxl` or allocating the decoded raster.
pub fn decode_with_djxl(
    config: &ToolConfig,
    src: Vec<u8>,
    report: &JxlInspection,
    budget: &WireBudget,
    deadlines: Deadlines,
) -> Result<DecodedJxl, PluginError> {
    let Some(expected_dims) = report.dims else {
        return Err(PluginError::malformed(
            "JXL decode input missing codestream SizeHeader",
        ));
    };
    if report.image_meta.is_some_and(|m| m.have_animation) {
        return Err(PluginError::unsupported(
            "animated/multi-frame JXL is not supported by single-image decode",
        ));
    }
    let use_pfm = report
        .image_meta
        .is_some_and(|m| m.is_float && !m.has_alpha);
    let want_icc = report.image_meta.is_some_and(|m| m.want_icc);
    let exif_slice = match report.exif_range {
        Some((s, e)) => src
            .get(s..e)
            .ok_or_else(|| PluginError::malformed("JXL Exif range out of bounds"))?,
        None => &[],
    };
    let exif_len = exif_slice.len() as u64;
    if exif_len > budget.max_metadata_bytes {
        return Err(PluginError::budget(format!(
            "JXL Exif payload {exif_len} exceeds max_metadata_bytes {}",
            budget.max_metadata_bytes
        )));
    }

    let pixels = budget.check_dimensions(expected_dims.0, expected_dims.1)?;
    let resp_limit = budget.max_response_bytes.min(u64::from(u32::MAX));
    let min_resp = (IMAGE_HEADER_LEN as u64)
        .checked_add(exif_len)
        .and_then(|v| v.checked_add(pixels))
        .ok_or_else(|| PluginError::budget("JXL minimum decode response length overflow"))?;
    if min_resp > resp_limit {
        return Err(PluginError::budget(format!(
            "JXL minimum decode response {min_resp} exceeds max_response_bytes {}",
            budget.max_response_bytes
        )));
    }
    let src_len = src.len() as u64;
    budget.check_decompressed_ratio(src_len, pixels)?;
    check_deadline(deadlines.child, budget.max_wall_ms)?;

    let tool = prepare_tool(&config.djxl, "djxl", "LIBIMG_JXL_DJXL")?;

    let resp_pixel_cap = resp_limit
        .saturating_sub(IMAGE_HEADER_LEN as u64)
        .saturating_sub(exif_len);
    let ratio_cap = u64::try_from(u128::from(src_len) * u128::from(budget.max_decompressed_ratio))
        .unwrap_or(u64::MAX);
    let raster_cap = pixels.saturating_mul(if use_pfm { 12 } else { 8 });
    let max_pixel_bytes = resp_pixel_cap.min(ratio_cap).min(raster_cap);
    let icc_cap = if want_icc {
        budget
            .max_metadata_bytes
            .saturating_sub(exif_len)
            .min(resp_pixel_cap)
    } else {
        0
    };
    let max_raster_file_bytes = max_pixel_bytes.saturating_add(MAX_PNM_HEADER_BYTES as u64);
    let max_output_bytes = max_raster_file_bytes.saturating_add(icc_cap);

    let mut exif = Vec::new();
    if !exif_slice.is_empty() {
        exif.try_reserve_exact(exif_slice.len())
            .map_err(|_| PluginError::io("out of memory copying JXL Exif payload"))?;
        exif.extend_from_slice(exif_slice);
    }

    let temp = TempDir::create()?;
    let input_path = temp.path().join(DECODE_INPUT_NAME);
    {
        let mut file = create_private_file(&input_path)?;
        std::io::Write::write_all(&mut file, &src)
            .map_err(|e| PluginError::io(format!("failed to write temporary JXL input: {e}")))?;
        std::io::Write::flush(&mut file)
            .map_err(|e| PluginError::io(format!("failed to flush temporary JXL input: {e}")))?;
    }
    drop(src);

    let output_name = if use_pfm {
        DECODE_OUTPUT_PFM
    } else {
        DECODE_OUTPUT_PAM
    };
    let mut args = vec![OsStr::new(DECODE_INPUT_NAME), OsStr::new(output_name)];
    if want_icc {
        args.push(OsStr::new("--icc_out=output.icc"));
    }
    run_bounded_tool(ToolInvocation {
        tool: &tool,
        label: "djxl",
        env_var: "LIBIMG_JXL_DJXL",
        args: &args,
        work_dir: temp.path(),
        input_name: DECODE_INPUT_NAME,
        extra_input_name: None,
        output_name,
        extra_output_name: want_icc.then_some(DECODE_OUTPUT_ICC),
        max_output_bytes,
        detect_anim_frames: true,
        deadline: deadlines.child,
        max_wall_ms: budget.max_wall_ms,
    })?;

    let output_path = temp.path().join(output_name);
    let mut out_file = match open_regular_output(&output_path, max_raster_file_bytes, "djxl") {
        Ok(file) => file,
        Err(OpenOutputError::Missing) => {
            if has_animated_pam_output(temp.path()) {
                return Err(PluginError::unsupported(
                    "animated/multi-frame JXL is not supported by single-image decode",
                ));
            }
            return Err(PluginError::io(format!(
                "djxl exited successfully without producing {output_name}"
            )));
        }
        Err(OpenOutputError::Other(err)) => return Err(err),
    };

    let raster = read_pnm(
        &mut out_file,
        PnmDecodeLimits {
            budget,
            src_len,
            expected_dims,
            reserved_meta_bytes: exif_len,
            deadline: deadlines.overall,
        },
    )?;

    let icc = if want_icc {
        let remaining_resp = resp_pixel_cap.saturating_sub(raster.pixels_le.len() as u64);
        let eff_icc_cap = icc_cap.min(remaining_resp);
        let icc_path = temp.path().join(DECODE_OUTPUT_ICC);
        match open_regular_output(&icc_path, eff_icc_cap, "djxl") {
            Ok(mut icc_file) => read_to_end_bounded(
                &mut icc_file,
                eff_icc_cap,
                deadlines.overall,
                budget.max_wall_ms,
            )?,
            Err(OpenOutputError::Missing) => Vec::new(),
            Err(OpenOutputError::Other(err)) => return Err(err),
        }
    } else {
        Vec::new()
    };

    Ok(DecodedJxl { raster, icc, exif })
}

/// Encode a validated interleaved little-endian raster using `cjxl -d 0` (lossless),
/// preserving optional ICC profiles (via `-x icc_pathname=input.icc`) and EXIF TIFF
/// payloads (via an ISO/IEC 18181-2 `Exif` container box).
///
/// Takes ownership of `pixels_le` and `meta` so the input buffers are freed once staged
/// to disk, before spawning `cjxl` or reading the encoded JXL output.
pub fn encode_with_cjxl(
    config: &ToolConfig,
    spec: PnmWriteSpec,
    pixels_le: Vec<u8>,
    meta: EncodeMetadata,
    budget: &WireBudget,
    deadlines: Deadlines,
) -> Result<Vec<u8>, PluginError> {
    check_deadline(deadlines.child, budget.max_wall_ms)?;
    let tool = prepare_tool(&config.cjxl, "cjxl", "LIBIMG_JXL_CJXL")?;
    let max_output_bytes = budget.max_response_bytes.min(u64::from(u32::MAX));

    let temp = TempDir::create()?;
    let input_name = spec.layout.encode_filename(spec.sample);
    let input_path = temp.path().join(input_name);
    {
        let mut file = create_private_file(&input_path)?;
        write_pnm(&mut file, spec, &pixels_le)?;
    }
    drop(pixels_le);

    let EncodeMetadata { icc, exif } = meta;
    let has_icc = !icc.is_empty();
    if has_icc {
        let icc_path = temp.path().join(ENCODE_INPUT_ICC);
        let mut file = create_private_file(&icc_path)?;
        std::io::Write::write_all(&mut file, &icc)
            .map_err(|e| PluginError::io(format!("failed to write temporary ICC input: {e}")))?;
        std::io::Write::flush(&mut file)
            .map_err(|e| PluginError::io(format!("failed to flush temporary ICC input: {e}")))?;
    }
    drop(icc);

    let mut args = vec![OsStr::new("-d"), OsStr::new("0")];
    if config.container {
        args.push(OsStr::new("--container=1"));
    }
    if has_icc {
        args.push(OsStr::new("-x"));
        args.push(OsStr::new("icc_pathname=input.icc"));
    }
    args.push(OsStr::new(input_name));
    args.push(OsStr::new(ENCODE_OUTPUT_NAME));

    run_bounded_tool(ToolInvocation {
        tool: &tool,
        label: "cjxl",
        env_var: "LIBIMG_JXL_CJXL",
        args: &args,
        work_dir: temp.path(),
        input_name,
        extra_input_name: has_icc.then_some(ENCODE_INPUT_ICC),
        output_name: ENCODE_OUTPUT_NAME,
        extra_output_name: None,
        max_output_bytes,
        detect_anim_frames: false,
        deadline: deadlines.child,
        max_wall_ms: budget.max_wall_ms,
    })?;

    let output_path = temp.path().join(ENCODE_OUTPUT_NAME);
    let mut out_file = match open_regular_output(&output_path, max_output_bytes, "cjxl") {
        Ok(file) => file,
        Err(OpenOutputError::Missing) => {
            return Err(PluginError::io(
                "cjxl exited successfully without producing output.jxl",
            ));
        }
        Err(OpenOutputError::Other(err)) => return Err(err),
    };

    let encoded = read_to_end_bounded(
        &mut out_file,
        max_output_bytes,
        deadlines.overall,
        budget.max_wall_ms,
    )?;
    if config.container {
        if !encoded.starts_with(&JXL_CONTAINER_MAGIC) {
            return Err(PluginError::malformed(
                "cjxl output did not use the requested JXL ISOBMFF container format",
            ));
        }
    } else if !is_jxl_magic(&encoded) {
        return Err(PluginError::malformed(
            "cjxl output is not a valid JXL codestream or container",
        ));
    }

    let encoded = if !exif.is_empty() {
        attach_exif_box(encoded, &exif, max_output_bytes)?
    } else {
        encoded
    };

    let report = inspect_jxl(&encoded, budget, ScanMode::VerifyEncoded, deadlines.overall)?;
    if report.dims != Some((spec.width, spec.height)) {
        return Err(PluginError::malformed(format!(
            "cjxl output dimensions {:?} do not match input {}x{}",
            report.dims, spec.width, spec.height
        )));
    }
    check_deadline(deadlines.overall, budget.max_wall_ms)?;
    Ok(encoded)
}

fn missing_tool_error(tool: &Path, label: &str, env_var: &str) -> PluginError {
    PluginError::unsupported(format!(
        "{label} executable not found ({}); install {label} or configure --{label} / {env_var}",
        tool.display()
    ))
}

fn prepare_tool(raw: &Path, label: &str, env_var: &str) -> Result<PathBuf, PluginError> {
    if raw.as_os_str().is_empty() {
        return Err(PluginError::malformed(format!(
            "{label} executable path cannot be empty"
        )));
    }
    let has_sep = raw.is_absolute()
        || raw
            .as_os_str()
            .as_encoded_bytes()
            .iter()
            .any(|&b| b == b'/' || (cfg!(windows) && b == b'\\'));
    let resolved = if has_sep && raw.is_relative() {
        let cwd = env::current_dir()
            .map_err(|e| PluginError::io(format!("failed to resolve current directory: {e}")))?;
        cwd.join(raw)
    } else {
        raw.to_path_buf()
    };

    // Fast pre-check so a missing tool fails cleanly without creating temp files or writing
    // potentially large input payloads to disk. `Command::spawn` remains authoritative for
    // permissions and executable format.
    if has_sep {
        if let Err(err) = fs::metadata(&resolved)
            && err.kind() == ErrorKind::NotFound
        {
            return Err(missing_tool_error(raw, label, env_var));
        }
    } else {
        #[cfg(unix)]
        if !exists_on_path(&resolved) {
            return Err(missing_tool_error(raw, label, env_var));
        }
    }
    Ok(resolved)
}

#[cfg(unix)]
fn exists_on_path(name: &Path) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path_var).any(|dir| {
        let base = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir.as_path()
        };
        fs::symlink_metadata(base.join(name)).is_ok()
    })
}

struct ToolInvocation<'a> {
    tool: &'a Path,
    label: &'a str,
    env_var: &'a str,
    args: &'a [&'a OsStr],
    work_dir: &'a Path,
    input_name: &'a str,
    extra_input_name: Option<&'a str>,
    output_name: &'a str,
    extra_output_name: Option<&'a str>,
    max_output_bytes: u64,
    detect_anim_frames: bool,
    deadline: Instant,
    max_wall_ms: u64,
}

fn run_bounded_tool(inv: ToolInvocation<'_>) -> Result<(), PluginError> {
    check_deadline(inv.deadline, inv.max_wall_ms)?;

    // Never inherit the plugin's stdin/stdout/stderr so a descendant can never corrupt the
    // LIPC v1 frame stream or hold host IPC pipes open if the host kills this process.
    let mut child = Command::new(inv.tool)
        .args(inv.args)
        .current_dir(inv.work_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| {
            if err.kind() == ErrorKind::NotFound {
                missing_tool_error(inv.tool, inv.label, inv.env_var)
            } else {
                PluginError::io(format!(
                    "failed to spawn {} ({}): {err}",
                    inv.label,
                    inv.tool.display()
                ))
            }
        })?;

    let stderr = child.stderr.take();
    thread::scope(|scope| {
        let mut guard = ChildGuard::new(child);
        let Some(stderr) = stderr else {
            guard.kill_and_wait();
            return Err(PluginError::io(format!(
                "{} subprocess missing piped stderr handle",
                inv.label
            )));
        };
        let stderr_handle = scope.spawn(move || drain_stderr_bounded(stderr));

        let status = match wait_with_output_guard(&mut guard, &inv) {
            Ok(status) => status,
            Err(err) => {
                guard.kill_and_wait();
                return Err(err);
            }
        };

        let stderr_text = stderr_handle
            .join()
            .unwrap_or_else(|_| String::from("<stderr reader failed>"));
        if !status.success() {
            let detail = if stderr_text.is_empty() {
                format!("{} exited with non-zero status {status}", inv.label)
            } else {
                format!(
                    "{} exited with non-zero status {status}: {stderr_text}",
                    inv.label
                )
            };
            return Err(PluginError::io(detail));
        }
        Ok(())
    })
}

fn wait_with_output_guard(
    guard: &mut ChildGuard,
    inv: &ToolInvocation<'_>,
) -> Result<ExitStatus, PluginError> {
    let mut sleep_step = MIN_POLL_INTERVAL;
    loop {
        let Some(child) = guard.child.as_mut() else {
            return Err(PluginError::io(format!(
                "{} subprocess handle missing",
                inv.label
            )));
        };
        match child.try_wait() {
            Ok(Some(status)) => {
                guard.child = None;
                return Ok(status);
            }
            Ok(None) => {
                check_temp_outputs(inv)?;
                let remaining = inv.deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(PluginError::budget(format!(
                        "{} exceeded wall-clock budget ({} ms) and was terminated",
                        inv.label, inv.max_wall_ms
                    )));
                }
                thread::sleep(remaining.min(sleep_step));
                sleep_step = (sleep_step + MIN_POLL_INTERVAL).min(MAX_POLL_INTERVAL);
            }
            Err(err) => {
                return Err(PluginError::io(format!(
                    "failed to wait on {} subprocess: {err}",
                    inv.label
                )));
            }
        }
    }
}

fn check_temp_outputs(inv: &ToolInvocation<'_>) -> Result<(), PluginError> {
    let Ok(entries) = fs::read_dir(inv.work_dir) else {
        return Ok(());
    };
    let mut count = 0usize;
    let mut total_bytes = 0u64;
    let mut saw_anim = false;
    for entry in entries {
        let Ok(entry) = entry else {
            continue;
        };
        let name = entry.file_name();
        if name == OsStr::new(inv.input_name)
            || inv.extra_input_name.is_some_and(|n| name == OsStr::new(n))
        {
            continue;
        }
        count += 1;
        if inv.detect_anim_frames && is_animated_pam_name(&name) {
            saw_anim = true;
        }
        if saw_anim && count > 1 {
            return Err(PluginError::unsupported(
                "animated/multi-frame JXL is not supported by single-image decode",
            ));
        }
        if count > MAX_TEMP_OUTPUT_ENTRIES {
            return Err(PluginError::budget(format!(
                "{} created more than {MAX_TEMP_OUTPUT_ENTRIES} temporary output entries",
                inv.label
            )));
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.file_type().is_file() {
            if name == OsStr::new(inv.output_name)
                || inv.extra_output_name.is_some_and(|n| name == OsStr::new(n))
            {
                return Err(PluginError::io(format!(
                    "{} output {} is not a regular file",
                    inv.label,
                    name.to_string_lossy()
                )));
            }
            continue;
        }
        total_bytes = total_bytes.saturating_add(meta.len());
        if total_bytes > inv.max_output_bytes {
            return Err(PluginError::budget(format!(
                "{} output size {total_bytes} exceeds cap {}",
                inv.label, inv.max_output_bytes
            )));
        }
    }
    Ok(())
}

fn is_animated_pam_name(name: &OsStr) -> bool {
    name.to_str().is_some_and(|s| {
        ((s.starts_with("output-") || s.starts_with("output.pam-")) && s.ends_with(".pam"))
            || ((s.starts_with("output-") || s.starts_with("output.pfm-")) && s.ends_with(".pfm"))
    })
}

fn has_animated_pam_output(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries
        .flatten()
        .any(|entry| is_animated_pam_name(&entry.file_name()))
}

enum OpenOutputError {
    Missing,
    Other(PluginError),
}

fn open_regular_output(path: &Path, max_bytes: u64, label: &str) -> Result<File, OpenOutputError> {
    let sym_meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => return Err(OpenOutputError::Missing),
        Err(err) => {
            return Err(OpenOutputError::Other(PluginError::io(format!(
                "failed to stat {label} output: {err}"
            ))));
        }
    };
    if !sym_meta.file_type().is_file() {
        return Err(OpenOutputError::Other(PluginError::io(format!(
            "{label} output is not a regular file"
        ))));
    }
    if sym_meta.len() > max_bytes {
        return Err(OpenOutputError::Other(PluginError::budget(format!(
            "{label} output size {} exceeds cap {max_bytes}",
            sym_meta.len()
        ))));
    }

    let file = File::open(path).map_err(|err| {
        OpenOutputError::Other(PluginError::io(format!(
            "failed to open {label} output: {err}"
        )))
    })?;
    let fd_meta = file.metadata().map_err(|err| {
        OpenOutputError::Other(PluginError::io(format!(
            "failed to inspect opened {label} output: {err}"
        )))
    })?;
    if !fd_meta.file_type().is_file() {
        return Err(OpenOutputError::Other(PluginError::io(format!(
            "{label} output is not a regular file"
        ))));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if sym_meta.dev() != fd_meta.dev() || sym_meta.ino() != fd_meta.ino() {
            return Err(OpenOutputError::Other(PluginError::io(format!(
                "{label} output changed while opening"
            ))));
        }
    }
    if fd_meta.len() > max_bytes {
        return Err(OpenOutputError::Other(PluginError::budget(format!(
            "{label} output size {} exceeds cap {max_bytes}",
            fd_meta.len()
        ))));
    }
    Ok(file)
}

fn read_to_end_bounded<R: Read>(
    reader: &mut R,
    max_bytes: u64,
    deadline: Instant,
    max_wall_ms: u64,
) -> Result<Vec<u8>, PluginError> {
    let max_usize = usize::try_from(max_bytes).unwrap_or(usize::MAX);
    let mut out = Vec::new();
    let mut scratch = vec![0u8; READ_CHUNK.min(max_usize.saturating_add(1)).max(1)];
    loop {
        check_deadline(deadline, max_wall_ms)?;
        match reader.read(&mut scratch) {
            Ok(0) => return Ok(out),
            Ok(n) => {
                let next_len = (out.len() as u64).saturating_add(n as u64);
                if next_len > max_bytes {
                    return Err(PluginError::budget(format!(
                        "cjxl output exceeds max_response_bytes {max_bytes}"
                    )));
                }
                if out.capacity() - out.len() < n {
                    let room = max_usize - out.len();
                    let grow = out.len().clamp(n, MAX_GROW_STEP).min(room);
                    out.try_reserve_exact(grow)
                        .map_err(|_| PluginError::io("out of memory reading cjxl output"))?;
                }
                out.extend_from_slice(&scratch[..n]);
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(PluginError::io(format!(
                    "failed to read cjxl output: {err}"
                )));
            }
        }
    }
}

fn create_private_file(path: &Path) -> Result<File, PluginError> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
        .map_err(|e| PluginError::io(format!("failed to create temporary file: {e}")))
}

fn drain_stderr_bounded(mut stderr: ChildStderr) -> String {
    let mut captured = Vec::new();
    let mut scratch = [0u8; STDERR_READ_CHUNK];
    loop {
        match stderr.read(&mut scratch) {
            Ok(0) => break,
            Ok(n) => {
                let room = MAX_TOOL_STDERR_BYTES.saturating_sub(captured.len());
                if room > 0 {
                    let take = n.min(room);
                    captured.extend_from_slice(&scratch[..take]);
                }
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&captured).trim().to_owned()
}

struct ChildGuard {
    child: Option<Child>,
}

impl ChildGuard {
    const fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    fn kill_and_wait(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.kill_and_wait();
    }
}

/// Private, atomically created temporary directory removed recursively on drop.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn create() -> Result<Self, PluginError> {
        let base = env::temp_dir();
        let pid = std::process::id();
        let mut builder = DirBuilder::new();
        builder.recursive(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }

        for attempt in 0..MAX_TEMP_DIR_ATTEMPTS {
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0u128, |d| d.as_nanos());
            let mut hasher = RandomState::new().build_hasher();
            hasher.write_u32(pid);
            hasher.write_u64(seq);
            hasher.write_u32(attempt);
            hasher.write_u128(nanos);
            let nonce = hasher.finish();

            let candidate = base.join(format!("libimg-jxl-{pid}-{seq}-{nonce:016x}"));
            match builder.create(&candidate) {
                Ok(()) => return Ok(Self { path: candidate }),
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(PluginError::io(format!(
                        "failed to create temporary directory: {err}"
                    )));
                }
            }
        }
        Err(PluginError::io(
            "failed to allocate unique temporary directory",
        ))
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}
