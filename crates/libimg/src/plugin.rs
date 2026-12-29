#![forbid(unsafe_code)]

//! Process-isolated Tier-2 subprocess IPC plugin bridge (`LIPC` v1, non-`wasm32` only).
//!
//! External codecs (including optional third-party or differently licensed Tier-2 codecs) run
//! in a separate OS process spawned per request via [`std::process::Command`] — never loaded
//! in-process via dynamic linking — keeping `libimg` strictly `#![forbid(unsafe_code)]` and
//! license-isolated.
//!
//! Every request and response uses a little-endian, length-prefixed `LIPC` v1 frame over
//! `stdin`/`stdout` with:
//! - strict request/response payload caps derived from [`PluginLimits`] clamped to the active
//!   [`ResourceBudget`];
//! - incremental payload reads (starting at `<= 64 KiB`) so a truncated response advertising a
//!   large `payload_len` never eagerly allocates the claimed size;
//! - bounded `stderr` draining so noisy plugins cannot deadlock OS pipe buffers or OOM the host;
//! - wall-clock timeouts and unconditional `kill` + `wait` reaping on error, timeout, or drop;
//! - full host-side validation of returned [`PreflightReport`] and [`DecodedImage`] values
//!   before returning them to callers.
//!
//! See `plugins/README.md` for the complete `LIPC` v1 wire specification,
//! `plugins/libimg-plugin-example/` for a runnable `MIT OR Apache-2.0` reference plugin, and
//! `plugins/libimg-plugin-jxl/` for the standalone Tier-2 JPEG XL plugin (paired with
//! [`jxl_plugin_manifest`], [`jxl_subprocess_plugin`], and [`register_jxl_plugin`]).

use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::Arc;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

use libimg_codec::{
    CodecPlugin, ContainerKind, DecodedImage, PREFLIGHT_HEADER_WINDOW, PreflightReport,
    validate_plugin_image, validate_plugin_preflight,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, Cicp, CodecInfo, CodecOrigin, ColorInfo,
    DecodeCapabilities, FormatProbe, ImageSpec, ImgError, ImgResult, IoErrorKind, Orientation,
    PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier, TransferFn,
};

use crate::context::{ImgContext, validate_plugin_id};

/// Four-byte magic prefix for `LIPC` v1 IPC frames.
pub const PLUGIN_IPC_MAGIC: [u8; 4] = *b"LIPC";
/// Current `LIPC` wire protocol version.
pub const PLUGIN_IPC_VERSION: u16 = 1;
/// Fixed byte length of an `LIPC` v1 frame header (`magic[4]`, `version`, `kind`, `flags`, `len`).
pub const PLUGIN_IPC_HEADER_LEN: usize = 12;
/// Default cap on captured plugin `stderr` bytes (bytes past the cap are drained and discarded).
pub const DEFAULT_MAX_STDERR_BYTES: usize = 16 * 1024;
/// Hard ceiling on [`PluginLimits::max_stderr_bytes`].
pub const MAX_STDERR_BYTES: usize = 1024 * 1024;

/// Canonical codec ID registered by [`jxl_plugin_manifest`] and [`register_jxl_plugin`].
pub const JXL_CODEC_ID: &str = "jxl";
/// Two-byte bare JPEG XL codestream signature (ISO/IEC 18181-1 §A.1).
pub const JXL_CODESTREAM_MAGIC: [u8; 2] = [0xFF, 0x0A];
/// Twelve-byte ISO BMFF JPEG XL container signature box (ISO/IEC 18181-2 §A.2.1).
pub const JXL_CONTAINER_MAGIC: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];
/// Default dispatch priority for the Tier-2 JPEG XL plugin (matches `configs/formats/jxl.toml`).
pub const JXL_DEFAULT_PRIORITY: i32 = 70;

const MAX_SPDX_LEN: usize = 256;
const MAX_SPDX_DEPTH: usize = 32;
const BUDGET_WIRE_LEN: usize = 52;
const IMAGE_HEADER_LEN: usize = 36;
const PREFLIGHT_WIRE_LEN: usize = 44;
const MAX_ERROR_MESSAGE_BYTES: u64 = 4096;
const IPC_READ_CHUNK: usize = 64 * 1024;
const IPC_MAX_GROW_STEP: usize = 4 * 1024 * 1024;
const STDERR_READ_CHUNK: usize = 4096;
const EXIT_POLL_INTERVAL: Duration = Duration::from_millis(1);

const OP_PROBE: u8 = 1;
const OP_PREFLIGHT: u8 = 2;
const OP_DECODE: u8 = 3;
const OP_ENCODE: u8 = 4;

const STATUS_OK: u8 = 0;
const STATUS_ERR_MALFORMED: u8 = 1;
const STATUS_ERR_UNSUPPORTED: u8 = 2;
const STATUS_ERR_BUDGET_EXCEEDED: u8 = 3;
const STATUS_ERR_IO: u8 = 4;

/// Metadata and launch descriptor for a process-isolated Tier-2 codec plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginManifest {
    /// Unique codec identifier registered in [`libimg_core::CodecRegistry`].
    pub id: String,
    /// Human-readable plugin name.
    pub display_name: String,
    /// Non-empty plugin version string (for example `"0.1.0"`).
    pub version: String,
    /// Mandatory SPDX license expression (for example `"MIT OR Apache-2.0"`).
    ///
    /// Validated syntactically by [`validate_spdx_expression`]; empty strings, `NONE`, and
    /// `NOASSERTION` are rejected.
    pub license: String,
    /// Path to the plugin executable speaking `LIPC` v1 on `stdin`/`stdout`.
    pub executable: PathBuf,
    /// Static CLI arguments passed before reading the IPC frame. Never place secrets in `args`.
    pub args: Vec<String>,
    /// Declarative magic-byte probe evaluated in-process by [`CodecPlugin::probe`] without
    /// spawning a child process.
    pub probe: FormatProbe,
    /// Default decoding capabilities advertised in [`CodecInfo`] and attached to decoded images.
    pub capabilities: DecodeCapabilities,
    /// Whether this plugin supports `preflight` and `decode`.
    pub can_decode: bool,
    /// Whether this plugin supports `encode`.
    pub can_encode: bool,
    /// Dispatch priority (higher wins; ties break lexicographically by `id`).
    pub priority: i32,
}

impl PluginManifest {
    /// Validate all manifest fields, including the mandatory SPDX `license` expression and
    /// declarative [`FormatProbe`].
    pub fn validate(&self) -> ImgResult<()> {
        validate_plugin_id(&self.id)?;
        if self.display_name.trim().is_empty() {
            return Err(ImgError::malformed(
                "plugin manifest display_name cannot be empty",
                None,
            ));
        }
        if self.version.trim().is_empty() {
            return Err(ImgError::malformed(
                "plugin manifest version cannot be empty",
                None,
            ));
        }
        validate_spdx_expression(&self.license)?;
        if self.executable.as_os_str().is_empty() {
            return Err(ImgError::malformed(
                "plugin manifest executable path cannot be empty",
                None,
            ));
        }
        if !self.can_decode && !self.can_encode {
            return Err(ImgError::malformed(
                "plugin manifest must enable can_decode or can_encode",
                None,
            ));
        }
        if let Some((cols, rows)) = self.capabilities.tile_grid
            && (cols == 0 || rows == 0)
        {
            return Err(ImgError::malformed(
                "plugin manifest capability tile_grid dimensions must be non-zero",
                None,
            ));
        }
        self.probe.validate()
    }

    /// Convert this manifest into a [`CodecInfo`] with [`CodecOrigin::NativePlugin`].
    #[must_use]
    pub fn to_codec_info(&self) -> CodecInfo {
        CodecInfo {
            id: self.id.clone(),
            display_name: self.display_name.clone(),
            probe: self.probe.clone(),
            capabilities: self.capabilities,
            can_decode: self.can_decode,
            can_encode: self.can_encode,
            priority: self.priority,
            origin: CodecOrigin::NativePlugin,
        }
    }
}

/// Validate the syntax of a mandatory SPDX license expression.
///
/// Accepts simple license identifiers (`[A-Za-z0-9.-]+` with an optional trailing `+`, or
/// `DocumentRef-<id>:LicenseRef-<id>`), optional `WITH <exception-id>`, uppercase `AND` / `OR`
/// operators, and balanced parentheses (nesting depth `<= 32`). Rejects empty expressions,
/// leading/trailing whitespace, non-ASCII/control characters, lowercase operators, `NONE`, and
/// `NOASSERTION`.
pub fn validate_spdx_expression(expr: &str) -> ImgResult<()> {
    if expr.is_empty() || expr.len() > MAX_SPDX_LEN {
        return Err(ImgError::malformed(
            format!("plugin SPDX license expression must be 1..={MAX_SPDX_LEN} bytes"),
            None,
        ));
    }
    if expr != expr.trim()
        || !expr
            .bytes()
            .all(|b| b.is_ascii_graphic() || b == b' ' || b == b'\t')
    {
        return Err(ImgError::malformed(
            "plugin SPDX license expression must be trimmed printable ASCII",
            None,
        ));
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum State {
        ExpectTerm,
        AfterLicense,
        ExpectException,
        AfterTerm,
    }

    let bytes = expr.as_bytes();
    let mut i = 0;
    let mut depth = 0usize;
    let mut state = State::ExpectTerm;

    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' => {
                i += 1;
            }
            b'(' => {
                if state != State::ExpectTerm {
                    return Err(ImgError::malformed(
                        "unexpected '(' in plugin SPDX license expression",
                        Some(i as u64),
                    ));
                }
                depth += 1;
                if depth > MAX_SPDX_DEPTH {
                    return Err(ImgError::malformed(
                        "plugin SPDX license expression exceeds maximum parenthesis depth",
                        Some(i as u64),
                    ));
                }
                i += 1;
            }
            b')' => {
                if depth == 0 || !matches!(state, State::AfterLicense | State::AfterTerm) {
                    return Err(ImgError::malformed(
                        "unexpected ')' in plugin SPDX license expression",
                        Some(i as u64),
                    ));
                }
                depth -= 1;
                state = State::AfterTerm;
                i += 1;
            }
            _ => {
                let start = i;
                while i < bytes.len() && !matches!(bytes[i], b' ' | b'\t' | b'(' | b')') {
                    i += 1;
                }
                let tok = &expr[start..i];
                state = match (state, tok) {
                    (State::ExpectTerm, id) if is_valid_spdx_id(id, true) => State::AfterLicense,
                    (State::AfterLicense, "WITH") => State::ExpectException,
                    (State::AfterLicense | State::AfterTerm, "AND" | "OR") => State::ExpectTerm,
                    (State::ExpectException, id) if is_valid_spdx_id(id, false) => State::AfterTerm,
                    _ => {
                        return Err(ImgError::malformed(
                            format!("invalid token `{tok}` in plugin SPDX license expression"),
                            Some(start as u64),
                        ));
                    }
                };
            }
        }
    }

    if depth != 0 || !matches!(state, State::AfterLicense | State::AfterTerm) {
        return Err(ImgError::malformed(
            "incomplete or unbalanced plugin SPDX license expression",
            Some(expr.len() as u64),
        ));
    }
    Ok(())
}

fn is_valid_spdx_id(tok: &str, is_license: bool) -> bool {
    let (base, has_plus) = match tok.strip_suffix('+') {
        Some(stripped) if is_license => (stripped, true),
        Some(_) => return false,
        None => (tok, false),
    };
    if base.is_empty()
        || base.eq_ignore_ascii_case("AND")
        || base.eq_ignore_ascii_case("OR")
        || base.eq_ignore_ascii_case("WITH")
        || base.eq_ignore_ascii_case("NONE")
        || base.eq_ignore_ascii_case("NOASSERTION")
    {
        return false;
    }
    if let Some((doc, lic)) = base.split_once(':') {
        let Some(doc_id) = doc.strip_prefix("DocumentRef-") else {
            return false;
        };
        let Some(lic_id) = lic.strip_prefix("LicenseRef-") else {
            return false;
        };
        return is_license && !has_plus && is_spdx_id_string(doc_id) && is_spdx_id_string(lic_id);
    }
    if let Some(lic_id) = base.strip_prefix("LicenseRef-") {
        return is_license && !has_plus && is_spdx_id_string(lic_id);
    }
    if base.starts_with("DocumentRef-") {
        return false;
    }
    is_spdx_id_string(base)
}

fn is_spdx_id_string(s: &str) -> bool {
    !s.is_empty()
        && s.bytes().any(|b| b.is_ascii_alphanumeric())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.')
}

/// Host-enforced framing, metadata, `stderr`, and wall-clock limits for a
/// [`SubprocessCodecPlugin`].
///
/// On every invocation these limits are clamped downward against the caller's
/// [`ResourceBudget`] via [`Self::clamped_to_budget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PluginLimits {
    /// Maximum `LIPC` v1 request frame payload length in bytes (`1..=u32::MAX`), including the
    /// fixed 52-byte budget envelope (and 36-byte image header for `encode`).
    pub max_request_bytes: u64,
    /// Maximum `LIPC` v1 response frame payload length in bytes (`1..=u32::MAX`), including the
    /// fixed 36-byte image header for `decode` or 44-byte report for `preflight`.
    pub max_response_bytes: u64,
    /// Maximum combined ICC + EXIF metadata bytes accepted in a plugin request or response.
    pub max_metadata_bytes: u64,
    /// Maximum `stderr` bytes retained for diagnostics (`0..=MAX_STDERR_BYTES`).
    pub max_stderr_bytes: usize,
    /// Maximum wall-clock duration per subprocess invocation (must be `> 0`).
    pub timeout: Duration,
}

impl Default for PluginLimits {
    fn default() -> Self {
        let budget = ResourceBudget::default();
        let max_frame = budget
            .max_live_bytes
            .min(budget.max_total_bytes)
            .min(u64::from(u32::MAX));
        Self {
            max_request_bytes: max_frame,
            max_response_bytes: max_frame,
            max_metadata_bytes: budget.max_metadata_bytes.min(max_frame),
            max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
            timeout: Duration::from_millis(budget.max_wall_ms),
        }
    }
}

impl PluginLimits {
    /// Derive [`PluginLimits`] directly from a validated [`ResourceBudget`].
    pub fn from_budget(budget: &ResourceBudget) -> ImgResult<Self> {
        budget.validate()?;
        let max_frame = budget
            .max_live_bytes
            .min(budget.max_total_bytes)
            .min(u64::from(u32::MAX));
        let limits = Self {
            max_request_bytes: max_frame,
            max_response_bytes: max_frame,
            max_metadata_bytes: budget.max_metadata_bytes.min(max_frame),
            max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
            timeout: Duration::from_millis(budget.max_wall_ms),
        };
        limits.validate()?;
        Ok(limits)
    }

    /// Return the element-wise minimum of `self` and the limits derived from `budget`,
    /// preserving `self.max_stderr_bytes`.
    pub fn clamped_to_budget(&self, budget: &ResourceBudget) -> ImgResult<Self> {
        self.validate()?;
        let from_budget = Self::from_budget(budget)?;
        Ok(Self {
            max_request_bytes: self.max_request_bytes.min(from_budget.max_request_bytes),
            max_response_bytes: self.max_response_bytes.min(from_budget.max_response_bytes),
            max_metadata_bytes: self.max_metadata_bytes.min(from_budget.max_metadata_bytes),
            max_stderr_bytes: self.max_stderr_bytes,
            timeout: self.timeout.min(from_budget.timeout),
        })
    }

    /// Validate that all byte caps and the timeout are within legal non-zero bounds.
    pub fn validate(&self) -> ImgResult<()> {
        let u32_max = u64::from(u32::MAX);
        if self.max_request_bytes == 0 || self.max_request_bytes > u32_max {
            return Err(ImgError::malformed(
                "PluginLimits.max_request_bytes must be in 1..=u32::MAX",
                None,
            ));
        }
        if self.max_response_bytes == 0 || self.max_response_bytes > u32_max {
            return Err(ImgError::malformed(
                "PluginLimits.max_response_bytes must be in 1..=u32::MAX",
                None,
            ));
        }
        if self.max_metadata_bytes == 0 {
            return Err(ImgError::malformed(
                "PluginLimits.max_metadata_bytes must be > 0",
                None,
            ));
        }
        if self.max_stderr_bytes > MAX_STDERR_BYTES {
            return Err(ImgError::malformed_bounds(
                "PluginLimits.max_stderr_bytes exceeds MAX_STDERR_BYTES",
                None,
                MAX_STDERR_BYTES as u64,
                self.max_stderr_bytes as u64,
            ));
        }
        if self.timeout.is_zero() {
            return Err(ImgError::malformed(
                "PluginLimits.timeout must be > 0",
                None,
            ));
        }
        Ok(())
    }
}

/// Process-isolated Tier-2 [`CodecPlugin`] backed by a one-shot `LIPC` v1 subprocess.
///
/// [`CodecPlugin::probe`] evaluates [`PluginManifest::probe`] and any secondary probes attached
/// via [`Self::with_extra_probes`] in-process without spawning a child. Use [`Self::probe_ipc`]
/// when you explicitly want to exercise the plugin's `OP_PROBE` IPC handler.
///
/// Plugins must not leak inherited `stdin`/`stdout`/`stderr` descriptors to background
/// descendant processes; on timeout or error the host kills and reaps the direct child process
/// before joining its stdio helper threads.
#[derive(Debug, Clone)]
pub struct SubprocessCodecPlugin {
    manifest: PluginManifest,
    extra_probes: Vec<FormatProbe>,
    limits: PluginLimits,
}

impl SubprocessCodecPlugin {
    /// Construct a validated [`SubprocessCodecPlugin`].
    pub fn new(manifest: PluginManifest, limits: PluginLimits) -> ImgResult<Self> {
        manifest.validate()?;
        limits.validate()?;
        Ok(Self {
            manifest,
            extra_probes: Vec::new(),
            limits,
        })
    }

    /// Append validated secondary [`FormatProbe`] rules evaluated by [`CodecPlugin::probe`] for
    /// multi-signature formats (such as bare vs. ISOBMFF-containerized JPEG XL).
    ///
    /// Each secondary probe's magic window (`magic_offset + magic_bytes.len()`) must fit within
    /// [`PREFLIGHT_HEADER_WINDOW`] so [`ImgContext::decode_source`] can evaluate it on the initial
    /// header prefix without bypassing built-in streaming guards. Note that
    /// [`libimg_core::CodecRegistry::probe_bytes`] remains metadata-only and inspects only the
    /// primary [`PluginManifest::probe`].
    pub fn with_extra_probes<I>(mut self, probes: I) -> ImgResult<Self>
    where
        I: IntoIterator<Item = FormatProbe>,
    {
        for probe in probes {
            probe.validate()?;
            let magic_len = probe.magic_bytes.len() as u64;
            let magic_end = probe.magic_offset.checked_add(magic_len).ok_or_else(|| {
                ImgError::overflow(
                    "plugin_extra_probe_end",
                    Some(probe.magic_offset),
                    Some(magic_len),
                )
            })?;
            if magic_end > PREFLIGHT_HEADER_WINDOW as u64 {
                return Err(ImgError::malformed_bounds(
                    "plugin extra probe magic window exceeds PREFLIGHT_HEADER_WINDOW",
                    Some(probe.magic_offset),
                    PREFLIGHT_HEADER_WINDOW as u64,
                    magic_end,
                ));
            }
            self.extra_probes.push(probe);
        }
        Ok(self)
    }

    /// Borrow the validated [`PluginManifest`].
    #[inline]
    pub fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    /// Borrow any secondary [`FormatProbe`] rules attached via [`Self::with_extra_probes`].
    #[inline]
    pub fn extra_probes(&self) -> &[FormatProbe] {
        &self.extra_probes
    }

    /// Return the configured [`PluginLimits`] (before per-call [`ResourceBudget`] clamping).
    #[inline]
    pub const fn limits(&self) -> PluginLimits {
        self.limits
    }

    /// Return the [`CodecInfo`] descriptor corresponding to [`Self::manifest`].
    #[must_use]
    pub fn codec_info(&self) -> CodecInfo {
        self.manifest.to_codec_info()
    }

    /// Invoke the plugin's `OP_PROBE` handler over `LIPC` v1 under `budget`.
    pub fn probe_ipc(&self, head: &[u8], budget: &ResourceBudget) -> ImgResult<bool> {
        let effective = self.limits.clamped_to_budget(budget)?;
        budget.check_bytes_read(head.len() as u64)?;
        let max_resp = effective.max_response_bytes.min(MAX_ERROR_MESSAGE_BYTES);
        self.invoke(OP_PROBE, &[head], effective, max_resp, |stdout, len| {
            if len != 1 {
                return Err(ImgError::malformed_bounds(
                    "plugin IPC probe response must be 1 byte",
                    Some(PLUGIN_IPC_HEADER_LEN as u64),
                    1,
                    u64::from(len),
                ));
            }
            let mut flag = [0u8; 1];
            read_exact_io(stdout, &mut flag, "probe response")?;
            match flag[0] {
                0 => Ok(false),
                1 => Ok(true),
                other => Err(ImgError::malformed(
                    format!("invalid plugin IPC probe boolean byte {other}"),
                    Some(PLUGIN_IPC_HEADER_LEN as u64),
                )),
            }
        })
    }

    fn invoke<T, F>(
        &self,
        opcode: u8,
        payload_parts: &[&[u8]],
        limits: PluginLimits,
        max_response_bytes: u64,
        parse_ok: F,
    ) -> ImgResult<T>
    where
        T: Send,
        F: FnOnce(&mut ChildStdout, u32) -> ImgResult<T> + Send,
    {
        let mut total_len = 0u64;
        for part in payload_parts {
            total_len = total_len.checked_add(part.len() as u64).ok_or_else(|| {
                ImgError::overflow(
                    "plugin_ipc_request_len",
                    Some(total_len),
                    Some(part.len() as u64),
                )
            })?;
        }
        if total_len > limits.max_request_bytes {
            return Err(ImgError::BudgetExceeded {
                kind: BudgetKind::BytesRead,
                limit: limits.max_request_bytes,
                observed: total_len,
                offset: None,
                detail: Some(format!(
                    "plugin `{}` IPC request exceeds max_request_bytes",
                    self.manifest.id
                )),
            });
        }
        let payload_len = u32::try_from(total_len)
            .map_err(|_| ImgError::overflow("plugin_ipc_request_u32", Some(total_len), None))?;
        let header = encode_frame_header(opcode, payload_len);

        let started = Instant::now();
        let deadline = started
            .checked_add(limits.timeout)
            .unwrap_or_else(|| started + Duration::from_secs(3600));

        let mut child = Command::new(&self.manifest.executable)
            .args(&self.manifest.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| ImgError::IoError {
                io_kind: IoErrorKind::from(err.kind()),
                message: format!(
                    "failed to spawn plugin `{}` ({}): {err}",
                    self.manifest.id,
                    self.manifest.executable.display()
                ),
                offset: None,
            })?;

        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let plugin_id = self.manifest.id.as_str();

        // Keep `ChildGuard` inside `thread::scope` so it is always killed and reaped before
        // scoped stdio threads are joined (including on timeout, error, or panic).
        thread::scope(|scope| {
            let mut guard = ChildGuard::new(child);
            let (Some(mut stdin), Some(mut stdout), Some(stderr)) = (stdin, stdout, stderr) else {
                guard.kill_and_wait();
                return Err(ImgError::IoError {
                    io_kind: IoErrorKind::Other,
                    message: format!("plugin `{plugin_id}` missing piped stdio handles"),
                    offset: None,
                });
            };

            let writer = scope.spawn(move || -> Result<(), std::io::Error> {
                write_all_ignore_broken_pipe(&mut stdin, &header)?;
                for part in payload_parts {
                    write_all_ignore_broken_pipe(&mut stdin, part)?;
                }
                match stdin.flush() {
                    Ok(()) => Ok(()),
                    Err(err) if err.kind() == ErrorKind::BrokenPipe => Ok(()),
                    Err(err) => Err(err),
                }
            });

            let stderr_cap = limits.max_stderr_bytes;
            let stderr_handle = scope.spawn(move || drain_stderr_bounded(stderr, stderr_cap));

            let (tx, rx) = mpsc::channel();
            let _reader = scope.spawn(move || {
                let res = read_response_frame(&mut stdout, plugin_id, max_response_bytes, parse_ok);
                let _ = tx.send(res);
            });

            let remaining = deadline.saturating_duration_since(Instant::now());
            let response = match rx.recv_timeout(remaining) {
                Ok(res) => res,
                Err(RecvTimeoutError::Timeout) => {
                    guard.kill_and_wait();
                    return Err(timeout_error(plugin_id, limits.timeout, started.elapsed()));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    guard.kill_and_wait();
                    return Err(ImgError::IoError {
                        io_kind: IoErrorKind::Other,
                        message: format!("plugin `{plugin_id}` IPC reader terminated unexpectedly"),
                        offset: None,
                    });
                }
            };

            match response {
                Err(err) => {
                    guard.kill_and_wait();
                    let stderr_text = stderr_handle
                        .join()
                        .unwrap_or_else(|_| String::from("<stderr reader panicked>"));
                    Err(attach_stderr_if_io(err, &stderr_text))
                }
                Ok(value) => {
                    let status = match guard.wait_until(deadline) {
                        Ok(Some(status)) => status,
                        Ok(None) => {
                            guard.kill_and_wait();
                            return Err(timeout_error(
                                plugin_id,
                                limits.timeout,
                                started.elapsed(),
                            ));
                        }
                        Err(err) => {
                            guard.kill_and_wait();
                            return Err(err);
                        }
                    };
                    let stderr_text = stderr_handle
                        .join()
                        .unwrap_or_else(|_| String::from("<stderr reader panicked>"));
                    match writer.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(write_err)) => {
                            return Err(attach_stderr_if_io(
                                ImgError::IoError {
                                    io_kind: IoErrorKind::from(write_err.kind()),
                                    message: format!(
                                        "failed to write IPC request to plugin `{plugin_id}`: {write_err}"
                                    ),
                                    offset: None,
                                },
                                &stderr_text,
                            ));
                        }
                        Err(_) => {
                            return Err(attach_stderr_if_io(
                                ImgError::IoError {
                                    io_kind: IoErrorKind::Other,
                                    message: format!(
                                        "IPC writer thread panicked for plugin `{plugin_id}`"
                                    ),
                                    offset: None,
                                },
                                &stderr_text,
                            ));
                        }
                    }
                    if !status.success() {
                        return Err(attach_stderr_if_io(
                            ImgError::IoError {
                                io_kind: IoErrorKind::Other,
                                message: format!(
                                    "plugin `{plugin_id}` exited with non-zero status {status}"
                                ),
                                offset: None,
                            },
                            &stderr_text,
                        ));
                    }
                    Ok(value)
                }
            }
        })
    }
}

impl CodecPlugin for SubprocessCodecPlugin {
    fn capabilities(&self) -> libimg_codec::CodecCapabilities {
        libimg_codec::CodecCapabilities::from_decode_caps(
            self.manifest.can_decode,
            self.manifest.can_encode,
            &self.manifest.capabilities,
        )
    }

    fn probe(&self, head: &[u8]) -> bool {
        self.manifest.probe.matches(head) || self.extra_probes.iter().any(|p| p.matches(head))
    }

    fn preflight(&self, src: &[u8], budget: &ResourceBudget) -> ImgResult<PreflightReport> {
        if !self.manifest.can_decode {
            return Err(ImgError::unsupported(
                format!("plugin `{}` does not support decoding", self.manifest.id),
                None,
            ));
        }
        let effective = self.limits.clamped_to_budget(budget)?;
        if src.is_empty() {
            return Err(ImgError::malformed("empty input buffer", Some(0)));
        }
        budget.check_bytes_read(src.len() as u64)?;

        let budget_wire = encode_budget(budget, effective);
        let max_resp = effective
            .max_response_bytes
            .min(MAX_ERROR_MESSAGE_BYTES.max(PREFLIGHT_WIRE_LEN as u64));
        self.invoke(
            OP_PREFLIGHT,
            &[&budget_wire, src],
            effective,
            max_resp,
            |stdout, len| parse_preflight_response(stdout, len, budget, effective),
        )
    }

    fn decode(&self, src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
        if !self.manifest.can_decode {
            return Err(ImgError::unsupported(
                format!("plugin `{}` does not support decoding", self.manifest.id),
                None,
            ));
        }
        let effective = self.limits.clamped_to_budget(budget)?;
        if src.is_empty() {
            return Err(ImgError::malformed("empty input buffer", Some(0)));
        }
        budget.check_bytes_read(src.len() as u64)?;

        let budget_wire = encode_budget(budget, effective);
        let caps = self.manifest.capabilities;
        let src_len = src.len() as u64;
        self.invoke(
            OP_DECODE,
            &[&budget_wire, src],
            effective,
            effective.max_response_bytes,
            |stdout, len| parse_decode_response(stdout, len, src_len, caps, budget, effective),
        )
    }

    fn encode(&self, image: &DecodedImage, budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
        if !self.manifest.can_encode {
            return Err(ImgError::unsupported(
                format!("plugin `{}` does not support encoding", self.manifest.id),
                None,
            ));
        }
        let effective = self.limits.clamped_to_budget(budget)?;
        validate_plugin_image(image, budget)?;
        if image.gain_map.is_some() {
            return Err(ImgError::unsupported(
                "LIPC v1 does not transport attached gain-map payloads",
                None,
            ));
        }
        let icc = image.spec.color.icc_profile.as_deref().unwrap_or(&[]);
        let exif = image.spec.exif.as_deref().unwrap_or(&[]);
        let meta_len = (icc.len() as u64)
            .checked_add(exif.len() as u64)
            .ok_or_else(|| {
                ImgError::overflow(
                    "plugin_encode_metadata_bytes",
                    Some(icc.len() as u64),
                    Some(exif.len() as u64),
                )
            })?;
        check_plugin_metadata_cap(meta_len, effective.max_metadata_bytes, budget)?;

        let budget_wire = encode_budget(budget, effective);
        let img_header = encode_image_header(&image.spec, icc.len(), exif.len(), image.data.len())?;
        #[cfg(target_endian = "big")]
        let le_pixels = {
            let mut copy = image.data.clone();
            swap_samples_endian(&mut copy, image.spec.format.sample_type);
            copy
        };
        #[cfg(target_endian = "big")]
        let pixels: &[u8] = &le_pixels;
        #[cfg(target_endian = "little")]
        let pixels: &[u8] = &image.data;

        self.invoke(
            OP_ENCODE,
            &[&budget_wire, &img_header, icc, exif, pixels],
            effective,
            effective.max_response_bytes,
            |stdout, len| {
                let len_u64 = u64::from(len);
                budget.check_alloc_bytes(len_u64)?;
                let len_usize = usize::try_from(len_u64).map_err(|_| {
                    ImgError::overflow("plugin_encode_response_usize", Some(len_u64), None)
                })?;
                read_exact_incremental(stdout, len_usize)
            },
        )
    }
}

/// Configuration for registering the standalone Tier-2 `libimg-plugin-jxl` `LIPC` v1 plugin.
///
/// Never place secrets in `djxl` or `cjxl` paths; they are forwarded as `--djxl=<path>` and
/// `--cjxl=<path>` CLI arguments in [`PluginManifest::args`]. When omitted, `libimg-plugin-jxl`
/// falls back to `LIBIMG_JXL_DJXL` / `LIBIMG_JXL_CJXL` and then `djxl` / `cjxl` on `PATH`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JxlPluginOptions {
    /// Optional explicit path to the `djxl` decoder executable.
    pub djxl: Option<PathBuf>,
    /// Optional explicit path to the `cjxl` encoder executable.
    pub cjxl: Option<PathBuf>,
    /// When `true`, pass `--container` so `cjxl` emits an ISO BMFF `JXL ` container
    /// (`--container=1`) instead of its default output (bare codestream, or container when
    /// required by the codestream level).
    pub container: bool,
    /// Dispatch priority (higher wins; ties break lexicographically by codec ID).
    pub priority: i32,
    /// Whether the registered plugin advertises `preflight` and `decode`.
    pub can_decode: bool,
    /// Whether the registered plugin advertises `encode`.
    pub can_encode: bool,
}

impl Default for JxlPluginOptions {
    fn default() -> Self {
        Self {
            djxl: None,
            cjxl: None,
            container: false,
            priority: JXL_DEFAULT_PRIORITY,
            can_decode: true,
            can_encode: true,
        }
    }
}

/// Return `true` when `head` begins with either [`JXL_CODESTREAM_MAGIC`] (`0xFF 0x0A`) or
/// [`JXL_CONTAINER_MAGIC`] (the 12-byte ISO BMFF `JXL ` signature box).
#[inline]
#[must_use]
pub fn is_jxl_magic(head: &[u8]) -> bool {
    head.starts_with(&JXL_CODESTREAM_MAGIC) || head.starts_with(&JXL_CONTAINER_MAGIC)
}

/// Return the declarative [`FormatProbe`] for bare JPEG XL codestreams (`0xFF 0x0A` at offset 0).
#[must_use]
pub fn jxl_codestream_probe() -> FormatProbe {
    FormatProbe {
        format_id: JXL_CODEC_ID.to_owned(),
        mime_type: "image/jxl".to_owned(),
        extensions: vec!["jxl".to_owned()],
        magic_offset: 0,
        magic_bytes: JXL_CODESTREAM_MAGIC.to_vec(),
        magic_mask: None,
    }
}

/// Return the declarative [`FormatProbe`] for ISO BMFF JPEG XL containers (`JXL ` signature box
/// at offset 0).
#[must_use]
pub fn jxl_container_probe() -> FormatProbe {
    FormatProbe {
        format_id: JXL_CODEC_ID.to_owned(),
        mime_type: "image/jxl".to_owned(),
        extensions: vec!["jxl".to_owned()],
        magic_offset: 0,
        magic_bytes: JXL_CONTAINER_MAGIC.to_vec(),
        magic_mask: None,
    }
}

/// Build and validate a [`PluginManifest`] for the standalone `libimg-plugin-jxl` binary.
///
/// The manifest uses [`JXL_CODEC_ID`] (`"jxl"`), SPDX license `"MIT OR Apache-2.0"`, and
/// [`jxl_codestream_probe`] as its primary registry probe. Prefer [`jxl_subprocess_plugin`] or
/// [`register_jxl_plugin`] so [`jxl_container_probe`] is also attached for in-process dual-magic
/// routing of ISO BMFF `JXL ` containers.
pub fn jxl_plugin_manifest(
    executable: impl Into<PathBuf>,
    options: &JxlPluginOptions,
) -> ImgResult<PluginManifest> {
    let mut args = Vec::new();
    if let Some(ref djxl) = options.djxl {
        args.push(format_jxl_tool_arg("djxl", djxl)?);
    }
    if let Some(ref cjxl) = options.cjxl {
        args.push(format_jxl_tool_arg("cjxl", cjxl)?);
    }
    if options.container {
        args.push("--container".to_owned());
    }

    let manifest = PluginManifest {
        id: JXL_CODEC_ID.to_owned(),
        display_name: "JPEG XL (Tier-2 LIPC Plugin)".to_owned(),
        version: "0.1.0".to_owned(),
        license: "MIT OR Apache-2.0".to_owned(),
        executable: executable.into(),
        args,
        probe: jxl_codestream_probe(),
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierCMinusMultiPass,
            supports_roi: false,
            supports_streaming: false,
            max_bit_depth: 32,
            early_abort_scanline: false,
            ..DecodeCapabilities::default()
        },
        can_decode: options.can_decode,
        can_encode: options.can_encode,
        priority: options.priority,
    };
    manifest.validate()?;
    Ok(manifest)
}

fn format_jxl_tool_arg(flag: &str, path: &Path) -> ImgResult<String> {
    if path.as_os_str().is_empty() {
        return Err(ImgError::malformed(
            format!("JXL plugin {flag} path cannot be empty"),
            None,
        ));
    }
    let Some(text) = path.to_str() else {
        return Err(ImgError::malformed(
            format!("JXL plugin {flag} path must be valid UTF-8"),
            None,
        ));
    };
    if text.contains('\0') {
        return Err(ImgError::malformed(
            format!("JXL plugin {flag} path cannot contain NUL bytes"),
            None,
        ));
    }
    Ok(format!("--{flag}={text}"))
}

/// Construct a validated [`SubprocessCodecPlugin`] for `libimg-plugin-jxl` that matches both bare
/// `0xFF 0x0A` codestreams and ISO BMFF `JXL ` containers in-process without spawning a child.
pub fn jxl_subprocess_plugin(
    executable: impl Into<PathBuf>,
    limits: PluginLimits,
    options: &JxlPluginOptions,
) -> ImgResult<SubprocessCodecPlugin> {
    let manifest = jxl_plugin_manifest(executable, options)?;
    SubprocessCodecPlugin::new(manifest, limits)?.with_extra_probes([jxl_container_probe()])
}

/// Construct and register the Tier-2 `libimg-plugin-jxl` plugin on `ctx` under [`JXL_CODEC_ID`]
/// (`"jxl"`), routing both bare `0xFF 0x0A` codestreams and ISO BMFF `JXL ` containers through
/// [`ImgContext::probe`], [`ImgContext::probe_source`], [`ImgContext::decode_bytes`],
/// [`ImgContext::decode_source`], [`ImgContext::open`], [`ImgContext::decode_bytes_as_id`], and
/// [`ImgContext::encode_bytes_as_id`].
///
/// When the built-in clean-room `jxl` feature (Modular + lossy VarDCT/XYB + `want_icc`) is
/// enabled, this replaces the `CodecOrigin::Builtin` `"jxl"` entry so the Tier-2 plugin handles
/// remaining single-frame JPEG XL modes (including float, patches/splines/noise, and custom
/// dequant frames; animated JXL is rejected pre-spawn); call
/// `ctx.unregister_codec(JXL_CODEC_ID)` first if a non-builtin entry named
/// `"jxl"` (for example a probe-only data-config descriptor or another plugin) is already
/// registered.
pub fn register_jxl_plugin(
    ctx: &mut ImgContext,
    executable: impl Into<PathBuf>,
    limits: PluginLimits,
    options: &JxlPluginOptions,
) -> ImgResult<Arc<SubprocessCodecPlugin>> {
    let plugin = Arc::new(jxl_subprocess_plugin(executable, limits, options)?);
    #[cfg(feature = "jxl")]
    let replaced_builtin = if ctx
        .codecs()
        .get(JXL_CODEC_ID)
        .is_some_and(|info| info.origin == CodecOrigin::Builtin)
    {
        ctx.unregister_codec(JXL_CODEC_ID)
    } else {
        None
    };
    let reg_result = ctx.register_codec_plugin(plugin.codec_info(), plugin.clone());
    #[cfg(feature = "jxl")]
    if reg_result.is_err()
        && let Some(prev) = replaced_builtin
    {
        let _ = ctx.codecs_mut().register(prev);
    }
    reg_result?;
    Ok(plugin)
}

/// RAII guard that kills and reaps a spawned child process on drop so no orphan or zombie
/// survives timeouts, malformed frames, or panics.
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

    fn wait_until(&mut self, deadline: Instant) -> ImgResult<Option<ExitStatus>> {
        loop {
            let Some(child) = self.child.as_mut() else {
                return Ok(None);
            };
            match child.try_wait() {
                Ok(Some(status)) => {
                    self.child = None;
                    return Ok(Some(status));
                }
                Ok(None) => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Ok(None);
                    }
                    thread::sleep(remaining.min(EXIT_POLL_INTERVAL));
                }
                Err(err) => {
                    return Err(ImgError::IoError {
                        io_kind: IoErrorKind::from(err.kind()),
                        message: format!("failed to wait on plugin subprocess: {err}"),
                        offset: None,
                    });
                }
            }
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.kill_and_wait();
    }
}

fn timeout_error(plugin_id: &str, limit: Duration, elapsed: Duration) -> ImgError {
    let limit_ms = u64::try_from(limit.as_millis()).unwrap_or(u64::MAX).max(1);
    let elapsed_ms = u64::try_from(elapsed.as_millis())
        .unwrap_or(u64::MAX)
        .max(limit_ms.saturating_add(1));
    ImgError::BudgetExceeded {
        kind: BudgetKind::WallMs,
        limit: limit_ms,
        observed: elapsed_ms,
        offset: None,
        detail: Some(format!(
            "plugin `{plugin_id}` exceeded wall-clock timeout and was terminated"
        )),
    }
}

fn write_all_ignore_broken_pipe<W: Write>(
    writer: &mut W,
    buf: &[u8],
) -> Result<(), std::io::Error> {
    match writer.write_all(buf) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == ErrorKind::BrokenPipe => Ok(()),
        Err(err) => Err(err),
    }
}

fn drain_stderr_bounded(mut stderr: ChildStderr, cap: usize) -> String {
    let mut captured = Vec::new();
    let mut scratch = [0u8; STDERR_READ_CHUNK];
    loop {
        match stderr.read(&mut scratch) {
            Ok(0) => break,
            Ok(n) => {
                let room = cap.saturating_sub(captured.len());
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

fn attach_stderr_if_io(err: ImgError, stderr: &str) -> ImgError {
    if stderr.is_empty() {
        return err;
    }
    match err {
        ImgError::IoError {
            io_kind,
            message,
            offset,
        } => ImgError::IoError {
            io_kind,
            message: format!("{message} (stderr: {stderr})"),
            offset,
        },
        other => other,
    }
}

fn encode_frame_header(kind: u8, payload_len: u32) -> [u8; PLUGIN_IPC_HEADER_LEN] {
    let mut hdr = [0u8; PLUGIN_IPC_HEADER_LEN];
    hdr[0..4].copy_from_slice(&PLUGIN_IPC_MAGIC);
    hdr[4..6].copy_from_slice(&PLUGIN_IPC_VERSION.to_le_bytes());
    hdr[6] = kind;
    hdr[7] = 0;
    hdr[8..12].copy_from_slice(&payload_len.to_le_bytes());
    hdr
}

fn encode_budget(budget: &ResourceBudget, limits: PluginLimits) -> [u8; BUDGET_WIRE_LEN] {
    let mut out = [0u8; BUDGET_WIRE_LEN];
    let wall_ms = u64::try_from(limits.timeout.as_millis())
        .unwrap_or(u64::MAX)
        .max(1);
    out[0..4].copy_from_slice(&budget.max_width.to_le_bytes());
    out[4..8].copy_from_slice(&budget.max_height.to_le_bytes());
    out[8..16].copy_from_slice(&budget.max_pixels.to_le_bytes());
    out[16..24].copy_from_slice(&limits.max_response_bytes.to_le_bytes());
    out[24..32].copy_from_slice(&limits.max_metadata_bytes.to_le_bytes());
    out[32..36].copy_from_slice(&budget.max_frames.to_le_bytes());
    out[36..40].copy_from_slice(&budget.max_scans.to_le_bytes());
    out[40..44].copy_from_slice(&budget.max_decompressed_ratio.to_le_bytes());
    out[44..52].copy_from_slice(&wall_ms.to_le_bytes());
    out
}

fn read_exact_io<R: Read>(reader: &mut R, buf: &mut [u8], label: &str) -> ImgResult<()> {
    reader.read_exact(buf).map_err(|err| ImgError::IoError {
        io_kind: IoErrorKind::from(err.kind()),
        message: format!("failed to read plugin IPC {label}: {err}"),
        offset: None,
    })
}

/// Read `len` bytes incrementally so a lying `payload_len` followed by EOF or hang allocates at
/// most `64 KiB` initially, while bounding reallocations on large legitimate payloads and never
/// reserving past `len`.
fn read_exact_incremental<R: Read>(reader: &mut R, len: usize) -> ImgResult<Vec<u8>> {
    let mut out = Vec::new();
    let mut remaining = len;
    while remaining > 0 {
        let step = remaining.min(IPC_READ_CHUNK);
        if out.capacity() - out.len() < step {
            let grow = out.len().clamp(step, IPC_MAX_GROW_STEP).min(remaining);
            out.try_reserve_exact(grow).map_err(|_| ImgError::IoError {
                io_kind: IoErrorKind::OutOfMemory,
                message: format!("failed to reserve {grow} bytes for plugin IPC payload"),
                offset: Some(out.len() as u64),
            })?;
        }
        let start = out.len();
        out.resize(start + step, 0);
        reader
            .read_exact(&mut out[start..])
            .map_err(|err| ImgError::IoError {
                io_kind: IoErrorKind::from(err.kind()),
                message: format!("failed to read plugin IPC payload: {err}"),
                offset: Some(start as u64),
            })?;
        remaining -= step;
    }
    Ok(out)
}

fn ensure_eof<R: Read>(reader: &mut R) -> ImgResult<()> {
    let mut extra = [0u8; 1];
    loop {
        match reader.read(&mut extra) {
            Ok(0) => return Ok(()),
            Ok(_) => {
                return Err(ImgError::malformed(
                    "unexpected trailing bytes after plugin IPC response frame",
                    None,
                ));
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(ImgError::IoError {
                    io_kind: IoErrorKind::from(err.kind()),
                    message: format!("failed to verify plugin IPC response EOF: {err}"),
                    offset: None,
                });
            }
        }
    }
}

fn read_response_frame<T, F>(
    stdout: &mut ChildStdout,
    plugin_id: &str,
    max_response_bytes: u64,
    parse_ok: F,
) -> ImgResult<T>
where
    F: FnOnce(&mut ChildStdout, u32) -> ImgResult<T>,
{
    let mut hdr = [0u8; PLUGIN_IPC_HEADER_LEN];
    read_exact_io(stdout, &mut hdr, "frame header")?;
    if hdr[0..4] != PLUGIN_IPC_MAGIC {
        return Err(ImgError::malformed(
            format!("plugin `{plugin_id}` returned invalid LIPC frame magic"),
            Some(0),
        ));
    }
    let version = u16::from_le_bytes([hdr[4], hdr[5]]);
    if version != PLUGIN_IPC_VERSION {
        return Err(ImgError::unsupported(
            format!(
                "plugin `{plugin_id}` returned unsupported LIPC version {version} (expected {PLUGIN_IPC_VERSION})"
            ),
            Some(4),
        ));
    }
    let status = hdr[6];
    let flags = hdr[7];
    if flags != 0 {
        return Err(ImgError::malformed(
            format!("plugin `{plugin_id}` set reserved LIPC frame flags 0x{flags:02x}"),
            Some(7),
        ));
    }
    let payload_len = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    let payload_u64 = u64::from(payload_len);
    if payload_u64 > max_response_bytes {
        return Err(ImgError::budget_exceeded_at(
            BudgetKind::LiveBytes,
            max_response_bytes,
            payload_u64,
            8,
            format!("plugin `{plugin_id}` IPC response frame exceeds max_response_bytes"),
        ));
    }

    match status {
        STATUS_OK => {
            let value = parse_ok(stdout, payload_len)?;
            ensure_eof(stdout)?;
            Ok(value)
        }
        STATUS_ERR_MALFORMED
        | STATUS_ERR_UNSUPPORTED
        | STATUS_ERR_BUDGET_EXCEEDED
        | STATUS_ERR_IO => {
            if payload_u64 > MAX_ERROR_MESSAGE_BYTES {
                return Err(ImgError::budget_exceeded_at(
                    BudgetKind::LiveBytes,
                    MAX_ERROR_MESSAGE_BYTES,
                    payload_u64,
                    8,
                    format!("plugin `{plugin_id}` IPC error payload exceeds cap"),
                ));
            }
            let raw = read_exact_incremental(stdout, payload_len as usize)?;
            ensure_eof(stdout)?;
            let msg = String::from_utf8_lossy(&raw).into_owned();
            let detail = if msg.is_empty() {
                format!("plugin `{plugin_id}` reported error status {status}")
            } else {
                format!("plugin `{plugin_id}`: {msg}")
            };
            Err(match status {
                STATUS_ERR_MALFORMED => ImgError::malformed(detail, None),
                STATUS_ERR_UNSUPPORTED => ImgError::unsupported(detail, None),
                STATUS_ERR_BUDGET_EXCEEDED => ImgError::BudgetExceeded {
                    kind: BudgetKind::LiveBytes,
                    limit: max_response_bytes,
                    observed: max_response_bytes.saturating_add(1),
                    offset: None,
                    detail: Some(detail),
                },
                _ => ImgError::IoError {
                    io_kind: IoErrorKind::Other,
                    message: detail,
                    offset: None,
                },
            })
        }
        other => Err(ImgError::malformed(
            format!("plugin `{plugin_id}` returned unknown LIPC status byte {other}"),
            Some(6),
        )),
    }
}

fn check_plugin_metadata_cap(
    meta_bytes: u64,
    plugin_cap: u64,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if meta_bytes > plugin_cap {
        return Err(ImgError::budget_exceeded(
            BudgetKind::MetadataBytes,
            plugin_cap,
            meta_bytes,
        ));
    }
    if meta_bytes > 0 {
        budget.check_metadata_bytes(meta_bytes)?;
    }
    Ok(())
}

fn parse_preflight_response<R: Read>(
    reader: &mut R,
    payload_len: u32,
    budget: &ResourceBudget,
    limits: PluginLimits,
) -> ImgResult<PreflightReport> {
    if payload_len as usize != PREFLIGHT_WIRE_LEN {
        return Err(ImgError::malformed_bounds(
            "plugin IPC preflight response length mismatch",
            Some(PLUGIN_IPC_HEADER_LEN as u64),
            PREFLIGHT_WIRE_LEN as u64,
            u64::from(payload_len),
        ));
    }
    let mut buf = [0u8; PREFLIGHT_WIRE_LEN];
    read_exact_io(reader, &mut buf, "preflight payload")?;

    let has_dims = decode_bool_byte(buf[0], "preflight.has_dims")?;
    let orientation = decode_orientation(buf[1])?;
    let has_gain_map = decode_bool_byte(buf[2], "preflight.has_gain_map")?;
    let container = decode_container_kind(buf[3])?;
    let raw_w = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let raw_h = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
    let (width, height) = if has_dims {
        (Some(raw_w), Some(raw_h))
    } else if raw_w == 0 && raw_h == 0 {
        (None, None)
    } else {
        return Err(ImgError::malformed(
            "plugin IPC preflight has_dims=0 requires zero width and height",
            None,
        ));
    };
    let frames = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
    let progressive_scans = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
    let estimated_live_bytes = u64::from_le_bytes([
        buf[20], buf[21], buf[22], buf[23], buf[24], buf[25], buf[26], buf[27],
    ]);
    let metadata_bytes = u64::from_le_bytes([
        buf[28], buf[29], buf[30], buf[31], buf[32], buf[33], buf[34], buf[35],
    ]);
    let chunks_or_boxes_inspected = u64::from_le_bytes([
        buf[36], buf[37], buf[38], buf[39], buf[40], buf[41], buf[42], buf[43],
    ]);

    check_plugin_metadata_cap(metadata_bytes, limits.max_metadata_bytes, budget)?;
    let report = PreflightReport {
        container,
        width,
        height,
        estimated_live_bytes,
        frames,
        progressive_scans,
        metadata_bytes,
        chunks_or_boxes_inspected,
        orientation,
        has_gain_map,
    };
    validate_plugin_preflight(&report, budget)?;
    Ok(report)
}

fn parse_decode_response<R: Read>(
    reader: &mut R,
    payload_len: u32,
    src_len: u64,
    capabilities: DecodeCapabilities,
    budget: &ResourceBudget,
    limits: PluginLimits,
) -> ImgResult<DecodedImage> {
    if (payload_len as usize) < IMAGE_HEADER_LEN {
        return Err(ImgError::malformed_bounds(
            "plugin IPC decode response shorter than image header",
            Some(PLUGIN_IPC_HEADER_LEN as u64),
            IMAGE_HEADER_LEN as u64,
            u64::from(payload_len),
        ));
    }
    let mut hdr = [0u8; IMAGE_HEADER_LEN];
    read_exact_io(reader, &mut hdr, "decode image header")?;
    let (mut spec, icc_len, exif_len, pixel_len) = decode_image_header(&hdr)?;

    let icc_u64 = u64::from(icc_len);
    let exif_u64 = u64::from(exif_len);
    let pixel_u64 = u64::from(pixel_len);
    let meta_u64 = icc_u64
        .checked_add(exif_u64)
        .ok_or_else(|| ImgError::overflow("plugin_ipc_meta_len", Some(icc_u64), Some(exif_u64)))?;
    let expected_payload = (IMAGE_HEADER_LEN as u64)
        .checked_add(meta_u64)
        .and_then(|s| s.checked_add(pixel_u64))
        .ok_or_else(|| {
            ImgError::overflow("plugin_ipc_decode_payload", Some(meta_u64), Some(pixel_u64))
        })?;
    if expected_payload != u64::from(payload_len) {
        return Err(ImgError::malformed_bounds(
            "plugin IPC decode payload length does not match header section lengths",
            Some(PLUGIN_IPC_HEADER_LEN as u64),
            expected_payload,
            u64::from(payload_len),
        ));
    }

    // Enforce every spec, metadata, live-byte, and decompression-ratio bound BEFORE allocating
    // or reading ICC, EXIF, or pixel bytes from the child pipe.
    budget.check_spec(&spec)?;
    let expected_pixels = spec.buffer_bytes_u64()?;
    if pixel_u64 != expected_pixels {
        return Err(ImgError::malformed_bounds(
            "plugin IPC decode pixel_len does not match ImageSpec buffer_bytes",
            Some((PLUGIN_IPC_HEADER_LEN + 32) as u64),
            expected_pixels,
            pixel_u64,
        ));
    }
    check_plugin_metadata_cap(meta_u64, limits.max_metadata_bytes, budget)?;
    let total_live = pixel_u64.checked_add(meta_u64).ok_or_else(|| {
        ImgError::overflow("plugin_ipc_total_live", Some(pixel_u64), Some(meta_u64))
    })?;
    budget.check_alloc_bytes(total_live)?;
    budget.check_decompressed_ratio(src_len, pixel_u64)?;

    if icc_len > 0 {
        let icc = read_exact_incremental(reader, icc_len as usize)?;
        spec.color.icc_profile = Some(Arc::from(icc));
    }
    if exif_len > 0 {
        let exif = read_exact_incremental(reader, exif_len as usize)?;
        spec.exif = Some(Arc::from(exif));
    }
    let pixels = read_exact_incremental(reader, pixel_len as usize)?;
    #[cfg(target_endian = "big")]
    let pixels = {
        let mut swapped = pixels;
        swap_samples_endian(&mut swapped, spec.format.sample_type);
        swapped
    };

    let image = DecodedImage::new(spec, capabilities, pixels)?;
    validate_plugin_image(&image, budget)?;
    Ok(image)
}

fn encode_image_header(
    spec: &ImageSpec,
    icc_len: usize,
    exif_len: usize,
    pixel_len: usize,
) -> ImgResult<[u8; IMAGE_HEADER_LEN]> {
    let layout = match spec.format.layout {
        ChannelLayout::Gray => 0,
        ChannelLayout::GrayAlpha => 1,
        ChannelLayout::Rgb => 2,
        ChannelLayout::Rgba => 3,
        ChannelLayout::Bgr => 4,
        ChannelLayout::Bgra => 5,
        ChannelLayout::Cmyk => 6,
        ChannelLayout::YCbCr => 7,
        ChannelLayout::Cfa { .. } | ChannelLayout::Custom { .. } => {
            return Err(ImgError::unsupported(
                format!(
                    "LIPC v1 does not support channel layout {:?}",
                    spec.format.layout
                ),
                None,
            ));
        }
    };
    let sample_type = match spec.format.sample_type {
        SampleType::U8 => 0,
        SampleType::U16 => 1,
        SampleType::F16 => 2,
        SampleType::F32 => 3,
    };
    let (primaries, primaries_custom) = match spec.color.primaries {
        Primaries::Unspecified => (0, 0),
        Primaries::Srgb => (1, 0),
        Primaries::DisplayP3 => (2, 0),
        Primaries::Rec2020 => (3, 0),
        Primaries::AdobeRgb => (4, 0),
        Primaries::ProPhotoRgb => (5, 0),
        Primaries::Xyz => (6, 0),
        Primaries::Custom(code) => (7, code),
    };
    let (transfer, transfer_custom) = match spec.color.transfer {
        TransferFn::Unspecified => (0, 0),
        TransferFn::Srgb => (1, 0),
        TransferFn::Linear => (2, 0),
        TransferFn::Pq => (3, 0),
        TransferFn::Hlg => (4, 0),
        TransferFn::Gamma22 => (5, 0),
        TransferFn::Gamma24 => (6, 0),
        TransferFn::Custom(code) => (7, code),
    };
    let alpha = match spec.color.alpha {
        AlphaMode::Straight => 0,
        AlphaMode::Premultiplied => 1,
        AlphaMode::Opaque => 2,
    };
    let icc_u32 = u32::try_from(icc_len)
        .map_err(|_| ImgError::overflow("plugin_ipc_icc_u32", Some(icc_len as u64), None))?;
    let exif_u32 = u32::try_from(exif_len)
        .map_err(|_| ImgError::overflow("plugin_ipc_exif_u32", Some(exif_len as u64), None))?;
    let pixel_u32 = u32::try_from(pixel_len)
        .map_err(|_| ImgError::overflow("plugin_ipc_pixel_u32", Some(pixel_len as u64), None))?;

    let mut hdr = [0u8; IMAGE_HEADER_LEN];
    hdr[0..4].copy_from_slice(&spec.width.to_le_bytes());
    hdr[4..8].copy_from_slice(&spec.height.to_le_bytes());
    hdr[8] = layout;
    hdr[9] = sample_type;
    hdr[10] = spec.format.bit_depth.bits();
    hdr[11] = u8::from(spec.format.is_planar);
    hdr[12] = primaries;
    hdr[13] = primaries_custom;
    hdr[14] = transfer;
    hdr[15] = transfer_custom;
    hdr[16] = alpha;
    hdr[17] = spec.orientation.map_or(0, |o| o.to_exif() as u8);
    hdr[18] = u8::from(spec.has_gain_map);
    hdr[19] = 0;
    hdr[20..24].copy_from_slice(&spec.frame_count.to_le_bytes());
    hdr[24..28].copy_from_slice(&icc_u32.to_le_bytes());
    hdr[28..32].copy_from_slice(&exif_u32.to_le_bytes());
    hdr[32..36].copy_from_slice(&pixel_u32.to_le_bytes());
    Ok(hdr)
}

fn decode_image_header(hdr: &[u8; IMAGE_HEADER_LEN]) -> ImgResult<(ImageSpec, u32, u32, u32)> {
    let width = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let height = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    let layout = match hdr[8] {
        0 => ChannelLayout::Gray,
        1 => ChannelLayout::GrayAlpha,
        2 => ChannelLayout::Rgb,
        3 => ChannelLayout::Rgba,
        4 => ChannelLayout::Bgr,
        5 => ChannelLayout::Bgra,
        6 => ChannelLayout::Cmyk,
        7 => ChannelLayout::YCbCr,
        other => {
            return Err(ImgError::malformed(
                format!("invalid LIPC channel layout byte {other}"),
                Some(8),
            ));
        }
    };
    let sample_type = match hdr[9] {
        0 => SampleType::U8,
        1 => SampleType::U16,
        2 => SampleType::F16,
        3 => SampleType::F32,
        other => {
            return Err(ImgError::malformed(
                format!("invalid LIPC sample type byte {other}"),
                Some(9),
            ));
        }
    };
    let bit_depth = BitDepth::new(hdr[10])?;
    let is_planar = decode_bool_byte(hdr[11], "image.is_planar")?;
    let primaries = match (hdr[12], hdr[13]) {
        (0, 0) => Primaries::Unspecified,
        (1, 0) => Primaries::Srgb,
        (2, 0) => Primaries::DisplayP3,
        (3, 0) => Primaries::Rec2020,
        (4, 0) => Primaries::AdobeRgb,
        (5, 0) => Primaries::ProPhotoRgb,
        (6, 0) => Primaries::Xyz,
        (7, code) => Primaries::Custom(code),
        (tag, ext) => {
            return Err(ImgError::malformed(
                format!("invalid LIPC primaries pair ({tag}, {ext})"),
                Some(12),
            ));
        }
    };
    let transfer = match (hdr[14], hdr[15]) {
        (0, 0) => TransferFn::Unspecified,
        (1, 0) => TransferFn::Srgb,
        (2, 0) => TransferFn::Linear,
        (3, 0) => TransferFn::Pq,
        (4, 0) => TransferFn::Hlg,
        (5, 0) => TransferFn::Gamma22,
        (6, 0) => TransferFn::Gamma24,
        (7, code) => TransferFn::Custom(code),
        (tag, ext) => {
            return Err(ImgError::malformed(
                format!("invalid LIPC transfer pair ({tag}, {ext})"),
                Some(14),
            ));
        }
    };
    let alpha = match hdr[16] {
        0 => AlphaMode::Straight,
        1 => AlphaMode::Premultiplied,
        2 => AlphaMode::Opaque,
        other => {
            return Err(ImgError::malformed(
                format!("invalid LIPC alpha mode byte {other}"),
                Some(16),
            ));
        }
    };
    let orientation = decode_orientation(hdr[17])?;
    let has_gain_map = decode_bool_byte(hdr[18], "image.has_gain_map")?;
    if hdr[19] != 0 {
        return Err(ImgError::malformed(
            format!("non-zero reserved LIPC image header byte 0x{:02x}", hdr[19]),
            Some(19),
        ));
    }
    let frame_count = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
    let icc_len = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
    let exif_len = u32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]);
    let pixel_len = u32::from_le_bytes([hdr[32], hdr[33], hdr[34], hdr[35]]);

    let format = PixelFormat::new(layout, sample_type, bit_depth, is_planar)?;
    let mut spec = ImageSpec::new(width, height, format)?;
    let cicp = (primaries == Primaries::Srgb && transfer == TransferFn::Srgb).then_some(Cicp::SRGB);
    spec.color = ColorInfo {
        primaries,
        transfer,
        alpha,
        cicp,
        icc_profile: None,
    };
    spec.frame_count = frame_count;
    spec.orientation = orientation;
    spec.has_gain_map = has_gain_map;
    Ok((spec, icc_len, exif_len, pixel_len))
}

fn decode_bool_byte(byte: u8, field: &str) -> ImgResult<bool> {
    match byte {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(ImgError::malformed(
            format!("invalid LIPC boolean byte {other} for {field}"),
            None,
        )),
    }
}

fn decode_orientation(byte: u8) -> ImgResult<Option<Orientation>> {
    if byte == 0 {
        return Ok(None);
    }
    Orientation::from_exif(u16::from(byte))
        .map(Some)
        .ok_or_else(|| ImgError::malformed(format!("invalid LIPC orientation byte {byte}"), None))
}

fn decode_container_kind(byte: u8) -> ImgResult<ContainerKind> {
    Ok(match byte {
        0 => ContainerKind::Unknown,
        1 => ContainerKind::Png,
        2 => ContainerKind::Jpeg,
        3 => ContainerKind::Tiff,
        4 => ContainerKind::Gif,
        5 => ContainerKind::Webp,
        6 => ContainerKind::Isobmff,
        7 => ContainerKind::OpenExr,
        8 => ContainerKind::Jxl,
        9 => ContainerKind::Pnm,
        10 => ContainerKind::Qoi,
        11 => ContainerKind::Bmp,
        12 => ContainerKind::Tga,
        13 => ContainerKind::Hdr,
        14 => ContainerKind::Ico,
        15 => ContainerKind::Farbfeld,
        16 => ContainerKind::Dds,
        17 => ContainerKind::Psd,
        18 => ContainerKind::Raw,
        other => {
            return Err(ImgError::malformed(
                format!("invalid LIPC container kind byte {other}"),
                None,
            ));
        }
    })
}

#[cfg(target_endian = "big")]
fn swap_samples_endian(bytes: &mut [u8], sample_type: SampleType) {
    match sample_type.byte_size() {
        2 => {
            for chunk in bytes.as_chunks_mut::<2>().0 {
                chunk.swap(0, 1);
            }
        }
        4 => {
            for chunk in bytes.as_chunks_mut::<4>().0 {
                chunk.reverse();
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spdx_validation_accepts_valid_and_rejects_invalid() {
        for valid in [
            "MIT",
            "Apache-2.0",
            "MIT OR Apache-2.0",
            "(MIT OR Apache-2.0) AND BSD-3-Clause",
            "Apache-2.0 WITH LLVM-exception",
            "MPL-2.0+",
            "LicenseRef-Custom-1.0",
            "DocumentRef-ext:LicenseRef-Vendor",
        ] {
            assert!(
                validate_spdx_expression(valid).is_ok(),
                "expected valid SPDX: {valid}"
            );
        }
        for invalid in [
            "",
            "   ",
            " MIT",
            "MIT ",
            "NONE",
            "NOASSERTION",
            "none",
            "MIT or Apache-2.0",
            "MIT OR",
            "OR MIT",
            "MIT AND AND BSD-3-Clause",
            "MIT Apache-2.0",
            "()",
            "(MIT",
            "MIT)",
            "MIT WITH",
            "MIT WITH LLVM-exception+",
            "(MIT) WITH LLVM-exception",
            "MIT++",
            "---",
            "MIT/Apache-2.0",
            "BadRef:LicenseRef-X",
        ] {
            assert!(
                validate_spdx_expression(invalid).is_err(),
                "expected invalid SPDX: {invalid:?}"
            );
        }
    }

    #[test]
    fn incremental_read_rejects_truncated_large_claim_without_eager_alloc() {
        let mut empty = std::io::Cursor::new([1u8, 2, 3]);
        let err = read_exact_incremental(&mut empty, 256 * 1024 * 1024).unwrap_err();
        assert!(matches!(
            err,
            ImgError::IoError {
                io_kind: IoErrorKind::UnexpectedEof,
                ..
            }
        ));
    }

    #[cfg(unix)]
    #[test]
    fn child_guard_kills_and_reaps_on_drop() {
        let mut child = Command::new("sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sleep");
        let mut stdout = child.stdout.take().expect("stdout");
        {
            let _guard = ChildGuard::new(child);
        }
        // Once killed and reaped, the child's stdout write end is closed (immediate EOF).
        let mut buf = [0u8; 1];
        assert_eq!(stdout.read(&mut buf).expect("read eof"), 0);
    }
}
