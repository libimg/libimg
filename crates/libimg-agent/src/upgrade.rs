//! Self-upgrade (`--release`, `--head`, `--version`, `--check`, `--status`,
//! `--rollback`, `--dry-run`) and install receipt management for the `img` CLI.

use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use chrono::Utc;
use libimg_agent::{AgentError, AgentResult};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tempfile::{NamedTempFile, TempDir};
use ureq::Agent;
use ureq::config::RedirectAuthHeaders;
use ureq::http::Uri;

use crate::human::{Style, sanitize};
use crate::{CLI_VERSION, CliFormat, OutputMode, UpgradeArgs, emit_report};

const DEFAULT_RELEASE_BASE_URL: &str = "https://github.com/libimg/libimg/releases";
const DEFAULT_GITHUB_API_LATEST_URL: &str =
    "https://api.github.com/repos/libimg/libimg/releases/latest";
const DEFAULT_GIT_URL: &str = "https://github.com/libimg/libimg.git";
const ENV_RELEASE_BASE_URL: &str = "LIBIMG_RELEASE_BASE_URL";
const ENV_GIT_URL: &str = "LIBIMG_GIT_URL";
const ENV_RELEASE_VERSION: &str = "LIBIMG_RELEASE_VERSION";
const INSTALL_RECEIPT_SCHEMA_VERSION: u32 = 1;
const MAX_ARCHIVE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_META_BYTES: usize = 256 * 1024;
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const HTTP_GLOBAL_TIMEOUT: Duration = Duration::from_secs(120);

#[cfg(windows)]
const BIN_NAME: &str = "img.exe";
#[cfg(not(windows))]
const BIN_NAME: &str = "img";

#[cfg(windows)]
const LKG_BACKUP_NAME: &str = ".img.lkg.exe";
#[cfg(not(windows))]
const LKG_BACKUP_NAME: &str = ".img.lkg";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum InstallChannel {
    Release,
    Head,
}

impl InstallChannel {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Release => "release",
            Self::Head => "head",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum UpgradeAction {
    Upgrade,
    Rollback,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct InstallReceipt {
    schema_version: u32,
    channel: InstallChannel,
    version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    commit: Option<String>,
    install_dir: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    src_dir: Option<PathBuf>,
    updated_at: String,
}

#[derive(Debug, Clone, Serialize)]
struct UpgradeCheckReport {
    ok: bool,
    channel: InstallChannel,
    available: bool,
    current_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    current_commit: Option<String>,
    target_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    target_commit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    target_triple: Option<&'static str>,
    source: String,
}

#[derive(Debug, Clone, Serialize)]
struct UpgradeStatusReport {
    ok: bool,
    current_version: String,
    binary_path: PathBuf,
    binary_exists: bool,
    install_dir: PathBuf,
    lkg_path: PathBuf,
    lkg_exists: bool,
    receipt_path: PathBuf,
    active_channel: InstallChannel,
    src_dir: PathBuf,
    src_exists: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    receipt: Option<InstallReceipt>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct UpgradeActionReport {
    ok: bool,
    action: UpgradeAction,
    channel: InstallChannel,
    changed: bool,
    dry_run: bool,
    current_version: String,
    target_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    commit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
    binary_path: PathBuf,
    lkg_path: PathBuf,
    receipt_path: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    src_dir: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_url: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    warnings: Vec<String>,
}

struct UpgradeCtx {
    install_dir: PathBuf,
    receipt_path: PathBuf,
    receipt: Option<InstallReceipt>,
    channel: InstallChannel,
    mode: OutputMode,
}

pub(crate) fn cmd_upgrade(args: &UpgradeArgs, mode: OutputMode) -> AgentResult<()> {
    let secrets = collect_env_secrets();
    run_upgrade(args, mode).map_err(|err| AgentError {
        code: "UPGRADE_FAILED".into(),
        category: "transport".into(),
        message: scrub_secrets(&format!("{err:#}"), &secrets).into_boxed_str(),
        node_id: None,
        limit: None,
        observed: None,
        retryable: false,
        remediation: Some(
            "Run `img upgrade --status` to inspect the current install, or `img upgrade --help` for options."
                .into(),
        ),
    })
}

fn collect_env_secrets() -> Vec<String> {
    ["GITHUB_TOKEN", "GH_TOKEN"]
        .into_iter()
        .filter_map(|k| std::env::var(k).ok())
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
        .collect()
}

fn scrub_secrets(msg: &str, secrets: &[String]) -> String {
    let mut out = msg.to_owned();
    for secret in secrets {
        if !secret.is_empty() {
            out = out.replace(secret, "[REDACTED]");
        }
    }
    out
}

fn run_upgrade(args: &UpgradeArgs, mode: OutputMode) -> Result<()> {
    let install_dir = resolve_install_dir(args.dir.as_deref())?;
    let receipt_path = resolve_libimg_state_dir()?.join("install.json");
    let receipt = if args.rollback {
        match read_install_receipt(&receipt_path) {
            Ok(r) => r,
            Err(err) => {
                if mode.format == CliFormat::Human {
                    print_warning(
                        mode.stderr_style,
                        &format!("ignoring unreadable install receipt during rollback: {err}"),
                    );
                }
                None
            }
        }
    } else {
        read_install_receipt(&receipt_path)?
    };
    let channel = resolve_channel(args, receipt.as_ref());
    let ctx = UpgradeCtx {
        install_dir,
        receipt_path,
        receipt,
        channel,
        mode,
    };

    if args.status {
        return run_status(&ctx, args.src_dir.as_deref());
    }
    if args.rollback {
        return run_rollback(&ctx, args.dry_run);
    }
    if args.check {
        return match ctx.channel {
            InstallChannel::Release => run_check_release(args, &ctx),
            InstallChannel::Head => run_check_head(args, &ctx),
        };
    }
    match ctx.channel {
        InstallChannel::Release => run_upgrade_release(args, &ctx),
        InstallChannel::Head => run_upgrade_head(args, &ctx),
    }
}

fn resolve_channel(args: &UpgradeArgs, receipt: Option<&InstallReceipt>) -> InstallChannel {
    if args.release || args.version.is_some() {
        InstallChannel::Release
    } else if args.head {
        InstallChannel::Head
    } else {
        receipt.map_or(InstallChannel::Release, |r| r.channel)
    }
}

fn canonical_or_self(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn paths_match(a: &Path, b: &Path) -> bool {
    a == b || canonical_or_self(a) == canonical_or_self(b)
}

fn probe_installed_binary_version(target_bin: &Path) -> Option<String> {
    if let Ok(exe) = std::env::current_exe()
        && let (Ok(exe_canon), Ok(target_canon)) =
            (fs::canonicalize(exe), fs::canonicalize(target_bin))
        && exe_canon == target_canon
    {
        return Some(CLI_VERSION.to_owned());
    }
    probe_binary_version(target_bin, false).ok()
}

fn installed_version_for_dir(install_dir: &Path, receipt: Option<&InstallReceipt>) -> String {
    let target_bin = install_dir.join(BIN_NAME);
    if !target_bin.is_file() {
        return "none".to_owned();
    }
    if let Some(probed) = probe_installed_binary_version(&target_bin) {
        return probed;
    }
    if let Some(r) = receipt.filter(|r| paths_match(&r.install_dir, install_dir)) {
        return r.version.clone();
    }
    "unknown".to_owned()
}

fn target_triple_for(arch: &str, os: &str) -> Result<&'static str> {
    match (arch, os) {
        ("x86_64", "linux") => Ok("x86_64-unknown-linux-gnu"),
        ("aarch64", "linux") => Ok("aarch64-unknown-linux-gnu"),
        ("x86_64", "macos") => Ok("x86_64-apple-darwin"),
        ("aarch64", "macos") => Ok("aarch64-apple-darwin"),
        _ => bail!(
            "unsupported platform `{arch}-{os}` for prebuilt releases (try `img upgrade --head`)"
        ),
    }
}

fn current_target_triple() -> Result<&'static str> {
    target_triple_for(std::env::consts::ARCH, std::env::consts::OS)
}

fn resolve_state_dir_from(
    xdg_state: Option<&OsStr>,
    home: Option<&OsStr>,
    user_profile: Option<&OsStr>,
) -> Result<PathBuf> {
    if let Some(xdg) = xdg_state.filter(|v| !v.is_empty()) {
        let p = PathBuf::from(xdg);
        if p.is_absolute() {
            return Ok(p.join("libimg"));
        }
    }
    if let Some(base) = home
        .filter(|v| !v.is_empty())
        .or_else(|| user_profile.filter(|v| !v.is_empty()))
    {
        return Ok(PathBuf::from(base).join(".local/state/libimg"));
    }
    bail!("cannot resolve libimg state directory (neither XDG_STATE_HOME nor HOME is set)")
}

fn resolve_libimg_state_dir() -> Result<PathBuf> {
    resolve_state_dir_from(
        std::env::var_os("XDG_STATE_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
        std::env::var_os("USERPROFILE").as_deref(),
    )
}

fn resolve_src_dir(explicit: Option<&Path>, receipt: Option<&InstallReceipt>) -> Result<PathBuf> {
    if let Some(dir) = explicit {
        return Ok(dir.to_path_buf());
    }
    if let Some(dir) = receipt.and_then(|r| r.src_dir.as_ref()) {
        return Ok(dir.clone());
    }
    Ok(resolve_libimg_state_dir()?.join("src"))
}

fn resolve_install_dir_from(
    explicit: Option<&Path>,
    current_exe: Option<&Path>,
    home: Option<&OsStr>,
) -> Result<PathBuf> {
    if let Some(dir) = explicit {
        return Ok(dir.to_path_buf());
    }
    if let Some(parent) = current_exe
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty())
    {
        return Ok(parent.to_path_buf());
    }
    if let Some(home) = home.filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(home).join(".local/bin"));
    }
    bail!("cannot determine install directory; pass --dir <PATH>")
}

fn resolve_install_dir(explicit: Option<&Path>) -> Result<PathBuf> {
    let exe = std::env::current_exe().ok();
    let home = std::env::var_os("HOME");
    resolve_install_dir_from(explicit, exe.as_deref(), home.as_deref())
}

fn read_install_receipt(path: &Path) -> Result<Option<InstallReceipt>> {
    match fs::read_to_string(path) {
        Ok(raw) => {
            let parsed: InstallReceipt = serde_json::from_str(&raw)
                .with_context(|| format!("parse install receipt '{}'", path.display()))?;
            if parsed.schema_version != INSTALL_RECEIPT_SCHEMA_VERSION {
                bail!(
                    "unsupported install receipt schema_version {} in '{}' (expected {})",
                    parsed.schema_version,
                    path.display(),
                    INSTALL_RECEIPT_SCHEMA_VERSION
                );
            }
            Ok(Some(parsed))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err).with_context(|| format!("read install receipt '{}'", path.display())),
    }
}

fn write_install_receipt(path: &Path, receipt: &InstallReceipt) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow!("invalid install receipt path '{}'", path.display()))?;
    fs::create_dir_all(parent)
        .with_context(|| format!("create receipt directory '{}'", parent.display()))?;
    if fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
        bail!(
            "refusing to overwrite symlinked install receipt '{}'",
            path.display()
        );
    }
    let json = serde_json::to_string_pretty(receipt)?;
    let mut tmp = NamedTempFile::new_in(parent)
        .with_context(|| format!("create temp receipt in '{}'", parent.display()))?;
    tmp.write_all(json.as_bytes())?;
    tmp.write_all(b"\n")?;
    tmp.as_file().sync_all()?;
    tmp.persist(path)
        .map_err(|e| e.error)
        .with_context(|| format!("write install receipt '{}'", path.display()))?;
    Ok(())
}

fn now_utc_iso8601() -> String {
    Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

fn pick_non_empty(explicit: Option<&str>, env_var: &str, default: &str) -> String {
    explicit
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            std::env::var(env_var)
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| default.to_owned())
}

fn resolve_release_base_url(args: &UpgradeArgs) -> Result<String> {
    let raw = pick_non_empty(
        args.release_base_url.as_deref(),
        ENV_RELEASE_BASE_URL,
        DEFAULT_RELEASE_BASE_URL,
    );
    let cleaned = raw.trim_end_matches('/').to_owned();
    if cleaned.contains(['?', '#']) {
        bail!("release base URL must not contain a query string or fragment");
    }
    validate_http_url(&cleaned, "release base URL")?;
    Ok(cleaned)
}

fn resolve_git_url(args: &UpgradeArgs) -> Result<String> {
    let raw = pick_non_empty(args.git_url.as_deref(), ENV_GIT_URL, DEFAULT_GIT_URL);
    validate_git_url(&raw)?;
    Ok(raw)
}

fn is_loopback_host(host: &str) -> bool {
    let h = host.trim_matches(['[', ']']);
    h.eq_ignore_ascii_case("localhost") || h == "127.0.0.1" || h == "::1"
}

fn has_unsafe_url_chars(raw: &str) -> bool {
    raw.is_empty() || raw.contains('\\') || raw.chars().any(|c| c.is_control() || c.is_whitespace())
}

fn parse_authority_uri(raw: &str, label: &str) -> Result<Uri> {
    if has_unsafe_url_chars(raw) {
        bail!("invalid {label}: '{raw}'");
    }
    let uri: Uri = raw
        .parse()
        .with_context(|| format!("invalid {label}: '{raw}'"))?;
    let auth = uri
        .authority()
        .ok_or_else(|| anyhow!("invalid {label}: '{raw}'"))?;
    if uri.scheme_str().is_none() || auth.host().is_empty() || auth.as_str().ends_with(':') {
        bail!("invalid {label}: '{raw}'");
    }
    Ok(uri)
}

fn validate_http_url(raw: &str, label: &str) -> Result<()> {
    let uri = parse_authority_uri(raw, label)?;
    let auth = uri.authority().expect("checked in parse_authority_uri");
    if auth.as_str().contains('@') {
        bail!("{label} must not embed credentials");
    }
    match uri.scheme_str().expect("checked in parse_authority_uri") {
        "https" => Ok(()),
        "http" if is_loopback_host(auth.host()) => Ok(()),
        "http" => bail!("{label} requires https:// (plain http:// is allowed only on loopback)"),
        other => bail!("unsupported {label} scheme '{other}' (expected https://)"),
    }
}

fn validate_git_url(raw: &str) -> Result<()> {
    if has_unsafe_url_chars(raw) {
        bail!("invalid git URL: '{raw}'");
    }
    if let Some(rest) = raw.strip_prefix("file://") {
        let path = rest.strip_prefix("localhost").unwrap_or(rest);
        if path.starts_with('/') && path.len() > 1 {
            return Ok(());
        }
        bail!("invalid file:// git URL: '{raw}'");
    }
    let uri = parse_authority_uri(raw, "git URL")?;
    let scheme = uri.scheme_str().expect("checked in parse_authority_uri");
    let auth = uri.authority().expect("checked in parse_authority_uri");
    if let Some((userinfo, _)) = auth.as_str().rsplit_once('@')
        && (userinfo.is_empty() || userinfo.contains(':') || scheme != "ssh")
    {
        bail!("git URL must not embed credentials");
    }
    match scheme {
        "https" | "ssh" => Ok(()),
        "http" if is_loopback_host(auth.host()) => Ok(()),
        other => bail!("unsupported git URL scheme '{other}'"),
    }
}

fn strip_v_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed.strip_prefix(['v', 'V']).unwrap_or(trimmed)
}

fn normalize_release_tag(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("release tag cannot be empty");
    }
    let body = strip_v_prefix(trimmed);
    let starts_digit = body.as_bytes().first().is_some_and(u8::is_ascii_digit);
    if !starts_digit
        || body.contains("..")
        || !body
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        bail!("invalid release tag '{trimmed}'");
    }
    Ok(format!("v{body}"))
}

fn versions_match(a: &str, b: &str) -> bool {
    strip_v_prefix(a) == strip_v_prefix(b)
}

fn is_github_auth_url(url_str: &str) -> bool {
    let Ok(uri) = parse_authority_uri(url_str, "URL") else {
        return false;
    };
    let auth = uri.authority().expect("checked in parse_authority_uri");
    if uri.scheme_str() != Some("https")
        || auth.as_str().contains('@')
        || auth.port_u16().unwrap_or(443) != 443
    {
        return false;
    }
    auth.host().eq_ignore_ascii_case("github.com")
        || auth.host().eq_ignore_ascii_case("api.github.com")
}

fn github_token_from(
    url_str: &str,
    github_token: Option<&str>,
    gh_token: Option<&str>,
) -> Option<String> {
    if !is_github_auth_url(url_str) {
        return None;
    }
    [github_token, gh_token]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|t| !t.is_empty() && !t.chars().any(char::is_control))
        .map(str::to_owned)
}

fn github_token_if_allowed(url_str: &str) -> Option<String> {
    let a = std::env::var("GITHUB_TOKEN").ok();
    let b = std::env::var("GH_TOKEN").ok();
    github_token_from(url_str, a.as_deref(), b.as_deref())
}

fn build_http_agent(max_redirects: u32) -> Agent {
    Agent::config_builder()
        .http_status_as_error(false)
        .max_redirects(max_redirects)
        .redirect_auth_headers(RedirectAuthHeaders::Never)
        .timeout_connect(Some(HTTP_CONNECT_TIMEOUT))
        .timeout_global(Some(HTTP_GLOBAL_TIMEOUT))
        .build()
        .into()
}

fn http_get_bounded(
    agent: &Agent,
    url: &str,
    label: &str,
    max_bytes: usize,
) -> Result<(u16, Option<String>, Vec<u8>)> {
    validate_http_url(url, label)?;
    let mut req = agent
        .get(url)
        .header("User-Agent", &format!("img/{CLI_VERSION}"));
    if let Some(tok) = github_token_if_allowed(url) {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    let mut resp = req.call().with_context(|| format!("GET {label} ({url})"))?;
    let status = resp.status().as_u16();
    let location = resp
        .headers()
        .get("location")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let mut buf = Vec::new();
    resp.body_mut()
        .as_reader()
        .take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("read {label} response body"))?;
    if buf.len() > max_bytes {
        bail!("{label} exceeds maximum size of {max_bytes} bytes");
    }
    Ok((status, location, buf))
}

fn parse_latest_body(body: &[u8]) -> Option<Result<String>> {
    if let Ok(v) = serde_json::from_slice::<serde_json::Value>(body)
        && let Some(tag) = v.get("tag_name").and_then(|x| x.as_str())
    {
        return Some(normalize_release_tag(tag));
    }
    let text = String::from_utf8_lossy(body);
    let first_line = text.lines().next().unwrap_or("").trim();
    if !first_line.is_empty() && !first_line.starts_with(['<', '{', '[']) {
        return Some(normalize_release_tag(first_line));
    }
    None
}

fn resolve_latest_release_tag(base_url: &str, target: &str) -> Result<String> {
    let api = (base_url == DEFAULT_RELEASE_BASE_URL).then_some(DEFAULT_GITHUB_API_LATEST_URL);
    resolve_latest_release_tag_with_api(base_url, target, api)
}

fn resolve_latest_release_tag_with_api(
    base_url: &str,
    target: &str,
    api_latest_url: Option<&str>,
) -> Result<String> {
    let no_redir = build_http_agent(0);
    let latest_url = format!("{base_url}/latest");
    let (status, location, body) =
        http_get_bounded(&no_redir, &latest_url, "latest release", MAX_META_BYTES)?;
    if (300..400).contains(&status)
        && let Some(loc) = location
    {
        if let Some((_, tag_part)) = loc.rsplit_once("/tag/") {
            let clean = tag_part
                .split(['?', '#'])
                .next()
                .unwrap_or(tag_part)
                .trim_matches('/');
            return normalize_release_tag(clean);
        }
        if !loc.contains("://") || validate_http_url(&loc, "redirect location").is_ok() {
            let redir_agent = build_http_agent(4);
            if let Ok((200, _, redir_body)) =
                http_get_bounded(&redir_agent, &latest_url, "latest release", MAX_META_BYTES)
                && let Some(parsed) = parse_latest_body(&redir_body)
            {
                return parsed;
            }
        }
    }
    if status == 200
        && let Some(parsed) = parse_latest_body(&body)
    {
        return parsed;
    }

    let agent = build_http_agent(4);
    if let Some(api_url) = api_latest_url {
        let (api_status, _, api_body) =
            http_get_bounded(&agent, api_url, "GitHub API latest release", MAX_META_BYTES)?;
        if api_status == 200 {
            let v: serde_json::Value = serde_json::from_slice(&api_body)
                .context("parse GitHub API latest release JSON")?;
            if let Some(tag) = v.get("tag_name").and_then(|x| x.as_str()) {
                return normalize_release_tag(tag);
            }
        }
    }

    let sums_url = format!("{base_url}/latest/download/SHA256SUMS");
    if let Ok((200, _, sums_body)) =
        http_get_bounded(&agent, &sums_url, "latest SHA256SUMS", MAX_META_BYTES)
        && let Ok(tag) = extract_release_tag_from_sha256sums(&sums_body, target)
    {
        return Ok(tag);
    }

    bail!(
        "failed to resolve latest release tag from '{base_url}' (HTTP {status}); try `img upgrade --head` if no release is published yet"
    )
}

fn extract_release_tag_from_sha256sums(sums: &[u8], target: &str) -> Result<String> {
    let text = std::str::from_utf8(sums).context("SHA256SUMS is not valid UTF-8")?;
    let suffix = format!("-{target}.tar.gz");
    let mut found: Option<String> = None;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let (Some(_hex), Some(name_raw)) = (parts.next(), parts.next()) else {
            continue;
        };
        let clean = name_raw.trim_start_matches('*');
        let base = clean.rsplit('/').next().unwrap_or(clean);
        if let Some(stem) = base
            .strip_prefix("img-")
            .and_then(|s| s.strip_suffix(&suffix))
        {
            let tag = normalize_release_tag(stem)?;
            if let Some(prev) = &found
                && prev != &tag
            {
                bail!("ambiguous release tags in SHA256SUMS for '{target}': '{prev}' and '{tag}'");
            }
            found = Some(tag);
        }
    }
    found.ok_or_else(|| {
        anyhow!("no release entry matching 'img-*-{target}.tar.gz' found in SHA256SUMS")
    })
}

fn parse_sha256_file(raw: &[u8], expected_asset: &str) -> Result<String> {
    let text = std::str::from_utf8(raw).context(".sha256 file is not valid UTF-8")?;
    let mut fallback: Option<String> = None;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(hex_part) = parts.next() else {
            continue;
        };
        if hex_part.len() != 64 || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let hex_lower = hex_part.to_ascii_lowercase();
        match parts.next() {
            Some(file_part) => {
                let clean = file_part.trim_start_matches('*');
                let base = clean.rsplit('/').next().unwrap_or(clean);
                if base == expected_asset {
                    return Ok(hex_lower);
                }
            }
            None => {
                fallback.get_or_insert(hex_lower);
            }
        }
    }
    fallback.ok_or_else(|| anyhow!("no valid 64-hex SHA-256 digest found for '{expected_asset}'"))
}

fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .fold(0u8, |acc, (&x, &y)| acc | (x ^ y))
            == 0
}

fn download_verified_release_archive(
    base_url: &str,
    tag: &str,
    target: &str,
    stage_dir: &Path,
) -> Result<(PathBuf, String)> {
    download_verified_release_archive_bounded(base_url, tag, target, stage_dir, MAX_ARCHIVE_BYTES)
}

fn download_verified_release_archive_bounded(
    base_url: &str,
    tag: &str,
    target: &str,
    stage_dir: &Path,
    max_bytes: u64,
) -> Result<(PathBuf, String)> {
    let asset_name = format!("img-{tag}-{target}.tar.gz");
    let sha_url = format!("{base_url}/download/{tag}/{asset_name}.sha256");
    let archive_url = format!("{base_url}/download/{tag}/{asset_name}");

    let agent = build_http_agent(5);
    let (sha_status, _, sha_bytes) =
        http_get_bounded(&agent, &sha_url, "release .sha256", MAX_META_BYTES)?;
    if sha_status != 200 {
        bail!("fetching checksum '{sha_url}' returned HTTP {sha_status}");
    }
    let expected_sha = parse_sha256_file(&sha_bytes, &asset_name)?;

    validate_http_url(&archive_url, "release archive URL")?;
    let mut req = agent
        .get(&archive_url)
        .header("User-Agent", &format!("img/{CLI_VERSION}"));
    if let Some(tok) = github_token_if_allowed(&archive_url) {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    let mut resp = req
        .call()
        .with_context(|| format!("GET release archive '{archive_url}'"))?;
    let status = resp.status().as_u16();
    if status != 200 {
        bail!("fetching release archive '{asset_name}' returned HTTP {status}");
    }
    if let Some(cl) = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        && cl > max_bytes
    {
        bail!("release archive '{asset_name}' exceeds {max_bytes} byte limit");
    }

    let archive_path = stage_dir.join(&asset_name);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&archive_path)
        .with_context(|| format!("create staging archive '{}'", archive_path.display()))?;

    let mut reader = resp.body_mut().as_reader();
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("stream release archive '{asset_name}'"))?;
        if n == 0 {
            break;
        }
        total = total
            .checked_add(n as u64)
            .filter(|&sum| sum <= max_bytes)
            .ok_or_else(|| {
                anyhow!("release archive '{asset_name}' exceeds {max_bytes} byte limit")
            })?;
        hasher.update(&buf[..n]);
        file.write_all(&buf[..n])?;
    }
    if total == 0 {
        bail!("release archive '{asset_name}' is empty");
    }
    file.sync_all()?;
    drop(file);

    let actual_sha = hex::encode(hasher.finalize());
    if !ct_eq_bytes(actual_sha.as_bytes(), expected_sha.as_bytes()) {
        bail!("SHA-256 mismatch for '{asset_name}': expected {expected_sha}, got {actual_sha}");
    }
    Ok((archive_path, actual_sha))
}

fn validate_tar_listings(verbose_stdout: &str, paths_stdout: &str) -> Result<()> {
    for line in verbose_stdout.lines() {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() {
            continue;
        }
        if !matches!(trimmed.as_bytes().first(), Some(b'-' | b'd')) {
            bail!("unsafe non-regular entry in release archive: '{trimmed}'");
        }
    }
    let mut count = 0usize;
    for raw_entry in paths_stdout.lines() {
        let entry = raw_entry.trim_end_matches('\r');
        if entry.is_empty() {
            continue;
        }
        count += 1;
        if entry.starts_with('/') || entry.contains(['\\', '\0']) {
            bail!("unsafe path in release archive: '{entry}'");
        }
        for comp in Path::new(entry).components() {
            if !matches!(comp, Component::Normal(_) | Component::CurDir) {
                bail!("path traversal or root component in release archive: '{entry}'");
            }
        }
    }
    if count == 0 {
        bail!("release archive contains no entries");
    }
    Ok(())
}

fn run_tar_list(flag: &str, archive_path: &Path) -> Result<String> {
    let out = Command::new("tar")
        .arg(flag)
        .arg(archive_path)
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("run `tar {flag}` to inspect release archive"))?;
    if !out.status.success() {
        bail!(
            "failed inspecting release archive (`tar {flag}`): {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    String::from_utf8(out.stdout).context("tar listing contains non-UTF-8 entries")
}

fn extract_verified_archive(
    archive_path: &Path,
    stage_dir: &Path,
    tag: &str,
    target: &str,
) -> Result<PathBuf> {
    let verbose = run_tar_list("-tvzf", archive_path)?;
    let paths = run_tar_list("-tzf", archive_path)?;
    validate_tar_listings(&verbose, &paths)?;

    let extract_dir = stage_dir.join("extract");
    fs::create_dir_all(&extract_dir)?;
    let out = Command::new("tar")
        .arg("-xzf")
        .arg(archive_path)
        .arg("--no-same-owner")
        .arg("-C")
        .arg(&extract_dir)
        .stdin(Stdio::null())
        .output()
        .context("run `tar -xzf` to extract release archive")?;
    if !out.status.success() {
        bail!(
            "failed extracting release archive: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }

    let extract_canon = fs::canonicalize(&extract_dir)?;
    let pkg_dir = extract_dir.join(format!("img-{tag}-{target}"));
    let mut candidates = vec![
        extract_dir.join(BIN_NAME),
        extract_dir.join("bin").join(BIN_NAME),
        pkg_dir.join(BIN_NAME),
        pkg_dir.join("bin").join(BIN_NAME),
    ];
    if let Ok(entries) = fs::read_dir(&extract_dir) {
        let mut subdirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                fs::symlink_metadata(p).is_ok_and(|m| m.is_dir() && !m.file_type().is_symlink())
            })
            .collect();
        subdirs.sort();
        for sub in subdirs {
            candidates.push(sub.join(BIN_NAME));
            candidates.push(sub.join("bin").join(BIN_NAME));
        }
    }

    for cand in candidates {
        if !is_regular_non_empty(&cand) {
            continue;
        }
        let canon = fs::canonicalize(&cand)?;
        if !canon.starts_with(&extract_canon) {
            bail!(
                "extracted binary escapes staging directory: '{}'",
                cand.display()
            );
        }
        ensure_executable(&canon)?;
        return Ok(canon);
    }
    bail!("release archive did not contain a valid '{BIN_NAME}' binary")
}

fn is_regular_non_empty(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .is_ok_and(|m| !m.file_type().is_symlink() && m.is_file() && m.len() > 0)
}

fn ensure_executable(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(path)?.permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms)?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

fn probe_binary_version(bin_path: &Path, make_executable: bool) -> Result<String> {
    if !is_regular_non_empty(bin_path) {
        bail!(
            "candidate '{}' must be a non-empty regular file",
            bin_path.display()
        );
    }
    if make_executable {
        ensure_executable(bin_path)?;
    }
    let out = Command::new(bin_path)
        .arg("--version")
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("run canary `{} --version`", bin_path.display()))?;
    if !out.status.success() {
        bail!(
            "candidate `{} --version` failed with status {}",
            bin_path.display(),
            out.status
        );
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.split_whitespace()
        .last()
        .map(str::to_owned)
        .ok_or_else(|| anyhow!("candidate `--version` produced empty output"))
}

fn stage_executable_in(dir: &Path, src: &Path) -> Result<NamedTempFile> {
    let mut in_f = File::open(src).with_context(|| format!("open '{}'", src.display()))?;
    let mut tmp = NamedTempFile::new_in(dir)
        .with_context(|| format!("create temp file in '{}'", dir.display()))?;
    std::io::copy(&mut in_f, tmp.as_file_mut())?;
    tmp.as_file().sync_all()?;
    ensure_executable(tmp.path())?;
    Ok(tmp)
}

fn atomic_install_binary(candidate: &Path, install_dir: &Path) -> Result<(PathBuf, PathBuf)> {
    fs::create_dir_all(install_dir)
        .with_context(|| format!("create install directory '{}'", install_dir.display()))?;
    let target_bin = install_dir.join(BIN_NAME);
    let lkg_bin = install_dir.join(LKG_BACKUP_NAME);
    let staged_bin = stage_executable_in(install_dir, candidate)?;
    if is_regular_non_empty(&target_bin) {
        stage_executable_in(install_dir, &target_bin)?
            .persist(&lkg_bin)
            .map_err(|e| e.error)
            .with_context(|| format!("save LKG backup '{}'", lkg_bin.display()))?;
    }
    staged_bin
        .persist(&target_bin)
        .map_err(|e| e.error)
        .with_context(|| format!("install binary '{}'", target_bin.display()))?;
    Ok((target_bin, lkg_bin))
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn detect_path_shadow_warning_in(install_dir: &Path, path_env: Option<&OsStr>) -> Option<String> {
    let target_bin = install_dir.join(BIN_NAME);
    let target_canon = fs::canonicalize(&target_bin).ok()?;
    for dir in std::env::split_paths(path_env?) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let cand = dir.join(BIN_NAME);
        if !is_executable_file(&cand) {
            continue;
        }
        let Ok(cand_canon) = fs::canonicalize(&cand) else {
            continue;
        };
        if cand_canon == target_canon {
            return None;
        }
        return Some(format!(
            "another `{BIN_NAME}` binary at '{}' precedes '{}' in PATH",
            cand.display(),
            target_bin.display()
        ));
    }
    None
}

fn collect_upgrade_warnings(install_dir: &Path) -> Vec<String> {
    detect_path_shadow_warning_in(install_dir, std::env::var_os("PATH").as_deref())
        .into_iter()
        .collect()
}

fn print_warning(st: Style, msg: &str) {
    eprintln!("{} {}", st.warn_mark(), sanitize(msg));
}

fn emit_with_warnings<T: Serialize>(
    report: &T,
    warnings: &[String],
    mode: OutputMode,
    human_fn: impl FnOnce(Style) -> String,
) -> Result<()> {
    emit_report(report, mode, || human_fn(mode.stdout_style)).map_err(|e| anyhow!("{e}"))?;
    if mode.format == CliFormat::Human {
        for w in warnings {
            print_warning(mode.stderr_style, w);
        }
    }
    Ok(())
}

fn short_git_sha(sha: &str) -> &str {
    let trimmed = sha.trim();
    match trimmed.char_indices().nth(7) {
        Some((idx, _)) => &trimmed[..idx],
        None => trimmed,
    }
}

fn release_installed_version_matches(
    install_dir: &Path,
    receipt: Option<&InstallReceipt>,
    tag: &str,
) -> bool {
    let target_bin = install_dir.join(BIN_NAME);
    if !target_bin.is_file() {
        return false;
    }
    let Some(probed) = probe_installed_binary_version(&target_bin) else {
        return false;
    };
    if let Some(r) = receipt.filter(|r| paths_match(&r.install_dir, install_dir)) {
        return r.channel == InstallChannel::Release
            && versions_match(tag, &r.version)
            && versions_match(tag, &probed);
    }
    versions_match(tag, &probed)
}

fn head_installed_matches(
    install_dir: &Path,
    receipt: Option<&InstallReceipt>,
    commit: &str,
) -> bool {
    let target_bin = install_dir.join(BIN_NAME);
    let Some(r) = receipt else {
        return false;
    };
    r.channel == InstallChannel::Head
        && paths_match(&r.install_dir, install_dir)
        && r.commit.as_deref() == Some(commit)
        && target_bin.is_file()
        && probe_installed_binary_version(&target_bin).is_some_and(|v| v == r.version)
}

fn run_status(ctx: &UpgradeCtx, explicit_src: Option<&Path>) -> Result<()> {
    let binary_path = ctx.install_dir.join(BIN_NAME);
    let lkg_path = ctx.install_dir.join(LKG_BACKUP_NAME);
    let src_dir = resolve_src_dir(explicit_src, ctx.receipt.as_ref())?;
    let warnings = collect_upgrade_warnings(&ctx.install_dir);
    let rep = UpgradeStatusReport {
        ok: true,
        current_version: installed_version_for_dir(&ctx.install_dir, ctx.receipt.as_ref()),
        binary_exists: binary_path.is_file(),
        binary_path,
        install_dir: ctx.install_dir.clone(),
        lkg_exists: is_regular_non_empty(&lkg_path),
        lkg_path,
        receipt_path: ctx.receipt_path.clone(),
        active_channel: ctx.channel,
        src_exists: src_dir.join(".git").exists(),
        src_dir,
        receipt: ctx.receipt.clone(),
        warnings: warnings.clone(),
    };
    emit_with_warnings(&rep, &warnings, ctx.mode, |st| {
        let mut lines = vec![
            format!("{} {}", st.bold("img"), sanitize(&rep.current_version)),
            st.row("channel", rep.active_channel.as_str()),
            st.row(
                "binary",
                &format!(
                    "{} ({})",
                    sanitize(&rep.binary_path.display().to_string()),
                    if rep.binary_exists {
                        "present"
                    } else {
                        "missing"
                    }
                ),
            ),
            st.row(
                "lkg",
                &format!(
                    "{} ({})",
                    sanitize(&rep.lkg_path.display().to_string()),
                    if rep.lkg_exists { "present" } else { "none" }
                ),
            ),
            st.row(
                "receipt",
                &format!(
                    "{} ({})",
                    sanitize(&rep.receipt_path.display().to_string()),
                    if rep.receipt.is_some() {
                        "present"
                    } else {
                        "none"
                    }
                ),
            ),
            st.row(
                "src",
                &format!(
                    "{} ({})",
                    sanitize(&rep.src_dir.display().to_string()),
                    if rep.src_exists { "present" } else { "none" }
                ),
            ),
        ];
        if let Some(r) = &rep.receipt {
            let mut detail = format!("{} ({})", sanitize(&r.version), r.channel.as_str());
            if let Some(c) = &r.commit {
                detail.push_str(&format!(", commit {}", sanitize(short_git_sha(c))));
            }
            lines.push(st.row("recorded", &detail));
        }
        lines.join("\n")
    })
}

fn run_rollback(ctx: &UpgradeCtx, dry_run: bool) -> Result<()> {
    let target_bin = ctx.install_dir.join(BIN_NAME);
    let lkg_bin = ctx.install_dir.join(LKG_BACKUP_NAME);
    if !is_regular_non_empty(&lkg_bin) {
        bail!(
            "LKG backup '{}' does not exist or is invalid",
            lkg_bin.display()
        );
    }
    let restored_version = probe_binary_version(&lkg_bin, !dry_run)?;
    let from_version = installed_version_for_dir(&ctx.install_dir, ctx.receipt.as_ref());
    let active_channel = ctx
        .receipt
        .as_ref()
        .map_or(InstallChannel::Release, |r| r.channel);
    let preserved_src = ctx.receipt.as_ref().and_then(|r| r.src_dir.clone());

    if dry_run {
        let rep = UpgradeActionReport {
            ok: true,
            action: UpgradeAction::Rollback,
            channel: active_channel,
            changed: false,
            dry_run: true,
            current_version: from_version,
            target_version: restored_version,
            commit: None,
            sha256: None,
            binary_path: target_bin,
            lkg_path: lkg_bin,
            receipt_path: ctx.receipt_path.clone(),
            src_dir: preserved_src,
            source_url: None,
            warnings: Vec::new(),
        };
        return emit_with_warnings(&rep, &[], ctx.mode, |st| {
            format!(
                "{} rollback {} {} {} ({})",
                st.amber("[dry-run]"),
                st.dim(&sanitize(&rep.current_version)),
                st.arrow(),
                st.bold(&sanitize(&rep.target_version)),
                sanitize(&rep.lkg_path.display().to_string()),
            )
        });
    }

    fs::create_dir_all(&ctx.install_dir)?;
    stage_executable_in(&ctx.install_dir, &lkg_bin)?
        .persist(&target_bin)
        .map_err(|e| e.error)
        .with_context(|| {
            format!(
                "restore '{}' onto '{}'",
                lkg_bin.display(),
                target_bin.display()
            )
        })?;

    let next_receipt = InstallReceipt {
        schema_version: INSTALL_RECEIPT_SCHEMA_VERSION,
        channel: active_channel,
        version: restored_version.clone(),
        commit: None,
        install_dir: canonical_or_self(&ctx.install_dir),
        src_dir: preserved_src.clone(),
        updated_at: now_utc_iso8601(),
    };
    write_install_receipt(&ctx.receipt_path, &next_receipt)?;

    let warnings = collect_upgrade_warnings(&ctx.install_dir);
    let rep = UpgradeActionReport {
        ok: true,
        action: UpgradeAction::Rollback,
        channel: active_channel,
        changed: true,
        dry_run: false,
        current_version: from_version,
        target_version: restored_version,
        commit: None,
        sha256: None,
        binary_path: target_bin,
        lkg_path: lkg_bin,
        receipt_path: ctx.receipt_path.clone(),
        src_dir: preserved_src,
        source_url: None,
        warnings: warnings.clone(),
    };
    emit_with_warnings(&rep, &warnings, ctx.mode, |st| {
        format!(
            "{} rolled back {} to {} ({})",
            st.ok_mark(),
            st.bold("img"),
            sanitize(&rep.target_version),
            sanitize(&rep.binary_path.display().to_string()),
        )
    })
}

fn run_check_release(args: &UpgradeArgs, ctx: &UpgradeCtx) -> Result<()> {
    let target = current_target_triple()?;
    let base_url = resolve_release_base_url(args)?;
    let latest_tag = resolve_latest_release_tag(&base_url, target)?;
    let from_version = installed_version_for_dir(&ctx.install_dir, ctx.receipt.as_ref());
    let available =
        !release_installed_version_matches(&ctx.install_dir, ctx.receipt.as_ref(), &latest_tag);
    let rep = UpgradeCheckReport {
        ok: true,
        channel: InstallChannel::Release,
        available,
        current_version: from_version,
        current_commit: None,
        target_version: latest_tag,
        target_commit: None,
        target_triple: Some(target),
        source: base_url,
    };
    emit_with_warnings(&rep, &[], ctx.mode, |st| {
        if rep.available {
            format!(
                "{} {} (release) {} {} {}\n{}",
                st.warn_mark(),
                st.bold("upgrade available"),
                st.dim(&sanitize(&rep.current_version)),
                st.arrow(),
                sanitize(&rep.target_version),
                st.hint_line("  ", "run `img upgrade --release` to install"),
            )
        } else {
            format!(
                "{} up-to-date (release {})",
                st.ok_mark(),
                sanitize(&rep.current_version),
            )
        }
    })
}

fn run_upgrade_release(args: &UpgradeArgs, ctx: &UpgradeCtx) -> Result<()> {
    let target = current_target_triple()?;
    let base_url = resolve_release_base_url(args)?;
    let tag = match args.version.as_deref().map(str::trim) {
        Some(v) if !v.eq_ignore_ascii_case("latest") => normalize_release_tag(v)?,
        _ => resolve_latest_release_tag(&base_url, target)?,
    };

    let target_bin = ctx.install_dir.join(BIN_NAME);
    let lkg_bin = ctx.install_dir.join(LKG_BACKUP_NAME);
    let preserved_src = ctx.receipt.as_ref().and_then(|r| r.src_dir.clone());
    let from_version = installed_version_for_dir(&ctx.install_dir, ctx.receipt.as_ref());

    if !args.force
        && release_installed_version_matches(&ctx.install_dir, ctx.receipt.as_ref(), &tag)
    {
        let warnings = collect_upgrade_warnings(&ctx.install_dir);
        let rep = UpgradeActionReport {
            ok: true,
            action: UpgradeAction::Upgrade,
            channel: InstallChannel::Release,
            changed: false,
            dry_run: args.dry_run,
            current_version: from_version,
            target_version: tag,
            commit: None,
            sha256: None,
            binary_path: target_bin,
            lkg_path: lkg_bin,
            receipt_path: ctx.receipt_path.clone(),
            src_dir: preserved_src,
            source_url: Some(base_url),
            warnings: warnings.clone(),
        };
        return emit_with_warnings(&rep, &warnings, ctx.mode, |st| {
            format!(
                "{} img is already up-to-date ({})",
                st.ok_mark(),
                sanitize(&rep.target_version)
            )
        });
    }

    if args.dry_run {
        let rep = UpgradeActionReport {
            ok: true,
            action: UpgradeAction::Upgrade,
            channel: InstallChannel::Release,
            changed: false,
            dry_run: true,
            current_version: from_version,
            target_version: tag.clone(),
            commit: None,
            sha256: None,
            binary_path: target_bin,
            lkg_path: lkg_bin,
            receipt_path: ctx.receipt_path.clone(),
            src_dir: preserved_src,
            source_url: Some(format!(
                "{base_url}/download/{tag}/img-{tag}-{target}.tar.gz"
            )),
            warnings: Vec::new(),
        };
        return emit_with_warnings(&rep, &[], ctx.mode, |st| {
            format!(
                "{} upgrade release {} {} {} ({target}) {} {}",
                st.amber("[dry-run]"),
                st.dim(&sanitize(&rep.current_version)),
                st.arrow(),
                st.bold(&sanitize(&rep.target_version)),
                st.arrow(),
                sanitize(&rep.binary_path.display().to_string()),
            )
        });
    }

    let tmp_dir = TempDir::new().context("create staging tempdir")?;
    let (archive_path, sha256) =
        download_verified_release_archive(&base_url, &tag, target, tmp_dir.path())?;
    let extracted_bin = extract_verified_archive(&archive_path, tmp_dir.path(), &tag, target)?;
    let candidate_ver = probe_binary_version(&extracted_bin, true)?;
    if !versions_match(&candidate_ver, &tag) {
        bail!("downloaded candidate binary reported version '{candidate_ver}', expected '{tag}'");
    }
    let (installed_bin, lkg_path) = atomic_install_binary(&extracted_bin, &ctx.install_dir)?;

    let next_receipt = InstallReceipt {
        schema_version: INSTALL_RECEIPT_SCHEMA_VERSION,
        channel: InstallChannel::Release,
        version: tag.clone(),
        commit: None,
        install_dir: canonical_or_self(&ctx.install_dir),
        src_dir: preserved_src.clone(),
        updated_at: now_utc_iso8601(),
    };
    write_install_receipt(&ctx.receipt_path, &next_receipt)?;

    let warnings = collect_upgrade_warnings(&ctx.install_dir);
    let rep = UpgradeActionReport {
        ok: true,
        action: UpgradeAction::Upgrade,
        channel: InstallChannel::Release,
        changed: true,
        dry_run: false,
        current_version: from_version,
        target_version: tag,
        commit: None,
        sha256: Some(sha256.clone()),
        binary_path: installed_bin,
        lkg_path,
        receipt_path: ctx.receipt_path.clone(),
        src_dir: preserved_src,
        source_url: Some(base_url),
        warnings: warnings.clone(),
    };
    emit_with_warnings(&rep, &warnings, ctx.mode, |st| {
        let digest = st.dim(short_git_sha(&sha256));
        if versions_match(&rep.current_version, &rep.target_version) {
            format!(
                "{} reinstalled {} {} (sha256 {digest})",
                st.ok_mark(),
                st.bold("img"),
                sanitize(&rep.target_version),
            )
        } else {
            format!(
                "{} upgraded {} {} {} {} (sha256 {digest})",
                st.ok_mark(),
                st.bold("img"),
                st.dim(&sanitize(&rep.current_version)),
                st.arrow(),
                sanitize(&rep.target_version),
            )
        }
    })
}

fn run_git(dir: Option<&Path>, args: &[&OsStr], label: &str) -> Result<Output> {
    let mut cmd = Command::new("git");
    cmd.env("GIT_TERMINAL_PROMPT", "0").stdin(Stdio::null());
    if let Some(d) = dir {
        cmd.arg("-C").arg(d);
    }
    cmd.args(args)
        .output()
        .with_context(|| format!("run `{label}` (is git installed?)"))
}

fn run_git_ok(dir: Option<&Path>, args: &[&OsStr], label: &str) -> Result<String> {
    let out = run_git(dir, args, label)?;
    if !out.status.success() {
        bail!(
            "`{label}` failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn git_ls_remote_head(git_url: &str) -> Result<String> {
    let stdout = run_git_ok(
        None,
        &[
            OsStr::new("ls-remote"),
            OsStr::new("--"),
            OsStr::new(git_url),
            OsStr::new("HEAD"),
        ],
        "git ls-remote",
    )?;
    stdout
        .split_whitespace()
        .next()
        .filter(|s| s.len() >= 7 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_owned)
        .ok_or_else(|| anyhow!("remote '{git_url}' returned no HEAD commit"))
}

fn resolve_workspace_maj_min(src_dir: &Path) -> Option<String> {
    let raw = fs::read_to_string(src_dir.join("Cargo.toml")).ok()?;
    let val: toml::Value = toml::from_str(&raw).ok()?;
    let ver = val
        .get("workspace")?
        .get("package")?
        .get("version")?
        .as_str()?
        .trim();
    let mut parts = ver.split('.');
    let (maj, min) = (parts.next()?, parts.next()?);
    (!maj.is_empty() && !min.is_empty()).then(|| format!("{maj}.{min}"))
}

fn resolve_head_build_version(src_dir: &Path, head_commit: &str) -> String {
    let short = short_git_sha(head_commit);
    let maj_min = resolve_workspace_maj_min(src_dir).unwrap_or_else(|| "0.1".to_owned());
    let is_shallow = run_git_ok(
        Some(src_dir),
        &[
            OsStr::new("rev-parse"),
            OsStr::new("--is-shallow-repository"),
        ],
        "git rev-parse --is-shallow-repository",
    )
    .map_or(true, |s| s == "true");
    if !is_shallow
        && let Ok(count_str) = run_git_ok(
            Some(src_dir),
            &[
                OsStr::new("rev-list"),
                OsStr::new("--count"),
                OsStr::new("HEAD"),
            ],
            "git rev-list --count HEAD",
        )
        && let Ok(count) = count_str.parse::<u64>()
        && count > 0
    {
        return format!("{maj_min}.{count}+g{short}");
    }
    format!("{maj_min}.0-head+g{short}")
}

fn run_check_head(args: &UpgradeArgs, ctx: &UpgradeCtx) -> Result<()> {
    let git_url = resolve_git_url(args)?;
    let remote_sha = git_ls_remote_head(&git_url)?;
    let from_version = installed_version_for_dir(&ctx.install_dir, ctx.receipt.as_ref());
    let local_commit = ctx
        .receipt
        .as_ref()
        .filter(|r| {
            r.channel == InstallChannel::Head && paths_match(&r.install_dir, &ctx.install_dir)
        })
        .and_then(|r| r.commit.clone());
    let available = !head_installed_matches(&ctx.install_dir, ctx.receipt.as_ref(), &remote_sha);
    let rep = UpgradeCheckReport {
        ok: true,
        channel: InstallChannel::Head,
        available,
        current_version: from_version,
        current_commit: local_commit.clone(),
        target_version: format!("head:{}", short_git_sha(&remote_sha)),
        target_commit: Some(remote_sha.clone()),
        target_triple: None,
        source: git_url,
    };
    emit_with_warnings(&rep, &[], ctx.mode, |st| {
        if rep.available {
            let cur = local_commit.as_deref().map_or("none", short_git_sha);
            format!(
                "{} {} (head) {} {} {}\n{}",
                st.warn_mark(),
                st.bold("upgrade available"),
                st.dim(&sanitize(cur)),
                st.arrow(),
                sanitize(short_git_sha(&remote_sha)),
                st.hint_line("  ", "run `img upgrade --head` to build & install"),
            )
        } else {
            format!(
                "{} up-to-date (head {})",
                st.ok_mark(),
                sanitize(short_git_sha(&remote_sha)),
            )
        }
    })
}

fn sync_head_checkout(git_url: &str, src_dir: &Path, force: bool) -> Result<String> {
    if !src_dir.join(".git").exists() {
        if let Some(parent) = src_dir.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        run_git_ok(
            None,
            &[
                OsStr::new("clone"),
                OsStr::new("--"),
                OsStr::new(git_url),
                src_dir.as_os_str(),
            ],
            "git clone",
        )?;
    } else {
        if !force {
            let status = run_git(
                Some(src_dir),
                &[OsStr::new("status"), OsStr::new("--porcelain")],
                "git status",
            )?;
            if !status.status.success() || !status.stdout.is_empty() {
                bail!(
                    "managed source directory '{}' has local changes (pass --force to override)",
                    src_dir.display()
                );
            }
        }
        run_git_ok(
            Some(src_dir),
            &[
                OsStr::new("fetch"),
                OsStr::new("--quiet"),
                OsStr::new("--"),
                OsStr::new(git_url),
                OsStr::new("HEAD"),
            ],
            "git fetch",
        )?;
        let ff = run_git(
            Some(src_dir),
            &[
                OsStr::new("merge"),
                OsStr::new("--ff-only"),
                OsStr::new("FETCH_HEAD"),
            ],
            "git merge --ff-only",
        )?;
        if !ff.status.success() {
            if !force {
                bail!(
                    "cannot fast-forward '{}' to upstream HEAD (pass --force to reset detached)",
                    src_dir.display()
                );
            }
            run_git_ok(
                Some(src_dir),
                &[
                    OsStr::new("checkout"),
                    OsStr::new("--quiet"),
                    OsStr::new("--force"),
                    OsStr::new("--detach"),
                    OsStr::new("FETCH_HEAD"),
                ],
                "git checkout FETCH_HEAD",
            )?;
        }
    }
    run_git_ok(
        Some(src_dir),
        &[OsStr::new("rev-parse"), OsStr::new("HEAD")],
        "git rev-parse HEAD",
    )
}

fn resolve_cargo_target_dir(cargo_bin: &OsStr, src_dir: &Path) -> PathBuf {
    if let Some(td) = std::env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(td);
        return if p.is_absolute() { p } else { src_dir.join(p) };
    }
    let meta = Command::new(cargo_bin)
        .current_dir(src_dir)
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .stdin(Stdio::null())
        .output();
    if let Ok(out) = meta
        && out.status.success()
        && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&out.stdout)
        && let Some(td) = v.get("target_directory").and_then(|x| x.as_str())
    {
        return PathBuf::from(td);
    }
    src_dir.join("target")
}

fn run_upgrade_head(args: &UpgradeArgs, ctx: &UpgradeCtx) -> Result<()> {
    let git_url = resolve_git_url(args)?;
    let src_dir = resolve_src_dir(args.src_dir.as_deref(), ctx.receipt.as_ref())?;
    let target_bin = ctx.install_dir.join(BIN_NAME);
    let lkg_bin = ctx.install_dir.join(LKG_BACKUP_NAME);
    let from_version = installed_version_for_dir(&ctx.install_dir, ctx.receipt.as_ref());
    let prev_commit = ctx
        .receipt
        .as_ref()
        .filter(|r| {
            r.channel == InstallChannel::Head && paths_match(&r.install_dir, &ctx.install_dir)
        })
        .and_then(|r| r.commit.clone());

    if args.dry_run {
        let remote_sha = git_ls_remote_head(&git_url)?;
        let rep = UpgradeActionReport {
            ok: true,
            action: UpgradeAction::Upgrade,
            channel: InstallChannel::Head,
            changed: false,
            dry_run: true,
            current_version: from_version,
            target_version: format!("head:{}", short_git_sha(&remote_sha)),
            commit: Some(remote_sha.clone()),
            sha256: None,
            binary_path: target_bin,
            lkg_path: lkg_bin,
            receipt_path: ctx.receipt_path.clone(),
            src_dir: Some(src_dir),
            source_url: Some(git_url),
            warnings: Vec::new(),
        };
        return emit_with_warnings(&rep, &[], ctx.mode, |st| {
            format!(
                "{} upgrade head {} {} {} {} {}",
                st.amber("[dry-run]"),
                st.dim(&sanitize(&rep.current_version)),
                st.arrow(),
                st.bold(&sanitize(short_git_sha(&remote_sha))),
                st.arrow(),
                sanitize(&rep.binary_path.display().to_string()),
            )
        });
    }

    let head_commit = sync_head_checkout(&git_url, &src_dir, args.force)?;
    if !args.force
        && head_installed_matches(&ctx.install_dir, ctx.receipt.as_ref(), &head_commit)
        && let Some(r) = ctx.receipt.as_ref()
    {
        let warnings = collect_upgrade_warnings(&ctx.install_dir);
        let rep = UpgradeActionReport {
            ok: true,
            action: UpgradeAction::Upgrade,
            channel: InstallChannel::Head,
            changed: false,
            dry_run: false,
            current_version: from_version,
            target_version: r.version.clone(),
            commit: Some(head_commit.clone()),
            sha256: None,
            binary_path: target_bin,
            lkg_path: lkg_bin,
            receipt_path: ctx.receipt_path.clone(),
            src_dir: Some(src_dir),
            source_url: Some(git_url),
            warnings: warnings.clone(),
        };
        return emit_with_warnings(&rep, &warnings, ctx.mode, |st| {
            format!(
                "{} img is already up-to-date (head {})",
                st.ok_mark(),
                sanitize(short_git_sha(&head_commit)),
            )
        });
    }

    let cargo_bin = std::env::var_os("CARGO")
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| OsString::from("cargo"));
    let head_build_version = resolve_head_build_version(&src_dir, &head_commit);
    let build_out = Command::new(&cargo_bin)
        .current_dir(&src_dir)
        .env(ENV_RELEASE_VERSION, &head_build_version)
        .args([
            "build",
            "--locked",
            "--release",
            "-p",
            "libimg-agent",
            "--bin",
            "img",
        ])
        .stdin(Stdio::null())
        .output()
        .context("run `cargo build --locked --release -p libimg-agent --bin img`")?;
    if !build_out.status.success() {
        bail!(
            "`cargo build --locked --release -p libimg-agent --bin img` failed:\n{}",
            String::from_utf8_lossy(&build_out.stderr).trim()
        );
    }

    let built_bin = resolve_cargo_target_dir(&cargo_bin, &src_dir)
        .join("release")
        .join(BIN_NAME);
    let built_ver = probe_binary_version(&built_bin, true)?;
    let (installed_bin, lkg_path) = atomic_install_binary(&built_bin, &ctx.install_dir)?;

    let canon_src = canonical_or_self(&src_dir);
    let next_receipt = InstallReceipt {
        schema_version: INSTALL_RECEIPT_SCHEMA_VERSION,
        channel: InstallChannel::Head,
        version: built_ver.clone(),
        commit: Some(head_commit.clone()),
        install_dir: canonical_or_self(&ctx.install_dir),
        src_dir: Some(canon_src.clone()),
        updated_at: now_utc_iso8601(),
    };
    write_install_receipt(&ctx.receipt_path, &next_receipt)?;

    let warnings = collect_upgrade_warnings(&ctx.install_dir);
    let rep = UpgradeActionReport {
        ok: true,
        action: UpgradeAction::Upgrade,
        channel: InstallChannel::Head,
        changed: true,
        dry_run: false,
        current_version: from_version,
        target_version: built_ver,
        commit: Some(head_commit.clone()),
        sha256: None,
        binary_path: installed_bin,
        lkg_path,
        receipt_path: ctx.receipt_path.clone(),
        src_dir: Some(canon_src),
        source_url: Some(git_url),
        warnings: warnings.clone(),
    };
    emit_with_warnings(&rep, &warnings, ctx.mode, |st| {
        let short = st.dim(short_git_sha(&head_commit));
        if rep.current_version == rep.target_version
            && prev_commit.as_deref() == Some(head_commit.as_str())
        {
            format!(
                "{} reinstalled {} {} (commit {short})",
                st.ok_mark(),
                st.bold("img"),
                sanitize(&rep.target_version),
            )
        } else {
            format!(
                "{} upgraded {} {} {} {} (commit {short})",
                st.ok_mark(),
                st.bold("img"),
                st.dim(&sanitize(&rep.current_version)),
                st.arrow(),
                sanitize(&rep.target_version),
            )
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    fn sample_receipt(dir: &Path, channel: InstallChannel, version: &str) -> InstallReceipt {
        InstallReceipt {
            schema_version: INSTALL_RECEIPT_SCHEMA_VERSION,
            channel,
            version: version.to_owned(),
            commit: None,
            install_dir: dir.to_path_buf(),
            src_dir: None,
            updated_at: "2027-01-01T00:00:00Z".to_owned(),
        }
    }

    #[test]
    fn url_validation_and_github_auth_scoping() {
        for ok in [
            "https://github.com/libimg/libimg/releases",
            "https://mirror.example.org:8443/releases",
            "http://127.0.0.1:8080/releases",
            "http://localhost:9000",
            "http://[::1]:8080/r",
        ] {
            assert!(validate_http_url(ok, "url").is_ok(), "expected ok: {ok}");
        }
        for bad in [
            "",
            "http://example.com/releases",
            "https://user:pass@github.com/libimg/libimg",
            "https://@github.com/libimg/libimg",
            "https://github.com:/releases",
            "https://github.com\\evil",
            "https://github.com/a b",
            "https://github.com/a\nb",
            "ftp://example.com/releases",
            "file:///tmp/releases",
            "not-a-url",
        ] {
            assert!(
                validate_http_url(bad, "url").is_err(),
                "expected err: {bad}"
            );
        }

        for ok in [
            "https://github.com/libimg/libimg.git",
            "ssh://git@github.com/libimg/libimg.git",
            "ssh://github.com/libimg/libimg.git",
            "file:///tmp/repo",
            "file://localhost/tmp/repo",
            "http://127.0.0.1:8080/repo.git",
        ] {
            assert!(validate_git_url(ok).is_ok(), "expected ok git: {ok}");
        }
        for bad in [
            "",
            "file:///",
            "file://evil.example/repo",
            "file://user@host/repo",
            "https://tok@github.com/libimg/libimg.git",
            "ssh://git:secret@github.com/libimg/libimg.git",
            "ssh://@github.com/libimg/libimg.git",
            "http://example.com/repo.git",
            "git://example.com/repo.git",
            "https://github.com/a\tb",
        ] {
            assert!(validate_git_url(bad).is_err(), "expected err git: {bad}");
        }

        assert!(is_github_auth_url("https://github.com/libimg/libimg"));
        assert!(is_github_auth_url("https://API.GITHUB.COM:443/repos/x"));
        assert!(!is_github_auth_url("https://github.com:8443/x"));
        assert!(!is_github_auth_url("https://github.com:/x"));
        assert!(!is_github_auth_url("http://github.com/x"));
        assert!(!is_github_auth_url("https://user@github.com/x"));
        assert!(!is_github_auth_url("https://evilgithub.com/x"));
        assert!(!is_github_auth_url("not a url"));

        assert_eq!(
            github_token_from("https://api.github.com/x", Some("  ghp_1 "), Some("ghp_2"))
                .as_deref(),
            Some("ghp_1")
        );
        assert_eq!(
            github_token_from("https://github.com/x", Some("bad\ntok"), Some("ghp_2")).as_deref(),
            Some("ghp_2")
        );
        assert_eq!(
            github_token_from("https://mirror.example.org/x", Some("ghp_1"), Some("ghp_2")),
            None
        );
        assert_eq!(
            scrub_secrets(
                "err ghp_secret and other",
                &[String::new(), "ghp_secret".to_owned()]
            ),
            "err [REDACTED] and other"
        );
    }

    #[test]
    fn tags_versions_targets_and_paths() {
        assert_eq!(normalize_release_tag("v0.1.202").unwrap(), "v0.1.202");
        assert_eq!(
            normalize_release_tag(" 0.1.5-rc_1 ").unwrap(),
            "v0.1.5-rc_1"
        );
        assert_eq!(normalize_release_tag("V1.2.3").unwrap(), "v1.2.3");
        for bad in [
            "", "   ", "v", "vv0.1.0", "v0.1..2", "v0.1.0/x", "-bad", "latest",
        ] {
            assert!(normalize_release_tag(bad).is_err(), "expected err: {bad}");
        }
        assert!(versions_match("v0.1.9", "0.1.9"));
        assert!(!versions_match("vv0.1.9", "0.1.9"));
        assert!(!versions_match("0.1.9+gabc1234", "v0.1.9"));

        assert_eq!(
            target_triple_for("x86_64", "linux").unwrap(),
            "x86_64-unknown-linux-gnu"
        );
        assert_eq!(
            target_triple_for("aarch64", "linux").unwrap(),
            "aarch64-unknown-linux-gnu"
        );
        assert_eq!(
            target_triple_for("x86_64", "macos").unwrap(),
            "x86_64-apple-darwin"
        );
        assert_eq!(
            target_triple_for("aarch64", "macos").unwrap(),
            "aarch64-apple-darwin"
        );
        assert!(target_triple_for("riscv64", "linux").is_err());

        assert_eq!(
            resolve_state_dir_from(Some(OsStr::new("/xdg")), Some(OsStr::new("/h")), None).unwrap(),
            PathBuf::from("/xdg/libimg")
        );
        assert_eq!(
            resolve_state_dir_from(Some(OsStr::new("relative")), Some(OsStr::new("/h")), None)
                .unwrap(),
            PathBuf::from("/h/.local/state/libimg")
        );
        assert_eq!(
            resolve_state_dir_from(None, Some(OsStr::new("")), Some(OsStr::new("/up"))).unwrap(),
            PathBuf::from("/up/.local/state/libimg")
        );
        assert!(resolve_state_dir_from(None, None, None).is_err());

        assert_eq!(
            resolve_install_dir_from(Some(Path::new("/opt/bin")), None, None).unwrap(),
            PathBuf::from("/opt/bin")
        );
        assert_eq!(
            resolve_install_dir_from(None, Some(Path::new("/usr/bin/img")), None).unwrap(),
            PathBuf::from("/usr/bin")
        );
        assert_eq!(
            resolve_install_dir_from(None, Some(Path::new("img")), Some(OsStr::new("/h"))).unwrap(),
            PathBuf::from("/h/.local/bin")
        );
        assert!(resolve_install_dir_from(None, None, None).is_err());

        let r_head = sample_receipt(Path::new("/b"), InstallChannel::Head, "0.1.2+g1234567");
        assert_eq!(
            resolve_channel(&UpgradeArgs::default(), Some(&r_head)),
            InstallChannel::Head
        );
        assert_eq!(
            resolve_channel(&UpgradeArgs::default(), None),
            InstallChannel::Release
        );
        assert_eq!(
            resolve_channel(
                &UpgradeArgs {
                    version: Some("v0.1.3".into()),
                    ..Default::default()
                },
                Some(&r_head)
            ),
            InstallChannel::Release
        );
        assert_eq!(short_git_sha("abc"), "abc");
        assert_eq!(short_git_sha("0123456789abcdef"), "0123456");
    }

    #[test]
    fn checksum_sums_latest_body_and_tar_listing_parsers() {
        let digest = "A".repeat(64);
        let lower = "a".repeat(64);
        let other = "b".repeat(64);
        let asset = "img-v0.1.9-x86_64-unknown-linux-gnu.tar.gz";

        let sums = format!("\nnothex foo\n{other}  other.tar.gz\n{digest} *dist/{asset}\n");
        assert_eq!(parse_sha256_file(sums.as_bytes(), asset).unwrap(), lower);
        assert_eq!(parse_sha256_file(digest.as_bytes(), asset).unwrap(), lower);
        assert!(parse_sha256_file(format!("{other}  other.tar.gz\n").as_bytes(), asset).is_err());
        assert!(parse_sha256_file(&[0xff], asset).is_err());

        assert_eq!(
            extract_release_tag_from_sha256sums(sums.as_bytes(), "x86_64-unknown-linux-gnu")
                .unwrap(),
            "v0.1.9"
        );
        let dup_same = format!("{lower}  {asset}\n{lower}  {asset}\n");
        assert_eq!(
            extract_release_tag_from_sha256sums(dup_same.as_bytes(), "x86_64-unknown-linux-gnu")
                .unwrap(),
            "v0.1.9"
        );
        let ambig =
            format!("{lower}  {asset}\n{other}  img-v0.1.10-x86_64-unknown-linux-gnu.tar.gz\n");
        assert!(
            extract_release_tag_from_sha256sums(ambig.as_bytes(), "x86_64-unknown-linux-gnu")
                .is_err()
        );
        assert!(
            extract_release_tag_from_sha256sums(b"onlyone\n", "x86_64-unknown-linux-gnu").is_err()
        );

        assert_eq!(
            parse_latest_body(br#"{"tag_name":"v0.1.7"}"#)
                .unwrap()
                .unwrap(),
            "v0.1.7"
        );
        assert_eq!(parse_latest_body(b"0.1.8\n").unwrap().unwrap(), "v0.1.8");
        assert!(parse_latest_body(b"<html></html>").is_none());
        assert!(parse_latest_body(b"{}").is_none());
        assert!(parse_latest_body(b"[]").is_none());
        assert!(parse_latest_body(b"").is_none());

        assert!(ct_eq_bytes(b"abc", b"abc"));
        assert!(!ct_eq_bytes(b"abc", b"abd"));
        assert!(!ct_eq_bytes(b"ab", b"abc"));

        assert!(
            validate_tar_listings(
                "drwxr-xr-x 0/0 0 pkg/\n-rwxr-xr-x 0/0 10 pkg/bin/img\n\n",
                "pkg/\n./pkg/bin/img\n\n"
            )
            .is_ok()
        );
        assert!(
            validate_tar_listings("lrwxrwxrwx 0/0 0 pkg/img -> /bin/sh\n", "pkg/img\n").is_err()
        );
        assert!(
            validate_tar_listings("hrwxr-xr-x 0/0 0 pkg/img link to x\n", "pkg/img\n").is_err()
        );
        assert!(validate_tar_listings("-rwxr-xr-x 0/0 1 /img\n", "/img\n").is_err());
        assert!(validate_tar_listings("-rwxr-xr-x 0/0 1 a\\b\n", "a\\b\n").is_err());
        assert!(validate_tar_listings("-rwxr-xr-x 0/0 1 ../img\n", "pkg/../img\n").is_err());
        assert!(validate_tar_listings("", "\n").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn receipt_symlink_and_fail_closed_version_matching() {
        let tmp = TempDir::new().unwrap();
        let bin_dir = tmp.path().join("bin");
        fs::create_dir_all(&bin_dir).unwrap();

        // Missing binary -> fail closed.
        assert_eq!(installed_version_for_dir(&bin_dir, None), "none");
        assert!(!release_installed_version_matches(&bin_dir, None, "v0.1.5"));
        assert!(!head_installed_matches(&bin_dir, None, "abcdef1"));

        // Corrupt/unprobeable binary -> fail closed even if receipt matches.
        let bin = bin_dir.join(BIN_NAME);
        fs::write(&bin, b"#!/bin/sh\nexit 1\n").unwrap();
        ensure_executable(&bin).unwrap();
        let r_rel = sample_receipt(&bin_dir, InstallChannel::Release, "v0.1.5");
        assert_eq!(installed_version_for_dir(&bin_dir, None), "unknown");
        assert_eq!(installed_version_for_dir(&bin_dir, Some(&r_rel)), "v0.1.5");
        assert!(!release_installed_version_matches(
            &bin_dir,
            Some(&r_rel),
            "v0.1.5"
        ));

        // Valid binary via symlinked dir matches canonical receipt.
        fs::write(&bin, b"#!/bin/sh\necho 'img 0.1.5'\n").unwrap();
        let alias_dir = tmp.path().join("bin-alias");
        std::os::unix::fs::symlink(&bin_dir, &alias_dir).unwrap();
        assert!(release_installed_version_matches(
            &alias_dir,
            Some(&r_rel),
            "v0.1.5"
        ));
        assert!(release_installed_version_matches(&bin_dir, None, "v0.1.5"));
        let r_head = sample_receipt(&bin_dir, InstallChannel::Head, "v0.1.5");
        assert!(!release_installed_version_matches(
            &bin_dir,
            Some(&r_head),
            "v0.1.5"
        ));

        // Receipt schema mismatch and symlink refusal.
        let receipt_path = tmp.path().join("state/install.json");
        write_install_receipt(&receipt_path, &r_rel).unwrap();
        assert_eq!(read_install_receipt(&receipt_path).unwrap().unwrap(), r_rel);
        fs::write(
            &receipt_path,
            r#"{"schema_version":99,"channel":"release","version":"v0.1.5","install_dir":"/b","updated_at":"t"}"#,
        )
        .unwrap();
        assert!(read_install_receipt(&receipt_path).is_err());
        let link_receipt = tmp.path().join("state/link.json");
        std::os::unix::fs::symlink(&receipt_path, &link_receipt).unwrap();
        assert!(write_install_receipt(&link_receipt, &r_rel).is_err());
        assert!(write_install_receipt(Path::new("bare.json"), &r_rel).is_err());

        // PATH shadow detection skips empty entries and non-executables.
        let nonexec_dir = tmp.path().join("nonexec");
        let shadow_dir = tmp.path().join("shadow");
        fs::create_dir_all(&nonexec_dir).unwrap();
        fs::create_dir_all(&shadow_dir).unwrap();
        fs::write(nonexec_dir.join(BIN_NAME), b"nope").unwrap();
        fs::write(shadow_dir.join(BIN_NAME), b"#!/bin/sh\n").unwrap();
        ensure_executable(&shadow_dir.join(BIN_NAME)).unwrap();
        let ok_path = format!(":{}:{}", nonexec_dir.display(), alias_dir.display());
        assert!(detect_path_shadow_warning_in(&bin_dir, Some(OsStr::new(&ok_path))).is_none());
        let bad_path = format!(":{}:{}", shadow_dir.display(), bin_dir.display());
        let warn = detect_path_shadow_warning_in(&bin_dir, Some(OsStr::new(&bad_path))).unwrap();
        assert!(warn.contains("precedes"), "{warn}");
        assert!(detect_path_shadow_warning_in(&bin_dir, Some(OsStr::new(""))).is_none());
        assert!(!is_executable_file(&nonexec_dir));

        // Non-git dir falls back to -head+g<sha> and reads workspace.package.version.
        let fake_src = tmp.path().join("src");
        fs::create_dir_all(&fake_src).unwrap();
        fs::write(
            fake_src.join("Cargo.toml"),
            "[workspace.package]\nversion = \"0.2.0\"\n",
        )
        .unwrap();
        assert_eq!(
            resolve_head_build_version(&fake_src, "abcdef0123456"),
            "0.2.0-head+gabcdef0"
        );
    }

    #[test]
    fn api_fallback_and_bounded_download_errors() {
        let server = Arc::new(tiny_http::Server::http("127.0.0.1:0").unwrap());
        let base = format!("http://{}", server.server_addr());
        let target = "x86_64-unknown-linux-gnu";
        let asset = format!("img-v0.1.9-{target}.tar.gz");
        let empty_asset = format!("img-v0.1.10-{target}.tar.gz");
        let payload = b"0123456789abcdef".to_vec();
        let payload_sha = hex::encode(Sha256::digest(&payload));
        let empty_sha = hex::encode(Sha256::digest(b""));
        let srv = Arc::clone(&server);
        let handle = thread::spawn(move || {
            for req in srv.incoming_requests() {
                let url = req.url().to_owned();
                let resp = match url.as_str() {
                    "/api-case/latest" => {
                        tiny_http::Response::from_string("").with_status_code(404)
                    }
                    "/api/latest" => tiny_http::Response::from_string(r#"{"tag_name":"v0.1.42"}"#),
                    "/redir-case/latest" => tiny_http::Response::from_string("")
                        .with_status_code(302)
                        .with_header(
                            tiny_http::Header::from_bytes("Location", "/redir-case/meta").unwrap(),
                        ),
                    "/redir-case/meta" => tiny_http::Response::from_string("v0.1.43\n"),
                    "/plain-case/latest" => tiny_http::Response::from_string("v0.1.44\n"),
                    "/big" => tiny_http::Response::from_string("x".repeat(32)),
                    u if u == format!("/dl/download/v0.1.9/{asset}.sha256") => {
                        tiny_http::Response::from_string(format!("{payload_sha}  {asset}\n"))
                    }
                    u if u == format!("/dl/download/v0.1.9/{asset}") => {
                        tiny_http::Response::from_data(payload.clone())
                    }
                    u if u == format!("/dl/download/v0.1.10/{empty_asset}.sha256") => {
                        tiny_http::Response::from_string(format!("{empty_sha}  {empty_asset}\n"))
                    }
                    u if u == format!("/dl/download/v0.1.10/{empty_asset}") => {
                        tiny_http::Response::from_data(Vec::new())
                    }
                    _ => tiny_http::Response::from_string("missing").with_status_code(404),
                };
                let _ = req.respond(resp);
            }
        });

        assert_eq!(
            resolve_latest_release_tag_with_api(
                &format!("{base}/api-case"),
                target,
                Some(&format!("{base}/api/latest")),
            )
            .unwrap(),
            "v0.1.42"
        );
        assert_eq!(
            resolve_latest_release_tag(&format!("{base}/redir-case"), target).unwrap(),
            "v0.1.43"
        );
        assert_eq!(
            resolve_latest_release_tag(&format!("{base}/plain-case"), target).unwrap(),
            "v0.1.44"
        );
        assert!(resolve_latest_release_tag(&format!("{base}/none"), target).is_err());

        let agent = build_http_agent(0);
        assert!(http_get_bounded(&agent, &format!("{base}/big"), "big", 8).is_err());

        let tmp = TempDir::new().unwrap();
        assert!(
            download_verified_release_archive_bounded(
                &format!("{base}/dl"),
                "v0.1.9",
                target,
                tmp.path(),
                8,
            )
            .is_err()
        );
        assert!(
            download_verified_release_archive_bounded(
                &format!("{base}/dl"),
                "v0.1.10",
                target,
                tmp.path(),
                1024,
            )
            .is_err()
        );
        assert!(
            download_verified_release_archive_bounded(
                &format!("{base}/dl"),
                "v0.1.11",
                target,
                tmp.path(),
                1024,
            )
            .is_err()
        );

        server.unblock();
        let _ = handle.join();
    }
}
