#![forbid(unsafe_code)]
#![cfg(unix)]

use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};

use serde_json::Value;
use sha2::{Digest, Sha256};
use tempfile::TempDir;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn current_target() -> &'static str {
    match (std::env::consts::ARCH, std::env::consts::OS) {
        ("x86_64", "linux") => "x86_64-unknown-linux-gnu",
        ("aarch64", "linux") => "aarch64-unknown-linux-gnu",
        ("x86_64", "macos") => "x86_64-apple-darwin",
        ("aarch64", "macos") => "aarch64-apple-darwin",
        (a, o) => panic!("unsupported test host {a}-{o}"),
    }
}

fn img_cmd(home: &Path, xdg: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_img"));
    for (k, _) in std::env::vars_os() {
        if let Some(s) = k.to_str()
            && (s.starts_with("IMG_") || s.starts_with("LIBIMG_"))
        {
            cmd.env_remove(k);
        }
    }
    cmd.env_remove("GITHUB_TOKEN")
        .env_remove("GH_TOKEN")
        .env_remove("CARGO_TARGET_DIR")
        .env_remove("NO_COLOR")
        .env_remove("CLICOLOR_FORCE")
        .env("HOME", home)
        .env("XDG_STATE_HOME", xdg)
        .stdin(Stdio::null());
    cmd
}

fn write_exec(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir");
    }
    fs::write(path, body).expect("write script");
    let mut perms = fs::metadata(path).expect("meta").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(path, perms).expect("chmod");
}

fn write_fake_img(path: &Path, version: &str) {
    write_exec(
        path,
        &format!("#!/bin/sh\nprintf 'img %s\\n' '{version}'\n"),
    );
}

fn read_bin_version(path: &Path) -> String {
    let out = Command::new(path)
        .arg("--version")
        .output()
        .expect("run fake img");
    assert!(out.status.success(), "version failed: {out:?}");
    String::from_utf8(out.stdout)
        .expect("utf8")
        .trim()
        .to_owned()
}

fn make_tarball(work: &Path, pkg_name: &str, reported_ver: Option<&str>, symlink: bool) -> Vec<u8> {
    let stage = work.join(format!("stage-{pkg_name}"));
    let _ = fs::remove_dir_all(&stage);
    let pkg_dir = stage.join(pkg_name);
    fs::create_dir_all(pkg_dir.join("bin")).expect("mkdir pkg");
    fs::write(pkg_dir.join("README.md"), "libimg\n").expect("readme");
    if let Some(ver) = reported_ver {
        write_fake_img(&pkg_dir.join("bin/img"), ver);
    }
    if symlink {
        std::os::unix::fs::symlink("/bin/sh", pkg_dir.join("bin/evil")).expect("symlink");
    }
    let out_tar = work.join(format!("{pkg_name}.tar.gz"));
    let status = Command::new("tar")
        .arg("-czf")
        .arg(&out_tar)
        .arg("-C")
        .arg(&stage)
        .arg(pkg_name)
        .status()
        .expect("tar");
    assert!(status.success(), "tar failed");
    fs::read(&out_tar).expect("read tar")
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn assert_ok(out: &Output, ctx: &str) -> String {
    assert!(
        out.status.success(),
        "{ctx} failed ({}):\nstdout: {}\nstderr: {}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let s = String::from_utf8(out.stdout.clone()).expect("utf8 stdout");
    assert!(!s.contains('\x1b'), "{ctx} leaked ANSI: {s}");
    s
}

fn assert_err(out: &Output, ctx: &str) -> String {
    assert!(
        !out.status.success(),
        "{ctx} unexpectedly succeeded:\nstdout: {}",
        String::from_utf8_lossy(&out.stdout),
    );
    String::from_utf8(out.stderr.clone()).expect("utf8 stderr")
}

#[derive(Clone)]
struct MockReply {
    status: u16,
    location: Option<String>,
    body: Vec<u8>,
}

struct MockServer {
    base_url: String,
    server: Arc<tiny_http::Server>,
    saw_auth: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl MockServer {
    fn start(routes: HashMap<String, MockReply>) -> Self {
        let server = Arc::new(tiny_http::Server::http("127.0.0.1:0").expect("bind tiny_http"));
        let base_url = format!("http://{}", server.server_addr());
        let saw_auth = Arc::new(AtomicBool::new(false));
        let srv = Arc::clone(&server);
        let auth_flag = Arc::clone(&saw_auth);
        let handle = thread::spawn(move || {
            for req in srv.incoming_requests() {
                if req.headers().iter().any(|h| h.field.equiv("Authorization")) {
                    auth_flag.store(true, Ordering::SeqCst);
                }
                let resp = if let Some(r) = routes.get(req.url()) {
                    let mut out =
                        tiny_http::Response::from_data(r.body.clone()).with_status_code(r.status);
                    if let Some(loc) = &r.location {
                        out = out.with_header(
                            tiny_http::Header::from_bytes("Location", loc.as_bytes())
                                .expect("header"),
                        );
                    }
                    out
                } else {
                    tiny_http::Response::from_data(b"not found".to_vec()).with_status_code(404)
                };
                let _ = req.respond(resp);
            }
        });
        Self {
            base_url,
            server,
            saw_auth,
            handle: Some(handle),
        }
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.server.unblock();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn git_run(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .current_dir(dir)
        .env("GIT_AUTHOR_NAME", "Test")
        .env("GIT_AUTHOR_EMAIL", "test@example.org")
        .env("GIT_COMMITTER_NAME", "Test")
        .env("GIT_COMMITTER_EMAIL", "test@example.org")
        .env("GIT_TERMINAL_PROMPT", "0")
        .args(args)
        .output()
        .expect("git");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .expect("utf8")
        .trim()
        .to_owned()
}

#[test]
fn version_stamping_and_build_rs_contract() {
    let tmp = TempDir::new().expect("tmp");
    let home = tmp.path().join("home");
    let xdg = tmp.path().join("xdg");
    let ver = assert_ok(
        &img_cmd(&home, &xdg).arg("--version").output().expect("ver"),
        "img --version",
    );
    let ver = ver.trim();
    assert!(ver.starts_with("img "), "unexpected: {ver}");
    if repo_root().join(".git").exists()
        && std::env::var("LIBIMG_RELEASE_VERSION")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .is_none()
    {
        assert!(
            ver.contains("+g"),
            "expected git-stamped version, got: {ver}"
        );
    }

    // Compile and invoke build.rs directly against full, shallow, worktree, and override cases.
    let build_bin = tmp.path().join("build_script");
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_owned());
    let compile = Command::new(rustc)
        .args(["--edition=2024", "-o"])
        .arg(&build_bin)
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("build.rs"))
        .output()
        .expect("rustc build.rs");
    assert_ok(&compile, "compile build.rs");

    // Explicit LIBIMG_RELEASE_VERSION wins.
    let ov = Command::new(&build_bin)
        .env("LIBIMG_RELEASE_VERSION", " 0.1.999 ")
        .env("CARGO_MANIFEST_DIR", tmp.path())
        .env("CARGO_PKG_VERSION", "0.1.0")
        .output()
        .expect("run build.rs");
    let ov_out = assert_ok(&ov, "build.rs override");
    assert!(ov_out.contains("cargo:rerun-if-env-changed=LIBIMG_RELEASE_VERSION"));
    assert!(ov_out.contains("cargo:rustc-env=LIBIMG_BUILD_VERSION=0.1.999"));

    // Control characters in LIBIMG_RELEASE_VERSION are rejected.
    let bad_ov = Command::new(&build_bin)
        .env("LIBIMG_RELEASE_VERSION", "0.1.1\ncargo:rustc-env=X=1")
        .output()
        .expect("run build.rs bad");
    assert!(!bad_ov.status.success());

    // Full repo with 2 commits -> 0.1.2+g<sha7> + HEAD rerun hint.
    let repo = tmp.path().join("repo");
    fs::create_dir_all(&repo).expect("mkdir repo");
    git_run(&repo, &["init", "-b", "main"]);
    fs::write(repo.join("a"), "1").expect("w");
    git_run(&repo, &["add", "a"]);
    git_run(&repo, &["commit", "-m", "c1"]);
    fs::write(repo.join("a"), "2").expect("w");
    git_run(&repo, &["commit", "-am", "c2"]);
    let sha = git_run(&repo, &["rev-parse", "HEAD"]);
    let short = &sha[..7];

    let full = Command::new(&build_bin)
        .env_remove("LIBIMG_RELEASE_VERSION")
        .env("CARGO_MANIFEST_DIR", &repo)
        .env("CARGO_PKG_VERSION", "0.1.0")
        .output()
        .expect("run build.rs full");
    let full_out = assert_ok(&full, "build.rs full");
    assert!(
        full_out.contains(&format!(
            "cargo:rustc-env=LIBIMG_BUILD_VERSION=0.1.2+g{short}"
        )),
        "{full_out}"
    );
    assert!(full_out.contains("cargo:rerun-if-changed="), "{full_out}");
    assert!(full_out.contains("/HEAD"), "{full_out}");

    // Shallow clone -> 0.1.0-head+g<sha7> + shallow rerun hint.
    let shallow = tmp.path().join("shallow");
    git_run(
        tmp.path(),
        &[
            "clone",
            "--depth",
            "1",
            &format!("file://{}", repo.display()),
            shallow.to_str().expect("utf8"),
        ],
    );
    let sh_out = assert_ok(
        &Command::new(&build_bin)
            .env_remove("LIBIMG_RELEASE_VERSION")
            .env("CARGO_MANIFEST_DIR", &shallow)
            .env("CARGO_PKG_VERSION", "0.1.0")
            .output()
            .expect("run build.rs shallow"),
        "build.rs shallow",
    );
    assert!(
        sh_out.contains(&format!(
            "cargo:rustc-env=LIBIMG_BUILD_VERSION=0.1.0-head+g{short}"
        )),
        "{sh_out}"
    );
    assert!(sh_out.contains("/shallow"), "{sh_out}");
}

#[test]
fn upgrade_release_lifecycle_rollback_shadow_and_errors() {
    let tmp = TempDir::new().expect("tmp");
    let home = tmp.path().join("home");
    let xdg = tmp.path().join("xdg");
    let bin_dir = tmp.path().join("bin");
    let shadow_dir = tmp.path().join("shadow");
    let work = tmp.path().join("work");
    fs::create_dir_all(&work).expect("mkdir");
    fs::create_dir_all(&bin_dir).expect("mkdir");
    let target = current_target();

    let pkg10 = format!("img-v0.1.10-{target}");
    let tar10 = make_tarball(&work, &pkg10, Some("0.1.10"), false);
    let sha10 = sha256_hex(&tar10);

    let pkg11 = format!("img-v0.1.11-{target}");
    let tar11 = make_tarball(&work, &pkg11, Some("0.1.11"), false);
    let sha11 = sha256_hex(&tar11);

    let pkg_badsha = format!("img-v0.1.12-{target}");
    let tar_badsha = make_tarball(&work, &pkg_badsha, Some("0.1.12"), false);

    let pkg_badver = format!("img-v0.1.13-{target}");
    let tar_badver = make_tarball(&work, &pkg_badver, Some("0.1.99"), false);
    let sha_badver = sha256_hex(&tar_badver);

    let pkg_nobin = format!("img-v0.1.14-{target}");
    let tar_nobin = make_tarball(&work, &pkg_nobin, None, false);
    let sha_nobin = sha256_hex(&tar_nobin);

    let pkg_sym = format!("img-v0.1.15-{target}");
    let tar_sym = make_tarball(&work, &pkg_sym, Some("0.1.15"), true);
    let sha_sym = sha256_hex(&tar_sym);

    let pkg_corrupt = format!("img-v0.1.16-{target}");
    let tar_corrupt = b"not a gzip tarball".to_vec();
    let sha_corrupt = sha256_hex(&tar_corrupt);

    let pkg_noarchive = format!("img-v0.1.17-{target}");

    let mut routes = HashMap::new();
    let mut add_ok = |path: String, body: Vec<u8>| {
        routes.insert(
            path,
            MockReply {
                status: 200,
                location: None,
                body,
            },
        );
    };
    for (tag, pkg, tar, sha) in [
        ("v0.1.10", &pkg10, &tar10, sha10.clone()),
        ("v0.1.11", &pkg11, &tar11, sha11.clone()),
        ("v0.1.12", &pkg_badsha, &tar_badsha, "0".repeat(64)),
        ("v0.1.13", &pkg_badver, &tar_badver, sha_badver),
        ("v0.1.14", &pkg_nobin, &tar_nobin, sha_nobin),
        ("v0.1.15", &pkg_sym, &tar_sym, sha_sym),
        ("v0.1.16", &pkg_corrupt, &tar_corrupt, sha_corrupt),
    ] {
        add_ok(
            format!("/releases/download/{tag}/{pkg}.tar.gz"),
            tar.clone(),
        );
        add_ok(
            format!("/releases/download/{tag}/{pkg}.tar.gz.sha256"),
            format!("{sha}  {pkg}.tar.gz\n").into_bytes(),
        );
    }
    add_ok(
        format!("/releases/download/v0.1.17/{pkg_noarchive}.tar.gz.sha256"),
        format!("{sha10}  {pkg_noarchive}.tar.gz\n").into_bytes(),
    );
    add_ok(
        "/sums/latest/download/SHA256SUMS".to_owned(),
        format!("{sha10}  {pkg10}.tar.gz\n").into_bytes(),
    );
    routes.insert(
        "/releases/latest".to_owned(),
        MockReply {
            status: 302,
            location: Some("https://github.com/libimg/libimg/releases/tag/v0.1.10?x=1".to_owned()),
            body: Vec::new(),
        },
    );
    let server = MockServer::start(routes);
    let rel_url = format!("{}/releases", server.base_url);
    let sums_url = format!("{}/sums", server.base_url);
    let clean_path = format!(
        "{}:{}",
        bin_dir.display(),
        std::env::var("PATH").unwrap_or_default()
    );

    // --help and --status (default dir = current exe, and missing binary with broken IMG_CONFIG).
    let help = assert_ok(
        &img_cmd(&home, &xdg)
            .args(["upgrade", "--help"])
            .output()
            .expect("help"),
        "upgrade --help",
    );
    assert!(help.contains("--version <TAG>"), "{help}");
    assert!(help.contains("--rollback"), "{help}");

    let self_status = assert_ok(
        &img_cmd(&home, &xdg)
            .env("IMG_CONFIG", "/nonexistent/broken.toml")
            .args(["upgrade", "--status", "--json"])
            .output()
            .expect("self status"),
        "self status",
    );
    let self_v: Value = serde_json::from_str(&self_status).expect("json");
    assert_eq!(self_v["ok"], true);
    assert_eq!(self_v["binary_exists"], true);

    let missing_status = assert_ok(
        &img_cmd(&home, &xdg)
            .args(["upgrade", "--status", "--dir"])
            .arg(&bin_dir)
            .output()
            .expect("missing status"),
        "missing status",
    );
    assert!(missing_status.contains("img none"), "{missing_status}");
    assert!(missing_status.contains("(missing)"), "{missing_status}");

    // Rollback without .img.lkg fails cleanly with structured JSON error.
    let no_lkg = assert_err(
        &img_cmd(&home, &xdg)
            .args(["upgrade", "--rollback", "--json", "--dir"])
            .arg(&bin_dir)
            .output()
            .expect("no lkg"),
        "rollback without lkg",
    );
    let err_v: Value = serde_json::from_str(&no_lkg).expect("err json");
    assert_eq!(err_v["code"], "UPGRADE_FAILED");

    // Seed 0.1.0 binary in bin_dir.
    let target_bin = bin_dir.join("img");
    let lkg_bin = bin_dir.join(".img.lkg");
    write_fake_img(&target_bin, "0.1.0");

    // --check (human via 302 redirect, JSON via SHA256SUMS fallback), with tokens set (must not leak).
    let chk_h = assert_ok(
        &img_cmd(&home, &xdg)
            .env("GITHUB_TOKEN", "ghp_must_not_leak")
            .env("GH_TOKEN", "gho_must_not_leak")
            .args(["upgrade", "--release", "--check", "--release-base-url"])
            .arg(&rel_url)
            .arg("--dir")
            .arg(&bin_dir)
            .output()
            .expect("check"),
        "check release human",
    );
    assert!(chk_h.contains("upgrade available"), "{chk_h}");
    assert!(chk_h.contains("v0.1.10"), "{chk_h}");

    let chk_sums = assert_ok(
        &img_cmd(&home, &xdg)
            .args(["upgrade", "--check", "--json", "--release-base-url"])
            .arg(&sums_url)
            .arg("--dir")
            .arg(&bin_dir)
            .output()
            .expect("check sums"),
        "check sums",
    );
    let chk_v: Value = serde_json::from_str(&chk_sums).expect("json");
    assert_eq!(chk_v["available"], true);
    assert_eq!(chk_v["current_version"], "0.1.0");
    assert_eq!(chk_v["target_version"], "v0.1.10");

    // --dry-run leaves binary at 0.1.0.
    let dry = assert_ok(
        &img_cmd(&home, &xdg)
            .args(["upgrade", "--release", "--dry-run", "--release-base-url"])
            .arg(&rel_url)
            .arg("--dir")
            .arg(&bin_dir)
            .output()
            .expect("dry"),
        "dry-run release",
    );
    assert!(dry.contains("[dry-run]"), "{dry}");
    assert_eq!(read_bin_version(&target_bin), "img 0.1.0");
    assert!(!lkg_bin.exists());

    // Upgrade 0.1.0 -> v0.1.10 (human), creating .img.lkg and install.json.
    let up = assert_ok(
        &img_cmd(&home, &xdg)
            .env("PATH", &clean_path)
            .env("GITHUB_TOKEN", "ghp_must_not_leak")
            .args(["upgrade", "--release", "--release-base-url"])
            .arg(&rel_url)
            .arg("--dir")
            .arg(&bin_dir)
            .output()
            .expect("upgrade"),
        "upgrade 0.1.10",
    );
    assert!(up.contains("upgraded img 0.1.0"), "{up}");
    assert_eq!(read_bin_version(&target_bin), "img 0.1.10");
    assert_eq!(read_bin_version(&lkg_bin), "img 0.1.0");
    let receipt_path = xdg.join("libimg/install.json");
    assert!(receipt_path.is_file());

    // Idempotent re-run + --check up-to-date + --force reinstall.
    let noop = assert_ok(
        &img_cmd(&home, &xdg)
            .env("PATH", &clean_path)
            .args(["upgrade", "--version", "latest", "--release-base-url"])
            .arg(&rel_url)
            .arg("--dir")
            .arg(&bin_dir)
            .output()
            .expect("noop"),
        "upgrade noop",
    );
    assert!(noop.contains("already up-to-date"), "{noop}");

    let chk_ok = assert_ok(
        &img_cmd(&home, &xdg)
            .args(["upgrade", "--check", "--release-base-url"])
            .arg(&rel_url)
            .arg("--dir")
            .arg(&bin_dir)
            .output()
            .expect("chk ok"),
        "check up-to-date",
    );
    assert!(chk_ok.contains("up-to-date"), "{chk_ok}");

    let force = assert_ok(
        &img_cmd(&home, &xdg)
            .env("PATH", &clean_path)
            .args(["upgrade", "--release", "--force", "--release-base-url"])
            .arg(&rel_url)
            .arg("--dir")
            .arg(&bin_dir)
            .output()
            .expect("force"),
        "force reinstall",
    );
    assert!(force.contains("reinstalled img v0.1.10"), "{force}");

    // Upgrade to specific --version 0.1.11 via LIBIMG_RELEASE_BASE_URL + PATH shadow warning (JSON + human).
    write_fake_img(&shadow_dir.join("img"), "0.0.1");
    let shadowed_path = format!("{}:{}", shadow_dir.display(), clean_path);
    let up11_raw = img_cmd(&home, &xdg)
        .env("PATH", &shadowed_path)
        .env("LIBIMG_RELEASE_BASE_URL", &rel_url)
        .args(["upgrade", "--version", "0.1.11", "--json", "--install-dir"])
        .arg(&bin_dir)
        .output()
        .expect("up11");
    let up11 = assert_ok(&up11_raw, "upgrade 0.1.11 json");
    assert!(up11_raw.stderr.is_empty(), "json mode leaked stderr");
    let up11_v: Value = serde_json::from_str(&up11).expect("json");
    assert_eq!(up11_v["changed"], true);
    assert_eq!(up11_v["target_version"], "v0.1.11");
    assert_eq!(up11_v["sha256"], sha11);
    assert!(
        up11_v["warnings"][0]
            .as_str()
            .unwrap_or("")
            .contains("precedes"),
        "{up11_v}"
    );
    assert_eq!(read_bin_version(&target_bin), "img 0.1.11");
    assert_eq!(read_bin_version(&lkg_bin), "img 0.1.10");

    // Status in human mode prints shadow warning to stderr.
    let st_raw = img_cmd(&home, &xdg)
        .env("PATH", &shadowed_path)
        .args(["upgrade", "--status", "--dir"])
        .arg(&bin_dir)
        .output()
        .expect("status");
    let st_out = assert_ok(&st_raw, "status human");
    assert!(st_out.contains("v0.1.11 (release)"), "{st_out}");
    assert!(
        String::from_utf8_lossy(&st_raw.stderr).contains("precedes"),
        "missing shadow warning"
    );

    // Failure cases leave installed 0.1.11 untouched.
    for (tag, needle) in [
        ("v0.1.12", "SHA-256 mismatch"),
        ("v0.1.13", "reported version '0.1.99'"),
        ("v0.1.14", "did not contain a valid 'img' binary"),
        ("v0.1.15", "unsafe non-regular entry"),
        ("v0.1.16", "failed inspecting release archive"),
        ("v0.1.17", "HTTP 404"),
        ("v0.1..2", "invalid release tag"),
        ("bad", "invalid release tag"),
    ] {
        let err = assert_err(
            &img_cmd(&home, &xdg)
                .args(["upgrade", "--version", tag, "--release-base-url"])
                .arg(&rel_url)
                .arg("--dir")
                .arg(&bin_dir)
                .output()
                .expect("err case"),
            tag,
        );
        assert!(
            err.contains(needle),
            "tag {tag}: expected {needle} in {err}"
        );
        assert_eq!(read_bin_version(&target_bin), "img 0.1.11");
    }

    // Invalid base URLs & secret scrubbing.
    let bad_q = assert_err(
        &img_cmd(&home, &xdg)
            .args([
                "upgrade",
                "--check",
                "--release-base-url",
                "https://example.org/r?x=1",
            ])
            .output()
            .expect("bad q"),
        "query url",
    );
    assert!(bad_q.contains("query string"), "{bad_q}");

    let scrub = assert_err(
        &img_cmd(&home, &xdg)
            .env("GITHUB_TOKEN", "ghp_super_secret_99")
            .args([
                "upgrade",
                "--check",
                "--release-base-url",
                "not-a-url-ghp_super_secret_99",
            ])
            .output()
            .expect("scrub"),
        "scrub",
    );
    assert!(
        !scrub.contains("ghp_super_secret_99"),
        "leaked token: {scrub}"
    );
    assert!(scrub.contains("[REDACTED]"), "{scrub}");

    // Rollback --dry-run, then corrupt receipt (fails --status, recovered by --rollback).
    let rb_dry = assert_ok(
        &img_cmd(&home, &xdg)
            .args(["upgrade", "--rollback", "--dry-run", "--dir"])
            .arg(&bin_dir)
            .output()
            .expect("rb dry"),
        "rollback dry-run",
    );
    assert!(rb_dry.contains("[dry-run] rollback"), "{rb_dry}");
    assert_eq!(read_bin_version(&target_bin), "img 0.1.11");

    fs::write(&receipt_path, "{broken json").expect("corrupt");
    let bad_st = assert_err(
        &img_cmd(&home, &xdg)
            .args(["upgrade", "--status", "--dir"])
            .arg(&bin_dir)
            .output()
            .expect("bad status"),
        "corrupt receipt status",
    );
    assert!(bad_st.contains("parse install receipt"), "{bad_st}");

    let rb_raw = img_cmd(&home, &xdg)
        .env("PATH", &clean_path)
        .args(["upgrade", "--rollback", "--dir"])
        .arg(&bin_dir)
        .output()
        .expect("rollback");
    let rb = assert_ok(&rb_raw, "rollback");
    assert!(rb.contains("rolled back img to 0.1.10"), "{rb}");
    assert!(
        String::from_utf8_lossy(&rb_raw.stderr).contains("ignoring unreadable install receipt")
    );
    assert_eq!(read_bin_version(&target_bin), "img 0.1.10");

    assert!(
        !server.saw_auth.load(Ordering::SeqCst),
        "Authorization header must never be sent to non-GitHub mirror"
    );
}

#[test]
fn upgrade_head_lifecycle_and_git_guards() {
    let tmp = TempDir::new().expect("tmp");
    let home = tmp.path().join("home");
    let xdg = tmp.path().join("xdg");
    let bin_dir = tmp.path().join("bin");
    let src_dir = tmp.path().join("managed/src");
    let remote = tmp.path().join("remote");
    fs::create_dir_all(&remote).expect("mkdir remote");
    fs::create_dir_all(&bin_dir).expect("mkdir bin");
    git_run(&remote, &["init", "-b", "main"]);
    let git_url = format!("file://{}", remote.display());

    // Empty remote fails cleanly.
    let empty_err = assert_err(
        &img_cmd(&home, &xdg)
            .args(["upgrade", "--head", "--check", "--git-url"])
            .arg(&git_url)
            .arg("--dir")
            .arg(&bin_dir)
            .output()
            .expect("empty"),
        "empty remote",
    );
    assert!(empty_err.contains("no HEAD commit"), "{empty_err}");

    fs::write(
        remote.join("Cargo.toml"),
        "[workspace.package]\nversion = \"0.1.0\"\n",
    )
    .expect("cargo.toml");
    fs::write(remote.join(".gitignore"), "target/\n").expect("gitignore");
    git_run(&remote, &["add", "."]);
    git_run(&remote, &["commit", "-m", "init"]);
    let c1 = git_run(&remote, &["rev-parse", "HEAD"]);

    let mock_cargo = tmp.path().join("mock-cargo");
    let meta_target = tmp.path().join("meta-target");
    write_exec(
        &mock_cargo,
        &format!(
            "#!/bin/sh\nset -eu\n\
             if [ \"${{MOCK_CARGO_FAIL:-0}}\" = \"1\" ]; then echo 'boom' >&2; exit 1; fi\n\
             if [ \"$1\" = \"metadata\" ]; then\n\
               printf '{{\"target_directory\":\"%s\"}}\\n' '{}'\n\
               exit 0\n\
             fi\n\
             td=\"${{CARGO_TARGET_DIR:-{}}}\"\n\
             case \"$td\" in /*) ;; *) td=\"$(pwd)/$td\" ;; esac\n\
             mkdir -p \"$td/release\"\n\
             printf '#!/bin/sh\\nprintf \"img %%s\\\\n\" \"%s\"\\n' \"$LIBIMG_RELEASE_VERSION\" > \"$td/release/img\"\n\
             chmod 0755 \"$td/release/img\"\n",
            meta_target.display(),
            meta_target.display(),
        ),
    );
    let clean_path = format!(
        "{}:{}",
        bin_dir.display(),
        std::env::var("PATH").unwrap_or_default()
    );

    // --check and --dry-run (human).
    let chk = assert_ok(
        &img_cmd(&home, &xdg)
            .args(["upgrade", "--head", "--check", "--git-url"])
            .arg(&git_url)
            .arg("--dir")
            .arg(&bin_dir)
            .output()
            .expect("chk"),
        "head check",
    );
    assert!(chk.contains("upgrade available (head)"), "{chk}");

    let dry = assert_ok(
        &img_cmd(&home, &xdg)
            .args(["upgrade", "--head", "--dry-run", "--git-url"])
            .arg(&git_url)
            .arg("--src-dir")
            .arg(&src_dir)
            .arg("--dir")
            .arg(&bin_dir)
            .output()
            .expect("dry"),
        "head dry-run",
    );
    assert!(dry.contains("[dry-run] upgrade head"), "{dry}");
    assert!(!src_dir.exists());

    // Initial clone + build via cargo metadata target_directory.
    let up1 = assert_ok(
        &img_cmd(&home, &xdg)
            .env("PATH", &clean_path)
            .env("CARGO", &mock_cargo)
            .args(["upgrade", "--head", "--git-url"])
            .arg(&git_url)
            .arg("--src-dir")
            .arg(&src_dir)
            .arg("--dir")
            .arg(&bin_dir)
            .output()
            .expect("up1"),
        "head install",
    );
    let expected_v1 = format!("0.1.1+g{}", &c1[..7]);
    assert!(up1.contains(&expected_v1), "{up1}");
    assert_eq!(
        read_bin_version(&bin_dir.join("img")),
        format!("img {expected_v1}")
    );

    // Status records head commit; check & upgrade are idempotent.
    let st = assert_ok(
        &img_cmd(&home, &xdg)
            .env("PATH", &clean_path)
            .args(["upgrade", "--status", "--dir"])
            .arg(&bin_dir)
            .output()
            .expect("status"),
        "head status",
    );
    assert!(st.contains(&format!("commit {}", &c1[..7])), "{st}");

    let chk_ok = assert_ok(
        &img_cmd(&home, &xdg)
            .env("LIBIMG_GIT_URL", &git_url)
            .args(["upgrade", "--check", "--dir"])
            .arg(&bin_dir)
            .output()
            .expect("chk ok"),
        "head check ok",
    );
    assert!(chk_ok.contains("up-to-date (head"), "{chk_ok}");

    let noop = assert_ok(
        &img_cmd(&home, &xdg)
            .env("PATH", &clean_path)
            .env("CARGO", &mock_cargo)
            .env("LIBIMG_GIT_URL", &git_url)
            .args(["upgrade", "--dir"])
            .arg(&bin_dir)
            .output()
            .expect("noop"),
        "head noop",
    );
    assert!(noop.contains("already up-to-date (head"), "{noop}");

    // --force reinstall with relative CARGO_TARGET_DIR.
    let reins = assert_ok(
        &img_cmd(&home, &xdg)
            .env("PATH", &clean_path)
            .env("CARGO", &mock_cargo)
            .env("CARGO_TARGET_DIR", "target")
            .env("LIBIMG_GIT_URL", &git_url)
            .args(["upgrade", "--head", "--force", "--dir"])
            .arg(&bin_dir)
            .output()
            .expect("reins"),
        "head force reinstall",
    );
    assert!(reins.contains("reinstalled img"), "{reins}");

    // Dirty checkout rejected without --force.
    fs::write(src_dir.join("dirty.txt"), "x").expect("dirty");
    let dirty_err = assert_err(
        &img_cmd(&home, &xdg)
            .env("CARGO", &mock_cargo)
            .env("LIBIMG_GIT_URL", &git_url)
            .args(["upgrade", "--head", "--dir"])
            .arg(&bin_dir)
            .output()
            .expect("dirty"),
        "dirty head",
    );
    assert!(dirty_err.contains("local changes"), "{dirty_err}");

    // Commit locally to diverge from new upstream commit.
    git_run(&src_dir, &["add", "dirty.txt"]);
    git_run(&src_dir, &["commit", "-m", "local"]);
    fs::write(remote.join("note.txt"), "v2").expect("note");
    git_run(&remote, &["add", "note.txt"]);
    git_run(&remote, &["commit", "-m", "c2"]);
    let c2 = git_run(&remote, &["rev-parse", "HEAD"]);

    let div_err = assert_err(
        &img_cmd(&home, &xdg)
            .env("CARGO", &mock_cargo)
            .env("LIBIMG_GIT_URL", &git_url)
            .args(["upgrade", "--head", "--dir"])
            .arg(&bin_dir)
            .output()
            .expect("div"),
        "diverged head",
    );
    assert!(div_err.contains("cannot fast-forward"), "{div_err}");

    // Failing cargo build leaves v1 intact.
    let fail_err = assert_err(
        &img_cmd(&home, &xdg)
            .env("CARGO", &mock_cargo)
            .env("MOCK_CARGO_FAIL", "1")
            .env("LIBIMG_GIT_URL", &git_url)
            .args(["upgrade", "--head", "--force", "--dir"])
            .arg(&bin_dir)
            .output()
            .expect("fail"),
        "cargo fail",
    );
    assert!(fail_err.contains("boom"), "{fail_err}");
    assert_eq!(
        read_bin_version(&bin_dir.join("img")),
        format!("img {expected_v1}")
    );

    // Succeeding build upgrades to c2 (0.1.2+g<c2>).
    let up2 = assert_ok(
        &img_cmd(&home, &xdg)
            .env("PATH", &clean_path)
            .env("CARGO", &mock_cargo)
            .env("LIBIMG_GIT_URL", &git_url)
            .args(["upgrade", "--head", "--json", "--dir"])
            .arg(&bin_dir)
            .output()
            .expect("up2"),
        "head upgrade c2",
    );
    let up2_v: Value = serde_json::from_str(&up2).expect("json");
    assert_eq!(up2_v["changed"], true);
    assert_eq!(up2_v["commit"], c2);
    assert_eq!(up2_v["target_version"], format!("0.1.2+g{}", &c2[..7]));
}

#[test]
fn install_sh_smoke_file_mirror_lkg_and_guards() {
    let tmp = TempDir::new().expect("tmp");
    let script = repo_root().join("install.sh");
    let target = current_target();
    let work = tmp.path().join("work");
    let mock = tmp.path().join("releases");
    let home = tmp.path().join("home");
    let xdg = tmp.path().join("xdg");
    let bin_dir = tmp.path().join("bin");
    let shadow_dir = tmp.path().join("shadow");
    fs::create_dir_all(mock.join("download/v0.1.10")).expect("mkdir");
    fs::create_dir_all(mock.join("download/v0.1.11")).expect("mkdir");
    fs::create_dir_all(mock.join("download/v0.1.12")).expect("mkdir");
    fs::create_dir_all(mock.join("latest/download")).expect("mkdir");
    fs::create_dir_all(&home).expect("mkdir");
    fs::create_dir_all(&xdg).expect("mkdir");

    let pkg10 = format!("img-v0.1.10-{target}");
    let tar10 = make_tarball(&work, &pkg10, Some("0.1.10"), false);
    let sha10 = format!("{}  {pkg10}.tar.gz\n", sha256_hex(&tar10));
    fs::write(
        mock.join(format!("download/v0.1.10/{pkg10}.tar.gz")),
        &tar10,
    )
    .expect("w");
    fs::write(
        mock.join(format!("download/v0.1.10/{pkg10}.tar.gz.sha256")),
        &sha10,
    )
    .expect("w");
    fs::write(mock.join("latest/download/SHA256SUMS"), &sha10).expect("w");

    // v0.1.11: bad sha; v0.1.12: mismatched binary version.
    let pkg11 = format!("img-v0.1.11-{target}");
    let tar11 = make_tarball(&work, &pkg11, Some("0.1.11"), false);
    fs::write(
        mock.join(format!("download/v0.1.11/{pkg11}.tar.gz")),
        &tar11,
    )
    .expect("w");
    fs::write(
        mock.join(format!("download/v0.1.11/{pkg11}.tar.gz.sha256")),
        format!("{}  {pkg11}.tar.gz\n", "0".repeat(64)),
    )
    .expect("w");

    let pkg12 = format!("img-v0.1.12-{target}");
    let tar12 = make_tarball(&work, &pkg12, Some("0.1.99"), false);
    fs::write(
        mock.join(format!("download/v0.1.12/{pkg12}.tar.gz")),
        &tar12,
    )
    .expect("w");
    fs::write(
        mock.join(format!("download/v0.1.12/{pkg12}.tar.gz.sha256")),
        format!("{}  {pkg12}.tar.gz\n", sha256_hex(&tar12)),
    )
    .expect("w");

    let base = format!("file://{}", mock.display());

    // --dry-run does not create bin_dir.
    let dry = assert_ok(
        &Command::new("sh")
            .arg(&script)
            .env("HOME", &home)
            .env("XDG_STATE_HOME", &xdg)
            .args(["--release-base-url", &base, "--dir"])
            .arg(&bin_dir)
            .args(["--no-modify-path", "--dry-run"])
            .output()
            .expect("dry"),
        "install.sh dry-run",
    );
    assert!(dry.contains("[dry-run]"), "{dry}");
    assert!(!bin_dir.exists());

    // Seed 0.1.0 and install latest (v0.1.10) with a shadowing binary on PATH.
    write_fake_img(&bin_dir.join("img"), "0.1.0");
    write_fake_img(&shadow_dir.join("img"), "0.0.1");
    let shadowed_path = format!(
        "{}:{}",
        shadow_dir.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let inst = Command::new("sh")
        .arg(&script)
        .env("HOME", &home)
        .env("XDG_STATE_HOME", &xdg)
        .env("PATH", &shadowed_path)
        .args(["--release-base-url", &base, "--dir"])
        .arg(&bin_dir)
        .args(["--no-modify-path", "--yes"])
        .output()
        .expect("install");
    assert_ok(&inst, "install.sh install");
    assert!(
        String::from_utf8_lossy(&inst.stderr).contains("precedes"),
        "expected PATH shadow warning: {}",
        String::from_utf8_lossy(&inst.stderr)
    );
    assert_eq!(read_bin_version(&bin_dir.join("img")), "img 0.1.10");
    assert_eq!(read_bin_version(&bin_dir.join(".img.lkg")), "img 0.1.0");

    // Receipt is readable by `img upgrade --status --json`.
    let st = assert_ok(
        &img_cmd(&home, &xdg)
            .args(["upgrade", "--status", "--json", "--dir"])
            .arg(&bin_dir)
            .output()
            .expect("status"),
        "status after install.sh",
    );
    let st_v: Value = serde_json::from_str(&st).expect("json");
    assert_eq!(st_v["receipt"]["channel"], "release");
    assert_eq!(st_v["receipt"]["version"], "v0.1.10");
    assert_eq!(st_v["lkg_exists"], true);

    // Bad sha, bad version, invalid tag, and conflicting flags all fail without touching 0.1.10.
    for args in [
        vec!["--version", "v0.1.11"],
        vec!["--version", "v0.1.12"],
        vec!["--version", "bad"],
        vec!["--version", "v0.1..2"],
        vec!["--release", "--head"],
    ] {
        let out = Command::new("sh")
            .arg(&script)
            .env("HOME", &home)
            .env("XDG_STATE_HOME", &xdg)
            .args(["--release-base-url", &base, "--dir"])
            .arg(&bin_dir)
            .args(["--no-modify-path", "--yes"])
            .args(&args)
            .output()
            .expect("bad install");
        assert_err(&out, &format!("install.sh {args:?}"));
        assert_eq!(read_bin_version(&bin_dir.join("img")), "img 0.1.10");
    }
}
