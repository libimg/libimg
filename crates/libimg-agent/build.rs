#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn git_stdout(manifest_dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(manifest_dir)
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn resolve_git_path(manifest_dir: &Path, raw: &str) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        p
    } else {
        manifest_dir.join(p)
    }
}

fn emit_git_rerun_hints(manifest_dir: &Path) {
    let Some(git_dir_raw) = git_stdout(manifest_dir, &["rev-parse", "--git-dir"]) else {
        return;
    };
    let git_dir = resolve_git_path(manifest_dir, &git_dir_raw);
    let common_dir = git_stdout(manifest_dir, &["rev-parse", "--git-common-dir"])
        .map(|raw| resolve_git_path(manifest_dir, &raw))
        .unwrap_or_else(|| git_dir.clone());

    let mut watch = BTreeSet::new();
    let head_path = git_dir.join("HEAD");
    watch.insert(head_path.clone());
    watch.insert(git_dir.join("logs/HEAD"));
    watch.insert(git_dir.join("reftable/tables.list"));
    watch.insert(common_dir.join("reftable/tables.list"));
    watch.insert(common_dir.join("packed-refs"));
    watch.insert(common_dir.join("shallow"));

    if let Ok(head_text) = std::fs::read_to_string(&head_path)
        && let Some(ref_rel) = head_text.trim().strip_prefix("ref: ")
    {
        let ref_rel = ref_rel.trim();
        if !ref_rel.is_empty() {
            watch.insert(common_dir.join(ref_rel));
            if let Some(gp_raw) = git_stdout(manifest_dir, &["rev-parse", "--git-path", ref_rel]) {
                watch.insert(resolve_git_path(manifest_dir, &gp_raw));
            }
        }
    }

    for path in watch {
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

fn derive_git_build_version(manifest_dir: &Path, pkg_version: &str) -> Option<String> {
    emit_git_rerun_hints(manifest_dir);
    let full_sha = git_stdout(manifest_dir, &["rev-parse", "HEAD"])?;
    if !full_sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let short_sha = match full_sha.char_indices().nth(7) {
        Some((idx, _)) => &full_sha[..idx],
        None => &full_sha,
    };
    let is_shallow = git_stdout(manifest_dir, &["rev-parse", "--is-shallow-repository"])
        .is_some_and(|s| s == "true");
    if !is_shallow
        && let Some(count_str) = git_stdout(manifest_dir, &["rev-list", "--count", "HEAD"])
        && let Ok(count) = count_str.parse::<u64>()
        && count > 0
    {
        let mut parts = pkg_version.split('.');
        if let (Some(maj), Some(min)) = (parts.next(), parts.next())
            && !maj.is_empty()
            && !min.is_empty()
        {
            return Some(format!("{maj}.{min}.{count}+g{short_sha}"));
        }
    }
    Some(format!("{pkg_version}-head+g{short_sha}"))
}

fn main() {
    println!("cargo:rerun-if-env-changed=LIBIMG_RELEASE_VERSION");
    if let Ok(rel) = std::env::var("LIBIMG_RELEASE_VERSION") {
        let trimmed = rel.trim();
        if !trimmed.is_empty() {
            assert!(
                !trimmed.chars().any(char::is_control),
                "LIBIMG_RELEASE_VERSION must not contain control characters"
            );
            println!("cargo:rustc-env=LIBIMG_BUILD_VERSION={trimmed}");
            return;
        }
    }
    let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let pkg_version = std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.1.0".to_owned());
    if let Some(ver) = derive_git_build_version(&manifest_dir, &pkg_version) {
        println!("cargo:rustc-env=LIBIMG_BUILD_VERSION={ver}");
    }
}
