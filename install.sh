#!/bin/sh
# Idempotent, POSIX-portable installer for the libimg (`img`) CLI.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/libimg/libimg/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/libimg/libimg/main/install.sh | sh -s -- --head
#
# Environment overrides:
#   LIBIMG_CHANNEL           Install/update channel: "release" (default) or "head"
#   LIBIMG_VERSION           Release tag (e.g. v0.1.0) or "latest" (default: latest)
#   LIBIMG_INSTALL_DIR       Destination directory for `img` (default: $HOME/.local/bin)
#   LIBIMG_SRC_DIR           Managed git checkout for --head
#                             (default: ${XDG_STATE_HOME:-$HOME/.local/state}/libimg/src)
#   LIBIMG_RELEASE_BASE_URL  Release base URL (default: https://github.com/libimg/libimg/releases)
#   LIBIMG_GIT_URL           Git remote URL for --head (default: https://github.com/libimg/libimg.git)
#   LIBIMG_DRY_RUN           Set to 1/true to preview without modifying files
#   LIBIMG_YES               Set to 1/true to assume yes on interactive prompts
#   LIBIMG_NO_MODIFY_PATH    Set to 1/true to skip updating shell profile PATH
#   LIBIMG_SKIP_DEPS         Set to 1/true to skip rustup toolchain installation
#   GITHUB_TOKEN / GH_TOKEN   Optional token for default github.com / api.github.com only
#                             (never sent to custom mirrors and never placed in argv)

# Wrap the entire script so a truncated piped download never executes.
{
set -eu

IMG_REPO="libimg/libimg"
IMG_DEFAULT_BASE_URL="https://github.com/${IMG_REPO}/releases"
IMG_DEFAULT_GIT_URL="https://github.com/${IMG_REPO}.git"
IMG_DEFAULT_BRANCH="main"
IMG_GITHUB_API_BASE="https://api.github.com/repos/${IMG_REPO}"
IMG_RUSTUP_INIT_URL="https://sh.rustup.rs"
IMG_PATH_BEGIN="# >>> libimg >>>"
IMG_PATH_END="# <<< libimg <<<"
IMG_MIN_RUST_MAJOR=1
IMG_MIN_RUST_MINOR=90

IMG_TMP_DIR=""
IMG_STAGED_BIN=""
IMG_STAGED_META=""
IMG_STAGED_PROFILE=""
IMG_ASSUME_YES=0
IMG_OS=""
IMG_ARCH=""
IMG_TARGET=""
IMG_RESOLVED_VERSION=""
IMG_INSTALLED_VERSION=""
IMG_INSTALLED_COMMIT=""
IMG_STATE_DIR=""
IMG_RECEIPT_PATH=""
IMG_DEFAULT_SRC_DIR=""

log() {
  printf '[img-install] %s\n' "$*"
}

warn() {
  printf '[img-install] warning: %s\n' "$*" >&2
}

die() {
  printf '[img-install] error: %s\n' "$*" >&2
  exit 1
}

cleanup() {
  if [ -n "${IMG_STAGED_BIN}" ] && [ -e "${IMG_STAGED_BIN}" ]; then
    rm -f "${IMG_STAGED_BIN}" 2>/dev/null || true
  fi
  if [ -n "${IMG_STAGED_META}" ] && [ -e "${IMG_STAGED_META}" ]; then
    rm -f "${IMG_STAGED_META}" 2>/dev/null || true
  fi
  if [ -n "${IMG_STAGED_PROFILE}" ] && [ -e "${IMG_STAGED_PROFILE}" ]; then
    rm -f "${IMG_STAGED_PROFILE}" 2>/dev/null || true
  fi
  if [ -n "${IMG_TMP_DIR}" ] && [ -d "${IMG_TMP_DIR}" ]; then
    rm -rf "${IMG_TMP_DIR}" 2>/dev/null || true
  fi
}

usage() {
  cat <<EOF
Install the libimg (img) CLI on Linux (x86_64/aarch64) or macOS (arm64/x86_64).

Usage:
  install.sh [OPTIONS]

Options:
  --release                 Install a SHA-256-verified GitHub Release binary (default)
                            and record channel = "release" in install.json
  --head                    Clone or fast-forward ${IMG_DEFAULT_BRANCH} HEAD, build with Cargo,
                            and record channel = "head" in install.json
  --version <TAG>           Install a specific release tag (e.g. v0.1.0) or "latest"
  --dir <INSTALL_DIR>       Destination directory for img (default: \$HOME/.local/bin)
  --install-dir <DIR>       Alias for --dir
  --src-dir <DIR>           Managed git checkout for --head
                            (default: \${XDG_STATE_HOME:-\$HOME/.local/state}/libimg/src)
  --release-base-url <URL>  Override GitHub Releases base URL
                            (default: ${IMG_DEFAULT_BASE_URL})
  --git-url <URL>           Override git remote URL for --head
                            (default: ${IMG_DEFAULT_GIT_URL})
  --dry-run                 Print planned actions without writing files or running commands
  -y, --yes                 Run non-interactively (allow rustup install/update without prompt)
  --no-modify-path          Do not update shell profile files to add install dir to PATH
  --skip-deps               Skip automatic rustup toolchain installation/updates
  -h, --help                Show this help message
EOF
}

has_cmd() {
  command -v "$1" >/dev/null 2>&1
}

is_truthy() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

strip_trailing_slashes() {
  sts_val="$1"
  while [ "${#sts_val}" -gt 1 ]; do
    case "${sts_val}" in
      */) sts_val="${sts_val%/}" ;;
      *) break ;;
    esac
  done
  printf '%s\n' "${sts_val}"
}

sh_single_quote() {
  printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

json_escape() {
  printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

require_single_line_no_ctrl() {
  rsl_val="$1"
  rsl_label="$2"
  if printf '%s' "${rsl_val}" | LC_ALL=C grep -q '[[:cntrl:]]'; then
    die "${rsl_label} must not contain control characters"
  fi
  case "${rsl_val}" in
    *'
'*)
      die "${rsl_label} must be a single line"
      ;;
  esac
}

has_interactive_tty() {
  [ -t 1 ] && [ -r /dev/tty ] && (: </dev/tty) 2>/dev/null
}

can_auto_install_deps() {
  [ "${IMG_ASSUME_YES}" = "1" ] || { [ -z "${CI:-}" ] && has_interactive_tty; }
}

is_loopback_authority() {
  ila_auth="$1"
  case "${ila_auth}" in
    localhost|localhost:*|127.0.0.1|127.0.0.1:*|"[::1]"|"[::1]":*)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

validate_http_url() {
  vhu_url="$1"
  vhu_label="$2"
  require_single_line_no_ctrl "${vhu_url}" "${vhu_label}"
  case "${vhu_url}" in
    https://*)
      vhu_rest="${vhu_url#https://}"
      vhu_auth="${vhu_rest%%/*}"
      case "${vhu_auth}" in
        ""|*@*) die "${vhu_label} must not embed credentials or lack a host" ;;
      esac
      ;;
    http://*)
      vhu_rest="${vhu_url#http://}"
      vhu_auth="${vhu_rest%%/*}"
      case "${vhu_auth}" in
        ""|*@*) die "${vhu_label} must not embed credentials" ;;
      esac
      if ! is_loopback_authority "${vhu_auth}"; then
        die "${vhu_label} requires https:// (plain http:// is allowed only on loopback)"
      fi
      ;;
    file:///*|file://localhost/*)
      ;;
    *)
      die "unsupported ${vhu_label} '${vhu_url}' (expected https://, loopback http://, or file:///)"
      ;;
  esac
}

validate_git_url() {
  vgu_url="$1"
  require_single_line_no_ctrl "${vgu_url}" "git URL"
  case "${vgu_url}" in
    https://*)
      vgu_rest="${vgu_url#https://}"
      vgu_auth="${vgu_rest%%/*}"
      case "${vgu_auth}" in
        ""|*@*) die "git URL must not embed credentials" ;;
      esac
      ;;
    http://*)
      vgu_rest="${vgu_url#http://}"
      vgu_auth="${vgu_rest%%/*}"
      case "${vgu_auth}" in
        ""|*@*) die "git URL must not embed credentials" ;;
      esac
      if ! is_loopback_authority "${vgu_auth}"; then
        die "git URL requires https:// (plain http:// is allowed only on loopback)"
      fi
      ;;
    ssh://*)
      vgu_rest="${vgu_url#ssh://}"
      vgu_auth="${vgu_rest%%/*}"
      case "${vgu_auth}" in
        ""|*:*@*) die "ssh git URL must not embed passwords" ;;
      esac
      ;;
    file:///*|file://localhost/*)
      ;;
    *)
      die "unsupported git URL '${vgu_url}' (expected https://, ssh://, file:///, or loopback http://)"
      ;;
  esac
}

is_default_github_release_base() {
  [ "$1" = "${IMG_DEFAULT_BASE_URL}" ]
}

resolve_github_token() {
  rgt_url="$1"
  if ! is_default_github_release_base "${rgt_url}"; then
    printf '\n'
    return 0
  fi
  rgt_tok=""
  if [ -n "${GITHUB_TOKEN:-}" ]; then
    rgt_tok="${GITHUB_TOKEN}"
  elif [ -n "${GH_TOKEN:-}" ]; then
    rgt_tok="${GH_TOKEN}"
  fi
  if [ -n "${rgt_tok}" ]; then
    case "${rgt_tok}" in
      *[!A-Za-z0-9._~+/=-]*)
        die "GITHUB_TOKEN/GH_TOKEN contains unexpected characters"
        ;;
    esac
  fi
  printf '%s\n' "${rgt_tok}"
}

write_curl_auth_config() {
  wcac_token="$1"
  wcac_path="$2"
  (
    umask 077
    printf 'header = "Authorization: Bearer %s"\n' "${wcac_token}" > "${wcac_path}"
  )
  chmod 600 "${wcac_path}"
}

normalize_version() {
  nv_raw="$1"
  if [ -z "${nv_raw}" ] || [ "${nv_raw}" = "latest" ]; then
    printf 'latest\n'
    return 0
  fi
  case "${nv_raw}" in
    v*) nv_body="${nv_raw#v}" ;;
    V*) nv_body="${nv_raw#V}" ;;
    *) nv_body="${nv_raw}" ;;
  esac
  case "${nv_body}" in
    ""|[!0-9]*|*..*|*[!A-Za-z0-9._-]*)
      die "invalid release tag '${nv_raw}'"
      ;;
  esac
  printf 'v%s\n' "${nv_body}"
}

detect_target() {
  dt_os="$(uname -s 2>/dev/null || true)"
  dt_arch="$(uname -m 2>/dev/null || true)"

  case "${dt_os}" in
    Linux) IMG_OS="linux" ;;
    Darwin) IMG_OS="darwin" ;;
    *) die "unsupported operating system '${dt_os:-unknown}' (supported: Linux, macOS)" ;;
  esac

  case "${dt_arch}" in
    x86_64|amd64)
      if [ "${IMG_OS}" = "darwin" ] && has_cmd sysctl; then
        if [ "$(sysctl -in sysctl.proc_translated 2>/dev/null || printf '0')" = "1" ]; then
          IMG_ARCH="aarch64"
        else
          IMG_ARCH="x86_64"
        fi
      else
        IMG_ARCH="x86_64"
      fi
      ;;
    arm64|aarch64)
      IMG_ARCH="aarch64"
      ;;
    *)
      die "unsupported architecture '${dt_arch:-unknown}' (supported: x86_64, aarch64/arm64)"
      ;;
  esac

  case "${IMG_OS}:${IMG_ARCH}" in
    linux:x86_64) IMG_TARGET="x86_64-unknown-linux-gnu" ;;
    linux:aarch64) IMG_TARGET="aarch64-unknown-linux-gnu" ;;
    darwin:x86_64) IMG_TARGET="x86_64-apple-darwin" ;;
    darwin:aarch64) IMG_TARGET="aarch64-apple-darwin" ;;
    *) die "unsupported target ${IMG_OS}/${IMG_ARCH}" ;;
  esac
}

resolve_user_paths() {
  IMG_STATE_DIR=""
  IMG_RECEIPT_PATH=""
  IMG_DEFAULT_SRC_DIR=""

  # Match crates/libimg-agent/src/upgrade.rs::resolve_libimg_state_dir():
  # use XDG_STATE_HOME only when non-empty and absolute, otherwise $HOME/.local/state.
  case "${XDG_STATE_HOME:-}" in
    /*)
      IMG_STATE_DIR="$(strip_trailing_slashes "${XDG_STATE_HOME}")/libimg"
      ;;
    *)
      if [ -n "${HOME:-}" ]; then
        IMG_STATE_DIR="$(strip_trailing_slashes "${HOME}")/.local/state/libimg"
      fi
      ;;
  esac

  if [ -n "${IMG_STATE_DIR}" ]; then
    IMG_RECEIPT_PATH="${IMG_STATE_DIR}/install.json"
    IMG_DEFAULT_SRC_DIR="${IMG_STATE_DIR}/src"
  fi
}

canonical_dir() {
  cd_path="$1"
  (cd "${cd_path}" 2>/dev/null && pwd -P) || printf '%s\n' "$(strip_trailing_slashes "${cd_path}")"
}

fetch_url() {
  fu_url="$1"
  fu_out="$2"

  case "${fu_url}" in
    file://localhost/*)
      fu_path="/${fu_url#file://localhost/}"
      if [ -f "${fu_path}" ]; then
        cp "${fu_path}" "${fu_out}"
        return 0
      fi
      return 22
      ;;
    file:///*)
      fu_path="/${fu_url#file:///}"
      if [ -f "${fu_path}" ]; then
        cp "${fu_path}" "${fu_out}"
        return 0
      fi
      return 22
      ;;
    file://*)
      warn "Unsupported non-local file URL: ${fu_url}"
      return 1
      ;;
    https://*|http://*)
      ;;
    *)
      warn "Unsupported URL scheme: ${fu_url}"
      return 1
      ;;
  esac

  if has_cmd curl; then
    fu_err="${IMG_TMP_DIR}/fetch.err"
    fu_rc=0
    case "${fu_url}" in
      https://*)
        fu_code="$(curl --proto-redir =https -sSL -o "${fu_out}" -w '%{http_code}' "${fu_url}" 2>"${fu_err}")" || fu_rc=$?
        ;;
      *)
        fu_code="$(curl -sSL -o "${fu_out}" -w '%{http_code}' "${fu_url}" 2>"${fu_err}")" || fu_rc=$?
        ;;
    esac
    if [ "${fu_code}" = "404" ]; then
      return 22
    fi
    if [ "${fu_rc}" -eq 0 ]; then
      case "${fu_code}" in
        2[0-9][0-9]) return 0 ;;
      esac
    fi
    if [ -s "${fu_err}" ]; then
      warn "curl failed for ${fu_url}: $(head -n 1 "${fu_err}")"
    elif [ -n "${fu_code}" ] && [ "${fu_code}" != "000" ]; then
      warn "HTTP ${fu_code} while fetching ${fu_url}"
    fi
    return 1
  fi

  if has_cmd wget; then
    fu_err="${IMG_TMP_DIR}/fetch.err"
    if wget -q -S -O "${fu_out}" "${fu_url}" 2>"${fu_err}"; then
      return 0
    fi
    if grep -Eq 'HTTP/[0-9.]+[[:space:]]+404([[:space:]]|$)' "${fu_err}"; then
      return 22
    fi
    if [ -s "${fu_err}" ]; then
      warn "wget failed for ${fu_url}: $(tail -n 1 "${fu_err}")"
    fi
    return 1
  fi

  die "neither curl nor wget is available"
}

json_extract_string_field() {
  jes_file="$1"
  jes_key="$2"
  tr -d '\r\n' < "${jes_file}" | awk -v key="${jes_key}" '
    {
      pat = "\"" key "\"[[:space:]]*:[[:space:]]*\"[^\"]+\""
      if (match($0, pat)) {
        s = substr($0, RSTART, RLENGTH)
        sub("^" "\"" key "\"[[:space:]]*:[[:space:]]*\"", "", s)
        sub(/"$/, "", s)
        print s
        exit 0
      }
    }
  '
}

json_extract_asset_url() {
  jea_file="$1"
  jea_name="$2"
  tr -d '\r\n' < "${jea_file}" \
    | sed 's/"uploader"[[:space:]]*:[[:space:]]*{[^}]*}//g' \
    | tr '{' '\n' | awk -v want="${jea_name}" '
    {
      if (index($0, "/releases/assets/") == 0) next
      name = ""
      url = ""
      if (match($0, /"name"[[:space:]]*:[[:space:]]*"[^"]+"/)) {
        s = substr($0, RSTART, RLENGTH)
        sub(/^"name"[[:space:]]*:[[:space:]]*"/, "", s)
        sub(/"$/, "", s)
        name = s
      }
      if (match($0, /"url"[[:space:]]*:[[:space:]]*"https:\/\/api\.github\.com\/repos\/[^"]+\/releases\/assets\/[0-9]+"/)) {
        u = substr($0, RSTART, RLENGTH)
        sub(/^"url"[[:space:]]*:[[:space:]]*"/, "", u)
        sub(/"$/, "", u)
        url = u
      }
      if (name == want && url != "") {
        print url
        exit 0
      }
    }
  '
}

gh_api_download_asset() {
  gada_cfg="$1"
  gada_url="$2"
  gada_out="$3"
  gada_hdr="${IMG_TMP_DIR}/gh_asset.hdr"
  gada_err="${IMG_TMP_DIR}/gh_asset.err"
  : > "${gada_hdr}"
  gada_rc=0
  gada_code="$(curl --proto-redir =https -sS --config "${gada_cfg}" \
    -H 'Accept: application/octet-stream' \
    -H 'X-GitHub-Api-Version: 2022-11-28' \
    -D "${gada_hdr}" -o "${gada_out}" -w '%{http_code}' \
    "${gada_url}" 2>"${gada_err}")" || gada_rc=$?

  if [ "${gada_rc}" -ne 0 ]; then
    die "failed to download release asset from ${gada_url}: $(head -n 1 "${gada_err}" 2>/dev/null || true)"
  fi
  case "${gada_code}" in
    200)
      return 0
      ;;
    301|302|303|307|308)
      gada_loc="$(tr -d '\r' < "${gada_hdr}" | awk 'tolower($1) == "location:" { sub(/^[^:]*:[[:space:]]*/, ""); print; exit }')"
      case "${gada_loc}" in
        https://*)
          if ! curl --proto-redir =https -fsSL -o "${gada_out}" "${gada_loc}" 2>"${gada_err}"; then
            die "failed to download redirected release asset: $(head -n 1 "${gada_err}" 2>/dev/null || true)"
          fi
          return 0
          ;;
        *)
          die "refusing non-HTTPS redirect while downloading release asset"
          ;;
      esac
      ;;
    401|403)
      die "GitHub API returned HTTP ${gada_code} while downloading release asset; check GITHUB_TOKEN/GH_TOKEN permissions."
      ;;
    404)
      return 22
      ;;
    *)
      die "GitHub API returned HTTP ${gada_code} while downloading release asset"
      ;;
  esac
}

resolve_version_from_sums() {
  rvfs_sums="$1"
  rvfs_target="$2"
  rvfs_suffix="-${rvfs_target}.tar.gz"
  rvfs_matches="$(tr -d '\r' < "${rvfs_sums}" | awk -v suf="${rvfs_suffix}" '
    NF >= 2 {
      f = $2
      sub(/^\*/, "", f)
      sub(/^.*\//, "", f)
      if (substr(f, 1, 4) == "img-" && length(f) > 4 + length(suf) && substr(f, length(f) - length(suf) + 1) == suf) {
        print substr(f, 5, length(f) - 4 - length(suf))
      }
    }
  ' | LC_ALL=C sort -u)"
  if [ -z "${rvfs_matches}" ]; then
    return 1
  fi
  rvfs_count="$(printf '%s\n' "${rvfs_matches}" | wc -l | tr -d '[:space:]')"
  if [ "${rvfs_count}" != "1" ]; then
    return 1
  fi
  normalize_version "${rvfs_matches}"
}

resolve_latest_tag_from_base() {
  rlb_base="$1"
  rlb_target="$2"

  case "${rlb_base}" in
    http://*|https://*)
      if has_cmd curl; then
        rlb_hdr="${IMG_TMP_DIR}/latest.hdr"
        rlb_body="${IMG_TMP_DIR}/latest.body"
        : > "${rlb_hdr}"
        : > "${rlb_body}"
        rlb_rc=0
        case "${rlb_base}" in
          https://*)
            rlb_code="$(curl --proto-redir =https -sS -D "${rlb_hdr}" -o "${rlb_body}" -w '%{http_code}' "${rlb_base}/latest" 2>/dev/null)" || rlb_rc=$?
            ;;
          *)
            rlb_code="$(curl -sS -D "${rlb_hdr}" -o "${rlb_body}" -w '%{http_code}' "${rlb_base}/latest" 2>/dev/null)" || rlb_rc=$?
            ;;
        esac
        [ "${rlb_rc}" -eq 0 ] || rlb_code="000"
        case "${rlb_code}" in
          301|302|303|307|308)
            rlb_loc="$(tr -d '\r' < "${rlb_hdr}" | awk 'tolower($1) == "location:" { sub(/^[^:]*:[[:space:]]*/, ""); print; exit }')"
            case "${rlb_loc}" in
              */tag/*)
                rlb_tag="${rlb_loc##*/tag/}"
                rlb_tag="${rlb_tag%%\?*}"
                rlb_tag="${rlb_tag%%#*}"
                rlb_tag="${rlb_tag%%/*}"
                if [ -n "${rlb_tag}" ]; then
                  normalize_version "${rlb_tag}"
                  return 0
                fi
                ;;
            esac
            ;;
          200)
            rlb_json_tag="$(json_extract_string_field "${rlb_body}" "tag_name" || true)"
            if [ -n "${rlb_json_tag}" ]; then
              normalize_version "${rlb_json_tag}"
              return 0
            fi
            rlb_line="$(tr -d '\r' < "${rlb_body}" | sed -n '1p' | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')"
            case "${rlb_line}" in
              ""|\<*|\{*|"["*) ;;
              *)
                normalize_version "${rlb_line}"
                return 0
                ;;
            esac
            ;;
        esac
      fi
      ;;
  esac

  if [ "${rlb_base}" = "${IMG_DEFAULT_BASE_URL}" ]; then
    rlb_api_json="${IMG_TMP_DIR}/gh_latest.json"
    if fetch_url "${IMG_GITHUB_API_BASE}/releases/latest" "${rlb_api_json}"; then
      rlb_api_tag="$(json_extract_string_field "${rlb_api_json}" "tag_name" || true)"
      if [ -n "${rlb_api_tag}" ]; then
        normalize_version "${rlb_api_tag}"
        return 0
      fi
    fi
  fi

  rlb_sums="${IMG_TMP_DIR}/latest_SHA256SUMS"
  if fetch_url "${rlb_base}/latest/download/SHA256SUMS" "${rlb_sums}"; then
    if rlb_tag="$(resolve_version_from_sums "${rlb_sums}" "${rlb_target}")"; then
      printf '%s\n' "${rlb_tag}"
      return 0
    fi
  fi

  return 1
}

parse_sha256_file() {
  psf_file="$1"
  psf_asset="$2"
  psf_allow_bare="${3:-1}"

  psf_match="$(tr -d '\r' < "${psf_file}" | awk -v want="${psf_asset}" '
    NF >= 2 {
      hex = tolower($1)
      if (length(hex) != 64 || hex !~ /^[0-9a-f]+$/) next
      f = $2
      sub(/^\*/, "", f)
      sub(/^.*\//, "", f)
      if (f == want) {
        print hex
        exit 0
      }
    }
  ')"
  if [ -n "${psf_match}" ]; then
    printf '%s\n' "${psf_match}"
    return 0
  fi

  if [ "${psf_allow_bare}" = "1" ]; then
    psf_bare="$(tr -d '\r' < "${psf_file}" | awk '
      NF == 1 {
        hex = tolower($1)
        if (length(hex) == 64 && hex ~ /^[0-9a-f]+$/) {
          print hex
          exit 0
        }
      }
    ')"
    if [ -n "${psf_bare}" ]; then
      printf '%s\n' "${psf_bare}"
      return 0
    fi
  fi

  return 1
}

compute_sha256() {
  cs_file="$1"
  if has_cmd sha256sum; then
    sha256sum "${cs_file}" | awk '{print $1}' | tr 'A-F' 'a-f'
  elif has_cmd shasum; then
    shasum -a 256 "${cs_file}" | awk '{print $1}' | tr 'A-F' 'a-f'
  else
    die "neither sha256sum nor shasum is available to verify SHA-256 checksums"
  fi
}

verify_sha256() {
  vs_expected="$1"
  vs_name="$2"
  vs_file="$3"

  vs_actual="$(compute_sha256 "${vs_file}")"
  if [ "${vs_actual}" != "${vs_expected}" ]; then
    die "SHA-256 checksum mismatch for ${vs_name} (expected ${vs_expected}, got ${vs_actual}); aborting install."
  fi
  log "Verified SHA-256 checksum for ${vs_name}."
}

validate_tar_archive() {
  vta_archive="$1"
  vta_vlist="${IMG_TMP_DIR}/tar_verbose.list"
  vta_plist="${IMG_TMP_DIR}/tar_paths.list"

  if ! tar -tvzf "${vta_archive}" > "${vta_vlist}" 2>/dev/null; then
    die "release archive is not a valid .tar.gz archive"
  fi
  if awk '
    /^[[:space:]]*$/ { next }
    {
      c = substr($0, 1, 1)
      if (c != "-" && c != "d") { bad = 1; exit }
    }
    END { exit(bad ? 0 : 1) }
  ' "${vta_vlist}"; then
    die "refusing release archive containing unsafe non-regular entry (symlink/hardlink/special)"
  fi

  if ! tar -tzf "${vta_archive}" > "${vta_plist}" 2>/dev/null; then
    die "failed listing release archive entries"
  fi
  vta_count="$(awk 'NF > 0 { n++ } END { print n + 0 }' "${vta_plist}")"
  if [ "${vta_count}" -eq 0 ]; then
    die "release archive contains no entries"
  fi
  if awk '
    /^[[:space:]]*$/ { next }
    /^\// || /^\\/ || /(^|[\/\\])\.\.([\/\\]|$)/ { bad = 1; exit }
    END { exit(bad ? 0 : 1) }
  ' "${vta_plist}"; then
    die "refusing release archive containing absolute or path-traversal entry"
  fi
}

extract_and_install_release() {
  eair_archive="$1"
  eair_tag="$2"
  eair_target="$3"
  eair_install_dir="$4"
  eair_extract="${IMG_TMP_DIR}/extract"

  validate_tar_archive "${eair_archive}"
  rm -rf "${eair_extract}"
  mkdir -p "${eair_extract}"

  if tar --help 2>&1 | grep -Fq -- '--no-same-owner'; then
    tar -xzf "${eair_archive}" --no-same-owner -C "${eair_extract}" \
      || die "failed extracting release archive"
  else
    tar -xzf "${eair_archive}" -C "${eair_extract}" \
      || die "failed extracting release archive"
  fi

  eair_pkg="img-${eair_tag}-${eair_target}"
  eair_cand=""
  for eair_rel in \
    "img" \
    "bin/img" \
    "${eair_pkg}/img" \
    "${eair_pkg}/bin/img"
  do
    if [ -e "${eair_extract}/${eair_rel}" ] && [ ! -L "${eair_extract}/${eair_rel}" ] \
      && [ -f "${eair_extract}/${eair_rel}" ] && [ -s "${eair_extract}/${eair_rel}" ]; then
      eair_cand="${eair_extract}/${eair_rel}"
      break
    fi
  done

  if [ -z "${eair_cand}" ]; then
    for eair_sub in "${eair_extract}"/*; do
      [ -d "${eair_sub}" ] && [ ! -L "${eair_sub}" ] || continue
      for eair_rel in "img" "bin/img"; do
        if [ -e "${eair_sub}/${eair_rel}" ] && [ ! -L "${eair_sub}/${eair_rel}" ] \
          && [ -f "${eair_sub}/${eair_rel}" ] && [ -s "${eair_sub}/${eair_rel}" ]; then
          eair_cand="${eair_sub}/${eair_rel}"
          break 2
        fi
      done
    done
  fi

  [ -n "${eair_cand}" ] || die "release archive did not contain a valid 'img' binary"

  stage_and_install_bin "${eair_cand}" "${eair_install_dir}" "downloaded" "${eair_tag#v}"
}

stage_and_install_bin() {
  sib_src="$1"
  sib_install_dir="$2"
  sib_origin="$3"
  sib_expected_ver="${4:-}"

  if [ -L "${sib_src}" ] || [ ! -f "${sib_src}" ] || [ ! -s "${sib_src}" ]; then
    die "${sib_origin} binary is missing, empty, or a symlink: ${sib_src}"
  fi
  if ! mkdir -p "${sib_install_dir}"; then
    die "could not create install directory ${sib_install_dir}"
  fi

  # Stage in install_dir so mv -f is an atomic same-filesystem rename(2).
  IMG_STAGED_BIN="$(mktemp "${sib_install_dir}/.img.tmp.XXXXXX")" \
    || die "could not create temporary file in ${sib_install_dir}"
  cp "${sib_src}" "${IMG_STAGED_BIN}"
  chmod 0755 "${IMG_STAGED_BIN}"

  sib_ver_err="${IMG_TMP_DIR}/version.err"
  if ! sib_staged_out="$("${IMG_STAGED_BIN}" --version 2>"${sib_ver_err}")"; then
    sib_detail="$(head -n 1 "${sib_ver_err}" 2>/dev/null || true)"
    die "${sib_origin} img binary failed '--version' check (${sib_detail:-non-zero exit}); existing installation left untouched."
  fi
  if [ -n "${sib_expected_ver}" ]; then
    sib_staged_ver="$(printf '%s\n' "${sib_staged_out}" | awk '{print $NF}')"
    sib_staged_ver="${sib_staged_ver#[vV]}"
    if [ "${sib_staged_ver}" != "${sib_expected_ver}" ]; then
      die "${sib_origin} img binary reported version '${sib_staged_ver}', expected '${sib_expected_ver}'; existing installation left untouched."
    fi
  fi

  sib_dest="${sib_install_dir}/img"
  if [ -e "${sib_dest}" ] && [ ! -L "${sib_dest}" ] && [ -f "${sib_dest}" ] && [ -s "${sib_dest}" ]; then
    sib_lkg_tmp="$(mktemp "${sib_install_dir}/.img.lkg.tmp.XXXXXX")" \
      || die "could not create temporary LKG backup in ${sib_install_dir}"
    if ! cp "${sib_dest}" "${sib_lkg_tmp}" || ! chmod 0755 "${sib_lkg_tmp}" || ! mv -f "${sib_lkg_tmp}" "${sib_install_dir}/.img.lkg"; then
      rm -f "${sib_lkg_tmp}" 2>/dev/null || true
      die "could not save LKG backup ${sib_install_dir}/.img.lkg"
    fi
  fi
  mv -f "${IMG_STAGED_BIN}" "${sib_dest}"
  IMG_STAGED_BIN=""

  sib_ver_out="$("${sib_dest}" --version 2>"${sib_ver_err}")" \
    || die "post-install '${sib_dest} --version' failed"
  IMG_INSTALLED_VERSION="$(printf '%s\n' "${sib_ver_out}" | awk '{print $NF}')"
  [ -n "${IMG_INSTALLED_VERSION}" ] || die "installed '${sib_dest} --version' produced empty output"
}

install_from_release() {
  ifr_version="$1"
  ifr_base_url="$2"
  ifr_install_dir="$3"
  ifr_token="$4"

  has_cmd tar || die "tar is required to install release archives"
  has_cmd gzip || die "gzip is required to decompress release archives"

  ifr_allow_bare=1
  if [ -n "${ifr_token}" ] && is_default_github_release_base "${ifr_base_url}"; then
    has_cmd curl || die "curl is required for authenticated GitHub release downloads"
    ifr_cfg="${IMG_TMP_DIR}/gh_auth.cfg"
    ifr_meta="${IMG_TMP_DIR}/gh_release.json"
    ifr_err="${IMG_TMP_DIR}/gh_meta.err"
    write_curl_auth_config "${ifr_token}" "${ifr_cfg}"

    if [ "${ifr_version}" = "latest" ]; then
      ifr_meta_url="${IMG_GITHUB_API_BASE}/releases/latest"
    else
      ifr_meta_url="${IMG_GITHUB_API_BASE}/releases/tags/${ifr_version}"
    fi

    ifr_rc=0
    ifr_code="$(curl --proto-redir =https -sS --config "${ifr_cfg}" \
      -H 'Accept: application/vnd.github+json' \
      -H 'X-GitHub-Api-Version: 2022-11-28' \
      -o "${ifr_meta}" -w '%{http_code}' \
      "${ifr_meta_url}" 2>"${ifr_err}")" || ifr_rc=$?
    if [ "${ifr_code}" = "404" ]; then
      die "release '${ifr_version}' not found on ${IMG_REPO} (or try --head)"
    fi
    if [ "${ifr_rc}" -ne 0 ] || [ "${ifr_code}" != "200" ]; then
      die "failed to query GitHub release metadata (HTTP ${ifr_code})"
    fi

    if [ "${ifr_version}" = "latest" ]; then
      ifr_tag_raw="$(json_extract_string_field "${ifr_meta}" "tag_name" || true)"
      [ -n "${ifr_tag_raw}" ] || die "could not parse tag_name from GitHub release metadata"
      IMG_RESOLVED_VERSION="$(normalize_version "${ifr_tag_raw}")"
    else
      IMG_RESOLVED_VERSION="${ifr_version}"
    fi

    ifr_asset="img-${IMG_RESOLVED_VERSION}-${IMG_TARGET}.tar.gz"
    ifr_sha_file="${IMG_TMP_DIR}/${ifr_asset}.sha256"
    ifr_archive="${IMG_TMP_DIR}/${ifr_asset}"

    ifr_sha_url="$(json_extract_asset_url "${ifr_meta}" "${ifr_asset}.sha256" || true)"
    if [ -n "${ifr_sha_url}" ]; then
      gh_api_download_asset "${ifr_cfg}" "${ifr_sha_url}" "${ifr_sha_file}" \
        || die "failed to download ${ifr_asset}.sha256 via GitHub API"
    else
      ifr_sums_url="$(json_extract_asset_url "${ifr_meta}" "SHA256SUMS" || true)"
      [ -n "${ifr_sums_url}" ] || die "release ${IMG_RESOLVED_VERSION} is missing ${ifr_asset}.sha256 and SHA256SUMS"
      ifr_allow_bare=0
      gh_api_download_asset "${ifr_cfg}" "${ifr_sums_url}" "${ifr_sha_file}" \
        || die "failed to download SHA256SUMS via GitHub API"
    fi

    ifr_arch_url="$(json_extract_asset_url "${ifr_meta}" "${ifr_asset}" || true)"
    [ -n "${ifr_arch_url}" ] || die "release ${IMG_RESOLVED_VERSION} does not include ${ifr_asset}"
    log "Downloading ${ifr_asset} via GitHub API..."
    gh_api_download_asset "${ifr_cfg}" "${ifr_arch_url}" "${ifr_archive}" \
      || die "failed to download ${ifr_asset} via GitHub API"
    rm -f "${ifr_cfg}"
  else
    if [ "${ifr_version}" = "latest" ]; then
      if ! IMG_RESOLVED_VERSION="$(resolve_latest_tag_from_base "${ifr_base_url}" "${IMG_TARGET}")"; then
        die "failed to resolve latest release tag from '${ifr_base_url}' (try --head if no release is published yet)"
      fi
    else
      IMG_RESOLVED_VERSION="${ifr_version}"
    fi

    ifr_asset="img-${IMG_RESOLVED_VERSION}-${IMG_TARGET}.tar.gz"
    ifr_sha_file="${IMG_TMP_DIR}/${ifr_asset}.sha256"
    ifr_archive="${IMG_TMP_DIR}/${ifr_asset}"
    ifr_sha_url="${ifr_base_url}/download/${IMG_RESOLVED_VERSION}/${ifr_asset}.sha256"
    ifr_sums_url="${ifr_base_url}/download/${IMG_RESOLVED_VERSION}/SHA256SUMS"
    ifr_arch_url="${ifr_base_url}/download/${IMG_RESOLVED_VERSION}/${ifr_asset}"

    ifr_rc=0
    fetch_url "${ifr_sha_url}" "${ifr_sha_file}" || ifr_rc=$?
    if [ "${ifr_rc}" -eq 22 ]; then
      ifr_rc=0
      ifr_allow_bare=0
      fetch_url "${ifr_sums_url}" "${ifr_sha_file}" || ifr_rc=$?
      if [ "${ifr_rc}" -ne 0 ]; then
        die "release checksum file not found at ${ifr_sha_url} or ${ifr_sums_url}"
      fi
    elif [ "${ifr_rc}" -ne 0 ]; then
      die "failed to download ${ifr_sha_url}"
    fi

    log "Downloading ${ifr_asset}..."
    ifr_rc=0
    fetch_url "${ifr_arch_url}" "${ifr_archive}" || ifr_rc=$?
    if [ "${ifr_rc}" -eq 22 ]; then
      die "release archive not found: ${ifr_arch_url}"
    elif [ "${ifr_rc}" -ne 0 ]; then
      die "failed to download ${ifr_arch_url}"
    fi
  fi

  ifr_expected_sha="$(parse_sha256_file "${ifr_sha_file}" "${ifr_asset}" "${ifr_allow_bare}" || true)"
  [ -n "${ifr_expected_sha}" ] || die "no valid 64-hex SHA-256 digest found for ${ifr_asset}"
  verify_sha256 "${ifr_expected_sha}" "${ifr_asset}" "${ifr_archive}"
  extract_and_install_release "${ifr_archive}" "${IMG_RESOLVED_VERSION}" "${IMG_TARGET}" "${ifr_install_dir}"
}

activate_cargo_env() {
  if has_cmd cargo && has_cmd rustc; then
    return 0
  fi
  ace_cargo_home="${CARGO_HOME:-}"
  if [ -z "${ace_cargo_home}" ] && [ -n "${HOME:-}" ]; then
    ace_cargo_home="$(strip_trailing_slashes "${HOME}")/.cargo"
  fi
  if [ -n "${ace_cargo_home}" ] && [ -f "${ace_cargo_home}/env" ]; then
    # shellcheck source=/dev/null
    . "${ace_cargo_home}/env"
  elif [ -n "${ace_cargo_home}" ] && [ -d "${ace_cargo_home}/bin" ]; then
    case ":${PATH}:" in
      *":${ace_cargo_home}/bin:"*) ;;
      *) PATH="${ace_cargo_home}/bin:${PATH}"; export PATH ;;
    esac
  fi
}

rustc_meets_msrv() {
  rmm_ver="$(rustc --version 2>/dev/null | awk '{print $2}' || true)"
  if [ -z "${rmm_ver}" ]; then
    printf 'none\n'
    return 1
  fi
  rmm_maj="${rmm_ver%%.*}"
  rmm_rest="${rmm_ver#*.}"
  rmm_min="${rmm_rest%%.*}"
  case "${rmm_maj}" in ''|*[!0-9]*) printf '%s\n' "${rmm_ver}"; return 1 ;; esac
  case "${rmm_min}" in ''|*[!0-9]*) printf '%s\n' "${rmm_ver}"; return 1 ;; esac
  if [ "${rmm_maj}" -gt "${IMG_MIN_RUST_MAJOR}" ] || {
    [ "${rmm_maj}" -eq "${IMG_MIN_RUST_MAJOR}" ] && [ "${rmm_min}" -ge "${IMG_MIN_RUST_MINOR}" ]
  }; then
    return 0
  fi
  printf '%s\n' "${rmm_ver}"
  return 1
}

ensure_rust_toolchain() {
  ert_skip="$1"
  activate_cargo_env

  if ! has_cmd cargo || ! has_cmd rustc; then
    if [ "${ert_skip}" = "0" ] && can_auto_install_deps; then
      if has_cmd rustup; then
        log "Installing Rust stable toolchain via rustup..."
        rustup toolchain install stable --no-self-update \
          || die "rustup failed to install stable toolchain"
        RUSTUP_TOOLCHAIN="stable"
        export RUSTUP_TOOLCHAIN
      else
        log "Rust toolchain not found; installing rustup (stable)..."
        ert_init="${IMG_TMP_DIR}/rustup-init.sh"
        fetch_url "${IMG_RUSTUP_INIT_URL}" "${ert_init}" \
          || die "failed to download rustup-init from ${IMG_RUSTUP_INIT_URL} (install curl or wget)"
        sh "${ert_init}" -y --no-modify-path --profile minimal --default-toolchain stable \
          || die "rustup installation failed"
        activate_cargo_env
      fi
    else
      die "Rust (cargo/rustc >= ${IMG_MIN_RUST_MAJOR}.${IMG_MIN_RUST_MINOR}.0) is required for --head (install via https://rustup.rs or pass --yes)."
    fi
  fi

  if ! ert_old_ver="$(rustc_meets_msrv)"; then
    if [ "${ert_skip}" = "0" ] && has_cmd rustup && can_auto_install_deps; then
      if [ "${ert_old_ver}" = "none" ]; then
        log "No active rustc toolchain configured; installing rustup stable..."
      else
        log "rustc ${ert_old_ver} is older than ${IMG_MIN_RUST_MAJOR}.${IMG_MIN_RUST_MINOR}.0; installing rustup stable..."
      fi
      rustup toolchain install stable --no-self-update \
        || die "failed to install Rust stable via rustup"
      RUSTUP_TOOLCHAIN="stable"
      export RUSTUP_TOOLCHAIN
      if ! ert_old_ver="$(rustc_meets_msrv)"; then
        die "rustc (${ert_old_ver}) is still unavailable or older than ${IMG_MIN_RUST_MAJOR}.${IMG_MIN_RUST_MINOR}.0"
      fi
    else
      if [ "${ert_old_ver}" = "none" ]; then
        die "no active rustc toolchain configured (run 'rustup toolchain install stable' or pass --yes)."
      fi
      die "rustc ${ert_old_ver} is older than required ${IMG_MIN_RUST_MAJOR}.${IMG_MIN_RUST_MINOR}.0 (run 'rustup update stable' or pass --yes)."
    fi
  fi
}

resolve_cargo_target_dir() {
  rctd_src="$1"
  if [ -n "${CARGO_TARGET_DIR:-}" ]; then
    case "${CARGO_TARGET_DIR}" in
      /*) printf '%s\n' "${CARGO_TARGET_DIR}" ;;
      *) printf '%s/%s\n' "${rctd_src}" "${CARGO_TARGET_DIR}" ;;
    esac
    return 0
  fi
  if has_cmd python3; then
    rctd_meta="$(cd "${rctd_src}" && cargo metadata --no-deps --format-version 1 2>/dev/null || true)"
    if [ -n "${rctd_meta}" ]; then
      rctd_td="$(printf '%s' "${rctd_meta}" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("target_directory",""))' 2>/dev/null || true)"
      if [ -n "${rctd_td}" ]; then
        printf '%s\n' "${rctd_td}"
        return 0
      fi
    fi
  fi
  printf '%s/target\n' "${rctd_src}"
}

resolve_head_release_version() {
  rhrv_src="$1"
  rhrv_commit="$2"
  rhrv_short="$(printf '%s' "${rhrv_commit}" | cut -c1-7)"
  rhrv_maj_min="0.1"
  if [ -f "${rhrv_src}/Cargo.toml" ]; then
    rhrv_ws_ver="$(awk '
      /^\[workspace\.package\]/ { in_ws = 1; next }
      /^\[/ { in_ws = 0 }
      in_ws && /^[[:space:]]*version[[:space:]]*=[[:space:]]*"/ {
        sub(/^[^"]*"/, "")
        sub(/".*$/, "")
        print
        exit
      }
    ' "${rhrv_src}/Cargo.toml" 2>/dev/null || true)"
    case "${rhrv_ws_ver}" in
      [0-9]*.[0-9]*.[0-9]*)
        rhrv_maj="${rhrv_ws_ver%%.*}"
        rhrv_rest="${rhrv_ws_ver#*.}"
        rhrv_min="${rhrv_rest%%.*}"
        rhrv_maj_min="${rhrv_maj}.${rhrv_min}"
        ;;
    esac
  fi
  rhrv_shallow="$(GIT_TERMINAL_PROMPT=0 git -C "${rhrv_src}" rev-parse --is-shallow-repository 2>/dev/null || printf 'true')"
  if [ "${rhrv_shallow}" != "true" ]; then
    rhrv_count="$(GIT_TERMINAL_PROMPT=0 git -C "${rhrv_src}" rev-list --count HEAD 2>/dev/null || true)"
    case "${rhrv_count}" in
      ''|*[!0-9]*|0) ;;
      *)
        printf '%s.%s+g%s\n' "${rhrv_maj_min}" "${rhrv_count}" "${rhrv_short}"
        return 0
        ;;
    esac
  fi
  printf '%s.0-head+g%s\n' "${rhrv_maj_min}" "${rhrv_short}"
}

warn_path_shadow() {
  wps_install_dir="$1"
  wps_target="${wps_install_dir}/img"
  wps_target_dir_canon="$(canonical_dir "${wps_install_dir}")"
  wps_rest="${PATH:-}:"
  while [ -n "${wps_rest}" ]; do
    wps_entry="${wps_rest%%:*}"
    wps_rest="${wps_rest#*:}"
    [ -n "${wps_entry}" ] || continue
    wps_entry="${wps_entry%/}"
    [ -n "${wps_entry}" ] || wps_entry="/"
    wps_cand="${wps_entry%/}/img"
    [ -f "${wps_cand}" ] && [ -x "${wps_cand}" ] || continue
    wps_entry_canon="$(canonical_dir "${wps_entry}")"
    if [ "${wps_entry_canon}" = "${wps_target_dir_canon}" ]; then
      return 0
    fi
    warn "another img binary at '${wps_cand}' precedes '${wps_target}' in PATH"
    return 0
  done
}

install_from_head() {
  ifh_git_url="$1"
  ifh_src_dir="$2"
  ifh_install_dir="$3"
  ifh_skip_deps="$4"

  has_cmd git || die "git is required for --head installs"
  ensure_rust_toolchain "${ifh_skip_deps}"

  if [ ! -e "${ifh_src_dir}/.git" ]; then
    ifh_parent="$(dirname "${ifh_src_dir}")"
    mkdir -p "${ifh_parent}" || die "could not create ${ifh_parent}"
    log "Cloning ${ifh_git_url} into ${ifh_src_dir}..."
    GIT_TERMINAL_PROMPT=0 git clone -- "${ifh_git_url}" "${ifh_src_dir}" \
      || die "git clone failed for ${ifh_git_url}"
  else
    ifh_dirty="$(GIT_TERMINAL_PROMPT=0 git -C "${ifh_src_dir}" status --porcelain 2>/dev/null || printf 'err')"
    if [ -n "${ifh_dirty}" ]; then
      die "managed source directory '${ifh_src_dir}' has local changes or is invalid"
    fi
    log "Updating ${ifh_src_dir} from ${ifh_git_url}..."
    GIT_TERMINAL_PROMPT=0 git -C "${ifh_src_dir}" fetch --quiet -- "${ifh_git_url}" HEAD \
      || die "git fetch failed for ${ifh_git_url}"
    GIT_TERMINAL_PROMPT=0 git -C "${ifh_src_dir}" merge --ff-only FETCH_HEAD \
      || die "cannot fast-forward '${ifh_src_dir}' to upstream HEAD"
  fi

  IMG_INSTALLED_COMMIT="$(GIT_TERMINAL_PROMPT=0 git -C "${ifh_src_dir}" rev-parse HEAD)" \
    || die "could not determine HEAD commit in ${ifh_src_dir}"
  ifh_release_version="$(resolve_head_release_version "${ifh_src_dir}" "${IMG_INSTALLED_COMMIT}")"

  log "Building img (${ifh_release_version}) from source (--locked --release)..."
  (
    cd "${ifh_src_dir}"
    LIBIMG_RELEASE_VERSION="${ifh_release_version}" cargo build --locked --release -p libimg-agent --bin img
  ) || die "cargo build --locked --release -p libimg-agent --bin img failed in ${ifh_src_dir}"

  ifh_target_dir="$(resolve_cargo_target_dir "${ifh_src_dir}")"
  ifh_built="${ifh_target_dir}/release/img"
  [ -f "${ifh_built}" ] || die "cargo build succeeded but binary was not found at ${ifh_built}"

  stage_and_install_bin "${ifh_built}" "${ifh_install_dir}" "built"
  IMG_RESOLVED_VERSION="${IMG_INSTALLED_VERSION}"
}

write_install_receipt() {
  wir_channel="$1"
  wir_version="$2"
  wir_commit="$3"
  wir_install_dir="$4"
  wir_src_dir="$5"

  resolve_user_paths
  if [ -z "${IMG_STATE_DIR}" ] || [ -z "${IMG_RECEIPT_PATH}" ]; then
    return 0
  fi
  if [ ! -d "${IMG_STATE_DIR}" ]; then
    mkdir -p "${IMG_STATE_DIR}" || die "could not create ${IMG_STATE_DIR}"
  fi
  if [ -L "${IMG_RECEIPT_PATH}" ]; then
    die "refusing to overwrite symlinked install receipt at ${IMG_RECEIPT_PATH}"
  fi

  require_single_line_no_ctrl "${wir_install_dir}" "install_dir"
  require_single_line_no_ctrl "${wir_version}" "version"
  [ -n "${wir_src_dir}" ] && require_single_line_no_ctrl "${wir_src_dir}" "src_dir"
  [ -n "${wir_commit}" ] && require_single_line_no_ctrl "${wir_commit}" "commit"

  wir_updated_at="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  IMG_STAGED_META="$(mktemp "${IMG_STATE_DIR}/.install.json.tmp.XXXXXX")" \
    || die "could not create temporary file in ${IMG_STATE_DIR}"
  chmod 0644 "${IMG_STAGED_META}"

  {
    printf '{\n'
    printf '  "schema_version": 1,\n'
    printf '  "channel": "%s",\n' "$(json_escape "${wir_channel}")"
    printf '  "version": "%s",\n' "$(json_escape "${wir_version}")"
    if [ -n "${wir_commit}" ]; then
      printf '  "commit": "%s",\n' "$(json_escape "${wir_commit}")"
    fi
    printf '  "install_dir": "%s",\n' "$(json_escape "${wir_install_dir}")"
    if [ -n "${wir_src_dir}" ]; then
      printf '  "src_dir": "%s",\n' "$(json_escape "${wir_src_dir}")"
    fi
    printf '  "updated_at": "%s"\n' "$(json_escape "${wir_updated_at}")"
    printf '}\n'
  } > "${IMG_STAGED_META}"

  mv -f "${IMG_STAGED_META}" "${IMG_RECEIPT_PATH}"
  IMG_STAGED_META=""
  log "Wrote install receipt: ${IMG_RECEIPT_PATH} (channel=${wir_channel})"
}

configure_path() {
  cp_dir="$1"
  cp_no_modify="$2"

  cp_dir_norm="$(strip_trailing_slashes "${cp_dir}")"
  case ":${PATH}:" in
    *":${cp_dir}:"*|*":${cp_dir_norm}:"*)
      return 0
      ;;
  esac

  cp_home="${HOME:-}"
  cp_is_default=0
  if [ -n "${cp_home}" ]; then
    cp_home_norm="$(strip_trailing_slashes "${cp_home}")"
    if [ "${cp_dir_norm}" = "${cp_home_norm}/.local/bin" ]; then
      cp_is_default=1
    fi
  fi

  cp_shell="$(basename "${SHELL:-sh}")"
  if [ "${cp_shell}" = "fish" ]; then
    if [ "${cp_is_default}" = "1" ]; then
      cp_line='fish_add_path -- "$HOME/.local/bin"'
    else
      cp_line="fish_add_path -- $(sh_single_quote "${cp_dir}")"
    fi
    cp_profile="${XDG_CONFIG_HOME:-${cp_home}/.config}/fish/config.fish"
  else
    if [ "${cp_is_default}" = "1" ]; then
      # shellcheck disable=SC2016
      cp_line='export PATH="$HOME/.local/bin:$PATH"'
    else
      # shellcheck disable=SC2016
      cp_line="export PATH=$(sh_single_quote "${cp_dir}"):\"\$PATH\""
    fi
    case "${cp_shell}" in
      zsh)
        cp_profile="${ZDOTDIR:-${cp_home}}/.zshrc"
        ;;
      bash)
        if [ "${IMG_OS}" = "darwin" ]; then
          if [ -f "${cp_home}/.bash_profile" ] || [ ! -f "${cp_home}/.bashrc" ]; then
            cp_profile="${cp_home}/.bash_profile"
          else
            cp_profile="${cp_home}/.bashrc"
          fi
        else
          cp_profile="${cp_home}/.bashrc"
        fi
        ;;
      *)
        cp_profile="${cp_home}/.profile"
        ;;
    esac
  fi

  if [ "${cp_no_modify}" = "1" ] || [ -z "${cp_home}" ]; then
    log "${cp_dir} is not in PATH. Add it with:"
    printf '  %s\n' "${cp_line}"
    return 0
  fi

  cp_block_state="none"
  if [ -f "${cp_profile}" ]; then
    cp_block_state="$(IMG_PATH_BEGIN="${IMG_PATH_BEGIN}" IMG_PATH_END="${IMG_PATH_END}" IMG_PATH_LINE="${cp_line}" awk '
      BEGIN {
        b = ENVIRON["IMG_PATH_BEGIN"]
        e = ENVIRON["IMG_PATH_END"]
        want = ENVIRON["IMG_PATH_LINE"]
        in_b = 0; bc = 0; ec = 0; body_n = 0; body = ""; bad = 0
      }
      $0 == b { if (in_b || bc > 0) bad = 1; in_b = 1; bc++; next }
      $0 == e { if (!in_b) bad = 1; in_b = 0; ec++; next }
      in_b { body_n++; body = $0 }
      END {
        if (bc == 0 && ec == 0) print "none"
        else if (bad || in_b || bc != 1 || ec != 1) print "malformed"
        else if (body_n == 1 && body == want) print "match"
        else print "update"
      }
    ' "${cp_profile}")"
  fi

  cp_parent="$(dirname "${cp_profile}")"
  case "${cp_block_state}" in
    match)
      log "PATH entry already present in ${cp_profile}."
      ;;
    malformed)
      warn "Found unmatched '${IMG_PATH_BEGIN}' / '${IMG_PATH_END}' markers in ${cp_profile}; leaving untouched."
      printf '  %s\n' "${cp_line}"
      return 0
      ;;
    update)
      if [ -w "${cp_profile}" ] && [ -w "${cp_parent}" ] \
        && IMG_STAGED_PROFILE="$(mktemp "${cp_parent}/.img-profile.tmp.XXXXXX" 2>/dev/null)"; then
        cp -p "${cp_profile}" "${IMG_STAGED_PROFILE}" 2>/dev/null || true
        IMG_PATH_BEGIN="${IMG_PATH_BEGIN}" IMG_PATH_END="${IMG_PATH_END}" IMG_PATH_LINE="${cp_line}" awk '
          BEGIN {
            b = ENVIRON["IMG_PATH_BEGIN"]
            e = ENVIRON["IMG_PATH_END"]
            want = ENVIRON["IMG_PATH_LINE"]
            in_b = 0
          }
          $0 == b { print b; print want; in_b = 1; next }
          $0 == e { print e; in_b = 0; next }
          !in_b { print }
        ' "${cp_profile}" > "${IMG_STAGED_PROFILE}"
        if [ -L "${cp_profile}" ]; then
          cat "${IMG_STAGED_PROFILE}" > "${cp_profile}"
          rm -f "${IMG_STAGED_PROFILE}"
        else
          mv -f "${IMG_STAGED_PROFILE}" "${cp_profile}"
        fi
        IMG_STAGED_PROFILE=""
        log "Updated ${cp_dir} PATH block in ${cp_profile}."
      else
        warn "Could not update ${cp_profile}; add ${cp_dir} to PATH manually:"
        printf '  %s\n' "${cp_line}"
        return 0
      fi
      ;;
    none)
      if [ -f "${cp_profile}" ] && grep -Fqx -- "${cp_line}" "${cp_profile}"; then
        log "PATH entry already present in ${cp_profile}."
      elif mkdir -p "${cp_parent}" 2>/dev/null && {
        { [ -e "${cp_profile}" ] && [ -w "${cp_profile}" ]; } ||
        { [ ! -e "${cp_profile}" ] && [ -w "${cp_parent}" ]; }
      }; then
        cp_need_nl=0
        if [ -s "${cp_profile}" ]; then
          cp_need_nl=1
        fi
        {
          if [ "${cp_need_nl}" = "1" ]; then
            printf '\n'
          fi
          printf '%s\n%s\n%s\n' "${IMG_PATH_BEGIN}" "${cp_line}" "${IMG_PATH_END}"
        } >> "${cp_profile}"
        log "Added ${cp_dir} to PATH in ${cp_profile}."
      else
        warn "Could not update ${cp_profile}; add ${cp_dir} to PATH manually:"
        printf '  %s\n' "${cp_line}"
        return 0
      fi
      ;;
  esac

  log "To use img in your current shell, run:"
  printf '  %s\n' "${cp_line}"
}

main() {
  m_channel="release"
  m_version="${LIBIMG_VERSION:-latest}"
  m_install_dir="${LIBIMG_INSTALL_DIR:-}"
  m_src_dir="${LIBIMG_SRC_DIR:-}"
  m_base_url="${LIBIMG_RELEASE_BASE_URL:-${IMG_DEFAULT_BASE_URL}}"
  m_git_url="${LIBIMG_GIT_URL:-${IMG_DEFAULT_GIT_URL}}"
  m_release_flag=0
  m_head_flag=0
  m_version_set=0
  m_dry_run=0
  m_no_modify_path=0
  m_skip_deps=0

  [ -n "${LIBIMG_VERSION:-}" ] && m_version_set=1
  case "${LIBIMG_CHANNEL:-}" in
    ""|release) ;;
    head)
      m_channel="head"
      ;;
    *)
      die "invalid LIBIMG_CHANNEL '${LIBIMG_CHANNEL}' (expected 'release' or 'head')"
      ;;
  esac
  is_truthy "${LIBIMG_DRY_RUN:-}" && m_dry_run=1
  is_truthy "${LIBIMG_YES:-}" && IMG_ASSUME_YES=1
  is_truthy "${LIBIMG_NO_MODIFY_PATH:-}" && m_no_modify_path=1
  is_truthy "${LIBIMG_SKIP_DEPS:-}" && m_skip_deps=1

  while [ $# -gt 0 ]; do
    case "$1" in
      --release)
        m_release_flag=1
        m_channel="release"
        shift
        ;;
      --head)
        m_head_flag=1
        m_channel="head"
        shift
        ;;
      --channel)
        [ $# -ge 2 ] || die "--channel requires a value ('release' or 'head')"
        case "$2" in
          release) m_release_flag=1; m_channel="release" ;;
          head) m_head_flag=1; m_channel="head" ;;
          *) die "invalid --channel '$2' (expected 'release' or 'head')" ;;
        esac
        shift 2
        ;;
      --channel=*)
        m_ch="${1#*=}"
        case "${m_ch}" in
          release) m_release_flag=1; m_channel="release" ;;
          head) m_head_flag=1; m_channel="head" ;;
          *) die "invalid --channel '${m_ch}' (expected 'release' or 'head')" ;;
        esac
        shift
        ;;
      --version)
        [ $# -ge 2 ] || die "--version requires a value"
        m_version="$2"
        m_version_set=1
        shift 2
        ;;
      --version=*)
        m_version="${1#*=}"
        m_version_set=1
        shift
        ;;
      --dir|--install-dir)
        [ $# -ge 2 ] || die "$1 requires a directory path"
        [ -n "$2" ] || die "$1 requires a non-empty path"
        m_install_dir="$2"
        shift 2
        ;;
      --dir=*|--install-dir=*)
        m_install_dir="${1#*=}"
        [ -n "${m_install_dir}" ] || die "--dir requires a non-empty path"
        shift
        ;;
      --src-dir)
        [ $# -ge 2 ] || die "--src-dir requires a directory path"
        [ -n "$2" ] || die "--src-dir requires a non-empty path"
        m_src_dir="$2"
        shift 2
        ;;
      --src-dir=*)
        m_src_dir="${1#*=}"
        [ -n "${m_src_dir}" ] || die "--src-dir requires a non-empty path"
        shift
        ;;
      --release-base-url)
        [ $# -ge 2 ] || die "--release-base-url requires a URL"
        [ -n "$2" ] || die "--release-base-url requires a non-empty URL"
        m_base_url="$2"
        shift 2
        ;;
      --release-base-url=*)
        m_base_url="${1#*=}"
        [ -n "${m_base_url}" ] || die "--release-base-url requires a non-empty URL"
        shift
        ;;
      --git-url)
        [ $# -ge 2 ] || die "--git-url requires a URL"
        [ -n "$2" ] || die "--git-url requires a non-empty URL"
        m_git_url="$2"
        shift 2
        ;;
      --git-url=*)
        m_git_url="${1#*=}"
        [ -n "${m_git_url}" ] || die "--git-url requires a non-empty URL"
        shift
        ;;
      --dry-run)
        m_dry_run=1
        shift
        ;;
      -y|--yes)
        IMG_ASSUME_YES=1
        shift
        ;;
      --no-modify-path)
        m_no_modify_path=1
        shift
        ;;
      --skip-deps)
        m_skip_deps=1
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        die "unknown option '$1' (run with --help for usage)"
        ;;
    esac
  done

  if [ "${m_release_flag}" = "1" ] && [ "${m_head_flag}" = "1" ]; then
    die "--release and --head are mutually exclusive"
  fi
  m_version="$(normalize_version "${m_version}")"
  if [ "${m_channel}" = "head" ] && [ "${m_version_set}" = "1" ] && [ "${m_version}" != "latest" ]; then
    die "--head and --version are mutually exclusive"
  fi

  m_base_url="$(strip_trailing_slashes "${m_base_url}")"
  validate_http_url "${m_base_url}" "release base URL"
  validate_git_url "${m_git_url}"

  detect_target
  resolve_user_paths

  if [ -z "${m_install_dir}" ]; then
    [ -n "${HOME:-}" ] || die "HOME is unset; pass --dir <INSTALL_DIR>"
    m_install_dir="$(strip_trailing_slashes "${HOME}")/.local/bin"
  else
    m_install_dir="$(strip_trailing_slashes "${m_install_dir}")"
  fi

  if [ -z "${m_src_dir}" ]; then
    if [ -n "${IMG_DEFAULT_SRC_DIR}" ]; then
      m_src_dir="${IMG_DEFAULT_SRC_DIR}"
    fi
  else
    m_src_dir="$(strip_trailing_slashes "${m_src_dir}")"
  fi

  if [ "${m_dry_run}" = "1" ]; then
    log "[dry-run] Target platform: ${IMG_TARGET}"
    log "[dry-run] Channel: ${m_channel}"
    if [ "${m_channel}" = "head" ]; then
      log "[dry-run] Install source: git clone/ff-only ${m_git_url} -> ${m_src_dir:-<unset>}"
      log "[dry-run] Build command: cargo build --locked --release -p libimg-agent --bin img"
    else
      log "[dry-run] Install source: release (${m_version}) from ${m_base_url}"
    fi
    log "[dry-run] Binary destination: ${m_install_dir}/img"
    if [ -n "${IMG_RECEIPT_PATH}" ]; then
      log "[dry-run] Install receipt: ${IMG_RECEIPT_PATH}"
    fi
    if [ "${m_no_modify_path}" = "1" ]; then
      log "[dry-run] Shell PATH: skip profile modification (--no-modify-path)"
    else
      log "[dry-run] Shell PATH: ensure ${m_install_dir} is configured"
    fi
    exit 0
  fi

  trap cleanup EXIT
  trap 'cleanup; exit 130' INT
  trap 'cleanup; exit 143' TERM
  IMG_TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/img-install.XXXXXX")"

  m_auth_token="$(resolve_github_token "${m_base_url}")"

  if [ "${m_channel}" = "head" ]; then
    [ -n "${m_src_dir}" ] || die "cannot resolve source directory; pass --src-dir <DIR>"
    install_from_head "${m_git_url}" "${m_src_dir}" "${m_install_dir}" "${m_skip_deps}"
    m_canon_install_dir="$(canonical_dir "${m_install_dir}")"
    m_canon_src_dir="$(canonical_dir "${m_src_dir}")"
    write_install_receipt "head" "${IMG_INSTALLED_VERSION}" "${IMG_INSTALLED_COMMIT}" "${m_canon_install_dir}" "${m_canon_src_dir}"
  else
    install_from_release "${m_version}" "${m_base_url}" "${m_install_dir}" "${m_auth_token}"
    m_canon_install_dir="$(canonical_dir "${m_install_dir}")"
    m_preserved_src=""
    if [ -n "${IMG_RECEIPT_PATH}" ] && [ -f "${IMG_RECEIPT_PATH}" ]; then
      m_preserved_src="$(json_extract_string_field "${IMG_RECEIPT_PATH}" "src_dir" || true)"
      if [ -n "${m_preserved_src}" ]; then
        m_preserved_src="$(printf '%s' "${m_preserved_src}" | sed 's/\\"/"/g; s/\\\\/\\/g')"
      fi
    fi
    write_install_receipt "release" "${IMG_RESOLVED_VERSION}" "" "${m_canon_install_dir}" "${m_preserved_src}"
  fi

  configure_path "${m_install_dir}" "${m_no_modify_path}"
  warn_path_shadow "${m_install_dir}"
  log "Installed img (${IMG_INSTALLED_VERSION}) to ${m_install_dir}/img."
}

main "$@"
}
