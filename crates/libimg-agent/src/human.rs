#![forbid(unsafe_code)]

//! Pure, zero-dependency human-readable terminal formatters for the `img` CLI.
//!
//! All ANSI escape emission is gated behind [`Style`], and every untrusted
//! string sourced from files, paths, or metadata is scrubbed of ASCII/C1
//! control characters before rendering.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use libimg_agent::{
    AgentError, ApplyModeArg, ApplyStyleReport, BudgetVerdict, ConvertReport, DiffReport,
    DryRunPlan, ExportManifest, FitStyleReport, GeometryPlanSummary, GeometryReport,
    MAX_PREVIEW_INLINE_BYTES, OpsCatalogReport, PreviewReport, ProbeExif, ProbeHdrgm, ProbeIcc,
    ProbeOptions, ProbePreviewSpan, ProbeReport, ProbeXmp, RunReport, StreamingTrap,
    StyleProfileFormat,
};
use libimg_core::ResourceBudget;

const KEY_WIDTH: usize = 12;
const SHORT_HASH_LEN: usize = 12;
const MAX_INLINE_TAGS: usize = 8;
const BUDGET_WARN_RATIO: f64 = 0.80;

/// Restrained semantic ANSI styling, enabled only on interactive TTYs when
/// color is permitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Style {
    color: bool,
}

impl Style {
    pub(crate) const fn new(color: bool) -> Self {
        Self { color }
    }

    fn wrap(self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_owned()
        }
    }

    pub(crate) fn bold(self, text: &str) -> String {
        self.wrap("1", text)
    }

    pub(crate) fn dim(self, text: &str) -> String {
        self.wrap("2", text)
    }

    fn green(self, text: &str) -> String {
        self.wrap("32", text)
    }

    fn bold_green(self, text: &str) -> String {
        self.wrap("1;32", text)
    }

    pub(crate) fn amber(self, text: &str) -> String {
        self.wrap("33", text)
    }

    fn red(self, text: &str) -> String {
        self.wrap("31", text)
    }

    fn bold_red(self, text: &str) -> String {
        self.wrap("1;31", text)
    }

    pub(crate) fn ok_mark(self) -> String {
        self.green("✓")
    }

    pub(crate) fn warn_mark(self) -> String {
        self.amber("⚠")
    }

    fn err_mark(self) -> String {
        self.red("✗")
    }

    fn sep(self) -> String {
        self.dim(" · ")
    }

    pub(crate) fn arrow(self) -> String {
        self.dim("→")
    }

    pub(crate) fn row(self, key: &str, value: &str) -> String {
        let padded = pad_right(key, KEY_WIDTH);
        format!("  {} {value}", self.dim(&padded))
    }

    pub(crate) fn hint_line(self, indent: &str, text: &str) -> String {
        format!("{indent}{} {}", self.dim("hint:"), sanitize(text))
    }
}

/// Replace ASCII and C1 control characters (including ESC, CR, LF, NUL) so
/// untrusted metadata or paths cannot inject ANSI sequences or break lines.
pub(crate) fn sanitize(raw: &str) -> String {
    if !raw.chars().any(char::is_control) {
        return raw.to_owned();
    }
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_control() {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out
}

fn sanitize_path(path: &Path) -> String {
    sanitize(&path.to_string_lossy())
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

fn pad_right(s: &str, width: usize) -> String {
    let len = char_len(s);
    if len >= width {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len() + (width - len));
    out.push_str(s);
    for _ in 0..(width - len) {
        out.push(' ');
    }
    out
}

fn pad_left(s: &str, width: usize) -> String {
    let len = char_len(s);
    if len >= width {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len() + (width - len));
    for _ in 0..(width - len) {
        out.push(' ');
    }
    out.push_str(s);
    out
}

/// Format a byte count using binary IEC units (`B`, `KiB`, `MiB`, `GiB`, `TiB`).
pub(crate) fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const TIB: f64 = 1024.0 * 1024.0 * 1024.0 * 1024.0;

    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let val = bytes as f64;
    let (scaled, unit) = if val < MIB {
        (val / KIB, "KiB")
    } else if val < GIB {
        (val / MIB, "MiB")
    } else if val < TIB {
        (val / GIB, "GiB")
    } else {
        (val / TIB, "TiB")
    };
    format!("{scaled:.1} {unit}")
}

fn format_count(n: u64) -> String {
    let digits = n.to_string();
    let len = digits.len();
    if len <= 3 {
        return digits;
    }
    let mut out = String::with_capacity(len + (len - 1) / 3);
    for (idx, ch) in digits.chars().enumerate() {
        if idx > 0 && (len - idx).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn format_duration_ms(ms: u64) -> String {
    if ms < 10_000 {
        format!("{ms} ms")
    } else {
        format!("{:.2} s ({ms} ms)", ms as f64 / 1000.0)
    }
}

fn format_mp(width: u32, height: u32) -> String {
    format!("{} MP", format_mp_short(width, height))
}

fn format_mp_short(width: u32, height: u32) -> String {
    let pixels = u64::from(width) * u64::from(height);
    if pixels == 0 {
        return "0".to_owned();
    }
    let mp = pixels as f64 / 1_000_000.0;
    if mp >= 1.0 {
        format!("{mp:.1}")
    } else if mp >= 0.01 {
        format!("{mp:.2}")
    } else {
        "<0.01".to_owned()
    }
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Format an aspect ratio as an exact reduced fraction when small (e.g. `3:2`,
/// `16:9`, `4:5`), otherwise as a decimal ratio `X.XX:1`.
pub(crate) fn format_aspect(width: u32, height: u32) -> String {
    if width == 0 || height == 0 {
        return "—".to_owned();
    }
    let g = gcd_u32(width, height);
    let rw = width / g;
    let rh = height / g;
    if rw <= 32 && rh <= 32 {
        format!("{rw}:{rh}")
    } else {
        format!("{:.2}:1", f64::from(width) / f64::from(height))
    }
}

fn format_dims_summary(width: u32, height: u32, st: Style) -> String {
    let sep = st.sep();
    format!(
        "{width}×{height}{sep}{}{sep}{}",
        format_mp(width, height),
        format_aspect(width, height)
    )
}

fn format_pct(used: u64, limit: u64) -> String {
    if limit == 0 {
        return "—".to_owned();
    }
    let pct = (used as f64 / limit as f64) * 100.0;
    if used > 0 && pct < 0.1 {
        "<0.1%".to_owned()
    } else {
        format!("{pct:.1}%")
    }
}

fn format_size_transition(
    before: Option<u64>,
    after: u64,
    after_suffix: &str,
    st: Style,
) -> String {
    let after_str = format!("{}{after_suffix}", format_bytes(after));
    let Some(before_bytes) = before else {
        return after_str;
    };
    let before_str = format_bytes(before_bytes);
    if before_bytes == 0 {
        return format!("{before_str} {} {after_str}", st.arrow());
    }
    let delta_pct = ((after as f64 - before_bytes as f64) / before_bytes as f64) * 100.0;
    let raw_delta = if after == before_bytes {
        "0.0%".to_owned()
    } else {
        format!("{delta_pct:+.1}%")
    };
    let styled_delta = if after < before_bytes {
        st.green(&raw_delta)
    } else if after > before_bytes {
        st.amber(&raw_delta)
    } else {
        st.dim(&raw_delta)
    };
    format!("{before_str} {} {after_str} ({styled_delta})", st.arrow())
}

fn short_hash(hash: &str) -> String {
    let clean = sanitize(hash);
    if char_len(&clean) <= SHORT_HASH_LEN {
        clean
    } else {
        clean.chars().take(SHORT_HASH_LEN).collect()
    }
}

fn short_hash_ellipsis(hash: &str) -> String {
    let clean = sanitize(hash);
    if char_len(&clean) <= SHORT_HASH_LEN {
        clean
    } else {
        let prefix: String = clean.chars().take(SHORT_HASH_LEN).collect();
        format!("{prefix}…")
    }
}

fn format_psnr(psnr_db: Option<f64>, zero_error: bool) -> String {
    match psnr_db {
        Some(v) if v.is_finite() => format!("{v:.2} dB"),
        Some(v) if v.is_infinite() && v.is_sign_positive() => "∞ dB".to_owned(),
        Some(_) => "—".to_owned(),
        None if zero_error => "∞ dB".to_owned(),
        None => "—".to_owned(),
    }
}

fn format_metric_f64(v: f64) -> String {
    if !v.is_finite() || v >= 1e12 {
        format!("{v:.4e}")
    } else {
        format!("{v:.6}")
    }
}

fn format_compact_f64(v: f64, decimals: usize) -> String {
    let s = format!("{v:.decimals$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        s
    }
}

fn format_apply_mode(mode: ApplyModeArg) -> &'static str {
    match mode {
        ApplyModeArg::Static => "static",
        ApplyModeArg::HighlightsOnly => "highlights-only",
        ApplyModeArg::SceneAdaptive => "scene-adaptive",
    }
}

fn format_profile_format(fmt: StyleProfileFormat) -> &'static str {
    match fmt {
        StyleProfileFormat::Toml => "toml",
        StyleProfileFormat::Json => "json",
    }
}

fn plural(n: usize, singular: &str, plural_word: &str) -> String {
    if n == 1 {
        format!("1 {singular}")
    } else {
        format!("{n} {plural_word}")
    }
}

fn format_label(report: &ProbeReport) -> String {
    let container = sanitize(&report.container);
    if let Some(rf) = report.raw_format.as_deref().filter(|s| !s.is_empty()) {
        return match report.format_id.as_deref() {
            Some(fid) if !fid.is_empty() && !fid.eq_ignore_ascii_case(&report.container) => {
                format!("{} ({}/{container})", sanitize(rf), sanitize(fid))
            }
            _ => format!("{} ({container})", sanitize(rf)),
        };
    }
    match report.format_id.as_deref() {
        Some(fid) if !fid.is_empty() && !fid.eq_ignore_ascii_case(&report.container) => {
            format!("{} ({container})", sanitize(fid))
        }
        Some(fid) if !fid.is_empty() => sanitize(fid),
        _ => container,
    }
}

fn format_budget_headroom(used: u64, limit: u64, label: &str, st: Style) -> String {
    let suffix = if label.is_empty() {
        String::new()
    } else {
        format!(" {label}")
    };
    if limit == 0 {
        if used == 0 {
            return format!("{} 0 B / 0 B{suffix}", st.ok_mark());
        }
        return format!(
            "{} {} / 0 B{suffix} (exceeds by {})",
            st.err_mark(),
            format_bytes(used),
            format_bytes(used)
        );
    }
    let pct = format_pct(used, limit);
    if used > limit {
        let over = used - limit;
        format!(
            "{} {} / {}{suffix} ({pct}, exceeds by {})",
            st.err_mark(),
            format_bytes(used),
            format_bytes(limit),
            format_bytes(over)
        )
    } else {
        let free = limit - used;
        let ratio = used as f64 / limit as f64;
        let mark = if ratio >= BUDGET_WARN_RATIO {
            st.warn_mark()
        } else {
            st.ok_mark()
        };
        format!(
            "{mark} {} / {}{suffix} ({pct} used, {} free)",
            format_bytes(used),
            format_bytes(limit),
            format_bytes(free)
        )
    }
}

fn join_make_model(make: Option<&str>, model: Option<&str>) -> Option<String> {
    let mk = make.map(str::trim).filter(|s| !s.is_empty());
    let md = model.map(str::trim).filter(|s| !s.is_empty());
    match (mk, md) {
        (Some(a), Some(b)) => {
            if b.to_ascii_lowercase().starts_with(&a.to_ascii_lowercase()) {
                Some(sanitize(b))
            } else {
                Some(format!("{} {}", sanitize(a), sanitize(b)))
            }
        }
        (Some(a), None) => Some(sanitize(a)),
        (None, Some(b)) => Some(sanitize(b)),
        (None, None) => None,
    }
}

fn format_shutter(exif: &ProbeExif) -> Option<String> {
    if let Some(raw) = exif
        .exposure_time
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let clean = sanitize(raw);
        return if clean.ends_with('s') {
            Some(clean)
        } else {
            Some(format!("{clean} s"))
        };
    }
    let s = exif.shutter_speed_s?;
    if !s.is_finite() || s <= 0.0 {
        return None;
    }
    if s < 0.5 {
        let denom = (1.0 / s).round();
        if !denom.is_finite() {
            return None;
        }
        if denom >= 2.0 {
            return Some(format!("1/{denom:.0} s"));
        }
    }
    Some(format!("{} s", format_compact_f64(s, 2)))
}

fn append_exif_rows(lines: &mut Vec<String>, exif: &ProbeExif, st: Style) {
    let sep = st.sep();

    let mut cam_parts = Vec::new();
    if let Some(body) = join_make_model(exif.make.as_deref(), exif.model.as_deref()) {
        cam_parts.push(body);
    }
    if let Some(lens) = join_make_model(exif.lens_make.as_deref(), exif.lens_model.as_deref()) {
        cam_parts.push(lens);
    }
    if !cam_parts.is_empty() {
        lines.push(st.row("Camera", &cam_parts.join(&sep)));
    }

    let mut exp_parts = Vec::new();
    if let Some(fl) = exif.focal_length_mm.filter(|v| v.is_finite() && *v > 0.0) {
        exp_parts.push(format!("{} mm", format_compact_f64(fl, 1)));
    }
    if let Some(ap) = exif.aperture_f_number.filter(|v| v.is_finite() && *v > 0.0) {
        exp_parts.push(format!("f/{}", format_compact_f64(ap, 1)));
    }
    if let Some(sh) = format_shutter(exif) {
        exp_parts.push(sh);
    }
    if let Some(iso) = exif.iso {
        exp_parts.push(format!("ISO {iso}"));
    }
    if let Some(ev) = exif
        .exposure_bias_ev
        .filter(|v| v.is_finite() && v.abs() >= 0.05)
    {
        exp_parts.push(format!("{ev:+.1} EV"));
    }
    if !exp_parts.is_empty() {
        lines.push(st.row("Exposure", &exp_parts.join(&sep)));
    }

    let mut cap_parts = Vec::new();
    if let Some(ts) = exif
        .capture_time
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let mut stamp = sanitize(ts);
        if let Some(off) = exif
            .offset_time
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            stamp.push_str(&sanitize(off));
        }
        cap_parts.push(stamp);
    }
    if let Some(orient) = exif.orientation.filter(|&o| o != 1) {
        cap_parts.push(format!("orientation {orient}"));
    }
    if let Some(gps) = exif.gps
        && gps.latitude.is_finite()
        && gps.longitude.is_finite()
    {
        let mut g = format!("GPS {:.4}, {:.4}", gps.latitude, gps.longitude);
        if let Some(alt) = gps.altitude_m.filter(|v| v.is_finite()) {
            g.push_str(&format!(" ({alt:.0} m)"));
        }
        cap_parts.push(g);
    }
    if !cap_parts.is_empty() {
        lines.push(st.row("Captured", &cap_parts.join(&sep)));
    }
}

fn append_icc_row(lines: &mut Vec<String>, icc: &ProbeIcc, st: Style) {
    let sep = st.sep();
    let mut parts = Vec::new();
    if let Some(desc) = icc
        .description
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        parts.push(sanitize(desc));
    }
    match (icc.primaries.as_deref(), icc.transfer.as_deref()) {
        (Some(p), Some(t)) => parts.push(format!("{} / {}", sanitize(p), sanitize(t))),
        (Some(p), None) => parts.push(sanitize(p)),
        (None, Some(t)) => parts.push(sanitize(t)),
        (None, None) => {
            if let Some(cs) = icc.color_space.as_deref().filter(|s| !s.trim().is_empty()) {
                parts.push(sanitize(cs.trim()));
            }
        }
    }
    match (icc.version.as_deref(), icc.byte_len) {
        (Some(v), Some(len)) => {
            parts.push(format!(
                "ICC v{} ({})",
                sanitize(v),
                format_bytes(len as u64)
            ));
        }
        (Some(v), None) => parts.push(format!("ICC v{}", sanitize(v))),
        (None, Some(len)) => parts.push(format!("ICC {}", format_bytes(len as u64))),
        (None, None) => {}
    }
    if let Some(c) = icc.cicp {
        let range = if c.full_range { "full" } else { "narrow" };
        parts.push(format!(
            "CICP {}/{}/{} {range}",
            c.color_primaries, c.transfer_characteristics, c.matrix_coefficients
        ));
    }
    if !parts.is_empty() {
        lines.push(st.row("Color", &parts.join(&sep)));
    }
}

fn format_hdrgm(hdr: &ProbeHdrgm, st: Style) -> String {
    let sep = st.sep();
    let channels = if hdr.is_multichannel {
        "RGB 3-ch"
    } else {
        "1-ch"
    };
    let space = if hdr.use_base_color_space {
        "base space"
    } else {
        "alt space"
    };
    format!(
        "gain map ({channels}){sep}headroom {:.2} {} {:.2} stops{sep}{space}",
        hdr.base_hdr_headroom,
        st.arrow(),
        hdr.alternate_hdr_headroom
    )
}

fn format_rating(rating: i8) -> String {
    if rating == -1 {
        "rejected (-1)".to_owned()
    } else if (0..=5).contains(&rating) {
        let filled = rating as usize;
        let mut stars = String::with_capacity(15);
        for i in 0..5 {
            stars.push(if i < filled { '★' } else { '☆' });
        }
        format!("{stars} ({rating}/5)")
    } else {
        format!("rating {rating}")
    }
}

fn append_xmp_rows(lines: &mut Vec<String>, xmp: &ProbeXmp, st: Style) {
    if let Some(ref hdr) = xmp.hdrgm {
        lines.push(st.row("HDR", &format_hdrgm(hdr, st)));
    }
    let sep = st.sep();
    let mut parts = Vec::new();
    if let Some(rating) = xmp.rating {
        parts.push(format_rating(rating));
    }
    if let Some(label) = xmp
        .label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        parts.push(format!("label {}", sanitize(label)));
    }
    if let Some(title) = xmp
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        parts.push(format!("\"{}\"", sanitize(title)));
    }
    let tags = if !xmp.subjects.is_empty() {
        &xmp.subjects
    } else {
        &xmp.hierarchical_subjects
    };
    if !tags.is_empty() {
        let shown: Vec<String> = tags
            .iter()
            .take(MAX_INLINE_TAGS)
            .map(|t| sanitize(t))
            .collect();
        let mut tag_text = shown.join(", ");
        if tags.len() > MAX_INLINE_TAGS {
            tag_text.push_str(&format!(" (+{} more)", tags.len() - MAX_INLINE_TAGS));
        }
        parts.push(format!("tags: {tag_text}"));
    }
    if let Some(ref crs) = xmp.crs
        && !crs.is_empty()
    {
        parts.push(plural(crs.len(), "crs field", "crs fields"));
    }
    if parts.is_empty() {
        parts.push(format_bytes(xmp.byte_len as u64));
    }
    lines.push(st.row("XMP", &parts.join(&sep)));
}

fn append_preview_table(lines: &mut Vec<String>, previews: &[ProbePreviewSpan], st: Style) {
    if previews.is_empty() {
        lines.push(st.row("Previews", &st.dim("none")));
        return;
    }
    lines.push(st.row("Previews", &format!("{} embedded", previews.len())));
    let mut rows: Vec<[String; 5]> = Vec::with_capacity(previews.len());
    for (idx, p) in previews.iter().enumerate() {
        let dims = match (p.width, p.height) {
            (Some(w), Some(h)) => format!("{w}×{h}"),
            _ => "—".to_owned(),
        };
        let mut offset = format!("0x{:08x}", p.offset);
        if p.soi_byte_fixup {
            offset.push_str(" (soi-fixup)");
        }
        rows.push([
            idx.to_string(),
            sanitize(&p.kind),
            dims,
            format_bytes(p.byte_len),
            offset,
        ]);
    }
    let headers = ["#", "KIND", "DIMENSIONS", "SIZE", "OFFSET"];
    let mut widths = headers.map(char_len);
    for row in &rows {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(char_len(cell));
        }
    }
    let hdr = format!(
        "    {}  {}  {}  {}  {}",
        pad_left(headers[0], widths[0]),
        pad_right(headers[1], widths[1]),
        pad_right(headers[2], widths[2]),
        pad_left(headers[3], widths[3]),
        headers[4],
    );
    lines.push(st.dim(&hdr));
    for row in &rows {
        lines.push(format!(
            "    {}  {}  {}  {}  {}",
            pad_left(&row[0], widths[0]),
            pad_right(&row[1], widths[1]),
            pad_right(&row[2], widths[2]),
            pad_left(&row[3], widths[3]),
            row[4],
        ));
    }
}

fn append_traps(lines: &mut Vec<String>, traps: &[StreamingTrap], st: Style) {
    for trap in traps {
        let mark = if trap.severity.eq_ignore_ascii_case("error") {
            st.err_mark()
        } else {
            st.warn_mark()
        };
        let mut msg = format!(
            "  {mark} [{}] {}",
            sanitize(&trap.kind),
            sanitize(&trap.message)
        );
        if let Some(overhead) = trap.estimated_overhead_bytes.filter(|&b| b > 0) {
            msg.push_str(&format!(
                " {}",
                st.dim(&format!("(+{})", format_bytes(overhead)))
            ));
        }
        lines.push(msg);
        if let Some(ref hint) = trap.remediation {
            lines.push(st.hint_line("    ", hint));
        }
    }
}

/// Format a single-file `img probe` / `img info` metadata card.
pub(crate) fn format_probe_single(
    path: &Path,
    report: &ProbeReport,
    opts: ProbeOptions,
    budget: &ResourceBudget,
    st: Style,
) -> String {
    let sep = st.sep();
    let mut lines = Vec::new();

    let title = match report.source_len {
        Some(len) => format!(
            "{}  {}",
            st.bold(&sanitize_path(path)),
            st.dim(&format!("({})", format_bytes(len)))
        ),
        None => st.bold(&sanitize_path(path)),
    };
    lines.push(title);

    let mut fmt_parts = vec![format_label(report)];
    if let Some(mime) = report.mime_type.as_deref().filter(|s| !s.is_empty()) {
        fmt_parts.push(sanitize(mime));
    }
    if report.capabilities.max_bit_depth > 0 {
        fmt_parts.push(format!("{}-bit max", report.capabilities.max_bit_depth));
    }
    if let Some(cam_id) = report
        .camera_profile_id
        .as_deref()
        .filter(|s| !s.is_empty())
    {
        fmt_parts.push(format!("profile {}", sanitize(cam_id)));
    }
    lines.push(st.row("Format", &fmt_parts.join(&sep)));

    let dims_str = match (report.width, report.height) {
        (Some(w), Some(h)) => {
            let mut summary = format_dims_summary(w, h, st);
            if let Some([cx, cy, cw, ch]) = report.default_crop
                && (cw, ch) != (w, h)
            {
                summary.push_str(&sep);
                summary.push_str(&format!("crop {cw}×{ch} @ ({cx}, {cy})"));
            }
            summary
        }
        _ => st.dim("unknown"),
    };
    lines.push(st.row("Dimensions", &dims_str));

    if report.frames > 1 || report.progressive_scans > 0 {
        let mut seq_parts = Vec::new();
        if report.frames > 1 {
            seq_parts.push(format!("{} frames", format_count(u64::from(report.frames))));
        }
        if report.progressive_scans > 0 {
            seq_parts.push(plural(
                report.progressive_scans as usize,
                "progressive scan",
                "progressive scans",
            ));
        }
        lines.push(st.row("Sequence", &seq_parts.join(&sep)));
    }

    if let Some(ref exif) = report.exif {
        append_exif_rows(&mut lines, exif, st);
    }
    if let Some(ref icc) = report.icc {
        append_icc_row(&mut lines, icc, st);
    }
    if let Some(ref xmp) = report.xmp {
        append_xmp_rows(&mut lines, xmp, st);
    }

    let caps = &report.capabilities;
    let mut cap_parts = vec![sanitize(&caps.seek_tier)];
    if caps.supports_roi {
        cap_parts.push("ROI".to_owned());
    }
    if caps.supports_streaming {
        cap_parts.push("streaming".to_owned());
    }
    if let Some((tw, th)) = caps.tile_shape {
        let tile = match caps.tile_grid {
            Some((gx, gy)) => format!("tiles {tw}×{th} ({gx}×{gy})"),
            None => format!("tiles {tw}×{th}"),
        };
        cap_parts.push(tile);
    }
    lines.push(st.row("Decode", &cap_parts.join(&sep)));

    lines.push(st.row(
        "Budget",
        &format_budget_headroom(report.estimated_live_bytes, budget.max_live_bytes, "", st),
    ));

    let req_word = if report.range_requests == 1 {
        "request"
    } else {
        "requests"
    };
    let mut io_parts = vec![
        format!("{} read", format_bytes(report.bytes_read)),
        format!("{} {req_word}", format_count(report.range_requests)),
    ];
    if report.metadata_bytes > 0 {
        io_parts.push(format!("{} metadata", format_bytes(report.metadata_bytes)));
    }
    if !report.header_complete {
        io_parts.push(format!("{} partial header", st.warn_mark()));
    }
    lines.push(st.row("I/O", &io_parts.join(&sep)));

    if let Some(ref previews) = report.previews {
        append_preview_table(&mut lines, previews, st);
    }

    append_traps(&mut lines, &report.streaming_traps, st);

    if report.metadata_bytes > 0 && !opts.any() {
        lines.push(st.hint_line(
            "  ",
            "pass --exif --icc --xmp --previews to inspect embedded metadata",
        ));
    }

    lines.join("\n")
}

/// Format a multi-file `img probe` / `img info` aligned summary table.
pub(crate) fn format_probe_table(
    paths: &[PathBuf],
    reports: &[ProbeReport],
    budget: &ResourceBudget,
    st: Style,
) -> String {
    let headers = [
        "FILE",
        "FORMAT",
        "DIMENSIONS",
        "MP",
        "SIZE",
        "EST. LIVE",
        "BUDGET",
    ];
    let mut widths = [
        char_len(headers[0]),
        char_len(headers[1]),
        char_len(headers[2]),
        char_len(headers[3]),
        char_len(headers[4]),
        char_len(headers[5]),
    ];

    let mut rows: Vec<([String; 6], String)> = Vec::with_capacity(reports.len());
    let mut total_size: u64 = 0;
    let mut all_sizes_known = true;
    let mut peak_live: u64 = 0;
    let mut total_traps: usize = 0;

    for (path, r) in paths.iter().zip(reports) {
        let (dims, mp) = match (r.width, r.height) {
            (Some(w), Some(h)) => (format!("{w}×{h}"), format_mp_short(w, h)),
            _ => ("—".to_owned(), "—".to_owned()),
        };
        let size = match r.source_len {
            Some(len) => {
                total_size = total_size.saturating_add(len);
                format_bytes(len)
            }
            None => {
                all_sizes_known = false;
                "—".to_owned()
            }
        };
        peak_live = peak_live.max(r.estimated_live_bytes);
        total_traps = total_traps.saturating_add(r.streaming_traps.len());

        let pct = format_pct(r.estimated_live_bytes, budget.max_live_bytes);
        let mark = if r.estimated_live_bytes > budget.max_live_bytes {
            st.err_mark()
        } else if budget.max_live_bytes > 0
            && (r.estimated_live_bytes as f64 / budget.max_live_bytes as f64) >= BUDGET_WARN_RATIO
        {
            st.warn_mark()
        } else {
            st.ok_mark()
        };
        let mut status = format!("{mark} {pct}");
        if !r.streaming_traps.is_empty() {
            status.push_str(&format!(
                "  {} {}",
                st.warn_mark(),
                plural(r.streaming_traps.len(), "trap", "traps")
            ));
        }

        let cols = [
            sanitize_path(path),
            format_label(r),
            dims,
            mp,
            size,
            format_bytes(r.estimated_live_bytes),
        ];
        for (i, cell) in cols.iter().enumerate() {
            widths[i] = widths[i].max(char_len(cell));
        }
        rows.push((cols, status));
    }

    let mut lines = Vec::with_capacity(rows.len() + 2);
    let hdr = format!(
        "{}  {}  {}  {}  {}  {}  {}",
        pad_right(headers[0], widths[0]),
        pad_right(headers[1], widths[1]),
        pad_right(headers[2], widths[2]),
        pad_left(headers[3], widths[3]),
        pad_left(headers[4], widths[4]),
        pad_left(headers[5], widths[5]),
        headers[6],
    );
    lines.push(st.dim(&hdr));

    for (cols, status) in &rows {
        lines.push(format!(
            "{}  {}  {}  {}  {}  {}  {status}",
            pad_right(&cols[0], widths[0]),
            pad_right(&cols[1], widths[1]),
            pad_right(&cols[2], widths[2]),
            pad_left(&cols[3], widths[3]),
            pad_left(&cols[4], widths[4]),
            pad_left(&cols[5], widths[5]),
        ));
    }

    let mut summary = vec![plural(rows.len(), "file", "files")];
    if all_sizes_known {
        summary.push(format!("{} total", format_bytes(total_size)));
    }
    summary.push(format!(
        "peak {} / {}",
        format_bytes(peak_live),
        format_bytes(budget.max_live_bytes)
    ));
    let mut footer = st.dim(&summary.join(" · "));
    if total_traps > 0 {
        footer.push_str(&format!(
            "{}{} {}",
            st.sep(),
            st.warn_mark(),
            st.dim(&plural(total_traps, "trap", "traps"))
        ));
    }
    lines.push(footer);

    lines.join("\n")
}

/// Format `img convert` output.
pub(crate) fn format_convert(
    input: &Path,
    input_bytes: Option<u64>,
    report: &ConvertReport,
    st: Style,
) -> String {
    let sep = st.sep();
    let dims = if (report.input_spec.width, report.input_spec.height)
        == (report.output_spec.width, report.output_spec.height)
    {
        format!(
            "{}×{} ({})",
            report.output_spec.width,
            report.output_spec.height,
            format_mp(report.output_spec.width, report.output_spec.height)
        )
    } else {
        format!(
            "{}×{} {} {}×{}",
            report.input_spec.width,
            report.input_spec.height,
            st.arrow(),
            report.output_spec.width,
            report.output_spec.height
        )
    };
    let size = format_size_transition(input_bytes, report.output_bytes as u64, "", st);
    [
        format!(
            "{} {} {} {}  {}",
            st.ok_mark(),
            sanitize_path(input),
            st.arrow(),
            st.bold(&sanitize(&report.output_path)),
            st.dim(&format_duration_ms(report.elapsed_ms)),
        ),
        format!(
            "  {dims}{sep}{}{sep}{size}",
            sanitize(&report.output_format)
        ),
        format!(
            "  {} {}",
            st.dim("sha256"),
            st.dim(&short_hash_ellipsis(&report.output_sha256))
        ),
    ]
    .join("\n")
}

/// Format `img preview` output.
pub(crate) fn format_preview(
    input: &Path,
    input_bytes: Option<u64>,
    report: &PreviewReport,
    st: Style,
) -> String {
    let sep = st.sep();
    let dest = match report.output_path.as_deref() {
        Some(p) => st.bold(&sanitize(p)),
        None => st.dim("(in-memory preview)"),
    };
    let size = format_size_transition(input_bytes, report.encoded_bytes as u64, "", st);
    let mut lines = vec![
        format!(
            "{} {} {} {dest}  {}",
            st.ok_mark(),
            sanitize_path(input),
            st.arrow(),
            st.dim(&format_duration_ms(report.elapsed_ms)),
        ),
        format!(
            "  {}×{} {} {}×{}{sep}{}{sep}{size}",
            report.input_spec.width,
            report.input_spec.height,
            st.arrow(),
            report.preview_width,
            report.preview_height,
            sanitize(&report.format),
        ),
    ];
    if let Some(ref b64) = report.inline_base64 {
        lines.push(format!(
            "  {} inline base64 ready ({})",
            st.dim("payload"),
            format_bytes(b64.len() as u64)
        ));
        lines.push(st.hint_line("  ", "pass --json to read the inline_base64 payload"));
    }
    if report.truncated {
        lines.push(format!(
            "  {} inline base64 omitted (exceeds {} cap)",
            st.warn_mark(),
            format_bytes(MAX_PREVIEW_INLINE_BYTES as u64)
        ));
    }
    lines.push(format!(
        "  {} {}",
        st.dim("sha256"),
        st.dim(&short_hash_ellipsis(&report.sha256))
    ));
    lines.join("\n")
}

fn format_geometry_plan(plan: &GeometryPlanSummary, st: Style) -> String {
    let sep = st.sep();
    let mut parts = vec![
        format!("canvas {}×{}", plan.canvas_width, plan.canvas_height),
        format!(
            "crop ({}, {}) {}×{}",
            plan.output_rect.x, plan.output_rect.y, plan.output_rect.width, plan.output_rect.height
        ),
    ];
    if let Some(ac) = plan.auto_crop_rect {
        parts.push(format!(
            "auto-crop ({}, {}) {}×{}",
            ac.x, ac.y, ac.width, ac.height
        ));
    }
    parts.push(if plan.is_identity_warp {
        "identity warp".to_owned()
    } else {
        "single-pass warp".to_owned()
    });
    parts.join(&sep)
}

/// Format `img geometry` output.
pub(crate) fn format_geometry(
    input: &Path,
    input_bytes: Option<u64>,
    report: &GeometryReport,
    st: Style,
) -> String {
    let sep = st.sep();
    let size = format_size_transition(input_bytes, report.output_bytes as u64, "", st);
    [
        format!(
            "{} {} {} {}  {}",
            st.ok_mark(),
            sanitize_path(input),
            st.arrow(),
            st.bold(&sanitize(&report.output_path)),
            st.dim(&format_duration_ms(report.elapsed_ms)),
        ),
        format!(
            "  {}×{} {} {}×{}{sep}{}{sep}{size}",
            report.input_spec.width,
            report.input_spec.height,
            st.arrow(),
            report.output_spec.width,
            report.output_spec.height,
            sanitize(&report.output_format),
        ),
        format!("  {}", format_geometry_plan(&report.plan, st)),
        format!(
            "  {} {}",
            st.dim("sha256"),
            st.dim(&short_hash_ellipsis(&report.output_sha256))
        ),
    ]
    .join("\n")
}

/// Format `img apply-style` output.
pub(crate) fn format_apply_style(
    input: &Path,
    input_bytes: Option<u64>,
    report: &ApplyStyleReport,
    st: Style,
) -> String {
    let sep = st.sep();
    let size = format_size_transition(input_bytes, report.output_bytes as u64, "", st);
    let mut lines = vec![
        format!(
            "{} {} {} {}  {}",
            st.ok_mark(),
            sanitize_path(input),
            st.arrow(),
            st.bold(&sanitize(&report.output_path)),
            st.dim(&format_duration_ms(report.elapsed_ms)),
        ),
        format!(
            "  {}×{} {} {}×{}{sep}{} ({}){sep}{size}",
            report.input_width,
            report.input_height,
            st.arrow(),
            report.output_width,
            report.output_height,
            sanitize(&report.output_format),
            sanitize(&report.output_transfer),
        ),
    ];

    let mut style_parts = vec![format!("mode {}", format_apply_mode(report.mode))];
    if report.adaptive_ev_offset.abs() >= 0.001 {
        style_parts.push(format!(
            "EV {:+.3} (adapt {:+.3})",
            report.applied_ev_delta, report.adaptive_ev_offset
        ));
    } else {
        style_parts.push(format!("EV {:+.3}", report.applied_ev_delta));
    }
    if report.applied_wb_temp_delta.abs() >= 0.5 || report.applied_wb_tint_delta.abs() >= 0.05 {
        style_parts.push(format!(
            "WB {:+.0} K, tint {:+.1}",
            report.applied_wb_temp_delta, report.applied_wb_tint_delta
        ));
    }
    if report.input_is_raw {
        style_parts.push(format!(
            "RAW (hl: {})",
            sanitize(&report.highlight_recovery_used)
        ));
    }
    lines.push(format!("  {}", style_parts.join(&sep)));

    let a = &report.active_stages;
    let mut active = Vec::new();
    if a.vignette {
        active.push("vignette".to_owned());
    }
    if a.halation {
        active.push("halation".to_owned());
    }
    if a.residual_lut {
        active.push("lut".to_owned());
    }
    if a.clarity {
        active.push("clarity".to_owned());
    }
    if a.sharpen {
        active.push("sharpen".to_owned());
    }
    if a.grain {
        match a.grain_seed {
            Some(seed) => active.push(format!("grain (seed {seed})")),
            None => active.push("grain".to_owned()),
        }
    }
    let stage_text = if active.is_empty() {
        st.dim("base only")
    } else {
        active.join(", ")
    };
    lines.push(format!("  {} {stage_text}", st.dim("stages")));

    if let Some(ref geom) = report.geometry {
        lines.push(format!(
            "  {} {}",
            st.dim("geometry"),
            format_geometry_plan(geom, st)
        ));
    }
    lines.push(format!(
        "  {} {}",
        st.dim("sha256"),
        st.dim(&short_hash_ellipsis(&report.output_sha256))
    ));
    lines.join("\n")
}

/// Format `img fit-style` output.
pub(crate) fn format_fit_style(report: &FitStyleReport, st: Style) -> String {
    let sep = st.sep();
    let mut lines = vec![
        format!(
            "{} {} {} {}  {}",
            st.ok_mark(),
            plural(report.pair_count, "pair", "pairs"),
            st.arrow(),
            st.bold(&sanitize(&report.profile_path)),
            st.dim(&format_duration_ms(report.elapsed_ms)),
        ),
        st.row(
            "Profile",
            &[
                format_profile_format(report.profile_format).to_owned(),
                format_bytes(report.profile_bytes as u64),
                format!("mode {}", format_apply_mode(report.default_apply_mode)),
                format!("sha256 {}", short_hash_ellipsis(&report.profile_sha256)),
            ]
            .join(&sep),
        ),
    ];

    if let Some(ref cube_path) = report.cube_path {
        let mut lut_parts = vec![sanitize(cube_path)];
        if let Some(bytes) = report.cube_bytes {
            lut_parts.push(format_bytes(bytes as u64));
        }
        if report.stages.lut_size > 0 {
            lut_parts.push(format!("{}³", report.stages.lut_size));
        }
        lut_parts.push(if report.residual_lut_linked {
            "linked".to_owned()
        } else {
            "external".to_owned()
        });
        if let Some(ref sha) = report.cube_sha256 {
            lut_parts.push(format!("sha256 {}", short_hash_ellipsis(sha)));
        }
        lines.push(st.row("LUT", &lut_parts.join(&sep)));
    }

    lines.push(st.row(
        "ΔE00",
        &format!(
            "mean {:.4}{sep}p95 {:.4}{sep}max {:.4}",
            report.mean_de2000, report.p95_de2000, report.max_de2000
        ),
    ));
    lines.push(st.row(
        "PSNR",
        &format_psnr(report.psnr_db, report.max_de2000 == 0.0),
    ));
    lines.push(st.row(
        "Learned",
        &format!(
            "EV {:+.3}{sep}WB {:+.0} K{sep}tint {:+.1}",
            report.learned_ev_delta, report.learned_wb_temp_delta, report.learned_wb_tint_delta
        ),
    ));

    let s = &report.stages;
    let mut stages = Vec::new();
    if s.sensor_dcp {
        stages.push("dcp".to_owned());
    }
    if s.highlight_compression_active {
        stages.push("hl-compress".to_owned());
    }
    if s.vignette.is_some() {
        stages.push("vignette".to_owned());
    }
    if s.halation.is_some() {
        stages.push("halation".to_owned());
    }
    if s.residual_lut {
        stages.push(format!(
            "lut ({}³, {:.1}% covered)",
            s.lut_size,
            f64::from(s.covered_cell_fraction) * 100.0
        ));
    }
    if s.clarity.is_some() {
        stages.push("clarity".to_owned());
    }
    if s.sharpen.is_some() {
        stages.push("sharpen".to_owned());
    }
    if s.grain.is_some() {
        stages.push("grain".to_owned());
    }
    if !stages.is_empty() {
        lines.push(st.row("Stages", &stages.join(", ")));
    }
    lines.join("\n")
}

fn append_manifest_table(lines: &mut Vec<String>, manifest: &ExportManifest, st: Style) {
    if manifest.outputs.is_empty() {
        return;
    }
    let headers = ["OUTPUT", "FORMAT", "DIMENSIONS", "COLOR", "SIZE", "SHA-256"];
    let mut widths = [
        char_len(headers[0]),
        char_len(headers[1]),
        char_len(headers[2]),
        char_len(headers[3]),
        char_len(headers[4]),
    ];
    let mut rows: Vec<([String; 5], String)> = Vec::with_capacity(manifest.outputs.len());
    for entry in &manifest.outputs {
        let label = entry
            .path
            .as_deref()
            .or(entry.name.as_deref())
            .unwrap_or(&entry.id);
        let mut color = sanitize(&entry.color_space);
        if entry.has_gain_map {
            color.push_str(" +hdr");
        }
        let cols = [
            sanitize(label),
            sanitize(&entry.format),
            format!("{}×{}", entry.width, entry.height),
            color,
            format_bytes(entry.bytes as u64),
        ];
        for (i, cell) in cols.iter().enumerate() {
            widths[i] = widths[i].max(char_len(cell));
        }
        rows.push((cols, short_hash(&entry.sha256)));
    }
    let hdr = format!(
        "  {}  {}  {}  {}  {}  {}",
        pad_right(headers[0], widths[0]),
        pad_right(headers[1], widths[1]),
        pad_right(headers[2], widths[2]),
        pad_right(headers[3], widths[3]),
        pad_left(headers[4], widths[4]),
        headers[5],
    );
    lines.push(st.dim(&hdr));
    for (cols, sha) in &rows {
        lines.push(format!(
            "  {}  {}  {}  {}  {}  {}",
            pad_right(&cols[0], widths[0]),
            pad_right(&cols[1], widths[1]),
            pad_right(&cols[2], widths[2]),
            pad_right(&cols[3], widths[3]),
            pad_left(&cols[4], widths[4]),
            st.dim(sha),
        ));
    }
}

/// Format `img export` output.
pub(crate) fn format_export(
    input: &Path,
    input_bytes: Option<u64>,
    manifest: &ExportManifest,
    manifest_path: Option<&Path>,
    elapsed_ms: u64,
    st: Style,
) -> String {
    let sep = st.sep();
    let size = format_size_transition(input_bytes, manifest.total_bytes, " total", st);
    let mut lines = vec![
        format!(
            "{} {} {} {}  {}",
            st.ok_mark(),
            sanitize_path(input),
            st.arrow(),
            st.bold(&plural(manifest.outputs.len(), "output", "outputs")),
            st.dim(&format_duration_ms(elapsed_ms)),
        ),
        format!(
            "  {}×{}{sep}{}{sep}{size}",
            manifest.input_width,
            manifest.input_height,
            plural(manifest.decode_count as usize, "decode", "decodes"),
        ),
    ];
    append_manifest_table(&mut lines, manifest, st);
    if let Some(mpath) = manifest_path {
        lines.push(format!("  {} {}", st.dim("manifest"), sanitize_path(mpath)));
    }
    lines.join("\n")
}

/// Format `img run` output (single-output or multi-branch manifest).
pub(crate) fn format_run(
    dag_path: &Path,
    input_bytes: Option<u64>,
    report: &RunReport,
    manifest_path: Option<&Path>,
    st: Style,
) -> String {
    let sep = st.sep();
    let dag_label = if dag_path == Path::new("-") {
        "stdin".to_owned()
    } else {
        sanitize_path(dag_path)
    };
    let stages_label = plural(report.fused_stages, "fused stage", "fused stages");

    if let Some(ref manifest) = report.manifest {
        let size = format_size_transition(input_bytes, manifest.total_bytes, " total", st);
        let mut lines = vec![
            format!(
                "{} {dag_label} {} {}  {}",
                st.ok_mark(),
                st.arrow(),
                st.bold(&plural(manifest.outputs.len(), "output", "outputs")),
                st.dim(&format_duration_ms(report.elapsed_ms)),
            ),
            format!(
                "  {}×{}{sep}{stages_label}{sep}{}{sep}{size}",
                report.input_spec.width,
                report.input_spec.height,
                plural(manifest.decode_count as usize, "decode", "decodes"),
            ),
        ];
        append_manifest_table(&mut lines, manifest, st);
        lines.push(format!(
            "  {} {}",
            st.dim("hash"),
            st.dim(&short_hash_ellipsis(&report.content_hash))
        ));
        if let Some(mpath) = manifest_path {
            lines.push(format!("  {} {}", st.dim("manifest"), sanitize_path(mpath)));
        }
        return lines.join("\n");
    }

    let dest = match report.output_path.as_deref() {
        Some(p) => st.bold(&sanitize(p)),
        None => st.dim("(in-memory output)"),
    };
    let size = format_size_transition(input_bytes, report.output_bytes as u64, "", st);
    let partial = report
        .tiles_partial_binary
        .saturating_add(report.tiles_partial_alpha);
    let mut exec_parts = vec![stages_label];
    let total_tiles = report
        .tiles_full
        .saturating_add(partial)
        .saturating_add(report.tiles_empty_skipped);
    if total_tiles > 0 {
        exec_parts.push(format!(
            "tiles {} full, {} partial, {} skipped",
            format_count(report.tiles_full as u64),
            format_count(partial as u64),
            format_count(report.tiles_empty_skipped as u64),
        ));
    }
    if report.pixels_evaluated > 0 {
        exec_parts.push(format!("{} px", format_count(report.pixels_evaluated)));
    }

    [
        format!(
            "{} {dag_label} {} {dest}  {}",
            st.ok_mark(),
            st.arrow(),
            st.dim(&format_duration_ms(report.elapsed_ms)),
        ),
        format!(
            "  {}×{} {} {}×{}{sep}{}{sep}{size}",
            report.input_spec.width,
            report.input_spec.height,
            st.arrow(),
            report.output_spec.width,
            report.output_spec.height,
            sanitize(&report.output_format),
        ),
        format!("  {}", exec_parts.join(&sep)),
        format!(
            "  {} {}{sep}{} {}",
            st.dim("hash"),
            st.dim(&short_hash_ellipsis(&report.content_hash)),
            st.dim("sha256"),
            st.dim(&short_hash_ellipsis(&report.output_sha256)),
        ),
    ]
    .join("\n")
}

/// Format `img diff` output using the exact metrics recorded on [`DiffReport`].
pub(crate) fn format_diff(left: &Path, right: &Path, report: &DiffReport, st: Style) -> String {
    let header = if report.exact_match {
        format!(
            "{}  {} {} {}  {}",
            st.bold_green("✓ MATCH"),
            sanitize_path(left),
            st.dim("↔"),
            sanitize_path(right),
            st.dim("(exact)"),
        )
    } else if report.mismatches == 0 {
        format!(
            "{}  {} {} {}  {}",
            st.bold_green("✓ MATCH"),
            sanitize_path(left),
            st.dim("↔"),
            sanitize_path(right),
            st.dim(&format!("(within tol ≤ {})", report.abs_tol)),
        )
    } else {
        format!(
            "{}  {} {} {}",
            st.bold_red("✗ DIFFER"),
            sanitize_path(left),
            st.dim("↔"),
            sanitize_path(right),
        )
    };

    let total_samples = u64::from(report.width)
        .saturating_mul(u64::from(report.height))
        .saturating_mul(4);
    let mismatch_pct = if total_samples == 0 {
        "0.00%".to_owned()
    } else {
        let pct = (report.mismatches as f64 / total_samples as f64) * 100.0;
        if report.mismatches > 0 && pct < 0.01 {
            "<0.01%".to_owned()
        } else {
            format!("{pct:.2}%")
        }
    };

    let mut lines = vec![
        header,
        st.row(
            "Dimensions",
            &format_dims_summary(report.width, report.height, st),
        ),
        st.row("Max |Δ|", &format_metric_f64(report.max_abs)),
        st.row("RMSE", &format_metric_f64(report.rmse)),
        st.row(
            "PSNR",
            &format_psnr(report.psnr_db, report.exact_match || report.rmse == 0.0),
        ),
        st.row(
            "Mismatches",
            &format!(
                "{} / {} RGBA samples ({mismatch_pct}, tol {})",
                format_count(report.mismatches as u64),
                format_count(total_samples),
                report.abs_tol,
            ),
        ),
    ];

    if report.sha256_left_rgba == report.sha256_right_rgba {
        lines.push(st.row(
            "SHA-256",
            &format!(
                "{} {}",
                short_hash_ellipsis(&report.sha256_left_rgba),
                st.dim("(identical)")
            ),
        ));
    } else {
        lines.push(st.row("Left SHA", &short_hash_ellipsis(&report.sha256_left_rgba)));
        lines.push(st.row("Right SHA", &short_hash_ellipsis(&report.sha256_right_rgba)));
    }
    lines.join("\n")
}

/// Format `img plan` zero-pixel dry-run output.
pub(crate) fn format_plan(report: &DryRunPlan, budget: &ResourceBudget, st: Style) -> String {
    let sep = st.sep();
    let badge = if report.verdict.is_pass() {
        st.bold_green("✓ PASS")
    } else {
        st.bold_red("✗ BUDGET EXCEEDED")
    };
    let mut lines = vec![format!(
        "{badge}  {}",
        st.dim(&short_hash_ellipsis(&report.content_hash))
    )];

    lines.push(st.row(
        "Dimensions",
        &format!(
            "{}×{} {} {}×{}",
            report.input_spec.width,
            report.input_spec.height,
            st.arrow(),
            report.output_spec.width,
            report.output_spec.height,
        ),
    ));

    let raw = report.fusion_plan.raw_op_count;
    let fused = report.fusion_plan.fused_stage_count;
    let reduction = if raw > 0 && fused < raw {
        let saved_pct = ((raw - fused) as f64 / raw as f64) * 100.0;
        format!(" ({})", st.green(&format!("-{saved_pct:.0}%")))
    } else {
        String::new()
    };
    lines.push(st.row(
        "Fusion",
        &format!(
            "{} {} {}{reduction}",
            plural(raw, "op", "ops"),
            st.arrow(),
            plural(fused, "fused stage", "fused stages"),
        ),
    ));

    if !report.fusion_plan.stages.is_empty() {
        let kind_w = report
            .fusion_plan
            .stages
            .iter()
            .map(|s| char_len(&sanitize(&s.kind)))
            .max()
            .unwrap_or(0);
        for stage in &report.fusion_plan.stages {
            let ops = if stage.raw_ops.is_empty() {
                "—".to_owned()
            } else {
                stage
                    .raw_ops
                    .iter()
                    .map(|o| sanitize(o))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let mut notes = Vec::new();
            if stage.compiled_micro_stages > 0 && stage.compiled_micro_stages != stage.raw_ops.len()
            {
                notes.push(plural(
                    stage.compiled_micro_stages,
                    "micro-stage",
                    "micro-stages",
                ));
            }
            if stage.halo_radius != (0, 0) {
                notes.push(format!(
                    "halo {}×{}",
                    stage.halo_radius.0, stage.halo_radius.1
                ));
            }
            let note_str = if notes.is_empty() {
                String::new()
            } else {
                format!("  {}", st.dim(&format!("({})", notes.join(", "))))
            };
            lines.push(format!(
                "    {}  {}  {ops}{note_str}",
                st.dim(&stage.stage_index.to_string()),
                st.dim(&pad_right(&sanitize(&stage.kind), kind_w)),
            ));
        }
    }

    let hp = &report.halo_plan;
    if hp.total_source_tiles > 0 || hp.total_halo_radius != (0, 0) {
        let mut tile_parts = Vec::new();
        if hp.total_source_tiles > 0 {
            tile_parts.push(format!(
                "{} / {} active ({:.1}%, {} skipped)",
                format_count(hp.required_source_tiles as u64),
                format_count(hp.total_source_tiles as u64),
                report.active_tile_fraction * 100.0,
                format_count(hp.skipped_source_tiles as u64),
            ));
        }
        if hp.total_halo_radius != (0, 0) {
            tile_parts.push(format!(
                "halo {}×{}",
                hp.total_halo_radius.0, hp.total_halo_radius.1
            ));
        }
        lines.push(st.row("Tiles", &tile_parts.join(&sep)));
    }

    lines.push(st.row(
        "Budget",
        &format!(
            "{}{sep}{} total alloc",
            format_budget_headroom(report.peak_live_bytes, budget.max_live_bytes, "peak", st),
            format_bytes(report.total_alloc_bytes),
        ),
    ));

    let req_word = if report.estimated_range_requests == 1 {
        "request"
    } else {
        "requests"
    };
    lines.push(st.row(
        "I/O",
        &format!(
            "{} est. read{sep}{} {req_word}{sep}backend {}",
            format_bytes(report.estimated_bytes_read),
            format_count(report.estimated_range_requests),
            sanitize(&report.chosen_backend),
        ),
    ));

    if !report.export_outputs.is_empty() {
        lines.push(st.row(
            "Exports",
            &plural(
                report.export_outputs.len(),
                "planned output",
                "planned outputs",
            ),
        ));
        for out in &report.export_outputs {
            let label = out.path.as_deref().unwrap_or(&out.id);
            lines.push(format!(
                "    {}{sep}{}×{}{sep}{}{sep}{}",
                sanitize(label),
                out.width,
                out.height,
                sanitize(&out.format),
                sanitize(&out.color_space),
            ));
        }
    }

    lines.push(st.row("Hash", &sanitize(&report.content_hash)));

    append_traps(&mut lines, &report.streaming_traps, st);

    if let BudgetVerdict::Fail {
        violations,
        remediations,
    } = &report.verdict
    {
        let mut seen_hints = BTreeSet::new();
        for v in violations {
            lines.push(format!(
                "  {} [{}] {}",
                st.err_mark(),
                sanitize(&v.code),
                sanitize(&v.message)
            ));
            if let Some(ref hint) = v.remediation
                && seen_hints.insert(hint.as_ref().to_owned())
            {
                lines.push(st.hint_line("    ", hint));
            }
        }
        for rem in remediations {
            if seen_hints.insert(rem.clone()) {
                lines.push(st.hint_line("  ", rem));
            }
        }
    }

    lines.join("\n")
}

/// Format `img ops` as a deterministic, category-grouped catalog.
pub(crate) fn format_ops(
    report: &OpsCatalogReport,
    kind_filter: Option<&str>,
    st: Style,
) -> String {
    let title = match kind_filter {
        Some(k) => format!("img ops (kind: {})", sanitize(k)),
        None => "img ops".to_owned(),
    };
    let counts = [
        plural(report.ops.len(), "op", "ops"),
        plural(report.codecs.len(), "codec", "codecs"),
        plural(report.camera_profiles.len(), "camera", "cameras"),
    ]
    .join(" · ");
    let mut lines = vec![format!("{}  {}", st.bold(&title), st.dim(&counts))];

    if report.ops.is_empty() {
        let msg = match kind_filter {
            Some(k) => format!("  no operators matched kind `{}`", sanitize(k)),
            None => "  no operators registered".to_owned(),
        };
        lines.push(String::new());
        lines.push(st.dim(&msg));
    } else {
        let mut groups: BTreeMap<String, Vec<_>> = BTreeMap::new();
        let mut id_w = 0usize;
        for op in &report.ops {
            id_w = id_w.max(char_len(&sanitize(&op.id)));
            groups.entry(sanitize(&op.category)).or_default().push(op);
        }
        for (cat, mut ops) in groups {
            ops.sort_by(|a, b| a.id.cmp(&b.id));
            lines.push(String::new());
            lines.push(format!(
                "  {} {}",
                st.bold(&cat),
                st.dim(&format!("({})", ops.len()))
            ));
            for op in ops {
                let mut tags = Vec::new();
                if op.is_fusible {
                    tags.push("fusible".to_owned());
                }
                if op.halo_radius > 0 {
                    tags.push(format!("halo r={}", op.halo_radius));
                }
                if op.supports_sparse_mask {
                    tags.push("mask".to_owned());
                }
                let tag_str = if tags.is_empty() {
                    String::new()
                } else {
                    format!("  {}", st.dim(&format!("[{}]", tags.join(", "))))
                };
                lines.push(format!(
                    "    {}  {}{tag_str}",
                    pad_right(&sanitize(&op.id), id_w),
                    sanitize(&op.description),
                ));
            }
        }
    }

    if kind_filter.is_none() && !report.codecs.is_empty() {
        let id_w = report
            .codecs
            .iter()
            .map(|c| char_len(&sanitize(&c.id)))
            .max()
            .unwrap_or(0);
        let mime_w = report
            .codecs
            .iter()
            .map(|c| char_len(&sanitize(&c.mime_type)))
            .max()
            .unwrap_or(0);
        lines.push(String::new());
        lines.push(format!(
            "  {} {}",
            st.bold("codecs"),
            st.dim(&format!("({})", report.codecs.len()))
        ));
        for c in &report.codecs {
            let rw = match (c.can_decode, c.can_encode) {
                (true, true) => "rw",
                (true, false) => "r-",
                (false, true) => "-w",
                (false, false) => "--",
            };
            let depth = if c.max_bit_depth > 0 {
                format!("{}-bit", c.max_bit_depth)
            } else {
                "—".to_owned()
            };
            let mut flags = Vec::new();
            if c.supports_roi {
                flags.push("roi");
            }
            if c.supports_streaming {
                flags.push("stream");
            }
            let mime = sanitize(&c.mime_type);
            let tail = if flags.is_empty() {
                mime
            } else {
                format!(
                    "{}  {}",
                    pad_right(&mime, mime_w),
                    st.dim(&flags.join(", "))
                )
            };
            lines.push(format!(
                "    {}  {}  {}  {tail}",
                pad_right(&sanitize(&c.id), id_w),
                st.dim(rw),
                pad_left(&depth, 6),
            ));
        }
    }

    if kind_filter.is_none() && !report.camera_profiles.is_empty() {
        lines.push(String::new());
        lines.push(format!(
            "  {} {}",
            st.bold("cameras"),
            st.dim(&format!("({})", report.camera_profiles.len()))
        ));
        let cams: Vec<String> = report.camera_profiles.iter().map(|c| sanitize(c)).collect();
        lines.push(format!("    {}", cams.join(", ")));
    }

    lines.push(String::new());
    lines.push(st.hint_line(
        "  ",
        "run `img ops --json-schema` for the full Draft 2020-12 schema bundle",
    ));
    lines.join("\n")
}

/// Format an [`AgentError`] for human stderr output.
pub(crate) fn format_error(err: &AgentError, st: Style) -> String {
    let mut lines = vec![format!(
        "{} [{}]: {}",
        st.bold_red("✗ error"),
        sanitize(&err.code),
        sanitize(&err.message)
    )];
    if let Some(ref node_id) = err.node_id {
        lines.push(format!("  {} {}", st.dim("node:"), sanitize(node_id)));
    }
    if let (Some(limit), Some(observed)) = (err.limit, err.observed) {
        lines.push(format!(
            "  {} {}{}{} {}",
            st.dim("limit:"),
            format_count(limit),
            st.sep(),
            st.dim("observed:"),
            format_count(observed),
        ));
    }
    if let Some(ref hint) = err.remediation {
        lines.push(st.hint_line("  ", hint));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use libimg_agent::{ProbeCapabilities, ProbeCicp, ProbeGps};

    fn sample_probe() -> ProbeReport {
        ProbeReport {
            container: "tiff".to_owned(),
            format_id: Some("dng".to_owned()),
            raw_format: None,
            mime_type: Some("image/x-adobe-dng".to_owned()),
            width: Some(6000),
            height: Some(4000),
            default_crop: None,
            estimated_live_bytes: 192 * 1024 * 1024,
            frames: 1,
            progressive_scans: 0,
            metadata_bytes: 4096,
            chunks_or_boxes_inspected: 8,
            capabilities: ProbeCapabilities {
                seek_tier: "random_access".to_owned(),
                tile_grid: Some((12, 8)),
                tile_shape: Some((512, 512)),
                supports_roi: true,
                supports_streaming: false,
                max_bit_depth: 16,
                subband_parallelism: 1,
                shrink_scales: 0,
                sparse_zero_tiles: false,
                early_abort_scanline: false,
                min_working_set_bytes: 0,
            },
            camera_profile_id: None,
            source_len: Some(42 * 1024 * 1024),
            bytes_read: 16 * 1024,
            range_requests: 1,
            header_complete: true,
            streaming_traps: Vec::new(),
            exif: Some(ProbeExif {
                make: Some("Acme".to_owned()),
                model: Some("Acme M1\x1b[31m".to_owned()),
                lens_model: Some("28mm F2.8".to_owned()),
                focal_length_mm: Some(28.0),
                aperture_f_number: Some(2.8),
                exposure_time: Some("1/250".to_owned()),
                iso: Some(400),
                exposure_bias_ev: Some(0.3),
                capture_time: Some("2026:12:30 12:00:00".to_owned()),
                offset_time: Some("-08:00".to_owned()),
                orientation: Some(6),
                gps: Some(ProbeGps {
                    latitude: 37.7749,
                    longitude: -122.4194,
                    altitude_m: Some(15.0),
                }),
                ..ProbeExif::default()
            }),
            icc: Some(ProbeIcc {
                byte_len: Some(548),
                version: Some("4.3".to_owned()),
                description: Some("Display P3".to_owned()),
                primaries: Some("display_p3".to_owned()),
                transfer: Some("srgb".to_owned()),
                cicp: Some(ProbeCicp {
                    color_primaries: 12,
                    transfer_characteristics: 13,
                    matrix_coefficients: 0,
                    full_range: true,
                }),
                ..ProbeIcc::default()
            }),
            xmp: Some(ProbeXmp {
                byte_len: 1024,
                rating: Some(4),
                label: Some("Green".to_owned()),
                subjects: vec!["street".to_owned(), "night\nbreak".to_owned()],
                hdrgm: Some(ProbeHdrgm {
                    is_multichannel: true,
                    use_base_color_space: true,
                    base_hdr_headroom: 0.0,
                    alternate_hdr_headroom: 2.3,
                    gain_map_min: [0.0; 3],
                    gain_map_max: [2.3; 3],
                    gamma: [1.0; 3],
                    base_offset: [0.0; 3],
                    alternate_offset: [0.0; 3],
                    negate_log_boost: false,
                }),
                ..ProbeXmp::default()
            }),
            previews: Some(vec![ProbePreviewSpan {
                container: "dng".to_owned(),
                kind: "jpeg".to_owned(),
                offset: 0x4000,
                byte_len: 320 * 1024,
                width: Some(1600),
                height: Some(1066),
                orientation: Some(1),
                soi_byte_fixup: false,
            }]),
        }
    }

    #[test]
    fn bytes_aspect_and_edge_cases() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(1023), "1023 B");
        assert_eq!(format_bytes(1024), "1.0 KiB");
        assert_eq!(format_bytes(1024 * 1024), "1.0 MiB");
        assert_eq!(format_bytes(2 * 1024 * 1024 * 1024), "2.0 GiB");
        assert!(format_bytes(u64::MAX).ends_with("TiB"));

        assert_eq!(format_aspect(6000, 4000), "3:2");
        assert_eq!(format_aspect(1920, 1080), "16:9");
        assert_eq!(format_aspect(800, 1000), "4:5");
        assert_eq!(format_aspect(1000, 667), "1.50:1");
        assert_eq!(format_aspect(0, 100), "—");
        assert_eq!(format_aspect(100, 0), "—");

        let plain = Style::new(false);
        assert_eq!(
            format_size_transition(Some(0), 512, "", plain),
            "0 B → 512 B"
        );
        assert_eq!(
            format_size_transition(Some(1000), 500, "", plain),
            "1000 B → 500 B (-50.0%)"
        );
        assert_eq!(
            format_size_transition(Some(500), 500, "", plain),
            "500 B → 500 B (0.0%)"
        );
        assert_eq!(format_budget_headroom(0, 0, "", plain), "✓ 0 B / 0 B");
        assert!(format_budget_headroom(100, 0, "", plain).contains("exceeds by 100 B"));
        assert!(format_budget_headroom(90, 100, "", plain).starts_with("⚠ "));
        assert!(format_budget_headroom(120, 100, "", plain).starts_with("✗ "));
    }

    #[test]
    fn probe_card_renders_sections_sanitizes_ansi_and_respects_style() {
        let report = sample_probe();
        let opts = ProbeOptions {
            exif: true,
            icc: true,
            xmp: true,
            previews: true,
        };
        let budget = ResourceBudget::default();

        let plain = format_probe_single(
            Path::new("shot.dng"),
            &report,
            opts,
            &budget,
            Style::new(false),
        );
        assert!(
            !plain.contains('\x1b'),
            "plain output must be ANSI-free: {plain}"
        );
        assert!(plain.contains("dng (tiff)"));
        assert!(plain.contains("6000×4000 · 24.0 MP · 3:2"));
        assert!(
            plain.contains("Acme M1 [31m"),
            "make deduped & ESC scrubbed: {plain}"
        );
        assert!(plain.contains("28 mm · f/2.8 · 1/250 s · ISO 400 · +0.3 EV"));
        assert!(
            plain.contains("Display P3 · display_p3 / srgb · ICC v4.3 (548 B) · CICP 12/13/0 full")
        );
        assert!(plain.contains("gain map (RGB 3-ch) · headroom 0.00 → 2.30 stops"));
        assert!(plain.contains("★★★★☆ (4/5)"));
        assert!(plain.contains("night break"));
        assert!(plain.contains("1600×1066"));
        assert!(plain.contains("0x00004000"));
        assert!(plain.contains("✓ 192.0 MiB / 2.0 GiB"));

        let mut arw_report = report.clone();
        arw_report.format_id = Some("raw".to_owned());
        arw_report.raw_format = Some("arw".to_owned());
        arw_report.mime_type = Some("image/x-raw".to_owned());
        arw_report.width = Some(8672);
        arw_report.height = Some(5784);
        arw_report.default_crop = Some([12, 12, 8640, 5760]);
        arw_report.camera_profile_id = Some("sony_ilce_1m2".to_owned());
        let arw_plain = format_probe_single(
            Path::new("shot.ARW"),
            &arw_report,
            opts,
            &budget,
            Style::new(false),
        );
        assert!(arw_plain.contains("arw (raw/tiff)"), "{arw_plain}");
        assert!(arw_plain.contains("profile sony_ilce_1m2"), "{arw_plain}");
        assert!(
            arw_plain.contains("8672×5784") && arw_plain.contains("crop 8640×5760 @ (12, 12)"),
            "{arw_plain}"
        );

        let colored = format_probe_single(
            Path::new("shot.dng"),
            &report,
            opts,
            &budget,
            Style::new(true),
        );
        assert!(colored.contains("\x1b[1mshot.dng\x1b[0m"));
        assert!(colored.contains("\x1b[32m✓\x1b[0m"));
        assert!(
            !colored.contains("\x1b[31m"),
            "untrusted ESC must stay scrubbed"
        );
    }

    #[test]
    fn diff_and_error_formatting_states() {
        let plain = Style::new(false);
        let within_tol = DiffReport {
            width: 10,
            height: 10,
            exact_match: false,
            max_abs: 0.0005,
            rmse: 0.0001,
            psnr_db: Some(80.0),
            mismatches: 0,
            abs_tol: 0.001,
            sha256_left_rgba: "aaaaaaaaaaaaaaaa".to_owned(),
            sha256_right_rgba: "bbbbbbbbbbbbbbbb".to_owned(),
        };
        let out = format_diff(Path::new("a.png"), Path::new("b.png"), &within_tol, plain);
        assert!(out.starts_with("✓ MATCH"));
        assert!(out.contains("within tol ≤ 0.001"));
        assert!(out.contains("0 / 400 RGBA samples"));
        assert!(out.contains("80.00 dB"));

        let exact = DiffReport {
            exact_match: true,
            max_abs: 0.0,
            rmse: 0.0,
            psnr_db: None,
            sha256_right_rgba: "aaaaaaaaaaaaaaaa".to_owned(),
            ..within_tol
        };
        let exact_out = format_diff(Path::new("a.png"), Path::new("b.png"), &exact, plain);
        assert!(exact_out.contains("∞ dB"));
        assert!(exact_out.contains("(identical)"));

        let err = AgentError::invalid_input("bad\x1b[31m arg", Some("try --help".to_owned()));
        let err_plain = format_error(&err, plain);
        assert!(!err_plain.contains('\x1b'));
        assert!(err_plain.starts_with("✗ error [INVALID_INPUT]: bad [31m arg"));
        assert!(err_plain.contains("hint: try --help"));
    }

    #[test]
    fn format_shutter_rejects_subnormal_overflow_and_non_positive() {
        let shutter = |s: f64| {
            format_shutter(&ProbeExif {
                shutter_speed_s: Some(s),
                ..ProbeExif::default()
            })
        };
        assert_eq!(shutter(1e-320), None);
        assert_eq!(shutter(0.0), None);
        assert_eq!(shutter(-0.01), None);
        assert_eq!(shutter(f64::NAN), None);
        assert_eq!(shutter(f64::INFINITY), None);
        assert_eq!(shutter(0.004).as_deref(), Some("1/250 s"));
        assert_eq!(shutter(1.5).as_deref(), Some("1.5 s"));
    }
}
