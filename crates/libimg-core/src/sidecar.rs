//! Pure-Rust, zero-catalog sidecar interoperability bridges:
//!
//! - Hierarchical keyword delimiter conversion between `|`
//!   (`lr:hierarchicalSubject`) and `/` (`digiKam:TagsList`) with reversible
//!   backslash escaping, empty-segment warnings, and output-collision
//!   diagnostics.
//! - Configurable bidirectional `photoshop:Urgency` (`0..=8`) ↔ `xmp:Label`
//!   color-label mapping with Lightroom and Photo Mechanic presets.
//!
//! Gated to `not(target_arch = "wasm32")` so `minimal` and `web_default` WASM
//! bundles remain byte-identical (`+0 B`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::budget::ResourceBudget;
use crate::error::{BudgetKind, ImgError, ImgResult};
use crate::xmp::validate_xml_text;

/// Maximum valid `photoshop:Urgency` color-class code (`1..=8`; `0` denotes none).
pub const MAX_URGENCY: u8 = 8;

/// Delimiter convention for hierarchical XMP keyword lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeywordDelimiter {
    /// Pipe-delimited hierarchy (`A|B|C`), used by `lr:hierarchicalSubject`.
    Pipe,
    /// Slash-delimited hierarchy (`A/B/C`), used by `digiKam:TagsList`.
    Slash,
}

impl KeywordDelimiter {
    /// Return the ASCII delimiter character (`'|'` or `'/'`).
    #[inline]
    pub const fn as_char(self) -> char {
        match self {
            Self::Pipe => '|',
            Self::Slash => '/',
        }
    }
}

/// Strategy when a literal keyword segment contains the target delimiter or `\`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeywordEscapeMode {
    /// Reversible backslash escaping: `\` is emitted as `\\` and the target
    /// delimiter `d` as `\d` (and `\\` / `\<src>` are unescaped when splitting).
    #[default]
    Escape,
    /// Leave literal target delimiters unescaped and emit
    /// [`KeywordDiagnosticKind::LiteralTargetDelimiter`] (plus
    /// [`KeywordDiagnosticKind::OutputCollision`] when distinct inputs collide).
    WarnOnly,
}

/// Category of diagnostic emitted while bridging hierarchical keywords.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeywordDiagnosticKind {
    /// A literal segment contained the target delimiter (escaped under
    /// [`KeywordEscapeMode::Escape`], or left ambiguous under
    /// [`KeywordEscapeMode::WarnOnly`]).
    LiteralTargetDelimiter,
    /// A literal segment contained a backslash that was escaped as `\\` under
    /// [`KeywordEscapeMode::Escape`].
    LiteralBackslash,
    /// The input was empty or contained a leading, trailing, or consecutive
    /// delimiter producing an empty hierarchy segment.
    EmptySegment,
    /// Under [`KeywordEscapeMode::Escape`], the source contained a trailing
    /// lone `\` or `\x` where `x` is neither `\` nor the source delimiter; the
    /// backslash was preserved literally.
    InvalidEscape,
    /// Two distinct input keywords mapped to the exact same output string.
    OutputCollision,
}

/// Diagnostic warning produced by [`convert_hierarchical_keyword`] or
/// [`convert_hierarchical_keywords`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeywordDiagnostic {
    /// Zero-based index of the input keyword in the batch (`0` for single-item calls).
    pub index: usize,
    /// Diagnostic category.
    pub kind: KeywordDiagnosticKind,
    /// Zero-based segment index when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segment_index: Option<usize>,
    /// Index of the earlier distinct input keyword that produced the same output
    /// (populated for [`KeywordDiagnosticKind::OutputCollision`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collides_with_index: Option<usize>,
    /// Original input keyword.
    pub input: String,
    /// Resulting output keyword (populated for collisions and delimiter warnings).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
}

/// Result of converting a batch of hierarchical keywords between delimiters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeywordBridgeReport {
    /// Converted keywords in 1:1 input order.
    pub keywords: Vec<String>,
    /// Diagnostics emitted during conversion (empty when strictly lossless and
    /// free of empty segments or collisions).
    pub diagnostics: Vec<KeywordDiagnostic>,
}

impl KeywordBridgeReport {
    /// Returns `true` when any diagnostic was emitted.
    #[inline]
    pub fn has_warnings(&self) -> bool {
        !self.diagnostics.is_empty()
    }

    /// Returns `true` when at least two distinct inputs mapped to the same output.
    #[inline]
    pub fn has_collisions(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.kind == KeywordDiagnosticKind::OutputCollision)
    }
}

fn try_reserve_string(cap: usize, budget: &ResourceBudget) -> ImgResult<String> {
    let mut s = String::new();
    s.try_reserve_exact(cap).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, cap as u64)
    })?;
    Ok(s)
}

fn charge_bytes(used: &mut u64, add: u64, budget: &ResourceBudget) -> ImgResult<()> {
    let next = used
        .checked_add(add)
        .ok_or_else(|| ImgError::overflow("keyword_bridge_bytes", Some(*used), Some(add)))?;
    budget.check_metadata_bytes(next)?;
    budget.check_alloc_bytes(next)?;
    *used = next;
    Ok(())
}

/// Split a single hierarchical keyword into its literal segments.
///
/// Under [`KeywordEscapeMode::Escape`], `\\` yields `\` and `\<delim>` yields
/// `<delim>`; any other `\x` or trailing `\` keeps the backslash literally.
/// Under [`KeywordEscapeMode::WarnOnly`], splitting occurs on every raw
/// occurrence of `delim`.
pub fn split_hierarchical_keyword(
    input: &str,
    delim: KeywordDelimiter,
    mode: KeywordEscapeMode,
) -> Vec<String> {
    let d = delim.as_char();
    match mode {
        KeywordEscapeMode::WarnOnly => input.split(d).map(str::to_owned).collect(),
        KeywordEscapeMode::Escape => {
            let mut segments = Vec::new();
            let mut cur = String::new();
            let mut chars = input.chars().peekable();
            while let Some(ch) = chars.next() {
                if ch == '\\' {
                    match chars.peek().copied() {
                        Some(next) if next == '\\' || next == d => {
                            let _ = chars.next();
                            cur.push(next);
                        }
                        _ => cur.push('\\'),
                    }
                } else if ch == d {
                    segments.push(std::mem::take(&mut cur));
                } else {
                    cur.push(ch);
                }
            }
            segments.push(cur);
            segments
        }
    }
}

/// Join literal hierarchy segments using `delim` and `mode`.
pub fn join_hierarchical_keyword<S: AsRef<str>>(
    segments: &[S],
    delim: KeywordDelimiter,
    mode: KeywordEscapeMode,
) -> String {
    let d = delim.as_char();
    let mut out = String::new();
    for (idx, seg) in segments.iter().enumerate() {
        if idx > 0 {
            out.push(d);
        }
        let s = seg.as_ref();
        match mode {
            KeywordEscapeMode::WarnOnly => out.push_str(s),
            KeywordEscapeMode::Escape => {
                for ch in s.chars() {
                    if ch == '\\' || ch == d {
                        out.push('\\');
                    }
                    out.push(ch);
                }
            }
        }
    }
    out
}

/// Convert a single hierarchical keyword from `from` to `to` under `mode`.
///
/// Validates that `input` contains only legal XML 1.0 characters and enforces
/// `budget.max_metadata_bytes` and `budget.max_live_bytes`.
pub fn convert_hierarchical_keyword(
    input: &str,
    from: KeywordDelimiter,
    to: KeywordDelimiter,
    mode: KeywordEscapeMode,
    budget: &ResourceBudget,
) -> ImgResult<(String, Vec<KeywordDiagnostic>)> {
    let mut report = convert_hierarchical_keywords(&[input], from, to, mode, budget)?;
    let out = report.keywords.pop().unwrap_or_else(String::new);
    Ok((out, report.diagnostics))
}

/// Convert a batch of hierarchical keywords from `from` to `to` under `mode`,
/// reporting literal-delimiter warnings, empty segments, invalid escapes, and
/// collisions where two distinct inputs map to the same output string.
pub fn convert_hierarchical_keywords<S: AsRef<str>>(
    inputs: &[S],
    from: KeywordDelimiter,
    to: KeywordDelimiter,
    mode: KeywordEscapeMode,
    budget: &ResourceBudget,
) -> ImgResult<KeywordBridgeReport> {
    budget.validate()?;
    let src_d = from.as_char();
    let dst_d = to.as_char();

    let mut used_bytes = 0u64;
    let vec_bytes = (inputs.len() as u64)
        .checked_mul(size_of::<String>() as u64)
        .ok_or_else(|| ImgError::overflow("keyword_bridge_vec", Some(inputs.len() as u64), None))?;
    charge_bytes(&mut used_bytes, vec_bytes, budget)?;
    let mut keywords = Vec::new();
    keywords.try_reserve_exact(inputs.len()).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, used_bytes)
    })?;
    let mut diagnostics: Vec<KeywordDiagnostic> = Vec::new();
    // Maps output string -> (first_index, first_input_str).
    let mut seen: BTreeMap<String, (usize, &str)> = BTreeMap::new();

    for (index, raw_item) in inputs.iter().enumerate() {
        let input = raw_item.as_ref();
        validate_xml_text(input, "hierarchical keyword")?;
        let worst_out = match mode {
            KeywordEscapeMode::Escape => (input.len() as u64).saturating_mul(2),
            KeywordEscapeMode::WarnOnly => input.len() as u64,
        };
        budget.check_metadata_bytes(used_bytes.saturating_add(worst_out))?;
        budget.check_alloc_bytes(used_bytes.saturating_add(worst_out))?;

        let mut out = try_reserve_string(input.len(), budget)?;
        let mut seg_idx = 0usize;
        let mut seg_len = 0usize;
        let mut seg_has_dst_delim = false;
        let mut seg_has_backslash = false;
        let mut seg_has_bad_escape = false;
        let mut pending_kinds: Vec<(KeywordDiagnosticKind, usize)> = Vec::new();
        let mut pending_bytes = 0u64;

        let push_pending = |kind: KeywordDiagnosticKind,
                            sidx: usize,
                            pending: &mut Vec<(KeywordDiagnosticKind, usize)>,
                            pbytes: &mut u64|
         -> ImgResult<()> {
            let elem_cost = size_of::<(KeywordDiagnosticKind, usize)>() as u64;
            let next = pbytes
                .saturating_add(elem_cost)
                .saturating_add(size_of::<KeywordDiagnostic>() as u64)
                .saturating_add(input.len() as u64);
            let peak = used_bytes.saturating_add(worst_out).saturating_add(next);
            budget.check_metadata_bytes(peak)?;
            budget.check_alloc_bytes(peak)?;
            pending.try_reserve(1).map_err(|_| {
                ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, peak)
            })?;
            pending.push((kind, sidx));
            *pbytes = next;
            Ok(())
        };

        let flush_seg = |seg_idx: usize,
                         seg_len: usize,
                         flags: (bool, bool, bool),
                         pending: &mut Vec<(KeywordDiagnosticKind, usize)>,
                         pbytes: &mut u64|
         -> ImgResult<()> {
            let (has_dst, has_bs, has_bad) = flags;
            if seg_len == 0 {
                push_pending(
                    KeywordDiagnosticKind::EmptySegment,
                    seg_idx,
                    pending,
                    pbytes,
                )?;
            }
            if has_bad {
                push_pending(
                    KeywordDiagnosticKind::InvalidEscape,
                    seg_idx,
                    pending,
                    pbytes,
                )?;
            }
            if has_dst {
                push_pending(
                    KeywordDiagnosticKind::LiteralTargetDelimiter,
                    seg_idx,
                    pending,
                    pbytes,
                )?;
            }
            if has_bs {
                push_pending(
                    KeywordDiagnosticKind::LiteralBackslash,
                    seg_idx,
                    pending,
                    pbytes,
                )?;
            }
            Ok(())
        };

        let mut chars = input.chars().peekable();
        while let Some(ch) = chars.next() {
            let (is_sep, lit) = match mode {
                KeywordEscapeMode::WarnOnly => (ch == src_d, ch),
                KeywordEscapeMode::Escape => {
                    if ch == '\\' {
                        match chars.peek().copied() {
                            Some(next) if next == '\\' || next == src_d => {
                                let _ = chars.next();
                                (false, next)
                            }
                            _ => {
                                seg_has_bad_escape = true;
                                (false, '\\')
                            }
                        }
                    } else if ch == src_d {
                        (true, ch)
                    } else {
                        (false, ch)
                    }
                }
            };

            if is_sep {
                flush_seg(
                    seg_idx,
                    seg_len,
                    (seg_has_dst_delim, seg_has_backslash, seg_has_bad_escape),
                    &mut pending_kinds,
                    &mut pending_bytes,
                )?;
                out.push(dst_d);
                seg_idx += 1;
                seg_len = 0;
                seg_has_dst_delim = false;
                seg_has_backslash = false;
                seg_has_bad_escape = false;
                continue;
            }

            seg_len += 1;
            if lit == dst_d {
                seg_has_dst_delim = true;
            }
            if mode == KeywordEscapeMode::Escape {
                if lit == '\\' {
                    seg_has_backslash = true;
                    out.push('\\');
                } else if lit == dst_d {
                    out.push('\\');
                }
            }
            out.push(lit);
        }
        flush_seg(
            seg_idx,
            seg_len,
            (seg_has_dst_delim, seg_has_backslash, seg_has_bad_escape),
            &mut pending_kinds,
            &mut pending_bytes,
        )?;

        // Charge output string (plus BTreeMap key copy when newly inserted).
        charge_bytes(&mut used_bytes, out.len() as u64, budget)?;

        for (kind, sidx) in pending_kinds {
            let include_out = kind == KeywordDiagnosticKind::LiteralTargetDelimiter;
            let diag_cost = (size_of::<KeywordDiagnostic>() as u64)
                .saturating_add(input.len() as u64)
                .saturating_add(if include_out { out.len() as u64 } else { 0 });
            charge_bytes(&mut used_bytes, diag_cost, budget)?;
            diagnostics.try_reserve(1).map_err(|_| {
                ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, used_bytes)
            })?;
            diagnostics.push(KeywordDiagnostic {
                index,
                kind,
                segment_index: Some(sidx),
                collides_with_index: None,
                input: input.to_owned(),
                output: if include_out { Some(out.clone()) } else { None },
            });
        }

        if let Some(&(first_idx, first_input)) = seen.get(&out) {
            if first_input != input {
                let diag_cost = (size_of::<KeywordDiagnostic>() as u64)
                    .saturating_add(input.len() as u64)
                    .saturating_add(out.len() as u64);
                charge_bytes(&mut used_bytes, diag_cost, budget)?;
                diagnostics.try_reserve(1).map_err(|_| {
                    ImgError::budget_exceeded(
                        BudgetKind::LiveBytes,
                        budget.max_live_bytes,
                        used_bytes,
                    )
                })?;
                diagnostics.push(KeywordDiagnostic {
                    index,
                    kind: KeywordDiagnosticKind::OutputCollision,
                    segment_index: None,
                    collides_with_index: Some(first_idx),
                    input: input.to_owned(),
                    output: Some(out.clone()),
                });
            }
        } else {
            let key_cost =
                (out.len() as u64).saturating_add(size_of::<(String, usize, &str)>() as u64);
            charge_bytes(&mut used_bytes, key_cost, budget)?;
            seen.insert(out.clone(), (index, input));
        }

        keywords.push(out);
    }

    Ok(KeywordBridgeReport {
        keywords,
        diagnostics,
    })
}

/// Validated bidirectional mapping between `photoshop:Urgency` (`1..=8`, with
/// `0` representing unlabeled / `None`) and `xmp:Label` color-label strings.
///
/// Lookups by label trim surrounding ASCII/Unicode whitespace and compare
/// case-insensitively (`str::to_lowercase`) so localized labels round-trip
/// cleanly; `urgency_to_label` returns the exact canonical label string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "Vec<ColorLabelEntry>", into = "Vec<ColorLabelEntry>")]
pub struct ColorLabelMap {
    entries: Vec<ColorLabelEntry>,
}

/// Single `(urgency, label)` entry inside a [`ColorLabelMap`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColorLabelEntry {
    /// `photoshop:Urgency` code in `1..=8`.
    pub urgency: u8,
    /// Canonical non-empty `xmp:Label` string.
    pub label: String,
}

impl Default for ColorLabelMap {
    fn default() -> Self {
        Self::lightroom()
    }
}

impl TryFrom<Vec<ColorLabelEntry>> for ColorLabelMap {
    type Error = ImgError;

    fn try_from(entries: Vec<ColorLabelEntry>) -> ImgResult<Self> {
        Self::from_entries(entries.into_iter().map(|e| (e.urgency, e.label)))
    }
}

impl From<ColorLabelMap> for Vec<ColorLabelEntry> {
    fn from(map: ColorLabelMap) -> Self {
        map.entries
    }
}

impl ColorLabelMap {
    /// Standard 5-color Lightroom / Bridge label preset (`1..=5`: `Red`,
    /// `Yellow`, `Green`, `Blue`, `Purple`; `6..=8` unmapped).
    pub fn lightroom() -> Self {
        const PRESET: &[(u8, &str)] = &[
            (1, "Red"),
            (2, "Yellow"),
            (3, "Green"),
            (4, "Blue"),
            (5, "Purple"),
        ];
        Self::from_static(PRESET)
    }

    /// Standard 8-class Photo Mechanic default color-class preset (`1..=8`:
    /// `Winner`, `Winner alt`, `Superior`, `Superior alt`, `Typical`,
    /// `Typical alt`, `Extras`, `Trash`).
    pub fn photo_mechanic() -> Self {
        const PRESET: &[(u8, &str)] = &[
            (1, "Winner"),
            (2, "Winner alt"),
            (3, "Superior"),
            (4, "Superior alt"),
            (5, "Typical"),
            (6, "Typical alt"),
            (7, "Extras"),
            (8, "Trash"),
        ];
        Self::from_static(PRESET)
    }

    fn from_static(preset: &[(u8, &str)]) -> Self {
        Self {
            entries: preset
                .iter()
                .map(|&(urgency, label)| ColorLabelEntry {
                    urgency,
                    label: label.to_owned(),
                })
                .collect(),
        }
    }

    /// Build a custom, user-overridable mapping table.
    ///
    /// Rejects urgency codes outside `1..=8` (`0` is reserved for unlabeled),
    /// empty/whitespace-only labels, illegal XML 1.0 characters, duplicate
    /// urgency codes, and duplicate case-folded labels. Entries are stored
    /// sorted ascending by `urgency`.
    pub fn from_entries<I, S>(iter: I) -> ImgResult<Self>
    where
        I: IntoIterator<Item = (u8, S)>,
        S: Into<String>,
    {
        let mut seen_urgency = [false; MAX_URGENCY as usize];
        let mut seen_labels: BTreeMap<String, u8> = BTreeMap::new();
        let mut entries = Vec::new();

        for (urgency, raw_label) in iter {
            if !(1..=MAX_URGENCY).contains(&urgency) {
                return Err(ImgError::malformed(
                    format!(
                        "color label urgency {urgency} out of range 1..={MAX_URGENCY} (0 is reserved for none)"
                    ),
                    None,
                ));
            }
            let label = raw_label.into();
            let trimmed = label.trim();
            if trimmed.is_empty() {
                return Err(ImgError::malformed(
                    format!("color label for urgency {urgency} must not be empty"),
                    None,
                ));
            }
            validate_xml_text(trimmed, "xmp:Label")?;
            let slot = (urgency - 1) as usize;
            if seen_urgency[slot] {
                return Err(ImgError::malformed(
                    format!("duplicate color label entry for urgency {urgency}"),
                    None,
                ));
            }
            let folded = trimmed.to_lowercase();
            if let Some(&prev) = seen_labels.get(&folded) {
                return Err(ImgError::malformed(
                    format!(
                        "duplicate color label '{trimmed}' for urgency {urgency} (already mapped to {prev})"
                    ),
                    None,
                ));
            }
            seen_urgency[slot] = true;
            seen_labels.insert(folded, urgency);
            entries.push(ColorLabelEntry {
                urgency,
                label: trimmed.to_owned(),
            });
        }
        entries.sort_by_key(|e| e.urgency);
        Ok(Self { entries })
    }

    /// Return the sorted `(urgency, label)` entries in this map.
    #[inline]
    pub fn entries(&self) -> &[ColorLabelEntry] {
        &self.entries
    }

    /// Map a `photoshop:Urgency` code (`0..=8`) to its canonical `xmp:Label`.
    ///
    /// Returns `Ok(None)` for `0` (unlabeled) and for valid codes in `1..=8`
    /// that have no entry in this table; returns `Err` for `urgency > 8`.
    pub fn urgency_to_label(&self, urgency: u8) -> ImgResult<Option<&str>> {
        if urgency == 0 {
            return Ok(None);
        }
        if urgency > MAX_URGENCY {
            return Err(ImgError::malformed(
                format!("photoshop:Urgency {urgency} out of range 0..={MAX_URGENCY}"),
                None,
            ));
        }
        Ok(self
            .entries
            .iter()
            .find(|e| e.urgency == urgency)
            .map(|e| e.label.as_str()))
    }

    /// Map an `xmp:Label` string to its `photoshop:Urgency` code (`1..=8`),
    /// returning `None` for empty or unmapped labels.
    pub fn label_to_urgency(&self, label: &str) -> Option<u8> {
        let trimmed = label.trim();
        if trimmed.is_empty() {
            return None;
        }
        let folded = trimmed.to_lowercase();
        self.entries
            .iter()
            .find(|e| e.label.to_lowercase() == folded)
            .map(|e| e.urgency)
    }
}
