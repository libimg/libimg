//! Pure-Rust, stateless, `ResourceBudget`-bounded CLIP-compatible byte-level
//! BPE text tokenizer ([`ClipBpeTokenizer`]).
//!
//! Implements the standard invertible 256-byte-to-Unicode mapping, linear-time
//! CLIP-compatible pre-tokenization (special tokens, English contractions,
//! Unicode letter runs, single Unicode digits, and punctuation/symbol runs,
//! without a regex dependency), and `u32`-interned `O(m log m)` rank-batched
//! byte-pair encoding with `</w>` end-of-word markers, `<|startoftext|>` /
//! `<|endoftext|>` framing, configurable padding/truncation, and attention
//! masks.

use core::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use libimg_core::{BudgetKind, BudgetTracker, ImgError, ImgResult, ResourceBudget};
use serde::de::{DeserializeSeed, MapAccess, Visitor};
use serde::{Deserialize, Serialize};

use crate::tensor::{AiTensor, MAX_EXACT_F32_INDEX, TensorDType, TensorShape};

/// Default CLIP sequence context length (`77` tokens including SOT and EOT).
pub const DEFAULT_CLIP_CONTEXT_LENGTH: usize = 77;

/// Minimum supported context length (must hold both SOT and EOT tokens).
pub const MIN_CLIP_CONTEXT_LENGTH: usize = 2;

/// Maximum supported context length.
pub const MAX_CLIP_CONTEXT_LENGTH: usize = 16_384;

/// Canonical CLIP start-of-text token string.
pub const CLIP_SOT_TOKEN: &str = "<|startoftext|>";

/// Canonical CLIP end-of-text token string.
pub const CLIP_EOT_TOKEN: &str = "<|endoftext|>";

/// Canonical CLIP end-of-word suffix appended to the final byte symbol of each
/// non-special pre-token before applying BPE merges.
pub const CLIP_END_OF_WORD: &str = "</w>";

/// Hard upper bound on vocabulary entries accepted by [`ClipBpeTokenizer`].
pub const MAX_TOKENIZER_VOCAB_SIZE: usize = 262_144;

/// Hard upper bound on BPE merge rules accepted by [`ClipBpeTokenizer`].
pub const MAX_TOKENIZER_MERGES: usize = 262_144;

/// Hard upper bound on the UTF-8 byte length of a single vocabulary or merged
/// BPE symbol.
pub const MAX_TOKEN_BYTES: usize = 1_024;

/// Hard upper bound on combined raw `vocab.json` + `merges.txt` bytes (further
/// clamped by `ResourceBudget::max_metadata_bytes`).
pub const MAX_TOKENIZER_INPUT_BYTES: u64 = 16 * 1024 * 1024;

/// Sentinel symbol ID representing a byte/EOW symbol absent from the interned
/// vocabulary and merge tables (never participates in any merge rule).
const UNKNOWN_SYM: u32 = u32::MAX;

/// Sentinel linked-list index used during heap-based BPE merging.
const NO_NODE: u32 = u32::MAX;

/// Word byte-length threshold above which BPE switches from a tight linear
/// scan to the `O(m log m)` rank-batched min-heap to prevent quadratic blowup
/// on adversarial unspaced inputs.
const BPE_HEAP_THRESHOLD: usize = 64;

/// Conservative per-entry heap overhead charged to [`BudgetTracker`] for
/// interned symbol strings and hash-map slots.
const VOCAB_ENTRY_OVERHEAD_BYTES: u64 = 64;

/// Conservative per-entry heap overhead charged to [`BudgetTracker`] for each
/// BPE merge rule.
const MERGE_ENTRY_OVERHEAD_BYTES: u64 = 32;

/// English contraction suffixes matched after `'` in CLIP pre-tokenization
/// (case-insensitive, matching `'s|'t|'re|'ve|'m|'ll|'d`).
const CONTRACTIONS: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];

/// Build the invertible 256-entry CLIP/GPT-2 byte-to-Unicode lookup table.
///
/// Printable bytes `0x21..=0x7E`, `0xA1..=0xAC`, and `0xAE..=0xFF` (188 bytes)
/// map to their identical Unicode scalar values; the remaining 68 bytes map in
/// ascending order to `U+0100..=U+0143`.
pub const fn clip_bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next_extra: u32 = 256;
    let mut b: usize = 0;
    while b < 256 {
        let direct = (b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || (b >= 0xae);
        let cp = if direct {
            b as u32
        } else {
            let v = next_extra;
            next_extra += 1;
            v
        };
        if let Some(ch) = char::from_u32(cp) {
            table[b] = ch;
        }
        b += 1;
    }
    table
}

const BYTE_TO_UNICODE: [char; 256] = clip_bytes_to_unicode();

const fn build_unicode_to_byte() -> [u16; 324] {
    let mut rev = [u16::MAX; 324];
    let mut b: usize = 0;
    while b < 256 {
        let cp = BYTE_TO_UNICODE[b] as usize;
        rev[cp] = b as u16;
        b += 1;
    }
    rev
}

const UNICODE_TO_BYTE: [u16; 324] = build_unicode_to_byte();

/// Invert [`clip_bytes_to_unicode`], returning `None` for characters outside
/// the 256-symbol CLIP byte alphabet.
#[inline]
pub const fn clip_unicode_to_byte(ch: char) -> Option<u8> {
    let cp = ch as usize;
    if cp >= UNICODE_TO_BYTE.len() {
        return None;
    }
    let raw = UNICODE_TO_BYTE[cp];
    if raw == u16::MAX {
        None
    } else {
        Some(raw as u8)
    }
}

/// Configuration for [`ClipBpeTokenizer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClipTokenizerConfig {
    /// Fixed padded output sequence length (`2..=MAX_CLIP_CONTEXT_LENGTH`,
    /// default `77`).
    pub context_length: usize,
    /// Start-of-text special token (must exist in the vocabulary).
    pub sot_token: String,
    /// End-of-text special token (must exist in the vocabulary and differ from
    /// `sot_token`).
    pub eot_token: String,
    /// Token ID written into padded positions (`attention_mask == 0`).
    /// Defaults to `0` (matching standard CLIP zero-padding).
    pub pad_token_id: u32,
    /// Optional fallback token string (must exist in the vocabulary) emitted
    /// when a partial vocabulary lacks a symbol. When `None` (default),
    /// unknown symbols fail closed with [`ImgError::MalformedContainer`].
    pub unk_token: Option<String>,
    /// When `true` (default), sequences exceeding `context_length` are
    /// truncated to `context_length` while preserving the trailing `eot_token`.
    /// When `false`, over-length sequences fail closed.
    pub truncate: bool,
    /// When `true` (default), non-special text is Unicode-lowercased prior to
    /// pre-tokenization.
    pub lowercase: bool,
}

impl Default for ClipTokenizerConfig {
    fn default() -> Self {
        Self {
            context_length: DEFAULT_CLIP_CONTEXT_LENGTH,
            sot_token: String::from(CLIP_SOT_TOKEN),
            eot_token: String::from(CLIP_EOT_TOKEN),
            pad_token_id: 0,
            unk_token: None,
            truncate: true,
            lowercase: true,
        }
    }
}

impl ClipTokenizerConfig {
    /// Construct a default CLIP tokenizer configuration with a custom
    /// `context_length`.
    #[must_use]
    pub fn with_context_length(mut self, context_length: usize) -> Self {
        self.context_length = context_length;
        self
    }

    /// Override the padding token ID.
    #[must_use]
    pub const fn with_pad_token_id(mut self, pad_token_id: u32) -> Self {
        self.pad_token_id = pad_token_id;
        self
    }

    /// Configure an optional unknown-symbol fallback token.
    #[must_use]
    pub fn with_unk_token(mut self, unk_token: Option<String>) -> Self {
        self.unk_token = unk_token;
        self
    }

    /// Enable or disable truncation of sequences longer than `context_length`.
    #[must_use]
    pub const fn with_truncate(mut self, truncate: bool) -> Self {
        self.truncate = truncate;
        self
    }

    /// Enable or disable Unicode lowercasing before pre-tokenization.
    #[must_use]
    pub const fn with_lowercase(mut self, lowercase: bool) -> Self {
        self.lowercase = lowercase;
        self
    }

    /// Validate configuration bounds and special-token invariants.
    pub fn validate(&self) -> ImgResult<()> {
        if !(MIN_CLIP_CONTEXT_LENGTH..=MAX_CLIP_CONTEXT_LENGTH).contains(&self.context_length) {
            return Err(ImgError::malformed(
                format!(
                    "ClipTokenizerConfig context_length must be in {MIN_CLIP_CONTEXT_LENGTH}..={MAX_CLIP_CONTEXT_LENGTH}, got {}",
                    self.context_length
                ),
                None,
            ));
        }
        if self.sot_token.is_empty() || self.sot_token.len() > MAX_TOKEN_BYTES {
            return Err(ImgError::malformed(
                format!("sot_token length must be in 1..={MAX_TOKEN_BYTES} bytes"),
                None,
            ));
        }
        if self.eot_token.is_empty() || self.eot_token.len() > MAX_TOKEN_BYTES {
            return Err(ImgError::malformed(
                format!("eot_token length must be in 1..={MAX_TOKEN_BYTES} bytes"),
                None,
            ));
        }
        if self.sot_token == self.eot_token {
            return Err(ImgError::malformed(
                "sot_token and eot_token must be distinct",
                None,
            ));
        }
        if let Some(ref unk) = self.unk_token
            && (unk.is_empty() || unk.len() > MAX_TOKEN_BYTES)
        {
            return Err(ImgError::malformed(
                format!("unk_token length must be in 1..={MAX_TOKEN_BYTES} bytes"),
                None,
            ));
        }
        Ok(())
    }
}

/// Flat row-major tokenized batch produced by [`ClipBpeTokenizer`].
///
/// Row `i` occupies `i * context_length .. (i + 1) * context_length` inside
/// both [`Self::input_ids`] and [`Self::attention_mask`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizedBatch {
    /// Row-major padded token IDs of length `batch_size * context_length`.
    pub input_ids: Vec<u32>,
    /// Row-major attention mask of length `batch_size * context_length`
    /// (`1` for active tokens including SOT and EOT, `0` for padding).
    pub attention_mask: Vec<u8>,
    /// Number of active (non-padding) tokens per sequence, including SOT and
    /// EOT (`2..=context_length` for every row emitted by
    /// [`ClipBpeTokenizer`]).
    pub token_lengths: Vec<usize>,
    /// Number of sequences in the batch.
    pub batch_size: usize,
    /// Fixed padded sequence length per row.
    pub context_length: usize,
}

impl TokenizedBatch {
    /// Validate internal shape, length, and mask consistency.
    pub fn validate(&self) -> ImgResult<()> {
        if self.context_length == 0 {
            return Err(ImgError::malformed(
                "TokenizedBatch context_length must be strictly positive",
                None,
            ));
        }
        if self.token_lengths.len() != self.batch_size {
            return Err(ImgError::malformed_bounds(
                "TokenizedBatch token_lengths length mismatch",
                None,
                self.batch_size as u64,
                self.token_lengths.len() as u64,
            ));
        }
        let expected = self
            .batch_size
            .checked_mul(self.context_length)
            .ok_or_else(|| {
                ImgError::overflow(
                    "tokenized_batch_numel",
                    Some(self.batch_size as u64),
                    Some(self.context_length as u64),
                )
            })?;
        if self.input_ids.len() != expected {
            return Err(ImgError::malformed_bounds(
                "TokenizedBatch input_ids length mismatch",
                None,
                expected as u64,
                self.input_ids.len() as u64,
            ));
        }
        if self.attention_mask.len() != expected {
            return Err(ImgError::malformed_bounds(
                "TokenizedBatch attention_mask length mismatch",
                None,
                expected as u64,
                self.attention_mask.len() as u64,
            ));
        }
        for (row, &len) in self.token_lengths.iter().enumerate() {
            if len == 0 || len > self.context_length {
                return Err(ImgError::malformed_bounds(
                    format!("TokenizedBatch row {row} token_length out of range"),
                    None,
                    self.context_length as u64,
                    len as u64,
                ));
            }
        }
        if let Some((idx, &m)) = self
            .attention_mask
            .iter()
            .enumerate()
            .find(|(_, m)| **m > 1)
        {
            return Err(ImgError::malformed(
                format!("TokenizedBatch attention_mask[{idx}] must be 0 or 1, got {m}"),
                Some(idx as u64),
            ));
        }
        Ok(())
    }

    /// Borrow the padded token IDs for sequence `row`.
    pub fn row_ids(&self, row: usize) -> Option<&[u32]> {
        if row >= self.batch_size {
            return None;
        }
        let start = row.checked_mul(self.context_length)?;
        let end = start.checked_add(self.context_length)?;
        self.input_ids.get(start..end)
    }

    /// Borrow the attention mask (`0`/`1`) for sequence `row`.
    pub fn row_mask(&self, row: usize) -> Option<&[u8]> {
        if row >= self.batch_size {
            return None;
        }
        let start = row.checked_mul(self.context_length)?;
        let end = start.checked_add(self.context_length)?;
        self.attention_mask.get(start..end)
    }

    /// Return the zero-based trailing EOS token index (`token_lengths[row] - 1`)
    /// for sequence `row`, if `row` is valid and non-empty.
    pub fn eos_index(&self, row: usize) -> Option<usize> {
        let &len = self.token_lengths.get(row)?;
        if len == 0 || len > self.context_length {
            return None;
        }
        Some(len - 1)
    }

    /// Convert `input_ids` into a `[batch_size, context_length]` `f32`
    /// [`AiTensor`] under `budget`, failing closed if any token ID is
    /// `>= MAX_EXACT_F32_INDEX` (`2^24`).
    pub fn to_input_tensor(&self, budget: &ResourceBudget) -> ImgResult<AiTensor> {
        budget.validate()?;
        self.validate()?;
        let shape = TensorShape::new(vec![self.batch_size, self.context_length])?;
        shape.check_budget(TensorDType::F32, budget)?;
        for (idx, &id) in self.input_ids.iter().enumerate() {
            if id >= MAX_EXACT_F32_INDEX {
                return Err(ImgError::malformed_bounds(
                    format!("token ID {id} at index {idx} exceeds exact f32 EmbeddingLookup limit"),
                    Some(idx as u64),
                    u64::from(MAX_EXACT_F32_INDEX),
                    u64::from(id),
                ));
            }
        }
        let data: Vec<f32> = self.input_ids.iter().map(|&id| id as f32).collect();
        AiTensor::from_vec(shape, data)
    }
}

/// Stateless, pure-Rust CLIP-compatible byte-level BPE tokenizer.
#[derive(Clone)]
pub struct ClipBpeTokenizer {
    config: ClipTokenizerConfig,
    /// Interned symbol strings indexed by dense `sym_id`.
    symbols: Vec<String>,
    /// Vocabulary token ID for each interned symbol (`None` for intermediate
    /// merge-only symbols absent from `vocab`).
    sym_vocab_id: Vec<Option<u32>>,
    /// Exact lookup from symbol string to dense `sym_id`.
    sym_to_id: HashMap<String, u32>,
    /// Reverse lookup from vocabulary token ID to dense `sym_id`.
    id_to_sym: HashMap<u32, u32>,
    /// `(left_sym, right_sym) -> (rank, merged_sym)`.
    merge_rules: HashMap<(u32, u32), (u32, u32)>,
    /// Precomputed `sym_id` for each non-final UTF-8 byte's Unicode symbol.
    byte_sym: [u32; 256],
    /// Precomputed `sym_id` for each final UTF-8 byte's `"{ch}</w>"` symbol.
    byte_eow_sym: [u32; 256],
    sot_id: u32,
    eot_id: u32,
    unk_id: Option<u32>,
}

impl core::fmt::Debug for ClipBpeTokenizer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ClipBpeTokenizer")
            .field("vocab_size", &self.id_to_sym.len())
            .field("merge_count", &self.merge_rules.len())
            .field("context_length", &self.config.context_length)
            .field("sot_id", &self.sot_id)
            .field("eot_id", &self.eot_id)
            .field("pad_token_id", &self.config.pad_token_id)
            .field("unk_id", &self.unk_id)
            .finish()
    }
}

struct TokenizerBuilder {
    tracker: BudgetTracker,
    meta_bytes: u64,
    meta_limit: u64,
    symbols: Vec<String>,
    sym_vocab_id: Vec<Option<u32>>,
    sym_to_id: HashMap<String, u32>,
    id_to_sym: HashMap<u32, u32>,
    merge_rules: HashMap<(u32, u32), (u32, u32)>,
}

impl TokenizerBuilder {
    fn new(budget: &ResourceBudget) -> ImgResult<Self> {
        budget.validate()?;
        let meta_limit = MAX_TOKENIZER_INPUT_BYTES.min(budget.max_metadata_bytes);
        Ok(Self {
            tracker: BudgetTracker::new(budget.clone()),
            meta_bytes: 0,
            meta_limit,
            symbols: Vec::new(),
            sym_vocab_id: Vec::new(),
            sym_to_id: HashMap::new(),
            id_to_sym: HashMap::new(),
            merge_rules: HashMap::new(),
        })
    }

    fn charge_meta(&mut self, add: u64) -> ImgResult<()> {
        let next = self.meta_bytes.checked_add(add).ok_or_else(|| {
            ImgError::overflow("tokenizer_meta_bytes", Some(self.meta_bytes), Some(add))
        })?;
        if next > self.meta_limit {
            return Err(ImgError::budget_exceeded(
                BudgetKind::MetadataBytes,
                self.meta_limit,
                next,
            ));
        }
        self.meta_bytes = next;
        Ok(())
    }

    fn intern(&mut self, token: &str) -> ImgResult<u32> {
        if let Some(&sid) = self.sym_to_id.get(token) {
            return Ok(sid);
        }
        if token.is_empty() || token.len() > MAX_TOKEN_BYTES {
            return Err(ImgError::malformed_bounds(
                "tokenizer symbol byte length out of range",
                None,
                MAX_TOKEN_BYTES as u64,
                token.len() as u64,
            ));
        }
        let sid = u32::try_from(self.symbols.len()).map_err(|_| {
            ImgError::overflow("tokenizer_sym_id", Some(self.symbols.len() as u64), None)
        })?;
        if sid == UNKNOWN_SYM {
            return Err(ImgError::overflow(
                "tokenizer_sym_id",
                Some(u64::from(sid)),
                None,
            ));
        }
        // Account for two owned copies of the string (`symbols` + `sym_to_id`)
        // plus hash-table/vec entry overhead before allocating.
        let heap_bytes = (token.len() as u64)
            .saturating_mul(2)
            .saturating_add(VOCAB_ENTRY_OVERHEAD_BYTES);
        self.tracker.try_alloc(heap_bytes)?;
        let owned = token.to_string();
        self.sym_to_id.insert(owned.clone(), sid);
        self.symbols.push(owned);
        self.sym_vocab_id.push(None);
        Ok(sid)
    }

    fn add_vocab(&mut self, token: &str, id: u32) -> ImgResult<()> {
        if self.id_to_sym.len() >= MAX_TOKENIZER_VOCAB_SIZE {
            return Err(ImgError::malformed_bounds(
                "tokenizer vocabulary exceeds MAX_TOKENIZER_VOCAB_SIZE",
                None,
                MAX_TOKENIZER_VOCAB_SIZE as u64,
                (self.id_to_sym.len() + 1) as u64,
            ));
        }
        if token.is_empty() || token.len() > MAX_TOKEN_BYTES {
            return Err(ImgError::malformed_bounds(
                "tokenizer vocabulary token length out of range",
                None,
                MAX_TOKEN_BYTES as u64,
                token.len() as u64,
            ));
        }
        self.charge_meta((token.len() as u64).saturating_add(4))?;
        if let Some(&existing) = self.sym_to_id.get(token)
            && self.sym_vocab_id[existing as usize].is_some()
        {
            return Err(ImgError::malformed(
                format!("duplicate tokenizer vocabulary token '{token}'"),
                None,
            ));
        }
        if self.id_to_sym.contains_key(&id) {
            return Err(ImgError::malformed(
                format!("duplicate tokenizer vocabulary token ID {id}"),
                None,
            ));
        }
        let sid = self.intern(token)?;
        self.sym_vocab_id[sid as usize] = Some(id);
        self.id_to_sym.insert(id, sid);
        Ok(())
    }

    fn add_merge(&mut self, left: &str, right: &str) -> ImgResult<()> {
        if self.merge_rules.len() >= MAX_TOKENIZER_MERGES {
            return Err(ImgError::malformed_bounds(
                "tokenizer merges exceed MAX_TOKENIZER_MERGES",
                None,
                MAX_TOKENIZER_MERGES as u64,
                (self.merge_rules.len() + 1) as u64,
            ));
        }
        if left.is_empty() || right.is_empty() {
            return Err(ImgError::malformed(
                "tokenizer merge pair symbols must be non-empty",
                None,
            ));
        }
        let merged_len = left.len().checked_add(right.len()).ok_or_else(|| {
            ImgError::overflow(
                "tokenizer_merge_len",
                Some(left.len() as u64),
                Some(right.len() as u64),
            )
        })?;
        if merged_len > MAX_TOKEN_BYTES {
            return Err(ImgError::malformed_bounds(
                "merged BPE symbol exceeds MAX_TOKEN_BYTES",
                None,
                MAX_TOKEN_BYTES as u64,
                merged_len as u64,
            ));
        }
        self.charge_meta((merged_len as u64).saturating_add(8))?;
        self.tracker.try_alloc(MERGE_ENTRY_OVERHEAD_BYTES)?;

        let l_sid = self.intern(left)?;
        let r_sid = self.intern(right)?;
        if self.merge_rules.contains_key(&(l_sid, r_sid)) {
            return Err(ImgError::malformed(
                format!("duplicate BPE merge pair ('{left}', '{right}')"),
                None,
            ));
        }
        let mut merged = String::with_capacity(merged_len);
        merged.push_str(left);
        merged.push_str(right);
        let m_sid = self.intern(&merged)?;
        let rank = self.merge_rules.len() as u32;
        self.merge_rules.insert((l_sid, r_sid), (rank, m_sid));
        Ok(())
    }

    fn finish(self, config: ClipTokenizerConfig) -> ImgResult<ClipBpeTokenizer> {
        let lookup_vocab = |tok: &str, role: &str| -> ImgResult<u32> {
            self.sym_to_id
                .get(tok)
                .and_then(|&sid| self.sym_vocab_id[sid as usize])
                .ok_or_else(|| {
                    ImgError::malformed(
                        format!("tokenizer vocabulary is missing required {role} token '{tok}'"),
                        None,
                    )
                })
        };
        let sot_id = lookup_vocab(&config.sot_token, "sot_token")?;
        let eot_id = lookup_vocab(&config.eot_token, "eot_token")?;
        let unk_id = match config.unk_token.as_deref() {
            Some(tok) => Some(lookup_vocab(tok, "unk_token")?),
            None => None,
        };

        let mut byte_sym = [UNKNOWN_SYM; 256];
        let mut byte_eow_sym = [UNKNOWN_SYM; 256];
        let mut buf = String::with_capacity(8);
        for (b, &ch) in BYTE_TO_UNICODE.iter().enumerate() {
            buf.clear();
            buf.push(ch);
            if let Some(&sid) = self.sym_to_id.get(buf.as_str()) {
                byte_sym[b] = sid;
            }
            buf.push_str(CLIP_END_OF_WORD);
            if let Some(&sid) = self.sym_to_id.get(buf.as_str()) {
                byte_eow_sym[b] = sid;
            }
        }

        Ok(ClipBpeTokenizer {
            config,
            symbols: self.symbols,
            sym_vocab_id: self.sym_vocab_id,
            sym_to_id: self.sym_to_id,
            id_to_sym: self.id_to_sym,
            merge_rules: self.merge_rules,
            byte_sym,
            byte_eow_sym,
            sot_id,
            eot_id,
            unk_id,
        })
    }
}

/// Streaming JSON vocabulary loader (`{ "token": u32, ... }`) preserving the
/// exact [`ImgError`] (including [`ImgError::BudgetExceeded`]) on failure.
struct VocabJsonSeed<'a> {
    builder: &'a mut TokenizerBuilder,
    captured_err: &'a mut Option<ImgError>,
}

impl<'de> DeserializeSeed<'de> for VocabJsonSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for VocabJsonSeed<'_> {
    type Value = ();

    fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("a JSON object mapping token strings to non-negative u32 IDs")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            let id = map.next_value::<u32>()?;
            if let Err(err) = self.builder.add_vocab(key.as_ref(), id) {
                let msg = err.to_string();
                *self.captured_err = Some(err);
                return Err(serde::de::Error::custom(msg));
            }
        }
        Ok(())
    }
}

impl ClipBpeTokenizer {
    /// Construct a [`ClipBpeTokenizer`] from explicit `(token, id)` vocabulary
    /// entries and ordered `(left, right)` BPE merge pairs under `budget`.
    ///
    /// Rejects duplicate token strings, duplicate token IDs, duplicate merge
    /// pairs, empty/oversized symbols, missing `sot_token`/`eot_token` (or
    /// `unk_token`), and tables exceeding `budget` (`max_metadata_bytes`,
    /// `max_live_bytes`, `max_total_bytes`).
    pub fn from_vocab_and_merges<V, M, K, L, R>(
        vocab: V,
        merges: M,
        config: ClipTokenizerConfig,
        budget: &ResourceBudget,
    ) -> ImgResult<Self>
    where
        V: IntoIterator<Item = (K, u32)>,
        M: IntoIterator<Item = (L, R)>,
        K: AsRef<str>,
        L: AsRef<str>,
        R: AsRef<str>,
    {
        config.validate()?;
        let mut builder = TokenizerBuilder::new(budget)?;
        for (tok, id) in vocab {
            builder.add_vocab(tok.as_ref(), id)?;
        }
        for (left, right) in merges {
            builder.add_merge(left.as_ref(), right.as_ref())?;
        }
        builder.finish(config)
    }

    /// Construct a [`ClipBpeTokenizer`] from a JSON vocabulary string
    /// (`{"token": id, ...}`) and a newline-delimited CLIP `merges.txt` string
    /// (optional `#version:` header lines and blank lines ignored; each rule
    /// formatted as `<left> <right>`, preserving real `#`-prefixed merge rules
    /// such as `# #</w>`) under `budget`.
    pub fn from_json_vocab_and_merges_str(
        vocab_json: &str,
        merges_txt: &str,
        config: ClipTokenizerConfig,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        budget.validate()?;
        config.validate()?;

        let vocab_len = vocab_json.len() as u64;
        let merges_len = merges_txt.len() as u64;
        let combined = vocab_len.checked_add(merges_len).ok_or_else(|| {
            ImgError::overflow("tokenizer_input_bytes", Some(vocab_len), Some(merges_len))
        })?;
        let meta_limit = MAX_TOKENIZER_INPUT_BYTES.min(budget.max_metadata_bytes);
        if combined > meta_limit {
            return Err(ImgError::budget_exceeded(
                BudgetKind::MetadataBytes,
                meta_limit,
                combined,
            ));
        }
        budget.check_bytes_read(combined)?;
        budget.check_chunk_bytes(vocab_len)?;
        budget.check_chunk_bytes(merges_len)?;

        let mut builder = TokenizerBuilder::new(budget)?;
        let mut captured_err = None;
        let mut de = serde_json::Deserializer::from_str(vocab_json);
        let seed = VocabJsonSeed {
            builder: &mut builder,
            captured_err: &mut captured_err,
        };
        if let Err(err) = seed.deserialize(&mut de) {
            if let Some(img_err) = captured_err {
                return Err(img_err);
            }
            return Err(ImgError::malformed(
                format!("invalid tokenizer vocab JSON: {err}"),
                None,
            ));
        }
        if let Err(err) = de.end() {
            return Err(ImgError::malformed(
                format!("trailing data after tokenizer vocab JSON: {err}"),
                None,
            ));
        }

        for (line_idx, raw_line) in merges_txt.lines().enumerate() {
            if raw_line.is_empty() || raw_line.starts_with("#version:") {
                continue;
            }
            let Some((left, right)) = raw_line.split_once(' ') else {
                return Err(ImgError::malformed(
                    format!(
                        "malformed BPE merge rule at line {}: expected '<left> <right>'",
                        line_idx + 1
                    ),
                    Some((line_idx + 1) as u64),
                ));
            };
            if left.is_empty()
                || right.is_empty()
                || left.chars().any(char::is_whitespace)
                || right.chars().any(char::is_whitespace)
            {
                return Err(ImgError::malformed(
                    format!(
                        "malformed BPE merge rule at line {}: expected exactly two whitespace-free symbols",
                        line_idx + 1
                    ),
                    Some((line_idx + 1) as u64),
                ));
            }
            builder.add_merge(left, right)?;
        }

        builder.finish(config)
    }

    /// Construct a full byte-level CLIP tokenizer directly from ordered BPE
    /// merge pairs, generating the canonical vocabulary layout:
    /// 256 byte symbols, 256 `byte</w>` symbols, each unique merged symbol in
    /// order, `sot_token`, `eot_token`, and (if distinct and configured)
    /// `unk_token`.
    pub fn from_byte_level_merges<M, L, R>(
        merges: M,
        config: ClipTokenizerConfig,
        budget: &ResourceBudget,
    ) -> ImgResult<Self>
    where
        M: IntoIterator<Item = (L, R)>,
        L: AsRef<str>,
        R: AsRef<str>,
    {
        config.validate()?;
        let mut builder = TokenizerBuilder::new(budget)?;
        let mut next_id = 0u32;
        let mut buf = String::with_capacity(8);

        // Canonical CLIP `bytes_to_unicode()` insertion order: 188 direct
        // printable bytes first (`!` = 0), then the 68 remapped bytes.
        let mut ordered = [0u8; 256];
        let mut oi = 0usize;
        for b in 0u8..=255 {
            if (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || b >= 0xae {
                ordered[oi] = b;
                oi += 1;
            }
        }
        for b in 0u8..=255 {
            if !((0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || b >= 0xae) {
                ordered[oi] = b;
                oi += 1;
            }
        }
        for &b in &ordered {
            buf.clear();
            buf.push(BYTE_TO_UNICODE[b as usize]);
            builder.add_vocab(&buf, next_id)?;
            next_id += 1;
        }
        for &b in &ordered {
            buf.clear();
            buf.push(BYTE_TO_UNICODE[b as usize]);
            buf.push_str(CLIP_END_OF_WORD);
            builder.add_vocab(&buf, next_id)?;
            next_id += 1;
        }
        for (left, right) in merges {
            let l = left.as_ref();
            let r = right.as_ref();
            builder.add_merge(l, r)?;
            let mut merged = String::with_capacity(l.len() + r.len());
            merged.push_str(l);
            merged.push_str(r);
            let already_in_vocab = builder
                .sym_to_id
                .get(merged.as_str())
                .is_some_and(|&sid| builder.sym_vocab_id[sid as usize].is_some());
            if !already_in_vocab {
                builder.add_vocab(&merged, next_id)?;
                next_id += 1;
            }
        }
        builder.add_vocab(&config.sot_token, next_id)?;
        next_id += 1;
        builder.add_vocab(&config.eot_token, next_id)?;
        next_id += 1;
        if let Some(ref unk) = config.unk_token {
            let already_in_vocab = builder
                .sym_to_id
                .get(unk.as_str())
                .is_some_and(|&sid| builder.sym_vocab_id[sid as usize].is_some());
            if !already_in_vocab {
                builder.add_vocab(unk, next_id)?;
            }
        }
        builder.finish(config)
    }

    /// Number of vocabulary entries.
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.id_to_sym.len()
    }

    /// Number of BPE merge rules.
    #[inline]
    pub fn merge_count(&self) -> usize {
        self.merge_rules.len()
    }

    /// Configured padded sequence length.
    #[inline]
    pub const fn context_length(&self) -> usize {
        self.config.context_length
    }

    /// Start-of-text token ID.
    #[inline]
    pub const fn sot_token_id(&self) -> u32 {
        self.sot_id
    }

    /// End-of-text token ID.
    #[inline]
    pub const fn eot_token_id(&self) -> u32 {
        self.eot_id
    }

    /// Padding token ID.
    #[inline]
    pub const fn pad_token_id(&self) -> u32 {
        self.config.pad_token_id
    }

    /// Optional unknown-symbol fallback token ID.
    #[inline]
    pub const fn unk_token_id(&self) -> Option<u32> {
        self.unk_id
    }

    /// Borrow the active [`ClipTokenizerConfig`].
    #[inline]
    pub const fn config(&self) -> &ClipTokenizerConfig {
        &self.config
    }

    /// Look up the vocabulary ID for an exact token string.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.sym_to_id
            .get(token)
            .and_then(|&sid| self.sym_vocab_id[sid as usize])
    }

    /// Look up the exact token string for a vocabulary ID.
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_sym
            .get(&id)
            .map(|&sid| self.symbols[sid as usize].as_str())
    }

    /// Tokenize a single text string into a batch-of-1 [`TokenizedBatch`] under
    /// `budget`.
    pub fn encode(&self, text: &str, budget: &ResourceBudget) -> ImgResult<TokenizedBatch> {
        self.encode_batch(core::slice::from_ref(&text), budget)
    }

    /// Tokenize a slice of text strings into a padded [`TokenizedBatch`] under
    /// `budget`.
    ///
    /// An empty `texts` slice yields an empty [`TokenizedBatch`]
    /// (`batch_size = 0`).
    pub fn encode_batch(
        &self,
        texts: &[&str],
        budget: &ResourceBudget,
    ) -> ImgResult<TokenizedBatch> {
        budget.validate()?;
        let batch_size = texts.len();
        let ctx_len = self.config.context_length;
        if batch_size == 0 {
            return Ok(TokenizedBatch {
                input_ids: Vec::new(),
                attention_mask: Vec::new(),
                token_lengths: Vec::new(),
                batch_size: 0,
                context_length: ctx_len,
            });
        }

        let mut total_in_bytes = 0u64;
        for text in texts {
            let len = text.len() as u64;
            budget.check_chunk_bytes(len)?;
            total_in_bytes = total_in_bytes.checked_add(len).ok_or_else(|| {
                ImgError::overflow("tokenizer_text_bytes", Some(total_in_bytes), Some(len))
            })?;
        }
        budget.check_bytes_read(total_in_bytes)?;

        let total_tokens = batch_size.checked_mul(ctx_len).ok_or_else(|| {
            ImgError::overflow(
                "tokenizer_batch_tokens",
                Some(batch_size as u64),
                Some(ctx_len as u64),
            )
        })?;
        let ids_bytes = (total_tokens as u64).checked_mul(4).ok_or_else(|| {
            ImgError::overflow("tokenizer_ids_bytes", Some(total_tokens as u64), Some(4))
        })?;
        let mask_bytes = total_tokens as u64;
        let lens_bytes = (batch_size as u64)
            .checked_mul(core::mem::size_of::<usize>() as u64)
            .ok_or_else(|| {
                ImgError::overflow(
                    "tokenizer_lengths_bytes",
                    Some(batch_size as u64),
                    Some(core::mem::size_of::<usize>() as u64),
                )
            })?;

        budget.check_chunk_bytes(ids_bytes)?;
        let tracker = BudgetTracker::new(budget.clone());
        tracker.try_alloc(ids_bytes)?;
        tracker.try_alloc(mask_bytes)?;
        tracker.try_alloc(lens_bytes)?;

        let mut input_ids = vec![self.config.pad_token_id; total_tokens];
        let mut attention_mask = vec![0u8; total_tokens];
        let mut token_lengths = Vec::with_capacity(batch_size);

        let mut scratch = EncodeScratch::default();
        for (row, &text) in texts.iter().enumerate() {
            let start = row * ctx_len;
            let row_ids = &mut input_ids[start..start + ctx_len];
            let row_mask = &mut attention_mask[start..start + ctx_len];
            let len = self.encode_one_into(text, row_ids, row_mask, &mut scratch, &tracker)?;
            token_lengths.push(len);
        }
        scratch.release(&tracker);

        Ok(TokenizedBatch {
            input_ids,
            attention_mask,
            token_lengths,
            batch_size,
            context_length: ctx_len,
        })
    }

    /// Decode a sequence of vocabulary token IDs back to UTF-8 text under
    /// `budget`, reversing the CLIP byte-to-Unicode mapping and converting
    /// `</w>` markers to ASCII spaces (trimmed at the ends).
    ///
    /// Special tokens (SOT, EOT, and the configured `unk_token`, if any) are
    /// omitted when `skip_special_tokens` is `true` and emitted verbatim as
    /// their literal UTF-8 token text when `false`.
    ///
    /// Fails closed on unknown token IDs or invalid UTF-8 byte sequences.
    pub fn decode(
        &self,
        token_ids: &[u32],
        skip_special_tokens: bool,
        budget: &ResourceBudget,
    ) -> ImgResult<String> {
        budget.validate()?;
        let is_special =
            |id: u32| id == self.sot_id || id == self.eot_id || self.unk_id == Some(id);
        let mut out_len = 0u64;
        for (pos, &id) in token_ids.iter().enumerate() {
            if skip_special_tokens && is_special(id) {
                continue;
            }
            let tok = self.id_to_token(id).ok_or_else(|| {
                ImgError::malformed(
                    format!("unknown token ID {id} at position {pos}"),
                    Some(pos as u64),
                )
            })?;
            out_len = out_len.checked_add(tok.len() as u64).ok_or_else(|| {
                ImgError::overflow(
                    "tokenizer_decode_bytes",
                    Some(out_len),
                    Some(tok.len() as u64),
                )
            })?;
        }
        budget.check_chunk_bytes(out_len)?;
        budget.check_alloc_bytes(out_len)?;
        let cap = usize::try_from(out_len)
            .map_err(|_| ImgError::overflow("tokenizer_decode_cap", Some(out_len), None))?;
        let mut bytes = Vec::with_capacity(cap);
        for &id in token_ids {
            if is_special(id) {
                if !skip_special_tokens && let Some(tok) = self.id_to_token(id) {
                    bytes.extend_from_slice(tok.as_bytes());
                }
                continue;
            }
            let Some(tok) = self.id_to_token(id) else {
                return Err(ImgError::malformed(format!("unknown token ID {id}"), None));
            };
            let (stem, has_eow) = match tok.strip_suffix(CLIP_END_OF_WORD) {
                Some(s) => (s, true),
                None => (tok, false),
            };
            for ch in stem.chars() {
                let b = clip_unicode_to_byte(ch).ok_or_else(|| {
                    ImgError::malformed(
                        format!(
                            "token '{tok}' contains character U+{:04X} outside CLIP byte alphabet",
                            ch as u32
                        ),
                        None,
                    )
                })?;
                bytes.push(b);
            }
            if has_eow {
                bytes.push(b' ');
            }
        }
        let decoded = String::from_utf8(bytes).map_err(|e| {
            ImgError::malformed(
                format!("decoded token bytes are not valid UTF-8: {e}"),
                None,
            )
        })?;
        Ok(decoded.trim().to_string())
    }

    fn encode_one_into(
        &self,
        text: &str,
        row_ids: &mut [u32],
        row_mask: &mut [u8],
        scratch: &mut EncodeScratch,
        tracker: &BudgetTracker,
    ) -> ImgResult<usize> {
        let ctx_len = self.config.context_length;
        let max_body_end = ctx_len - 1; // Reserve final slot for EOT.

        // Clean whitespace and (optionally) lowercase while preserving literal
        // SOT/EOT special tokens.
        scratch.ensure_cleaned(text.len(), tracker)?;
        self.clean_text_into(
            text,
            &mut scratch.cleaned,
            &mut scratch.cleaned_reserved,
            tracker,
        )?;

        row_ids[0] = self.sot_id;
        row_mask[0] = 1;
        let mut cursor = 1usize;
        let mut truncated = false;

        let mut pos = 0usize;
        let cleaned_len = scratch.cleaned.len();
        while pos < cleaned_len {
            let rest = &scratch.cleaned[pos..];
            let Some((piece_len, special_id)) = self.next_pretoken(rest) else {
                // Leading whitespace: advance past it.
                let ws_len = rest.chars().next().map_or(0, char::len_utf8);
                pos += ws_len;
                continue;
            };
            if let Some(id) = special_id {
                if cursor < max_body_end {
                    row_ids[cursor] = id;
                    row_mask[cursor] = 1;
                    cursor += 1;
                } else if self.config.truncate {
                    break;
                } else {
                    return Err(ImgError::malformed_bounds(
                        "tokenized sequence exceeds context_length (truncate = false)",
                        None,
                        ctx_len as u64,
                        (ctx_len + 1) as u64,
                    ));
                }
                pos += piece_len;
                continue;
            }

            if cursor >= max_body_end && self.config.truncate {
                break;
            }
            let piece_bytes_len = piece_len;
            scratch.ensure_bpe(piece_bytes_len, tracker)?;
            let piece = &scratch.cleaned[pos..pos + piece_len];
            self.bpe_piece(piece.as_bytes(), &mut scratch.bpe)?;

            for &sym in &scratch.bpe.out_syms {
                if cursor >= max_body_end {
                    if self.config.truncate {
                        truncated = true;
                        break;
                    }
                    return Err(ImgError::malformed_bounds(
                        "tokenized sequence exceeds context_length (truncate = false)",
                        None,
                        ctx_len as u64,
                        (ctx_len + 1) as u64,
                    ));
                }
                let id = self.resolve_sym_id(sym, piece)?;
                row_ids[cursor] = id;
                row_mask[cursor] = 1;
                cursor += 1;
            }
            if truncated {
                break;
            }
            pos += piece_len;
        }

        row_ids[cursor] = self.eot_id;
        row_mask[cursor] = 1;
        Ok(cursor + 1)
    }

    fn clean_text_into(
        &self,
        text: &str,
        out: &mut String,
        reserved: &mut u64,
        tracker: &BudgetTracker,
    ) -> ImgResult<()> {
        out.clear();
        let mut pending_space = false;
        let mut pos = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            if let Some((tok_len, _)) = self.match_special_prefix(rest) {
                if pending_space && !out.is_empty() {
                    grow_reserved(out.len() + 1, reserved, tracker)?;
                    out.push(' ');
                }
                pending_space = false;
                grow_reserved(out.len() + tok_len, reserved, tracker)?;
                out.push_str(&rest[..tok_len]);
                pos += tok_len;
                continue;
            }
            let Some(ch) = rest.chars().next() else {
                break;
            };
            if ch.is_whitespace() {
                pending_space = true;
                pos += ch.len_utf8();
                continue;
            }
            if pending_space && !out.is_empty() {
                grow_reserved(out.len() + 1, reserved, tracker)?;
                out.push(' ');
            }
            pending_space = false;
            if self.config.lowercase {
                if ch.is_ascii() {
                    grow_reserved(out.len() + 1, reserved, tracker)?;
                    out.push(ch.to_ascii_lowercase());
                } else {
                    for lc in ch.to_lowercase() {
                        grow_reserved(out.len() + lc.len_utf8(), reserved, tracker)?;
                        out.push(lc);
                    }
                }
            } else {
                grow_reserved(out.len() + ch.len_utf8(), reserved, tracker)?;
                out.push(ch);
            }
            pos += ch.len_utf8();
        }
        Ok(())
    }

    fn match_special_prefix(&self, rest: &str) -> Option<(usize, u32)> {
        let sot = self.config.sot_token.as_str();
        let eot = self.config.eot_token.as_str();
        // Match the longer special token first if one is a prefix of the other.
        let (first, second) = if sot.len() >= eot.len() {
            ((sot, self.sot_id), (eot, self.eot_id))
        } else {
            ((eot, self.eot_id), (sot, self.sot_id))
        };
        if starts_with_special(rest, first.0, self.config.lowercase) {
            return Some((first.0.len(), first.1));
        }
        if starts_with_special(rest, second.0, self.config.lowercase) {
            return Some((second.0.len(), second.1));
        }
        None
    }

    /// Return `None` when `rest` starts with whitespace; otherwise return
    /// `Some((byte_len, optional_special_token_id))`.
    fn next_pretoken(&self, rest: &str) -> Option<(usize, Option<u32>)> {
        let first = rest.chars().next()?;
        if first.is_whitespace() {
            return None;
        }
        if let Some((len, id)) = self.match_special_prefix(rest) {
            return Some((len, Some(id)));
        }
        if first == '\'' {
            for pat in CONTRACTIONS {
                if rest.len() >= pat.len()
                    && rest.as_bytes()[..pat.len()].eq_ignore_ascii_case(pat.as_bytes())
                {
                    return Some((pat.len(), None));
                }
            }
        }
        if first.is_alphabetic() {
            let mut len = first.len_utf8();
            for ch in rest[len..].chars() {
                if !ch.is_alphabetic() {
                    break;
                }
                len += ch.len_utf8();
            }
            return Some((len, None));
        }
        if first.is_numeric() {
            return Some((first.len_utf8(), None));
        }
        let mut len = first.len_utf8();
        for ch in rest[len..].chars() {
            if ch.is_whitespace() || ch.is_alphabetic() || ch.is_numeric() {
                break;
            }
            len += ch.len_utf8();
        }
        Some((len, None))
    }

    fn bpe_piece(&self, bytes: &[u8], bpe: &mut BpeScratch) -> ImgResult<()> {
        bpe.out_syms.clear();
        let n = bytes.len();
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            bpe.out_syms.push(self.byte_eow_sym[bytes[0] as usize]);
            return Ok(());
        }

        bpe.out_syms.reserve(n);
        for &b in &bytes[..n - 1] {
            bpe.out_syms.push(self.byte_sym[b as usize]);
        }
        bpe.out_syms.push(self.byte_eow_sym[bytes[n - 1] as usize]);

        if self.merge_rules.is_empty() {
            return Ok(());
        }
        if n <= BPE_HEAP_THRESHOLD {
            self.bpe_merge_linear(&mut bpe.out_syms);
            return Ok(());
        }
        self.bpe_merge_heap(bpe)
    }

    fn bpe_merge_linear(&self, syms: &mut Vec<u32>) {
        while syms.len() >= 2 {
            let mut best: Option<(u32, u32, u32, u32)> = None; // (rank, left, right, merged)
            for win in syms.windows(2) {
                let (l, r) = (win[0], win[1]);
                if l == UNKNOWN_SYM || r == UNKNOWN_SYM {
                    continue;
                }
                if let Some(&(rank, merged)) = self.merge_rules.get(&(l, r))
                    && best.is_none_or(|(br, _, _, _)| rank < br)
                {
                    best = Some((rank, l, r, merged));
                }
            }
            let Some((_, target_l, target_r, merged)) = best else {
                break;
            };
            let mut read = 0usize;
            let mut write = 0usize;
            let len = syms.len();
            while read < len {
                if read + 1 < len && syms[read] == target_l && syms[read + 1] == target_r {
                    syms[write] = merged;
                    read += 2;
                } else {
                    syms[write] = syms[read];
                    read += 1;
                }
                write += 1;
            }
            syms.truncate(write);
        }
    }

    /// `O(m log m)` rank-batched min-heap BPE producing identical output to
    /// [`Self::bpe_merge_linear`] even when merge ranks are non-monotonic.
    fn bpe_merge_heap(&self, bpe: &mut BpeScratch) -> ImgResult<()> {
        let n = bpe.out_syms.len();
        let n_u32 = u32::try_from(n)
            .map_err(|_| ImgError::overflow("bpe_piece_len", Some(n as u64), None))?;
        if n_u32 == NO_NODE {
            return Err(ImgError::overflow("bpe_piece_len", Some(n as u64), None));
        }

        bpe.prev.clear();
        bpe.next.clear();
        bpe.alive.clear();
        bpe.heap.clear();
        bpe.pending.clear();

        bpe.prev.reserve(n);
        bpe.next.reserve(n);
        bpe.alive.resize(n, true);
        for i in 0..n_u32 {
            bpe.prev.push(if i == 0 { NO_NODE } else { i - 1 });
            bpe.next.push(if i + 1 == n_u32 { NO_NODE } else { i + 1 });
        }
        for i in 0..n - 1 {
            let l = bpe.out_syms[i];
            let r = bpe.out_syms[i + 1];
            if l != UNKNOWN_SYM
                && r != UNKNOWN_SYM
                && let Some(&(rank, merged)) = self.merge_rules.get(&(l, r))
            {
                bpe.heap.push(HeapPair {
                    rank: Reverse(rank),
                    pos: Reverse(i as u32),
                    left: l,
                    right: r,
                    merged,
                });
            }
        }

        while let Some(top) = bpe.heap.peek().copied() {
            let cur_rank = top.rank.0;
            bpe.pending.clear();
            // Drain all candidates sharing `cur_rank` in ascending `pos` order
            // before inserting newly formed neighbor pairs so left-to-right
            // non-overlapping semantics match classic BPE even for
            // non-monotonic merge tables.
            while let Some(entry) = bpe.heap.peek().copied() {
                if entry.rank.0 != cur_rank {
                    break;
                }
                let _ = bpe.heap.pop();
                let li = entry.pos.0 as usize;
                if !bpe.alive[li] || bpe.out_syms[li] != entry.left {
                    continue;
                }
                let rn = bpe.next[li];
                if rn == NO_NODE {
                    continue;
                }
                let ri = rn as usize;
                if !bpe.alive[ri] || bpe.out_syms[ri] != entry.right {
                    continue;
                }

                bpe.out_syms[li] = entry.merged;
                bpe.alive[ri] = false;
                let after = bpe.next[ri];
                bpe.next[li] = after;
                if after != NO_NODE {
                    bpe.prev[after as usize] = li as u32;
                }
                bpe.pending.push(li as u32);
            }

            for &pos_u in &bpe.pending {
                let li = pos_u as usize;
                let mid = bpe.out_syms[li];
                let pn = bpe.prev[li];
                if pn != NO_NODE {
                    let ls = bpe.out_syms[pn as usize];
                    if ls != UNKNOWN_SYM
                        && let Some(&(rank, merged)) = self.merge_rules.get(&(ls, mid))
                    {
                        bpe.heap.push(HeapPair {
                            rank: Reverse(rank),
                            pos: Reverse(pn),
                            left: ls,
                            right: mid,
                            merged,
                        });
                    }
                }
                let nn = bpe.next[li];
                if nn != NO_NODE {
                    let rs = bpe.out_syms[nn as usize];
                    if rs != UNKNOWN_SYM
                        && let Some(&(rank, merged)) = self.merge_rules.get(&(mid, rs))
                    {
                        bpe.heap.push(HeapPair {
                            rank: Reverse(rank),
                            pos: Reverse(pos_u),
                            left: mid,
                            right: rs,
                            merged,
                        });
                    }
                }
            }
        }

        let mut write = 0usize;
        for i in 0..n {
            if bpe.alive[i] {
                bpe.out_syms[write] = bpe.out_syms[i];
                write += 1;
            }
        }
        bpe.out_syms.truncate(write);
        Ok(())
    }

    fn resolve_sym_id(&self, sym: u32, piece: &str) -> ImgResult<u32> {
        if sym != UNKNOWN_SYM
            && let Some(id) = self.sym_vocab_id[sym as usize]
        {
            return Ok(id);
        }
        if let Some(unk) = self.unk_id {
            return Ok(unk);
        }
        Err(ImgError::malformed(
            format!("tokenizer vocabulary is missing symbol while encoding '{piece}'"),
            None,
        ))
    }
}

#[inline]
fn starts_with_special(rest: &str, special: &str, ignore_ascii_case: bool) -> bool {
    if rest.starts_with(special) {
        return true;
    }
    ignore_ascii_case
        && special.is_ascii()
        && rest.len() >= special.len()
        && rest.as_bytes()[..special.len()].eq_ignore_ascii_case(special.as_bytes())
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct HeapPair {
    rank: Reverse<u32>,
    pos: Reverse<u32>,
    left: u32,
    right: u32,
    merged: u32,
}

#[derive(Default)]
struct BpeScratch {
    out_syms: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    alive: Vec<bool>,
    heap: BinaryHeap<HeapPair>,
    pending: Vec<u32>,
}

#[derive(Default)]
struct EncodeScratch {
    cleaned: String,
    cleaned_reserved: u64,
    bpe: BpeScratch,
    bpe_reserved: u64,
}

impl EncodeScratch {
    fn ensure_cleaned(&mut self, needed: usize, tracker: &BudgetTracker) -> ImgResult<()> {
        grow_reserved(needed, &mut self.cleaned_reserved, tracker)
    }

    fn ensure_bpe(&mut self, piece_len: usize, tracker: &BudgetTracker) -> ImgResult<()> {
        // Linear path uses 4 B/byte (`out_syms`). Heap path uses `out_syms` (4)
        // + `prev` (4) + `next` (4) + `alive` (1) + `pending` (4) + at most
        // `3 * n` pushed `HeapPair` entries (20 B each) <= 80 B/byte.
        let per_byte: u64 = if piece_len <= BPE_HEAP_THRESHOLD {
            4
        } else {
            80
        };
        let needed = (piece_len as u64).checked_mul(per_byte).ok_or_else(|| {
            ImgError::overflow("bpe_scratch_bytes", Some(piece_len as u64), Some(per_byte))
        })?;
        if needed > self.bpe_reserved {
            tracker.budget().check_chunk_bytes(needed)?;
            let delta = needed - self.bpe_reserved;
            tracker.try_alloc(delta)?;
            self.bpe_reserved = needed;
        }
        Ok(())
    }

    fn release(&mut self, tracker: &BudgetTracker) {
        if self.cleaned_reserved > 0 {
            tracker.free(self.cleaned_reserved);
            self.cleaned_reserved = 0;
        }
        if self.bpe_reserved > 0 {
            tracker.free(self.bpe_reserved);
            self.bpe_reserved = 0;
        }
    }
}

fn grow_reserved(needed: usize, reserved: &mut u64, tracker: &BudgetTracker) -> ImgResult<()> {
    let needed_u64 = needed as u64;
    if needed_u64 > *reserved {
        let delta = needed_u64 - *reserved;
        tracker.try_alloc(delta)?;
        *reserved = needed_u64;
    }
    Ok(())
}
