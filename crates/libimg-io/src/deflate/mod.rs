//! Clean-room RFC 1950 (zlib), RFC 1951 (DEFLATE), Adler-32, and RFC 1952 /
//! ISO 3309 CRC-32 primitives with bounded-output and `ResourceBudget` guards.
//!
//! All implementations live under `#![forbid(unsafe_code)]` with zero external
//! compression dependencies.

mod checksum;
mod decode;
#[cfg(target_arch = "wasm32")]
mod encode;
#[cfg(not(target_arch = "wasm32"))]
mod encode_fast;

use std::fmt;

pub use checksum::{Adler32, Crc32, adler32, crc32};
pub use decode::{
    Decompressor, decompress_deflate_bounded, decompress_zlib_bounded, decompress_zlib_into,
    decompress_zlib_with_budget,
};
#[cfg(target_arch = "wasm32")]
pub use encode::{CompressionLevel, Encoder, compress_deflate, compress_zlib};
#[cfg(not(target_arch = "wasm32"))]
pub use encode_fast::{CompressionLevel, Encoder, compress_deflate, compress_zlib};

/// Maximum DEFLATE backward-reference sliding-window size in bytes (32 KiB, RFC 1951 §3.2.5).
pub const MAX_WINDOW_SIZE: usize = 32 * 1024;

/// Maximum Huffman code bit length in RFC 1951 §3.2.7.
pub(super) const MAX_BITS: usize = 15;

/// RFC 1951 §3.2.7 transmission order of the 19 code-length alphabet symbols.
pub(super) const CODE_LENGTH_ORDER: [u8; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// RFC 1951 §3.2.5 base match lengths for literal/length symbols `257..=285`.
pub(super) const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

/// RFC 1951 §3.2.5 extra-bit counts for literal/length symbols `257..=285`.
pub(super) const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// RFC 1951 §3.2.5 base backward distances for distance symbols `0..=29`.
pub(super) const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// RFC 1951 §3.2.5 extra-bit counts for distance symbols `0..=29`.
pub(super) const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Errors returned by RFC 1950 (zlib) and RFC 1951 (DEFLATE) decompression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeflateError {
    /// Invalid zlib `CMF`/`FLG` header (unsupported method, `CINFO > 7`, or failed `FCHECK`).
    InvalidHeader,
    /// Zlib header sets `FDICT = 1`, which requires an unsupported preset dictionary.
    PresetDictionaryUnsupported,
    /// Reserved DEFLATE block type (`BTYPE = 3`).
    InvalidBlockType,
    /// Stored-block `LEN` does not equal the bitwise complement of `NLEN`.
    InvalidStoredLength,
    /// Malformed, over-subscribed, incomplete, or EOB-less dynamic Huffman tree.
    InvalidHuffmanTree,
    /// Invalid or reserved literal/length Huffman symbol (`286`, `287`, or unused code).
    InvalidSymbol,
    /// Invalid or reserved distance Huffman symbol (`30`, `31`, empty tree, or unused code).
    InvalidDistance,
    /// Back-reference distance exceeds available output history or the declared zlib window.
    DistanceTooFarBack,
    /// Trailing RFC 1950 Adler-32 checksum did not match the decompressed bytes.
    ChecksumMismatch,
    /// Input ended before the DEFLATE stream (or zlib Adler-32 trailer) completed.
    UnexpectedEof,
    /// Decompressed output exceeded the caller-supplied byte bound (or allocation failed).
    OutputTooLarge,
    /// Caller supplied `output_pos > output.len()` to [`Decompressor::read`].
    InvalidOutputPosition,
}

impl DeflateError {
    /// Short static description of the error.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidHeader => "invalid zlib header",
            Self::PresetDictionaryUnsupported => "preset dictionary unsupported",
            Self::InvalidBlockType => "invalid deflate block type",
            Self::InvalidStoredLength => "invalid stored block length",
            Self::InvalidHuffmanTree => "invalid huffman tree",
            Self::InvalidSymbol => "invalid literal/length symbol",
            Self::InvalidDistance => "invalid distance symbol",
            Self::DistanceTooFarBack => "distance too far back",
            Self::ChecksumMismatch => "adler-32 checksum mismatch",
            Self::UnexpectedEof => "incomplete deflate stream",
            Self::OutputTooLarge => "decompressed output exceeds limit",
            Self::InvalidOutputPosition => "output position out of bounds",
        }
    }
}

impl fmt::Display for DeflateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for DeflateError {}
