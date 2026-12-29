#![forbid(unsafe_code)]

//! Core specifications, checked resource budgets, structured errors, and
//! runtime codec/op registries for `libimg`.

pub mod budget;
pub mod error;
pub mod registry;
pub mod spec;

pub use budget::{BudgetTracker, ResourceBudget, WASM32_MAX_BYTES, WASM32_MAX_LIVE_BYTES};
pub use error::{BudgetKind, ErrorContext, ImgError, ImgResult, IoErrorKind};
pub use registry::{
    CodecInfo, CodecOrigin, CodecRegistry, DecodeCapabilities, FormatProbe, OpDescriptor,
    OpParameterKind, OpParameterSchema, OpRegistry, SeekTier,
};
pub use spec::{
    AlphaMode, BitDepth, CANONICAL_TILE_EDGE, CfaPattern, ChannelLayout, Cicp, ColorInfo,
    ImageSpec, Orientation, PixelFormat, Primaries, SampleType, TileGridSpec, TransferFn,
};

/// Unstable `O(n log n)` worst-case in-place sort delegating to `slice::sort_unstable_by` on
/// native targets and a compact zero-allocation heapsort on `wasm32` (avoiding per-type
/// `ipnsort` + sorting-network monomorphization bloat in size-optimized WASM bundles).
#[doc(hidden)]
#[inline]
pub fn sort_unstable_compact_by<T, F>(slice: &mut [T], compare: F)
where
    F: FnMut(&T, &T) -> core::cmp::Ordering,
{
    #[cfg(not(target_arch = "wasm32"))]
    {
        slice.sort_unstable_by(compare);
    }
    #[cfg(target_arch = "wasm32")]
    {
        heapsort_by(slice, compare);
    }
}

/// Unstable `O(n log n)` worst-case in-place sort for `Ord` elements; see
/// [`sort_unstable_compact_by`].
#[doc(hidden)]
#[inline]
pub fn sort_unstable_compact<T: Ord>(slice: &mut [T]) {
    sort_unstable_compact_by(slice, Ord::cmp);
}

#[cfg(any(target_arch = "wasm32", test))]
fn heapsort_by<T, F>(s: &mut [T], mut cmp: F)
where
    F: FnMut(&T, &T) -> core::cmp::Ordering,
{
    let n = s.len();
    if n < 2 {
        return;
    }
    let mut sift_down = |s: &mut [T], mut root: usize, end: usize| {
        while let Some(left) = root.checked_mul(2).and_then(|v| v.checked_add(1)) {
            if left >= end {
                break;
            }
            let mut child = left;
            if left + 1 < end && cmp(&s[left], &s[left + 1]).is_lt() {
                child = left + 1;
            }
            if !cmp(&s[root], &s[child]).is_lt() {
                break;
            }
            s.swap(root, child);
            root = child;
        }
    };
    for start in (0..n / 2).rev() {
        sift_down(s, start, n);
    }
    for end in (1..n).rev() {
        s.swap(0, end);
        sift_down(s, 0, end);
    }
}

// Placed below `heapsort_by` so `wasm32` panic-location line numbers remain
// byte-identical to builds without the native-only XMP sidecar module.
#[cfg(not(target_arch = "wasm32"))]
pub mod xmp;
#[cfg(not(target_arch = "wasm32"))]
pub use xmp::{
    CrsSettings, MAX_CRS_TONE_CURVE_POINTS, MAX_XMP_ATTRS_PER_ELEM, MAX_XMP_BYTES, MAX_XMP_DEPTH,
    MAX_XMP_ENTITY_REFS, MAX_XMP_NODES, XmpDocument, XmpMetadata,
};

#[cfg(test)]
mod compact_sort_tests {
    use super::heapsort_by;

    #[test]
    fn heapsort_matches_std_across_sizes_and_patterns() {
        for len in [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 63, 256, 286, 1025] {
            let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ (len as u64);
            let mut rand_v = Vec::with_capacity(len);
            for i in 0..len {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                rand_v.push(((state >> 48) as u16 % 19, i as u16));
            }
            let mut rev_v: Vec<usize> = (0..len).rev().collect();
            let mut eq_v = vec![7u32; len];

            let mut expected = rand_v.clone();
            expected.sort_unstable();
            heapsort_by(&mut rand_v, Ord::cmp);
            assert_eq!(rand_v, expected, "len={len}");

            heapsort_by(&mut rev_v, Ord::cmp);
            assert_eq!(rev_v, (0..len).collect::<Vec<_>>());

            heapsort_by(&mut eq_v, Ord::cmp);
            assert!(eq_v.iter().all(|&x| x == 7));
        }
    }
}

// Appended at EOF so `wasm32` panic-location line numbers remain byte-identical.
#[cfg(not(target_arch = "wasm32"))]
pub mod metadata;
#[cfg(not(target_arch = "wasm32"))]
pub use metadata::{MetadataPolicy, scrub_xmp, scrub_xmp_preserving_gain_map};
#[cfg(not(target_arch = "wasm32"))]
pub mod sidecar;
#[cfg(not(target_arch = "wasm32"))]
pub use sidecar::{
    ColorLabelEntry, ColorLabelMap, KeywordBridgeReport, KeywordDelimiter, KeywordDiagnostic,
    KeywordDiagnosticKind, KeywordEscapeMode, MAX_URGENCY, convert_hierarchical_keyword,
    convert_hierarchical_keywords, join_hierarchical_keyword, split_hierarchical_keyword,
};
#[cfg(not(target_arch = "wasm32"))]
pub use xmp::{
    XmpConflictKind, XmpFieldValue, XmpMergeConflict, XmpMergeResult, merge_xmp_disjoint,
};
