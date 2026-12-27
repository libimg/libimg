#![forbid(unsafe_code)]

//! 4-state `64x64` typed-slab sparse [`Mask`], deterministic `P1-P9` mask algebra,
//! zero-JIT continuation-passing [`OpChain`], and backward stencil-halo [`DagGraph`] for `libimg`.

pub mod dag;
pub mod mask;
pub mod mask_filters;
pub mod mask_ops;
pub mod mask_topology;
pub mod opchain;

pub use dag::{
    CompiledDag, CompiledDagStage, DagGraph, DagNode, DagPlan, StencilSpec, TileByteMap,
};
pub use mask::{
    AlphaPrecision, AlphaSlab, AlphaSlabVec, BinaryTile, MASK_TILE_EDGE, MASK_TILE_PIXELS,
    MAX_SLAB_ENTRIES, Mask, MaskBuilder, RectU32, SUPER_TILE_GRID_EDGE, SUPER_TILE_PIXEL_THRESHOLD,
    TileCounts, TileState, TileTag,
};
pub use mask_ops::{
    BlendMode, ComponentStats, ConnectedComponents, Connectivity, ImageViewF32, ImageViewF32Mut,
    RangePredicate, RleRun, SignedDistanceField, SpanCtx, StencilMode, active_area, apply_masked,
    apply_masked_fn, blend, boundary, close, connected_components, convolve, crop, difference,
    dilate, erode, feather_gaussian, feather_smoothstep, fill_holes, filter_islands, flip_h,
    flip_v, from_bitmap, from_predicate, from_predicate_fn, from_rect, from_rects, from_rle,
    gaussian_blur, gaussian_kernel_1d, halo_expand, histogram, intersect, intersect_mul, invert,
    mask_pyramid, mean_var, min_max, morph_gradient, open, remap, rotate90, signed_distance,
    split_islands, sum, threshold, to_rle, to_tiles, translate, union, unsharp, xor,
};
pub use opchain::{
    CompiledOpChain, CompiledStage, LocalToneMapParams, MAX_OPCHAIN_LEN, Op, OpChain,
    PreparedToneMap, ToneMapCurve, ToneMapParams, register_builtin_ops,
};
