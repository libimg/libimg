/*
 * SPDX-License-Identifier: MIT OR Apache-2.0
 *
 * libimg C99 ABI header (crates/libimg-ffi).
 *
 * Ownership & thread-safety contract:
 * - Every function catches Rust panics at the FFI boundary; panics never unwind
 *   into C. Fallible functions return LIBIMG_STATUS_INTERNAL_PANIC on panic.
 * - Fallible functions accept an optional `char **out_err`. When non-NULL (and
 *   properly aligned), `*out_err` is reset to NULL on entry and set to a
 *   heap-allocated, NUL-terminated UTF-8 message on failure (any interior NUL
 *   bytes are replaced with U+FFFD). Free non-NULL `*out_err` strings with
 *   `libimg_string_free`. There is no shared global error state, so concurrent
 *   calls from multiple threads never race on error reporting.
 * - All non-NULL, properly aligned output pointers (`out_ctx`, `out_image`,
 *   `out_seq`, `out_frame`, `out_data`, `out_len`, `out_preflight`,
 *   `out_formats`, `out_color`, `out_has_gain_map`) are cleared to NULL / 0 on
 *   entry before validation or execution.
 * - `const LibimgContext *`, `const LibimgImage *`, and `const LibimgSequence *`
 *   handles may be shared concurrently across threads for read-only calls,
 *   provided no thread calls `libimg_context_free` / `libimg_image_free` /
 *   `libimg_sequence_free` on the handle until all other calls using it have
 *   returned.
 * - Free functions accept NULL as a safe no-op. Never free pointers returned by
 *   `libimg_version_string`, `libimg_image_data`, or borrowed
 *   `LibimgFrame.image` handles returned by `libimg_sequence_frame`, and never
 *   pass libimg-allocated pointers to libc `free()`.
 * - Do not compile with `-fshort-enums`; enum types match Rust's default
 *   platform `#[repr(C)]` enum ABI.
 */

#ifndef LIBIMG_FFI_LIBIMG_H
#define LIBIMG_FFI_LIBIMG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Monotonic C-ABI version; compare against `libimg_abi_version()` at runtime. */
#define LIBIMG_FFI_ABI_VERSION 1u

/** Status code returned by fallible `libimg_*` functions. */
typedef enum LibimgStatus {
    LIBIMG_STATUS_OK = 0,
    LIBIMG_STATUS_NULL_ARG = 1,
    LIBIMG_STATUS_INVALID_UTF8 = 2,
    LIBIMG_STATUS_INVALID_ARG = 3,
    LIBIMG_STATUS_BUDGET_EXCEEDED = 4,
    LIBIMG_STATUS_MALFORMED_CONTAINER = 5,
    LIBIMG_STATUS_UNSUPPORTED_FEATURE = 6,
    LIBIMG_STATUS_IO_ERROR = 7,
    LIBIMG_STATUS_CYCLE_DETECTED = 8,
    LIBIMG_STATUS_CANCELLED = 9,
    LIBIMG_STATUS_INTEGER_OVERFLOW = 10,
    LIBIMG_STATUS_INTERNAL_PANIC = 11
} LibimgStatus;

/** Per-channel scalar sample representation returned by `libimg_image_sample_type`. */
typedef enum LibimgSampleType {
    LIBIMG_SAMPLE_TYPE_UNKNOWN = 0,
    LIBIMG_SAMPLE_TYPE_U8 = 1,
    LIBIMG_SAMPLE_TYPE_U16 = 2,
    LIBIMG_SAMPLE_TYPE_F16 = 3,
    LIBIMG_SAMPLE_TYPE_F32 = 4
} LibimgSampleType;

/** Container family identified by zero-pixel `libimg_preflight`. */
typedef enum LibimgContainerKind {
    LIBIMG_CONTAINER_UNKNOWN = 0,
    LIBIMG_CONTAINER_PNG = 1,
    LIBIMG_CONTAINER_JPEG = 2,
    LIBIMG_CONTAINER_TIFF = 3,
    LIBIMG_CONTAINER_GIF = 4,
    LIBIMG_CONTAINER_WEBP = 5,
    LIBIMG_CONTAINER_ISOBMFF = 6,
    LIBIMG_CONTAINER_OPENEXR = 7,
    LIBIMG_CONTAINER_JXL = 8,
    LIBIMG_CONTAINER_PNM = 9,
    LIBIMG_CONTAINER_QOI = 10,
    LIBIMG_CONTAINER_BMP = 11,
    LIBIMG_CONTAINER_TGA = 12,
    LIBIMG_CONTAINER_HDR = 13,
    LIBIMG_CONTAINER_ICO = 14,
    LIBIMG_CONTAINER_FARBFELD = 15,
    LIBIMG_CONTAINER_DDS = 16,
    LIBIMG_CONTAINER_PSD = 17,
    LIBIMG_CONTAINER_RAW = 18
} LibimgContainerKind;

/** Boundary sampling policy for border-aware spatial operators. */
typedef enum LibimgBorderMode {
    LIBIMG_BORDER_CLAMP = 0,
    LIBIMG_BORDER_ZERO = 1,
    LIBIMG_BORDER_REFLECT = 2
} LibimgBorderMode;

/**
 * Pipeline operator tag stored in `LibimgOp.kind`.
 *
 * Consecutive pointwise operators (0..11) are fused into a single compiled
 * `OpChain` pass by `libimg::Pipeline`; spatial operators (12..19) execute in
 * declaration order in normalized RGBA `f32`.
 */
typedef enum LibimgOpKind {
    LIBIMG_OP_EXPOSURE = 0,         /* params.ev (stops, 2^ev on RGB) */
    LIBIMG_OP_GAMMA = 1,            /* params.gamma (uniform RGB exponent) */
    LIBIMG_OP_INVERT = 2,           /* no params */
    LIBIMG_OP_WHITE_BALANCE = 3,    /* params.white_balance ([r, g, b]) */
    LIBIMG_OP_LEVELS = 4,           /* params.levels */
    LIBIMG_OP_THRESHOLD = 5,        /* params.threshold (uniform RGB) */
    LIBIMG_OP_SRGB_TO_LINEAR = 6,   /* no params */
    LIBIMG_OP_LINEAR_TO_SRGB = 7,   /* no params */
    LIBIMG_OP_PREMUL = 8,           /* no params */
    LIBIMG_OP_UNPREMUL = 9,         /* no params */
    LIBIMG_OP_CLAMP = 10,           /* params.clamp (all 4 RGBA channels) */
    LIBIMG_OP_COLOR_MATRIX_3X3 = 11,/* params.matrix3x3 (row-major 3x3 RGB) */
    LIBIMG_OP_BOX_BLUR = 12,        /* params.radius (<= 512), border */
    LIBIMG_OP_GAUSSIAN_BLUR = 13,   /* params.sigma ([0, 256]), border */
    LIBIMG_OP_SOBEL = 14,           /* no params, border */
    LIBIMG_OP_CONVOLVE_3X3 = 15,    /* params.kernel3x3 (row-major 3x3), border */
    LIBIMG_OP_CROP = 16,            /* params.crop */
    LIBIMG_OP_RESIZE = 17,          /* params.resize (bilinear), border */
    LIBIMG_OP_FLIP = 18,            /* params.flip (0 = false, non-zero = true) */
    LIBIMG_OP_ROTATE90 = 19         /* params.quarter_turns (clockwise * 90 deg) */
} LibimgOpKind;

/** Opaque execution context owning a validated `ResourceBudget` and registries. */
typedef struct LibimgContext LibimgContext;

/** Opaque owned decoded image buffer and validated metadata. */
typedef struct LibimgImage LibimgImage;

/** Opaque owned multi-frame animation or multi-page image sequence. */
typedef struct LibimgSequence LibimgSequence;

/**
 * Context-scoped resource and adversarial-bomb limits (mirrors `ResourceBudget`).
 *
 * Every field must be strictly positive and `max_live_bytes <= max_total_bytes`.
 * Contains implicit alignment padding; compare field-by-field, not via `memcmp`.
 */
typedef struct LibimgBudget {
    uint32_t max_width;
    uint32_t max_height;
    uint64_t max_pixels;
    uint64_t max_live_bytes;
    uint64_t max_total_bytes;
    uint64_t max_wall_ms;
    uint32_t max_frames;
    uint32_t max_ifd_entries;
    uint32_t max_scans;
    uint32_t max_decompressed_ratio;
    uint64_t max_chunk_bytes;
    uint32_t max_recursion_depth;
    uint64_t max_bytes_read;
    uint64_t max_range_requests;
    uint64_t max_metadata_bytes;
    uint64_t max_tile_count;
} LibimgBudget;

/**
 * Zero-pixel container preflight summary (mirrors `PreflightReport`).
 * Contains implicit alignment padding; compare field-by-field, not via `memcmp`.
 */
typedef struct LibimgPreflight {
    uint32_t container;               /* LibimgContainerKind */
    uint32_t width;                   /* 0 when has_width == 0 */
    uint32_t height;                  /* 0 when has_height == 0 */
    uint8_t has_width;                /* 1 if width was reported, else 0 */
    uint8_t has_height;               /* 1 if height was reported, else 0 */
    uint32_t frames;
    uint32_t progressive_scans;
    uint64_t estimated_live_bytes;
    uint64_t metadata_bytes;
    uint64_t chunks_or_boxes_inspected;
} LibimgPreflight;

/** Color primaries discriminant stored in `LibimgColorSpace.primaries`. */
typedef enum LibimgPrimaries {
    LIBIMG_PRIMARIES_UNSPECIFIED = 0,
    LIBIMG_PRIMARIES_SRGB = 1,
    LIBIMG_PRIMARIES_DISPLAY_P3 = 2,
    LIBIMG_PRIMARIES_REC2020 = 3,
    LIBIMG_PRIMARIES_ADOBE_RGB = 4,
    LIBIMG_PRIMARIES_PRO_PHOTO_RGB = 5,
    LIBIMG_PRIMARIES_XYZ = 6,
    LIBIMG_PRIMARIES_CUSTOM = 7
} LibimgPrimaries;

/** Transfer function discriminant stored in `LibimgColorSpace.transfer`. */
typedef enum LibimgTransferFn {
    LIBIMG_TRANSFER_UNSPECIFIED = 0,
    LIBIMG_TRANSFER_SRGB = 1,
    LIBIMG_TRANSFER_LINEAR = 2,
    LIBIMG_TRANSFER_PQ = 3,
    LIBIMG_TRANSFER_HLG = 4,
    LIBIMG_TRANSFER_GAMMA22 = 5,
    LIBIMG_TRANSFER_GAMMA24 = 6,
    LIBIMG_TRANSFER_CUSTOM = 7
} LibimgTransferFn;

/** Alpha channel interpretation stored in `LibimgColorSpace.alpha`. */
typedef enum LibimgAlphaMode {
    LIBIMG_ALPHA_STRAIGHT = 0,
    LIBIMG_ALPHA_PREMULTIPLIED = 1,
    LIBIMG_ALPHA_OPAQUE = 2
} LibimgAlphaMode;

/**
 * Additive color-space descriptor mirroring `ColorInfo` (20 bytes, 4-byte
 * aligned, no implicit padding; `reserved` is always zero).
 */
typedef struct LibimgColorSpace {
    uint32_t primaries;       /* LibimgPrimaries */
    uint32_t transfer;        /* LibimgTransferFn */
    uint32_t alpha;           /* LibimgAlphaMode */
    uint8_t has_cicp;         /* 1 if CICP is present, else 0 */
    uint8_t cicp_primaries;   /* 0 when has_cicp == 0 */
    uint8_t cicp_transfer;    /* 0 when has_cicp == 0 */
    uint8_t cicp_matrix;      /* 0 when has_cicp == 0 */
    uint8_t cicp_full_range;  /* 1 if full range, else 0 */
    uint8_t has_icc_profile;  /* 1 if non-empty ICC profile is attached, else 0 */
    uint8_t reserved[2];      /* always 0 */
} LibimgColorSpace;

/** Sentinel `loop_count` value meaning repeat indefinitely (`LoopCount::Infinite`). */
#define LIBIMG_LOOP_INFINITE 0u

/** Frame disposal method discriminant stored in `LibimgFrame.disposal`. */
typedef enum LibimgFrameDisposal {
    LIBIMG_DISPOSAL_NONE = 0,
    LIBIMG_DISPOSAL_BACKGROUND = 1,
    LIBIMG_DISPOSAL_PREVIOUS = 2
} LibimgFrameDisposal;

/** Frame blending mode discriminant stored in `LibimgFrame.blend`. */
typedef enum LibimgFrameBlend {
    LIBIMG_BLEND_SOURCE = 0,
    LIBIMG_BLEND_OVER = 1
} LibimgFrameBlend;

/**
 * Additive canvas and loop-count descriptor passed to `libimg_sequence_new`
 * (12 bytes, 4-byte aligned, no implicit padding).
 * `loop_count == LIBIMG_LOOP_INFINITE` (0) means infinite; `>= 1` means a
 * finite play count (`1` = play once).
 */
typedef struct LibimgSequenceInfo {
    uint32_t width;
    uint32_t height;
    uint32_t loop_count;
} LibimgSequenceInfo;

/**
 * Additive frame descriptor pairing a borrowed `LibimgImage` handle with
 * timing and compositing metadata (no implicit padding on 32-bit or 64-bit
 * targets; `reserved` must be 0 on input and is always 0 on output).
 *
 * `disposal` and `blend` are fixed-width `uint32_t` fields so out-of-range tags
 * fail with `LIBIMG_STATUS_INVALID_ARG` without undefined behavior.
 * When returned by `libimg_sequence_frame`, `image` is borrowed from the
 * parent `LibimgSequence` and valid until `libimg_sequence_free`; do NOT pass
 * it to `libimg_image_free`.
 */
typedef struct LibimgFrame {
    const LibimgImage *image;
    uint32_t delay_ms;
    uint32_t disposal;        /* LibimgFrameDisposal */
    uint32_t blend;           /* LibimgFrameBlend */
    uint32_t x_offset;
    uint32_t y_offset;
    uint32_t reserved;        /* must be 0 */
} LibimgFrame;

/** Parameters for `LIBIMG_OP_LEVELS` (RGB remapped; alpha mapped/clamped over [0.0, 1.0]). */
typedef struct LibimgOpLevels {
    float in_min;
    float in_max;
    float gamma;
    float out_min;
    float out_max;
} LibimgOpLevels;

/** Parameters for `LIBIMG_OP_CLAMP`. */
typedef struct LibimgOpClamp {
    float min;
    float max;
} LibimgOpClamp;

/** Parameters for `LIBIMG_OP_CROP`. */
typedef struct LibimgOpCrop {
    uint32_t x;
    uint32_t y;
    uint32_t width;
    uint32_t height;
} LibimgOpCrop;

/** Parameters for `LIBIMG_OP_RESIZE`. */
typedef struct LibimgOpResize {
    uint32_t width;
    uint32_t height;
} LibimgOpResize;

/** Parameters for `LIBIMG_OP_FLIP` (0 = false, non-zero = true). */
typedef struct LibimgOpFlip {
    uint32_t horizontal;
    uint32_t vertical;
} LibimgOpFlip;

/** Parameter payload selected by `LibimgOp.kind`. */
typedef union LibimgOpParams {
    float ev;
    float gamma;
    float threshold;
    float sigma;
    float white_balance[3];
    LibimgOpLevels levels;
    LibimgOpClamp clamp;
    float matrix3x3[9];
    float kernel3x3[9];
    uint32_t radius;
    uint32_t quarter_turns;
    LibimgOpCrop crop;
    LibimgOpResize resize;
    LibimgOpFlip flip;
} LibimgOpParams;

/**
 * Single pipeline operation passed to `libimg_apply_ops`.
 *
 * `kind` and `border` are fixed-width `uint32_t` fields holding `LibimgOpKind`
 * and `LibimgBorderMode` values so out-of-range tags are rejected cleanly with
 * `LIBIMG_STATUS_INVALID_ARG` rather than causing undefined behavior.
 * Callers must initialize `kind`, `border`, and the active `params` member
 * (for example via `memset(&op, 0, sizeof(op))` or `= {0}`). `border` is
 * validated only for border-aware spatial ops (`BOX_BLUR`, `GAUSSIAN_BLUR`,
 * `SOBEL`, `CONVOLVE_3X3`, `RESIZE`).
 */
typedef struct LibimgOp {
    uint32_t kind;
    uint32_t border;
    LibimgOpParams params;
} LibimgOp;

/* ---- Version & capability queries ---- */

/** Return the compiled C-ABI version (`LIBIMG_FFI_ABI_VERSION`). */
uint32_t libimg_abi_version(void);

/**
 * Return the static, NUL-terminated UTF-8 crate version string (e.g. "0.1.0").
 * The returned pointer is owned by the library; do NOT free it.
 */
const char *libimg_version_string(void);

/**
 * Write a heap-allocated, sorted, comma-separated list of built-in codec IDs
 * usable through `libimg_decode_bytes_as` (e.g. "avif,bmp,dds,...,webp"; note
 * `psd` is decode-only, `jpeg` encodes baseline 8-bit JPEG dropping alpha on
 * `RGBA8`, and `raw` is excluded because headerless
 * Bayer RAW requires explicit unpack parameters, while vendor camera RAW
 * containers CR2/NEF/ARW/ORF/RW2/RAF decode via `libimg_decode_bytes` or
 * `libimg_decode_bytes_as` with `"raw"` or their extension) into `*out_formats`.
 * Free `*out_formats` with `libimg_string_free`.
 */
LibimgStatus libimg_supported_formats(char **out_formats, char **out_err);

/* ---- Budgets & contexts ---- */

/** Return `ResourceBudget::default()` as a `LibimgBudget`. */
LibimgBudget libimg_budget_default(void);

/** Return the adversarial-hardened `ResourceBudget::strict()` as a `LibimgBudget`. */
LibimgBudget libimg_budget_strict(void);

/**
 * Create a new context with a validated copy of `*budget`.
 * Returns `LIBIMG_STATUS_INVALID_ARG` if any budget field is zero or
 * `max_live_bytes > max_total_bytes`. Free `*out_ctx` with `libimg_context_free`.
 */
LibimgStatus libimg_context_new(
    const LibimgBudget *budget,
    LibimgContext **out_ctx,
    char **out_err
);

/**
 * Create a new context using `libimg_budget_default()`.
 * Free `*out_ctx` with `libimg_context_free`.
 */
LibimgStatus libimg_context_default(LibimgContext **out_ctx, char **out_err);

/* ---- Preflight, decode, encode & file I/O ---- */

/**
 * Run zero-pixel B1-B10 container preflight on `[data, data + len)` under
 * `ctx`'s budget. `data` must be non-NULL (`LIBIMG_STATUS_NULL_ARG`) and `len`
 * must satisfy `0 < len <= PTRDIFF_MAX` (`LIBIMG_STATUS_INVALID_ARG`).
 */
LibimgStatus libimg_preflight(
    const LibimgContext *ctx,
    const uint8_t *data,
    size_t len,
    LibimgPreflight *out_preflight,
    char **out_err
);

/**
 * Run zero-pixel B1-B10 container preflight on `[data, data + len)` under
 * `ctx`'s budget and write `1` to `*out_has_gain_map` if the container signals
 * an ISO/TS 21496-1 or UltraHDR gain map, else `0`.
 *
 * Exposed additively so `LibimgPreflight`'s ABI v1 layout stays unchanged.
 */
LibimgStatus libimg_preflight_has_gain_map(
    const LibimgContext *ctx,
    const uint8_t *data,
    size_t len,
    uint8_t *out_has_gain_map,
    char **out_err
);

/**
 * Open and decode the image file at NUL-terminated UTF-8 `path` under `ctx`'s
 * budget (streaming via `FileSource`). Returns
 * `LIBIMG_STATUS_UNSUPPORTED_FEATURE` on `wasm32`.
 * Free `*out_image` with `libimg_image_free`.
 */
LibimgStatus libimg_open(
    const LibimgContext *ctx,
    const char *path,
    LibimgImage **out_image,
    char **out_err
);

/**
 * Auto-detect format, run B1-B10 preflight, and decode `[data, data + len)`
 * under `ctx`'s budget. `data` must be non-NULL and `0 < len <= PTRDIFF_MAX`.
 * Free `*out_image` with `libimg_image_free`.
 */
LibimgStatus libimg_decode_bytes(
    const LibimgContext *ctx,
    const uint8_t *data,
    size_t len,
    LibimgImage **out_image,
    char **out_err
);

/**
 * Decode `[data, data + len)` explicitly as `format` (NUL-terminated UTF-8
 * codec ID or extension without leading dot, e.g. "png", "jpeg", "qoi") under
 * `ctx`'s budget. `data` must be non-NULL and `0 < len <= PTRDIFF_MAX`.
 * Free `*out_image` with `libimg_image_free`.
 */
LibimgStatus libimg_decode_bytes_as(
    const LibimgContext *ctx,
    const uint8_t *data,
    size_t len,
    const char *format,
    LibimgImage **out_image,
    char **out_err
);

/**
 * Encode `image` into `format` (NUL-terminated UTF-8 codec ID, e.g. "png",
 * "jpeg"). On success, `*out_data` and `*out_len` hold the owned byte buffer
 * (if `*out_len == 0`, `*out_data` is NULL). Free with
 * `libimg_bytes_free(*out_data, *out_len)`.
 */
LibimgStatus libimg_encode_bytes(
    const LibimgContext *ctx,
    const LibimgImage *image,
    const char *format,
    uint8_t **out_data,
    size_t *out_len,
    char **out_err
);

/**
 * Encode `image` and write it to NUL-terminated UTF-8 `path`, inferring the
 * format from `path`'s extension. Encoding finishes before opening `path` so
 * encode/extension errors never create or truncate the destination file.
 * Returns `LIBIMG_STATUS_UNSUPPORTED_FEATURE` on `wasm32`.
 */
LibimgStatus libimg_save(
    const LibimgContext *ctx,
    const LibimgImage *image,
    const char *path,
    char **out_err
);

/* ---- Multi-frame / multi-page sequences ---- */

/**
 * Decode all frames or pages (GIF, PNG/APNG, WebP, AVIF/avis, or multi-page
 * TIFF) from `[data, data + len)` under `ctx`'s `ResourceBudget`.
 * `data` must be non-NULL and `0 < len <= PTRDIFF_MAX`, and `len` is checked
 * against `ctx.budget.max_bytes_read` before reading.
 * Free `*out_seq` with `libimg_sequence_free`.
 */
LibimgStatus libimg_decode_frames(
    const LibimgContext *ctx,
    const uint8_t *data,
    size_t len,
    LibimgSequence **out_seq,
    char **out_err
);

/**
 * Construct a new owned `LibimgSequence` by validating and cloning
 * `frames[0..frames_len)` under `ctx`'s `ResourceBudget` (`max_frames`,
 * canvas and per-frame dimensions/specs, and cumulative `max_live_bytes` /
 * `max_total_bytes`). `frames` must be non-NULL, aligned,
 * `0 < frames_len <= ctx.budget.max_frames`, and
 * `frames_len * sizeof(LibimgFrame) <= PTRDIFF_MAX`.
 * Every frame descriptor is validated before cloning any pixel buffer, so
 * mid-sequence errors leak nothing and leave `*out_seq == NULL`.
 * Free `*out_seq` with `libimg_sequence_free`.
 */
LibimgStatus libimg_sequence_new(
    const LibimgContext *ctx,
    const LibimgSequenceInfo *info,
    const LibimgFrame *frames,
    size_t frames_len,
    LibimgSequence **out_seq,
    char **out_err
);

/**
 * Encode `seq` into `format` (e.g. `"gif"`, `"png"`/`"apng"`, `"webp"`,
 * `"avif"`, or `"tiff"`/`"tif"`) under `ctx`'s `ResourceBudget`.
 * Free `*out_data` with `libimg_bytes_free(*out_data, *out_len)`.
 */
LibimgStatus libimg_encode_frames(
    const LibimgContext *ctx,
    const LibimgSequence *seq,
    const char *format,
    uint8_t **out_data,
    size_t *out_len,
    char **out_err
);

/** Return logical canvas width in pixels, or 0 if `seq` is NULL/misaligned. */
uint32_t libimg_sequence_width(const LibimgSequence *seq);

/** Return logical canvas height in pixels, or 0 if `seq` is NULL/misaligned. */
uint32_t libimg_sequence_height(const LibimgSequence *seq);

/**
 * Return playback loop count (`LIBIMG_LOOP_INFINITE` = 0 for infinite, `>= 1`
 * for finite play count), or 0 if `seq` is NULL/misaligned.
 */
uint32_t libimg_sequence_loop_count(const LibimgSequence *seq);

/** Return the number of frames or pages in `seq`, or 0 if `seq` is NULL/misaligned. */
size_t libimg_sequence_len(const LibimgSequence *seq);

/**
 * Populate `*out_frame` with frame `index` of `seq`.
 * `out_frame->image` is borrowed from `seq` and valid until
 * `libimg_sequence_free(seq)`; do NOT pass it to `libimg_image_free`.
 * Returns `LIBIMG_STATUS_INVALID_ARG` if `index >= libimg_sequence_len(seq)`.
 */
LibimgStatus libimg_sequence_frame(
    const LibimgSequence *seq,
    size_t index,
    LibimgFrame *out_frame,
    char **out_err
);

/* ---- Image inspection (borrowed; valid until `libimg_image_free`) ---- */

/** Return image width in pixels, or 0 if `image` is NULL/misaligned. */
uint32_t libimg_image_width(const LibimgImage *image);

/** Return image height in pixels, or 0 if `image` is NULL/misaligned. */
uint32_t libimg_image_height(const LibimgImage *image);

/** Return channel count per pixel, or 0 if `image` is NULL/misaligned. */
uint32_t libimg_image_channels(const LibimgImage *image);

/** Return sample type, or `LIBIMG_SAMPLE_TYPE_UNKNOWN` if `image` is NULL/misaligned. */
LibimgSampleType libimg_image_sample_type(const LibimgImage *image);

/** Return per-sample bit depth (1..32), or 0 if `image` is NULL/misaligned. */
uint8_t libimg_image_bit_depth(const LibimgImage *image);

/**
 * Return a borrowed pointer to raw native-endian pixel bytes, or NULL if
 * `image` is NULL, misaligned, or empty. Only 1-byte alignment is guaranteed;
 * use `memcpy` when reading `U16`/`F16`/`F32` samples rather than casting
 * directly to `uint16_t *` or `float *`. Valid until `libimg_image_free(image)`.
 * Do NOT free the returned pointer.
 */
const uint8_t *libimg_image_data(const LibimgImage *image);

/** Return byte length of `libimg_image_data(image)`, or 0 if `image` is NULL/misaligned. */
size_t libimg_image_len(const LibimgImage *image);

/**
 * Return a borrowed pointer to the embedded ICC profile bytes, or NULL if
 * `image` is NULL/misaligned, `out_len` is misaligned, or no non-empty ICC
 * profile is attached. When `out_len` is non-NULL and aligned, writes the byte
 * length (or 0 when returning NULL). Valid until `libimg_image_free(image)`.
 * Do NOT free the returned pointer.
 */
const uint8_t *libimg_image_icc_profile(const LibimgImage *image, size_t *out_len);

/**
 * Return a borrowed pointer to the raw TIFF-headered EXIF metadata bytes, or
 * NULL if `image` is NULL/misaligned, `out_len` is misaligned, or no non-empty
 * EXIF payload is attached. When `out_len` is non-NULL and aligned, writes the
 * byte length (or 0 when returning NULL). Valid until `libimg_image_free(image)`.
 * Do NOT free the returned pointer.
 */
const uint8_t *libimg_image_exif(const LibimgImage *image, size_t *out_len);

/** Return EXIF display orientation (`1..8`), or `0` if absent or `image` is NULL/misaligned. */
uint8_t libimg_image_orientation(const LibimgImage *image);

/**
 * Return `1` if `image` signals or carries an ISO/TS 21496-1 or UltraHDR gain
 * map, else `0` (including when `image` is NULL/misaligned).
 */
uint8_t libimg_image_has_gain_map(const LibimgImage *image);

/** Populate `*out_color` with `image`'s color-space metadata (`LibimgColorSpace`). */
LibimgStatus libimg_image_color_space(
    const LibimgImage *image,
    LibimgColorSpace *out_color,
    char **out_err
);

/* ---- Pipeline execution & color conversion ---- */

/**
 * Apply `ops[0..ops_len)` to `image` via `libimg::Pipeline` under `ctx`'s
 * `ResourceBudget`, fusing consecutive pointwise ops and running spatial ops in
 * order in normalized RGBA `f32`.
 *
 * When `ops_len == 0`, `ops` may be NULL or non-NULL and a validated clone of
 * `image` is returned. When `ops_len > 0`, `ops` must be non-NULL, aligned,
 * and `ops_len * sizeof(LibimgOp) <= PTRDIFF_MAX`.
 * Free `*out_image` with `libimg_image_free`.
 */
LibimgStatus libimg_apply_ops(
    const LibimgContext *ctx,
    const LibimgImage *image,
    const LibimgOp *ops,
    size_t ops_len,
    LibimgImage **out_image,
    char **out_err
);

/**
 * Convert `image` into standard sRGB via `libimg::Pipeline::convert_to_srgb`
 * under `ctx`'s `ResourceBudget`. Free `*out_image` with `libimg_image_free`.
 */
LibimgStatus libimg_image_convert_to_srgb(
    const LibimgContext *ctx,
    const LibimgImage *image,
    LibimgImage **out_image,
    char **out_err
);

/**
 * Convert `image` into the destination ICC profile `[icc_data, icc_data + icc_len)`
 * via `libimg::Pipeline::convert_icc` under `ctx`'s `ResourceBudget`.
 * `icc_data` must be non-NULL and `0 < icc_len <= PTRDIFF_MAX`, and `icc_len`
 * is checked against `max_metadata_bytes`, `max_live_bytes`, `max_total_bytes`,
 * and `max_bytes_read` before reading. Free `*out_image` with `libimg_image_free`.
 */
LibimgStatus libimg_image_convert_icc(
    const LibimgContext *ctx,
    const LibimgImage *image,
    const uint8_t *icc_data,
    size_t icc_len,
    LibimgImage **out_image,
    char **out_err
);

/**
 * Apply `image`'s EXIF orientation (`1..8`) via `libimg::Pipeline::auto_orient`
 * under `ctx`'s `ResourceBudget`. Free `*out_image` with `libimg_image_free`.
 */
LibimgStatus libimg_image_auto_orient(
    const LibimgContext *ctx,
    const LibimgImage *image,
    LibimgImage **out_image,
    char **out_err
);

/* ---- Deallocation (all accept NULL as a no-op) ---- */

/** Free a string returned by `libimg_supported_formats` or `out_err`. */
void libimg_string_free(char *s);

/**
 * Free a byte buffer returned by `libimg_encode_bytes` or
 * `libimg_encode_frames`. When `data` is non-NULL, `len` must match the exact
 * `*out_len` produced by that call.
 */
void libimg_bytes_free(uint8_t *data, size_t len);

/** Free an image handle returned by `libimg_open`, `libimg_decode_bytes*`, or `libimg_apply_ops`. */
void libimg_image_free(LibimgImage *image);

/**
 * Free a sequence handle returned by `libimg_decode_frames` or
 * `libimg_sequence_new`. Invalidates all borrowed `LibimgFrame.image` pointers
 * previously returned by `libimg_sequence_frame` for `seq`.
 */
void libimg_sequence_free(LibimgSequence *seq);

/** Free a context handle returned by `libimg_context_new` or `libimg_context_default`. */
void libimg_context_free(LibimgContext *ctx);

#ifdef __cplusplus
}
#endif

#endif /* LIBIMG_FFI_LIBIMG_H */
