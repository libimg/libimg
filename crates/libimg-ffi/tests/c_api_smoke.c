/*
 * SPDX-License-Identifier: MIT OR Apache-2.0
 *
 * Standalone strict ISO C99 integration test for libimg-ffi (include/libimg.h).
 * Compiled with: gcc -std=c99 -Wall -Wextra -Werror -Wpedantic
 */

/* Include libimg.h first (and twice) to verify self-containment & include guard. */
#include "libimg.h"
#include "libimg.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                           \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

#define DEFINE_ALIGN_PROBE(T) \
    struct align_probe_##T {  \
        char c;               \
        T v;                  \
    }

DEFINE_ALIGN_PROBE(LibimgStatus);
DEFINE_ALIGN_PROBE(LibimgSampleType);
DEFINE_ALIGN_PROBE(LibimgContainerKind);
DEFINE_ALIGN_PROBE(LibimgBorderMode);
DEFINE_ALIGN_PROBE(LibimgOpKind);
DEFINE_ALIGN_PROBE(LibimgBudget);
DEFINE_ALIGN_PROBE(LibimgPreflight);
DEFINE_ALIGN_PROBE(LibimgOpLevels);
DEFINE_ALIGN_PROBE(LibimgOpClamp);
DEFINE_ALIGN_PROBE(LibimgOpCrop);
DEFINE_ALIGN_PROBE(LibimgOpResize);
DEFINE_ALIGN_PROBE(LibimgOpFlip);
DEFINE_ALIGN_PROBE(LibimgOpParams);
DEFINE_ALIGN_PROBE(LibimgOp);
DEFINE_ALIGN_PROBE(LibimgPrimaries);
DEFINE_ALIGN_PROBE(LibimgTransferFn);
DEFINE_ALIGN_PROBE(LibimgAlphaMode);
DEFINE_ALIGN_PROBE(LibimgColorSpace);
DEFINE_ALIGN_PROBE(LibimgFrameDisposal);
DEFINE_ALIGN_PROBE(LibimgFrameBlend);
DEFINE_ALIGN_PROBE(LibimgSequenceInfo);
DEFINE_ALIGN_PROBE(LibimgFrame);

#define PRINT_TYPE(T)                                                         \
    do {                                                                      \
        printf("LAYOUT sizeof.%s=%zu\n", #T, sizeof(T));                      \
        printf("LAYOUT alignof.%s=%zu\n", #T,                                 \
               offsetof(struct align_probe_##T, v));                          \
    } while (0)

#define PRINT_FIELD(T, F) \
    printf("LAYOUT offsetof.%s.%s=%zu\n", #T, #F, offsetof(T, F))

#define PRINT_ENUM(E) \
    printf("LAYOUT enum.%s=%zu\n", #E, (size_t)(E))

static void print_layout(void) {
    printf("LAYOUT const.LIBIMG_FFI_ABI_VERSION=%zu\n",
           (size_t)LIBIMG_FFI_ABI_VERSION);

    PRINT_TYPE(LibimgStatus);
    PRINT_TYPE(LibimgSampleType);
    PRINT_TYPE(LibimgContainerKind);
    PRINT_TYPE(LibimgBorderMode);
    PRINT_TYPE(LibimgOpKind);
    PRINT_TYPE(LibimgBudget);
    PRINT_TYPE(LibimgPreflight);
    PRINT_TYPE(LibimgOpLevels);
    PRINT_TYPE(LibimgOpClamp);
    PRINT_TYPE(LibimgOpCrop);
    PRINT_TYPE(LibimgOpResize);
    PRINT_TYPE(LibimgOpFlip);
    PRINT_TYPE(LibimgOpParams);
    PRINT_TYPE(LibimgOp);

    PRINT_FIELD(LibimgBudget, max_width);
    PRINT_FIELD(LibimgBudget, max_height);
    PRINT_FIELD(LibimgBudget, max_pixels);
    PRINT_FIELD(LibimgBudget, max_live_bytes);
    PRINT_FIELD(LibimgBudget, max_total_bytes);
    PRINT_FIELD(LibimgBudget, max_wall_ms);
    PRINT_FIELD(LibimgBudget, max_frames);
    PRINT_FIELD(LibimgBudget, max_ifd_entries);
    PRINT_FIELD(LibimgBudget, max_scans);
    PRINT_FIELD(LibimgBudget, max_decompressed_ratio);
    PRINT_FIELD(LibimgBudget, max_chunk_bytes);
    PRINT_FIELD(LibimgBudget, max_recursion_depth);
    PRINT_FIELD(LibimgBudget, max_bytes_read);
    PRINT_FIELD(LibimgBudget, max_range_requests);
    PRINT_FIELD(LibimgBudget, max_metadata_bytes);
    PRINT_FIELD(LibimgBudget, max_tile_count);

    PRINT_FIELD(LibimgPreflight, container);
    PRINT_FIELD(LibimgPreflight, width);
    PRINT_FIELD(LibimgPreflight, height);
    PRINT_FIELD(LibimgPreflight, has_width);
    PRINT_FIELD(LibimgPreflight, has_height);
    PRINT_FIELD(LibimgPreflight, frames);
    PRINT_FIELD(LibimgPreflight, progressive_scans);
    PRINT_FIELD(LibimgPreflight, estimated_live_bytes);
    PRINT_FIELD(LibimgPreflight, metadata_bytes);
    PRINT_FIELD(LibimgPreflight, chunks_or_boxes_inspected);

    PRINT_FIELD(LibimgOpLevels, in_min);
    PRINT_FIELD(LibimgOpLevels, in_max);
    PRINT_FIELD(LibimgOpLevels, gamma);
    PRINT_FIELD(LibimgOpLevels, out_min);
    PRINT_FIELD(LibimgOpLevels, out_max);

    PRINT_FIELD(LibimgOpClamp, min);
    PRINT_FIELD(LibimgOpClamp, max);

    PRINT_FIELD(LibimgOpCrop, x);
    PRINT_FIELD(LibimgOpCrop, y);
    PRINT_FIELD(LibimgOpCrop, width);
    PRINT_FIELD(LibimgOpCrop, height);

    PRINT_FIELD(LibimgOpResize, width);
    PRINT_FIELD(LibimgOpResize, height);

    PRINT_FIELD(LibimgOpFlip, horizontal);
    PRINT_FIELD(LibimgOpFlip, vertical);

    PRINT_FIELD(LibimgOp, kind);
    PRINT_FIELD(LibimgOp, border);
    PRINT_FIELD(LibimgOp, params);

    PRINT_ENUM(LIBIMG_STATUS_OK);
    PRINT_ENUM(LIBIMG_STATUS_NULL_ARG);
    PRINT_ENUM(LIBIMG_STATUS_INVALID_UTF8);
    PRINT_ENUM(LIBIMG_STATUS_INVALID_ARG);
    PRINT_ENUM(LIBIMG_STATUS_BUDGET_EXCEEDED);
    PRINT_ENUM(LIBIMG_STATUS_MALFORMED_CONTAINER);
    PRINT_ENUM(LIBIMG_STATUS_UNSUPPORTED_FEATURE);
    PRINT_ENUM(LIBIMG_STATUS_IO_ERROR);
    PRINT_ENUM(LIBIMG_STATUS_CYCLE_DETECTED);
    PRINT_ENUM(LIBIMG_STATUS_CANCELLED);
    PRINT_ENUM(LIBIMG_STATUS_INTEGER_OVERFLOW);
    PRINT_ENUM(LIBIMG_STATUS_INTERNAL_PANIC);

    PRINT_ENUM(LIBIMG_SAMPLE_TYPE_UNKNOWN);
    PRINT_ENUM(LIBIMG_SAMPLE_TYPE_U8);
    PRINT_ENUM(LIBIMG_SAMPLE_TYPE_U16);
    PRINT_ENUM(LIBIMG_SAMPLE_TYPE_F16);
    PRINT_ENUM(LIBIMG_SAMPLE_TYPE_F32);

    PRINT_ENUM(LIBIMG_CONTAINER_UNKNOWN);
    PRINT_ENUM(LIBIMG_CONTAINER_PNG);
    PRINT_ENUM(LIBIMG_CONTAINER_JPEG);
    PRINT_ENUM(LIBIMG_CONTAINER_TIFF);
    PRINT_ENUM(LIBIMG_CONTAINER_GIF);
    PRINT_ENUM(LIBIMG_CONTAINER_WEBP);
    PRINT_ENUM(LIBIMG_CONTAINER_ISOBMFF);
    PRINT_ENUM(LIBIMG_CONTAINER_OPENEXR);
    PRINT_ENUM(LIBIMG_CONTAINER_JXL);
    PRINT_ENUM(LIBIMG_CONTAINER_PNM);
    PRINT_ENUM(LIBIMG_CONTAINER_QOI);
    PRINT_ENUM(LIBIMG_CONTAINER_BMP);
    PRINT_ENUM(LIBIMG_CONTAINER_TGA);
    PRINT_ENUM(LIBIMG_CONTAINER_HDR);
    PRINT_ENUM(LIBIMG_CONTAINER_ICO);
    PRINT_ENUM(LIBIMG_CONTAINER_FARBFELD);
    PRINT_ENUM(LIBIMG_CONTAINER_DDS);
    PRINT_ENUM(LIBIMG_CONTAINER_PSD);
    PRINT_ENUM(LIBIMG_CONTAINER_RAW);

    PRINT_ENUM(LIBIMG_BORDER_CLAMP);
    PRINT_ENUM(LIBIMG_BORDER_ZERO);
    PRINT_ENUM(LIBIMG_BORDER_REFLECT);

    PRINT_ENUM(LIBIMG_OP_EXPOSURE);
    PRINT_ENUM(LIBIMG_OP_GAMMA);
    PRINT_ENUM(LIBIMG_OP_INVERT);
    PRINT_ENUM(LIBIMG_OP_WHITE_BALANCE);
    PRINT_ENUM(LIBIMG_OP_LEVELS);
    PRINT_ENUM(LIBIMG_OP_THRESHOLD);
    PRINT_ENUM(LIBIMG_OP_SRGB_TO_LINEAR);
    PRINT_ENUM(LIBIMG_OP_LINEAR_TO_SRGB);
    PRINT_ENUM(LIBIMG_OP_PREMUL);
    PRINT_ENUM(LIBIMG_OP_UNPREMUL);
    PRINT_ENUM(LIBIMG_OP_CLAMP);
    PRINT_ENUM(LIBIMG_OP_COLOR_MATRIX_3X3);
    PRINT_ENUM(LIBIMG_OP_BOX_BLUR);
    PRINT_ENUM(LIBIMG_OP_GAUSSIAN_BLUR);
    PRINT_ENUM(LIBIMG_OP_SOBEL);
    PRINT_ENUM(LIBIMG_OP_CONVOLVE_3X3);
    PRINT_ENUM(LIBIMG_OP_CROP);
    PRINT_ENUM(LIBIMG_OP_RESIZE);
    PRINT_ENUM(LIBIMG_OP_FLIP);
    PRINT_ENUM(LIBIMG_OP_ROTATE90);

    PRINT_TYPE(LibimgPrimaries);
    PRINT_TYPE(LibimgTransferFn);
    PRINT_TYPE(LibimgAlphaMode);
    PRINT_TYPE(LibimgColorSpace);

    PRINT_FIELD(LibimgColorSpace, primaries);
    PRINT_FIELD(LibimgColorSpace, transfer);
    PRINT_FIELD(LibimgColorSpace, alpha);
    PRINT_FIELD(LibimgColorSpace, has_cicp);
    PRINT_FIELD(LibimgColorSpace, cicp_primaries);
    PRINT_FIELD(LibimgColorSpace, cicp_transfer);
    PRINT_FIELD(LibimgColorSpace, cicp_matrix);
    PRINT_FIELD(LibimgColorSpace, cicp_full_range);
    PRINT_FIELD(LibimgColorSpace, has_icc_profile);
    PRINT_FIELD(LibimgColorSpace, reserved);

    PRINT_ENUM(LIBIMG_PRIMARIES_UNSPECIFIED);
    PRINT_ENUM(LIBIMG_PRIMARIES_SRGB);
    PRINT_ENUM(LIBIMG_PRIMARIES_DISPLAY_P3);
    PRINT_ENUM(LIBIMG_PRIMARIES_REC2020);
    PRINT_ENUM(LIBIMG_PRIMARIES_ADOBE_RGB);
    PRINT_ENUM(LIBIMG_PRIMARIES_PRO_PHOTO_RGB);
    PRINT_ENUM(LIBIMG_PRIMARIES_XYZ);
    PRINT_ENUM(LIBIMG_PRIMARIES_CUSTOM);

    PRINT_ENUM(LIBIMG_TRANSFER_UNSPECIFIED);
    PRINT_ENUM(LIBIMG_TRANSFER_SRGB);
    PRINT_ENUM(LIBIMG_TRANSFER_LINEAR);
    PRINT_ENUM(LIBIMG_TRANSFER_PQ);
    PRINT_ENUM(LIBIMG_TRANSFER_HLG);
    PRINT_ENUM(LIBIMG_TRANSFER_GAMMA22);
    PRINT_ENUM(LIBIMG_TRANSFER_GAMMA24);
    PRINT_ENUM(LIBIMG_TRANSFER_CUSTOM);

    PRINT_ENUM(LIBIMG_ALPHA_STRAIGHT);
    PRINT_ENUM(LIBIMG_ALPHA_PREMULTIPLIED);
    PRINT_ENUM(LIBIMG_ALPHA_OPAQUE);

    /* Additive M9 multi-frame / multi-page sequence types. */
    printf("LAYOUT const.LIBIMG_LOOP_INFINITE=%zu\n",
           (size_t)LIBIMG_LOOP_INFINITE);
    PRINT_TYPE(LibimgFrameDisposal);
    PRINT_TYPE(LibimgFrameBlend);
    PRINT_TYPE(LibimgSequenceInfo);
    PRINT_TYPE(LibimgFrame);

    PRINT_FIELD(LibimgSequenceInfo, width);
    PRINT_FIELD(LibimgSequenceInfo, height);
    PRINT_FIELD(LibimgSequenceInfo, loop_count);

    PRINT_FIELD(LibimgFrame, image);
    PRINT_FIELD(LibimgFrame, delay_ms);
    PRINT_FIELD(LibimgFrame, disposal);
    PRINT_FIELD(LibimgFrame, blend);
    PRINT_FIELD(LibimgFrame, x_offset);
    PRINT_FIELD(LibimgFrame, y_offset);
    PRINT_FIELD(LibimgFrame, reserved);

    PRINT_ENUM(LIBIMG_DISPOSAL_NONE);
    PRINT_ENUM(LIBIMG_DISPOSAL_BACKGROUND);
    PRINT_ENUM(LIBIMG_DISPOSAL_PREVIOUS);

    PRINT_ENUM(LIBIMG_BLEND_SOURCE);
    PRINT_ENUM(LIBIMG_BLEND_OVER);
}

static uint8_t *read_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    long sz = 0;
    uint8_t *buf = NULL;
    size_t nread = 0;

    CHECK(fp != NULL);
    CHECK(fseek(fp, 0, SEEK_END) == 0);
    sz = ftell(fp);
    CHECK(sz > 0);
    CHECK(fseek(fp, 0, SEEK_SET) == 0);
    buf = (uint8_t *)malloc((size_t)sz);
    CHECK(buf != NULL);
    nread = fread(buf, 1, (size_t)sz, fp);
    CHECK(nread == (size_t)sz);
    CHECK(fclose(fp) == 0);
    *out_len = (size_t)sz;
    return buf;
}

static void expect_err(LibimgStatus got, LibimgStatus want, char **err, int line) {
    if (got != want) {
        fprintf(stderr, "FAIL line %d: status got %d, want %d (err=%s)\n",
                line, (int)got, (int)want,
                (err != NULL && *err != NULL) ? *err : "<null>");
        exit(1);
    }
    if (err != NULL) {
        if (*err == NULL || (*err)[0] == '\0') {
            fprintf(stderr, "FAIL line %d: expected non-empty out_err\n", line);
            exit(1);
        }
        libimg_string_free(*err);
        *err = NULL;
    }
}

#define EXPECT_ERR(call, want, err_ptr) expect_err((call), (want), (err_ptr), __LINE__)

static int csv_contains(const char *csv, const char *needle) {
    size_t nlen = strlen(needle);
    const char *p = csv;
    while (*p != '\0') {
        const char *comma = strchr(p, ',');
        size_t tlen = (comma != NULL) ? (size_t)(comma - p) : strlen(p);
        if (tlen == nlen && memcmp(p, needle, nlen) == 0) {
            return 1;
        }
        if (comma == NULL) {
            break;
        }
        p = comma + 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *sample_path = NULL;
    const char *bomb_path = NULL;
    const char *expected_ops_path = NULL;
    const char *save_path = NULL;
    const char *bad_save_path = NULL;
    const char *expected_version = NULL;

    uint8_t *sample = NULL;
    size_t sample_len = 0;
    uint8_t *bomb = NULL;
    size_t bomb_len = 0;
    uint8_t *expected_ops = NULL;
    size_t expected_ops_len = 0;

    char *err = NULL;
    char *formats = NULL;
    const char *ver = NULL;
    char stale_sentinel = 'x';
    const char bad_utf8[3] = {(char)0xFF, (char)0xFE, '\0'};
    const uint8_t dummy_byte = 0x42;
    const uint8_t unknown_bytes[8] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08};

    LibimgBudget def_budget;
    LibimgBudget strict_budget;
    LibimgBudget bad_budget;
    LibimgContext *def_ctx = NULL;
    LibimgContext *strict_ctx = NULL;
    LibimgContext *tmp_ctx = NULL;
    LibimgPreflight pf;
    LibimgImage *img = NULL;
    LibimgImage *img_as = NULL;
    LibimgImage *img_rt = NULL;
    LibimgImage *img_qoi = NULL;
    LibimgImage *img_opened = NULL;
    LibimgImage *img_ops = NULL;
    LibimgImage *img_tmp = NULL;
    uint8_t *enc_data = NULL;
    size_t enc_len = 0;
    uint8_t *qoi_data = NULL;
    size_t qoi_len = 0;
    LibimgOp ops[4];
    LibimgOp single_op = {0};
    FILE *probe_fp = NULL;

    CHECK(argc == 18);
    sample_path = argv[1];
    bomb_path = argv[2];
    expected_ops_path = argv[3];
    save_path = argv[4];
    bad_save_path = argv[5];
    expected_version = argv[6];

    print_layout();

    sample = read_file(sample_path, &sample_len);
    bomb = read_file(bomb_path, &bomb_len);
    expected_ops = read_file(expected_ops_path, &expected_ops_len);

    /* 1. ABI version, version string, supported formats. */
    CHECK(LIBIMG_FFI_ABI_VERSION == 1u);
    CHECK(libimg_abi_version() == LIBIMG_FFI_ABI_VERSION);
    ver = libimg_version_string();
    CHECK(ver != NULL);
    CHECK(strcmp(ver, expected_version) == 0);

    EXPECT_ERR(libimg_supported_formats(NULL, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_supported_formats(NULL, NULL), LIBIMG_STATUS_NULL_ARG, NULL);
    err = &stale_sentinel;
    CHECK(libimg_supported_formats(&formats, &err) == LIBIMG_STATUS_OK);
    CHECK(err == NULL);
    CHECK(formats != NULL);
    CHECK(csv_contains(formats, "png"));
    CHECK(csv_contains(formats, "jpeg"));
    CHECK(csv_contains(formats, "qoi"));
    CHECK(csv_contains(formats, "webp"));
    CHECK(csv_contains(formats, "tiff"));
    CHECK(csv_contains(formats, "avif"));
    CHECK(!csv_contains(formats, "raw"));
    libimg_string_free(formats);
    formats = NULL;

    /* 2. Budgets & contexts (including invalid budget rejection). */
    def_budget = libimg_budget_default();
    strict_budget = libimg_budget_strict();
    CHECK(def_budget.max_width == 65536u);
    CHECK(strict_budget.max_width == 16384u);
    CHECK(strict_budget.max_live_bytes < def_budget.max_live_bytes);
    CHECK(strict_budget.max_live_bytes <= strict_budget.max_total_bytes);

    EXPECT_ERR(libimg_context_default(NULL, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_context_new(NULL, &tmp_ctx, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_context_new(&strict_budget, NULL, &err), LIBIMG_STATUS_NULL_ARG, &err);

    bad_budget = strict_budget;
    bad_budget.max_width = 0;
    EXPECT_ERR(libimg_context_new(&bad_budget, &tmp_ctx, &err), LIBIMG_STATUS_INVALID_ARG, &err);
    CHECK(tmp_ctx == NULL);

    bad_budget = strict_budget;
    bad_budget.max_live_bytes = bad_budget.max_total_bytes + 1u;
    EXPECT_ERR(libimg_context_new(&bad_budget, &tmp_ctx, &err), LIBIMG_STATUS_INVALID_ARG, &err);
    CHECK(tmp_ctx == NULL);

    CHECK(libimg_context_default(&def_ctx, &err) == LIBIMG_STATUS_OK);
    CHECK(def_ctx != NULL && err == NULL);
    CHECK(libimg_context_new(&strict_budget, &strict_ctx, &err) == LIBIMG_STATUS_OK);
    CHECK(strict_ctx != NULL && err == NULL);

    /* Stale out_ctx pointer is cleared on failure. */
    tmp_ctx = def_ctx;
    EXPECT_ERR(libimg_context_new(NULL, &tmp_ctx, &err), LIBIMG_STATUS_NULL_ARG, &err);
    CHECK(tmp_ctx == NULL);

    /* 3. Null image getters & null frees are safe no-ops. */
    CHECK(libimg_image_width(NULL) == 0u);
    CHECK(libimg_image_height(NULL) == 0u);
    CHECK(libimg_image_channels(NULL) == 0u);
    CHECK(libimg_image_sample_type(NULL) == LIBIMG_SAMPLE_TYPE_UNKNOWN);
    CHECK(libimg_image_bit_depth(NULL) == 0u);
    CHECK(libimg_image_data(NULL) == NULL);
    CHECK(libimg_image_len(NULL) == 0u);

    libimg_string_free(NULL);
    libimg_bytes_free(NULL, 0);
    libimg_bytes_free(NULL, 128);
    libimg_image_free(NULL);
    libimg_context_free(NULL);

    /* 4. Null-pointer, invalid-len, and invalid-UTF-8 rejection on I/O entrypoints. */
    memset(&pf, 0xAA, sizeof(pf));
    EXPECT_ERR(libimg_preflight(NULL, sample, sample_len, &pf, &err), LIBIMG_STATUS_NULL_ARG, &err);
    CHECK(pf.width == 0u && pf.has_width == 0u && pf.container == 0u);
    EXPECT_ERR(libimg_preflight(strict_ctx, NULL, sample_len, &pf, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_preflight(strict_ctx, NULL, 0, &pf, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_preflight(strict_ctx, sample, sample_len, NULL, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_preflight(strict_ctx, &dummy_byte, 0, &pf, &err), LIBIMG_STATUS_INVALID_ARG, &err);
    EXPECT_ERR(libimg_preflight(strict_ctx, &dummy_byte, SIZE_MAX, &pf, &err), LIBIMG_STATUS_INVALID_ARG, &err);
    EXPECT_ERR(libimg_preflight(strict_ctx, &dummy_byte, (size_t)PTRDIFF_MAX + 1u, &pf, &err),
               LIBIMG_STATUS_INVALID_ARG, &err);
    EXPECT_ERR(libimg_preflight(strict_ctx, &dummy_byte, (size_t)strict_budget.max_bytes_read + 1u, &pf, &err),
               LIBIMG_STATUS_BUDGET_EXCEEDED, &err);

    EXPECT_ERR(libimg_decode_bytes(NULL, sample, sample_len, &img_tmp, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_decode_bytes(strict_ctx, NULL, sample_len, &img_tmp, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_decode_bytes(strict_ctx, NULL, 0, &img_tmp, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_decode_bytes(strict_ctx, sample, sample_len, NULL, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_decode_bytes(strict_ctx, &dummy_byte, 0, &img_tmp, &err), LIBIMG_STATUS_INVALID_ARG, &err);
    EXPECT_ERR(libimg_decode_bytes(strict_ctx, &dummy_byte, SIZE_MAX, &img_tmp, &err), LIBIMG_STATUS_INVALID_ARG, &err);

    EXPECT_ERR(libimg_decode_bytes_as(NULL, sample, sample_len, "png", &img_tmp, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_decode_bytes_as(strict_ctx, NULL, 0, "png", &img_tmp, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_decode_bytes_as(strict_ctx, sample, sample_len, NULL, &img_tmp, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_decode_bytes_as(strict_ctx, sample, sample_len, "png", NULL, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_decode_bytes_as(strict_ctx, &dummy_byte, 0, "png", &img_tmp, &err), LIBIMG_STATUS_INVALID_ARG, &err);
    EXPECT_ERR(libimg_decode_bytes_as(strict_ctx, &dummy_byte, SIZE_MAX, "png", &img_tmp, &err), LIBIMG_STATUS_INVALID_ARG, &err);
    EXPECT_ERR(libimg_decode_bytes_as(strict_ctx, sample, sample_len, bad_utf8, &img_tmp, &err), LIBIMG_STATUS_INVALID_UTF8, &err);
    EXPECT_ERR(libimg_decode_bytes_as(strict_ctx, sample, sample_len, "no_such_fmt", &img_tmp, &err),
               LIBIMG_STATUS_UNSUPPORTED_FEATURE, &err);
    EXPECT_ERR(libimg_decode_bytes_as(strict_ctx, sample, sample_len, "raw", &img_tmp, &err),
               LIBIMG_STATUS_UNSUPPORTED_FEATURE, &err);

    EXPECT_ERR(libimg_open(NULL, sample_path, &img_tmp, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_open(strict_ctx, NULL, &img_tmp, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_open(strict_ctx, sample_path, NULL, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_open(strict_ctx, bad_utf8, &img_tmp, &err), LIBIMG_STATUS_INVALID_UTF8, &err);
    EXPECT_ERR(libimg_open(strict_ctx, "", &img_tmp, &err), LIBIMG_STATUS_INVALID_ARG, &err);
    EXPECT_ERR(libimg_open(strict_ctx, bad_save_path, &img_tmp, &err), LIBIMG_STATUS_IO_ERROR, &err);

    /* 5. Preflight: valid PNG, unknown bytes, and B1 bomb rejection under strict(). */
    CHECK(libimg_preflight(strict_ctx, sample, sample_len, &pf, &err) == LIBIMG_STATUS_OK);
    CHECK(err == NULL);
    CHECK(pf.container == LIBIMG_CONTAINER_PNG);
    CHECK(pf.has_width == 1u && pf.width == 16u);
    CHECK(pf.has_height == 1u && pf.height == 12u);
    CHECK(pf.frames == 1u);
    CHECK(pf.estimated_live_bytes >= 16u * 12u * 4u);
    CHECK(pf.chunks_or_boxes_inspected > 0u);

    CHECK(libimg_preflight(strict_ctx, unknown_bytes, sizeof(unknown_bytes), &pf, &err) == LIBIMG_STATUS_OK);
    CHECK(pf.container == LIBIMG_CONTAINER_UNKNOWN);
    CHECK(pf.has_width == 0u && pf.width == 0u);
    CHECK(pf.has_height == 0u && pf.height == 0u);

    EXPECT_ERR(libimg_preflight(strict_ctx, bomb, bomb_len, &pf, &err),
               LIBIMG_STATUS_BUDGET_EXCEEDED, &err);
    EXPECT_ERR(libimg_decode_bytes(strict_ctx, bomb, bomb_len, &img_tmp, &err),
               LIBIMG_STATUS_BUDGET_EXCEEDED, &err);
    CHECK(img_tmp == NULL);
    EXPECT_ERR(libimg_open(strict_ctx, bomb_path, &img_tmp, &err),
               LIBIMG_STATUS_BUDGET_EXCEEDED, &err);
    CHECK(img_tmp == NULL);

    /* 6. decode_bytes, decode_bytes_as, encode_bytes, save, open round-trips. */
    CHECK(libimg_decode_bytes(strict_ctx, sample, sample_len, &img, &err) == LIBIMG_STATUS_OK);
    CHECK(img != NULL && err == NULL);
    CHECK(libimg_image_width(img) == 16u);
    CHECK(libimg_image_height(img) == 12u);
    CHECK(libimg_image_channels(img) == 4u);
    CHECK(libimg_image_sample_type(img) == LIBIMG_SAMPLE_TYPE_U8);
    CHECK(libimg_image_bit_depth(img) == 8u);
    CHECK(libimg_image_len(img) == 16u * 12u * 4u);
    CHECK(libimg_image_data(img) != NULL);

    CHECK(libimg_decode_bytes_as(strict_ctx, sample, sample_len, "png", &img_as, &err) == LIBIMG_STATUS_OK);
    CHECK(libimg_image_len(img_as) == libimg_image_len(img));
    CHECK(memcmp(libimg_image_data(img_as), libimg_image_data(img), libimg_image_len(img)) == 0);
    libimg_image_free(img_as);
    img_as = NULL;

    /* Encode/save error paths (with stale out_data/out_len reset check). */
    enc_data = sample;
    enc_len = 999u;
    EXPECT_ERR(libimg_encode_bytes(NULL, img, "png", &enc_data, &enc_len, &err), LIBIMG_STATUS_NULL_ARG, &err);
    CHECK(enc_data == NULL && enc_len == 0u);
    EXPECT_ERR(libimg_encode_bytes(strict_ctx, NULL, "png", &enc_data, &enc_len, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_encode_bytes(strict_ctx, img, NULL, &enc_data, &enc_len, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_encode_bytes(strict_ctx, img, "png", NULL, &enc_len, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_encode_bytes(strict_ctx, img, "png", &enc_data, NULL, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_encode_bytes(strict_ctx, img, bad_utf8, &enc_data, &enc_len, &err), LIBIMG_STATUS_INVALID_UTF8, &err);
    EXPECT_ERR(libimg_encode_bytes(strict_ctx, img, "psd", &enc_data, &enc_len, &err),
               LIBIMG_STATUS_UNSUPPORTED_FEATURE, &err);

    /* Baseline 8-bit JPEG encode + preflight + decode round-trip (RGBA8 -> RGB8). */
    {
        uint8_t *jpg_data = NULL;
        size_t jpg_len = 0;
        LibimgImage *img_jpg = NULL;
        LibimgPreflight jpg_pf;
        memset(&jpg_pf, 0, sizeof(jpg_pf));
        CHECK(libimg_encode_bytes(strict_ctx, img, "jpeg", &jpg_data, &jpg_len, &err) ==
              LIBIMG_STATUS_OK);
        CHECK(jpg_data != NULL && jpg_len > 4u && err == NULL);
        CHECK(jpg_data[0] == 0xFFu && jpg_data[1] == 0xD8u);
        CHECK(jpg_data[jpg_len - 2u] == 0xFFu && jpg_data[jpg_len - 1u] == 0xD9u);
        CHECK(libimg_preflight(strict_ctx, jpg_data, jpg_len, &jpg_pf, &err) == LIBIMG_STATUS_OK);
        CHECK(jpg_pf.container == LIBIMG_CONTAINER_JPEG);
        CHECK(jpg_pf.has_width == 1u && jpg_pf.width == 16u);
        CHECK(jpg_pf.has_height == 1u && jpg_pf.height == 12u);
        CHECK(libimg_decode_bytes_as(strict_ctx, jpg_data, jpg_len, "jpeg", &img_jpg, &err) ==
              LIBIMG_STATUS_OK);
        CHECK(libimg_image_width(img_jpg) == 16u);
        CHECK(libimg_image_height(img_jpg) == 12u);
        CHECK(libimg_image_channels(img_jpg) == 3u);
        CHECK(libimg_image_sample_type(img_jpg) == LIBIMG_SAMPLE_TYPE_U8);
        CHECK(libimg_image_bit_depth(img_jpg) == 8u);
        CHECK(libimg_image_len(img_jpg) == 16u * 12u * 3u);
        libimg_image_free(img_jpg);
        libimg_bytes_free(jpg_data, jpg_len);
    }

    CHECK(libimg_encode_bytes(strict_ctx, img, "png", &enc_data, &enc_len, &err) == LIBIMG_STATUS_OK);
    CHECK(enc_data != NULL && enc_len > 0u && err == NULL);
    CHECK(libimg_decode_bytes(strict_ctx, enc_data, enc_len, &img_rt, &err) == LIBIMG_STATUS_OK);
    CHECK(libimg_image_len(img_rt) == libimg_image_len(img));
    CHECK(memcmp(libimg_image_data(img_rt), libimg_image_data(img), libimg_image_len(img)) == 0);
    libimg_image_free(img_rt);
    libimg_bytes_free(enc_data, enc_len);
    enc_data = NULL;
    enc_len = 0;

    /* Cross-format lossless QOI round-trip. */
    CHECK(libimg_encode_bytes(def_ctx, img, "qoi", &qoi_data, &qoi_len, &err) == LIBIMG_STATUS_OK);
    CHECK(qoi_data != NULL && qoi_len > 0u);
    CHECK(libimg_decode_bytes_as(def_ctx, qoi_data, qoi_len, "qoi", &img_qoi, &err) == LIBIMG_STATUS_OK);
    CHECK(libimg_image_len(img_qoi) == libimg_image_len(img));
    CHECK(memcmp(libimg_image_data(img_qoi), libimg_image_data(img), libimg_image_len(img)) == 0);
    libimg_image_free(img_qoi);
    libimg_bytes_free(qoi_data, qoi_len);

    /* save + open round-trip and no-create-on-error. */
    EXPECT_ERR(libimg_save(NULL, img, save_path, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_save(strict_ctx, NULL, save_path, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_save(strict_ctx, img, NULL, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_save(strict_ctx, img, bad_utf8, &err), LIBIMG_STATUS_INVALID_UTF8, &err);
    EXPECT_ERR(libimg_save(strict_ctx, img, "", &err), LIBIMG_STATUS_INVALID_ARG, &err);
    EXPECT_ERR(libimg_save(strict_ctx, img, bad_save_path, &err),
               LIBIMG_STATUS_UNSUPPORTED_FEATURE, &err);
    probe_fp = fopen(bad_save_path, "rb");
    CHECK(probe_fp == NULL);

    CHECK(libimg_save(strict_ctx, img, save_path, &err) == LIBIMG_STATUS_OK);
    CHECK(err == NULL);
    CHECK(libimg_open(strict_ctx, save_path, &img_opened, &err) == LIBIMG_STATUS_OK);
    CHECK(libimg_image_width(img_opened) == 16u);
    CHECK(libimg_image_height(img_opened) == 12u);
    CHECK(libimg_image_len(img_opened) == libimg_image_len(img));
    CHECK(memcmp(libimg_image_data(img_opened), libimg_image_data(img), libimg_image_len(img)) == 0);
    libimg_image_free(img_opened);

    /* 7. apply_ops: validation, empty (NULL vs non-NULL), pipeline, and double-flip. */
    EXPECT_ERR(libimg_apply_ops(NULL, img, &single_op, 1, &img_tmp, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_apply_ops(strict_ctx, NULL, &single_op, 1, &img_tmp, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_apply_ops(strict_ctx, img, NULL, 1, &img_tmp, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_apply_ops(strict_ctx, img, &single_op, 1, NULL, &err), LIBIMG_STATUS_NULL_ARG, &err);
    EXPECT_ERR(libimg_apply_ops(strict_ctx, img, &single_op, SIZE_MAX, &img_tmp, &err),
               LIBIMG_STATUS_INVALID_ARG, &err);
    EXPECT_ERR(libimg_apply_ops(strict_ctx, img, &single_op,
                                (size_t)PTRDIFF_MAX / sizeof(LibimgOp) + 1u, &img_tmp, &err),
               LIBIMG_STATUS_INVALID_ARG, &err);

    CHECK(libimg_apply_ops(strict_ctx, img, NULL, 0, &img_tmp, &err) == LIBIMG_STATUS_OK);
    CHECK(libimg_image_len(img_tmp) == libimg_image_len(img));
    CHECK(memcmp(libimg_image_data(img_tmp), libimg_image_data(img), libimg_image_len(img)) == 0);
    libimg_image_free(img_tmp);
    img_tmp = NULL;

    CHECK(libimg_apply_ops(strict_ctx, img, &single_op, 0, &img_tmp, &err) == LIBIMG_STATUS_OK);
    CHECK(memcmp(libimg_image_data(img_tmp), libimg_image_data(img), libimg_image_len(img)) == 0);
    libimg_image_free(img_tmp);
    img_tmp = NULL;

    memset(ops, 0, sizeof(ops));
    ops[0].kind = LIBIMG_OP_EXPOSURE;
    ops[0].params.ev = 0.5f;

    ops[1].kind = LIBIMG_OP_GAUSSIAN_BLUR;
    ops[1].border = LIBIMG_BORDER_REFLECT;
    ops[1].params.sigma = 1.0f;

    ops[2].kind = LIBIMG_OP_CROP;
    ops[2].params.crop.x = 2u;
    ops[2].params.crop.y = 2u;
    ops[2].params.crop.width = 10u;
    ops[2].params.crop.height = 6u;

    ops[3].kind = LIBIMG_OP_FLIP;
    ops[3].params.flip.horizontal = 1u;
    ops[3].params.flip.vertical = 0u;

    CHECK(libimg_apply_ops(strict_ctx, img, ops, 4, &img_ops, &err) == LIBIMG_STATUS_OK);
    CHECK(img_ops != NULL && err == NULL);
    CHECK(libimg_image_width(img_ops) == 10u);
    CHECK(libimg_image_height(img_ops) == 6u);
    CHECK(libimg_image_channels(img_ops) == 4u);
    CHECK(libimg_image_sample_type(img_ops) == LIBIMG_SAMPLE_TYPE_U8);
    CHECK(libimg_image_bit_depth(img_ops) == 8u);
    CHECK(libimg_image_len(img_ops) == expected_ops_len);
    CHECK(memcmp(libimg_image_data(img_ops), expected_ops, expected_ops_len) == 0);
    libimg_image_free(img_ops);

    /* Double flip (horizontal + vertical) is an involution. */
    memset(ops, 0, sizeof(ops));
    ops[0].kind = LIBIMG_OP_FLIP;
    ops[0].params.flip.horizontal = 1u;
    ops[0].params.flip.vertical = 1u;
    ops[1] = ops[0];
    CHECK(libimg_apply_ops(strict_ctx, img, ops, 2, &img_tmp, &err) == LIBIMG_STATUS_OK);
    CHECK(memcmp(libimg_image_data(img_tmp), libimg_image_data(img), libimg_image_len(img)) == 0);
    libimg_image_free(img_tmp);
    img_tmp = NULL;

    /* Invalid op kind, invalid border mode, OOB crop, and budget-exceeding resize. */
    memset(&single_op, 0, sizeof(single_op));
    single_op.kind = 9999u;
    EXPECT_ERR(libimg_apply_ops(strict_ctx, img, &single_op, 1, &img_tmp, &err),
               LIBIMG_STATUS_INVALID_ARG, &err);

    memset(&single_op, 0, sizeof(single_op));
    single_op.kind = LIBIMG_OP_GAUSSIAN_BLUR;
    single_op.border = 77u;
    single_op.params.sigma = 1.0f;
    EXPECT_ERR(libimg_apply_ops(strict_ctx, img, &single_op, 1, &img_tmp, &err),
               LIBIMG_STATUS_INVALID_ARG, &err);

    memset(&single_op, 0, sizeof(single_op));
    single_op.kind = LIBIMG_OP_CROP;
    single_op.params.crop.x = 10u;
    single_op.params.crop.y = 0u;
    single_op.params.crop.width = 10u;
    single_op.params.crop.height = 4u;
    EXPECT_ERR(libimg_apply_ops(strict_ctx, img, &single_op, 1, &img_tmp, &err),
               LIBIMG_STATUS_MALFORMED_CONTAINER, &err);

    memset(&single_op, 0, sizeof(single_op));
    single_op.kind = LIBIMG_OP_RESIZE;
    single_op.border = LIBIMG_BORDER_CLAMP;
    single_op.params.resize.width = 20000u;
    single_op.params.resize.height = 20000u;
    EXPECT_ERR(libimg_apply_ops(strict_ctx, img, &single_op, 1, &img_tmp, &err),
               LIBIMG_STATUS_BUDGET_EXCEEDED, &err);

    /* 8. M6 additive parity: ICC, EXIF, orientation, GainMap, color space, conversions, codecs. */
    {
        size_t p3_png_len = 0, p3_icc_len = 0, srgb_icc_len = 0, exif_len = 0;
        size_t gm_avif_len = 0, exp_srgb_len = 0, exp_icc_len = 0, exp_orient_len = 0;
        size_t psd_len = 0, raw_len = 0, ff_len = 0;
        uint8_t *p3_png = read_file(argv[7], &p3_png_len);
        uint8_t *p3_icc = read_file(argv[8], &p3_icc_len);
        uint8_t *srgb_icc = read_file(argv[9], &srgb_icc_len);
        uint8_t *exif = read_file(argv[10], &exif_len);
        uint8_t *gm_avif = read_file(argv[11], &gm_avif_len);
        uint8_t *exp_srgb = read_file(argv[12], &exp_srgb_len);
        uint8_t *exp_icc = read_file(argv[13], &exp_icc_len);
        uint8_t *exp_orient = read_file(argv[14], &exp_orient_len);
        uint8_t *psd = read_file(argv[15], &psd_len);
        uint8_t *raw = read_file(argv[16], &raw_len);
        uint8_t *ff = read_file(argv[17], &ff_len);

        size_t meta_len = 123u;
        uint8_t has_gm = 0xAAu;
        LibimgColorSpace cs;
        const uint8_t *ptr = NULL;
        LibimgImage *p3_img = NULL;
        LibimgImage *gm_img = NULL;
        LibimgImage *conv = NULL;
        LibimgImage *m6_img = NULL;
        LibimgImage *m6_rt = NULL;
        uint8_t *m6_enc = NULL;
        size_t m6_enc_len = 0;
        char *m6_fmts = NULL;

        /* supported_formats includes farbfeld, dds, psd. */
        CHECK(libimg_supported_formats(&m6_fmts, &err) == LIBIMG_STATUS_OK);
        CHECK(strstr(m6_fmts, "farbfeld") != NULL);
        CHECK(strstr(m6_fmts, "dds") != NULL);
        CHECK(strstr(m6_fmts, "psd") != NULL);
        libimg_string_free(m6_fmts);

        /* Null & invalid-arg guards + stale out-param resets. */
        CHECK(libimg_image_icc_profile(NULL, &meta_len) == NULL && meta_len == 0u);
        CHECK(libimg_image_icc_profile(NULL, NULL) == NULL);
        meta_len = 456u;
        CHECK(libimg_image_exif(NULL, &meta_len) == NULL && meta_len == 0u);
        CHECK(libimg_image_exif(NULL, NULL) == NULL);
        CHECK(libimg_image_orientation(NULL) == 0u);
        CHECK(libimg_image_has_gain_map(NULL) == 0u);

        memset(&cs, 0xAA, sizeof(cs));
        EXPECT_ERR(libimg_image_color_space(NULL, &cs, &err), LIBIMG_STATUS_NULL_ARG, &err);
        CHECK(cs.primaries == 0u && cs.has_icc_profile == 0u && cs.reserved[0] == 0u);
        EXPECT_ERR(libimg_image_color_space(img, NULL, &err), LIBIMG_STATUS_NULL_ARG, &err);

        has_gm = 0xAAu;
        EXPECT_ERR(libimg_preflight_has_gain_map(NULL, sample, sample_len, &has_gm, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        CHECK(has_gm == 0u);
        EXPECT_ERR(libimg_preflight_has_gain_map(strict_ctx, NULL, 0, &has_gm, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_preflight_has_gain_map(strict_ctx, sample, sample_len, NULL, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_preflight_has_gain_map(strict_ctx, &dummy_byte, 0, &has_gm, &err),
                   LIBIMG_STATUS_INVALID_ARG, &err);
        EXPECT_ERR(libimg_preflight_has_gain_map(strict_ctx, bomb, bomb_len, &has_gm, &err),
                   LIBIMG_STATUS_BUDGET_EXCEEDED, &err);

        conv = img;
        EXPECT_ERR(libimg_image_convert_to_srgb(NULL, img, &conv, &err), LIBIMG_STATUS_NULL_ARG, &err);
        CHECK(conv == NULL);
        EXPECT_ERR(libimg_image_convert_to_srgb(strict_ctx, NULL, &conv, &err), LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_image_convert_to_srgb(strict_ctx, img, NULL, &err), LIBIMG_STATUS_NULL_ARG, &err);

        conv = img;
        EXPECT_ERR(libimg_image_auto_orient(NULL, img, &conv, &err), LIBIMG_STATUS_NULL_ARG, &err);
        CHECK(conv == NULL);
        EXPECT_ERR(libimg_image_auto_orient(strict_ctx, NULL, &conv, &err), LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_image_auto_orient(strict_ctx, img, NULL, &err), LIBIMG_STATUS_NULL_ARG, &err);

        conv = img;
        EXPECT_ERR(libimg_image_convert_icc(NULL, img, srgb_icc, srgb_icc_len, &conv, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        CHECK(conv == NULL);
        EXPECT_ERR(libimg_image_convert_icc(strict_ctx, NULL, srgb_icc, srgb_icc_len, &conv, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_image_convert_icc(strict_ctx, img, NULL, 0, &conv, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_image_convert_icc(strict_ctx, img, srgb_icc, srgb_icc_len, NULL, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_image_convert_icc(strict_ctx, img, &dummy_byte, 0, &conv, &err),
                   LIBIMG_STATUS_INVALID_ARG, &err);
        EXPECT_ERR(libimg_image_convert_icc(strict_ctx, img, &dummy_byte, SIZE_MAX, &conv, &err),
                   LIBIMG_STATUS_INVALID_ARG, &err);
        EXPECT_ERR(libimg_image_convert_icc(strict_ctx, img, &dummy_byte,
                                            (size_t)strict_budget.max_metadata_bytes + 1u,
                                            &conv, &err),
                   LIBIMG_STATUS_BUDGET_EXCEEDED, &err);
        EXPECT_ERR(libimg_image_convert_icc(strict_ctx, img, unknown_bytes, sizeof(unknown_bytes),
                                            &conv, &err),
                   LIBIMG_STATUS_MALFORMED_CONTAINER, &err);

        /* Plain PNG has no ICC/EXIF/GainMap and reports sRGB. */
        CHECK(libimg_preflight_has_gain_map(strict_ctx, sample, sample_len, &has_gm, &err) == LIBIMG_STATUS_OK);
        CHECK(has_gm == 0u);
        meta_len = 99u;
        CHECK(libimg_image_icc_profile(img, &meta_len) == NULL && meta_len == 0u);
        meta_len = 99u;
        CHECK(libimg_image_exif(img, &meta_len) == NULL && meta_len == 0u);
        CHECK(libimg_image_has_gain_map(img) == 0u);
        CHECK(libimg_image_color_space(img, &cs, &err) == LIBIMG_STATUS_OK);
        CHECK(cs.primaries == LIBIMG_PRIMARIES_SRGB);
        CHECK(cs.transfer == LIBIMG_TRANSFER_SRGB);
        CHECK(cs.has_icc_profile == 0u);
        CHECK(cs.reserved[0] == 0u && cs.reserved[1] == 0u);

        /* Display P3 + EXIF (Rotate90) PNG metadata + conversions match Rust oracles. */
        CHECK(libimg_decode_bytes(strict_ctx, p3_png, p3_png_len, &p3_img, &err) == LIBIMG_STATUS_OK);
        ptr = libimg_image_icc_profile(p3_img, &meta_len);
        CHECK(ptr != NULL && meta_len == p3_icc_len && memcmp(ptr, p3_icc, p3_icc_len) == 0);
        CHECK(libimg_image_icc_profile(p3_img, NULL) == ptr);
        ptr = libimg_image_exif(p3_img, &meta_len);
        CHECK(ptr != NULL && meta_len == exif_len && memcmp(ptr, exif, exif_len) == 0);
        CHECK(libimg_image_orientation(p3_img) == 6u);
        CHECK(libimg_image_color_space(p3_img, &cs, &err) == LIBIMG_STATUS_OK);
        CHECK(cs.has_icc_profile == 1u);

        /* Note: test harness enables moxcms/avx via dev-dep libimg-test -> image, while the
         * standalone --lib builds scalar moxcms (`lut` only), allowing <= 1 LSB RGB rounding. */
        CHECK(libimg_image_convert_to_srgb(strict_ctx, p3_img, &conv, &err) == LIBIMG_STATUS_OK);
        CHECK(libimg_image_len(conv) == exp_srgb_len);
        CHECK(memcmp(libimg_image_data(conv), libimg_image_data(p3_img), exp_srgb_len) != 0);
        for (size_t i = 0; i < exp_srgb_len; i++) {
            int diff = (int)libimg_image_data(conv)[i] - (int)exp_srgb[i];
            CHECK((i % 4u == 3u) ? (diff == 0) : (diff >= -1 && diff <= 1));
        }
        CHECK(libimg_image_color_space(conv, &cs, &err) == LIBIMG_STATUS_OK);
        CHECK(cs.primaries == LIBIMG_PRIMARIES_SRGB && cs.transfer == LIBIMG_TRANSFER_SRGB);
        libimg_image_free(conv);

        CHECK(libimg_image_convert_icc(strict_ctx, p3_img, srgb_icc, srgb_icc_len, &conv, &err) == LIBIMG_STATUS_OK);
        CHECK(libimg_image_len(conv) == exp_icc_len);
        CHECK(memcmp(libimg_image_data(conv), libimg_image_data(p3_img), exp_icc_len) != 0);
        for (size_t i = 0; i < exp_icc_len; i++) {
            int diff = (int)libimg_image_data(conv)[i] - (int)exp_icc[i];
            CHECK((i % 4u == 3u) ? (diff == 0) : (diff >= -1 && diff <= 1));
        }
        libimg_image_free(conv);

        CHECK(libimg_image_auto_orient(strict_ctx, p3_img, &conv, &err) == LIBIMG_STATUS_OK);
        CHECK(libimg_image_width(conv) == 12u && libimg_image_height(conv) == 16u);
        CHECK(libimg_image_len(conv) == exp_orient_len);
        CHECK(memcmp(libimg_image_data(conv), exp_orient, exp_orient_len) == 0);
        CHECK(libimg_image_orientation(conv) <= 1u);
        libimg_image_free(conv);
        libimg_image_free(p3_img);

        /* AVIF with ISO 21496-1 GainMap + ICC + EXIF. */
        CHECK(libimg_preflight_has_gain_map(strict_ctx, gm_avif, gm_avif_len, &has_gm, &err) == LIBIMG_STATUS_OK);
        CHECK(has_gm == 1u);
        CHECK(libimg_decode_bytes(strict_ctx, gm_avif, gm_avif_len, &gm_img, &err) == LIBIMG_STATUS_OK);
        CHECK(libimg_image_has_gain_map(gm_img) == 1u);
        CHECK(libimg_image_orientation(gm_img) == 6u);
        ptr = libimg_image_icc_profile(gm_img, &meta_len);
        CHECK(ptr != NULL && meta_len == p3_icc_len && memcmp(ptr, p3_icc, p3_icc_len) == 0);
        libimg_image_free(gm_img);

        /* DDS (RGBA8) and farbfeld (RGBA16) encode/decode-by-id round-trips. */
        CHECK(libimg_encode_bytes(strict_ctx, img, "dds", &m6_enc, &m6_enc_len, &err) == LIBIMG_STATUS_OK);
        CHECK(libimg_decode_bytes_as(strict_ctx, m6_enc, m6_enc_len, "dds", &m6_rt, &err) == LIBIMG_STATUS_OK);
        CHECK(libimg_image_len(m6_rt) == libimg_image_len(img));
        CHECK(memcmp(libimg_image_data(m6_rt), libimg_image_data(img), libimg_image_len(img)) == 0);
        libimg_image_free(m6_rt);
        libimg_bytes_free(m6_enc, m6_enc_len);

        CHECK(libimg_decode_bytes_as(strict_ctx, ff, ff_len, "farbfeld", &m6_img, &err) == LIBIMG_STATUS_OK);
        CHECK(libimg_image_sample_type(m6_img) == LIBIMG_SAMPLE_TYPE_U16);
        CHECK(libimg_encode_bytes(strict_ctx, m6_img, "ff", &m6_enc, &m6_enc_len, &err) == LIBIMG_STATUS_OK);
        CHECK(libimg_decode_bytes(strict_ctx, m6_enc, m6_enc_len, &m6_rt, &err) == LIBIMG_STATUS_OK);
        CHECK(libimg_image_len(m6_rt) == libimg_image_len(m6_img));
        CHECK(memcmp(libimg_image_data(m6_rt), libimg_image_data(m6_img), libimg_image_len(m6_img)) == 0);
        libimg_image_free(m6_rt);
        libimg_image_free(m6_img);
        libimg_bytes_free(m6_enc, m6_enc_len);

        /* PSD decode-only and camera RAW (NEF) auto + explicit decode-by-id. */
        CHECK(libimg_decode_bytes_as(strict_ctx, psd, psd_len, "psd", &m6_img, &err) == LIBIMG_STATUS_OK);
        CHECK(libimg_image_width(m6_img) > 0u && libimg_image_height(m6_img) > 0u);
        EXPECT_ERR(libimg_encode_bytes(strict_ctx, m6_img, "psd", &m6_enc, &m6_enc_len, &err),
                   LIBIMG_STATUS_UNSUPPORTED_FEATURE, &err);
        libimg_image_free(m6_img);

        CHECK(libimg_decode_bytes(strict_ctx, raw, raw_len, &m6_img, &err) == LIBIMG_STATUS_OK);
        CHECK(libimg_decode_bytes_as(strict_ctx, raw, raw_len, "raw", &m6_rt, &err) == LIBIMG_STATUS_OK);
        CHECK(libimg_image_len(m6_img) == libimg_image_len(m6_rt));
        CHECK(memcmp(libimg_image_data(m6_img), libimg_image_data(m6_rt), libimg_image_len(m6_img)) == 0);
        libimg_image_free(m6_rt);
        libimg_image_free(m6_img);

        free(ff);
        free(raw);
        free(psd);
        free(exp_orient);
        free(exp_icc);
        free(exp_srgb);
        free(gm_avif);
        free(exif);
        free(srgb_icc);
        free(p3_icc);
        free(p3_png);
    }

    /* 8b. Additive M9 multi-frame / multi-page sequence API. */
    {
        LibimgSequence *seq = NULL;
        LibimgSequence *seq_rt = NULL;
        LibimgSequence *seq_tmp = NULL;
        LibimgImage *img_flip = NULL;
        LibimgOp flip_op;
        LibimgSequenceInfo info;
        LibimgFrame in_frames[2];
        LibimgFrame out_frame;
        uint8_t *seq_bytes = NULL;
        size_t seq_len = 0;
        LibimgBudget tight_budget;
        LibimgContext *tight_ctx = NULL;

        /* NULL-safe accessors and free. */
        libimg_sequence_free(NULL);
        CHECK(libimg_sequence_width(NULL) == 0u);
        CHECK(libimg_sequence_height(NULL) == 0u);
        CHECK(libimg_sequence_loop_count(NULL) == 0u);
        CHECK(libimg_sequence_len(NULL) == 0u);

        memset(&flip_op, 0, sizeof(flip_op));
        flip_op.kind = LIBIMG_OP_FLIP;
        flip_op.params.flip.horizontal = 1u;
        CHECK(libimg_apply_ops(strict_ctx, img, &flip_op, 1u, &img_flip, &err) == LIBIMG_STATUS_OK);

        info.width = 16u;
        info.height = 12u;
        info.loop_count = 3u;

        memset(in_frames, 0, sizeof(in_frames));
        in_frames[0].image = img;
        in_frames[0].delay_ms = 40u;
        in_frames[0].disposal = LIBIMG_DISPOSAL_NONE;
        in_frames[0].blend = LIBIMG_BLEND_SOURCE;
        in_frames[1].image = img_flip;
        in_frames[1].delay_ms = 80u;
        in_frames[1].disposal = LIBIMG_DISPOSAL_BACKGROUND;
        in_frames[1].blend = LIBIMG_BLEND_OVER;

        /* libimg_sequence_new validation + mid-sequence error paths + stale out reset. */
        EXPECT_ERR(libimg_sequence_new(NULL, &info, in_frames, 2u, &seq_tmp, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_sequence_new(strict_ctx, NULL, in_frames, 2u, &seq_tmp, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_sequence_new(strict_ctx, &info, NULL, 2u, &seq_tmp, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_sequence_new(strict_ctx, &info, in_frames, 2u, NULL, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_sequence_new(strict_ctx, &info, in_frames, 0u, &seq_tmp, &err),
                   LIBIMG_STATUS_INVALID_ARG, &err);
        EXPECT_ERR(libimg_sequence_new(strict_ctx, &info, in_frames, SIZE_MAX, &seq_tmp, &err),
                   LIBIMG_STATUS_INVALID_ARG, &err);
        EXPECT_ERR(libimg_sequence_new(strict_ctx, &info, in_frames,
                                       (size_t)PTRDIFF_MAX / sizeof(LibimgFrame) + 1u,
                                       &seq_tmp, &err),
                   LIBIMG_STATUS_INVALID_ARG, &err);

        info.width = 0u;
        EXPECT_ERR(libimg_sequence_new(strict_ctx, &info, in_frames, 2u, &seq_tmp, &err),
                   LIBIMG_STATUS_INVALID_ARG, &err);
        info.width = 16u;

        in_frames[1].image = NULL;
        EXPECT_ERR(libimg_sequence_new(strict_ctx, &info, in_frames, 2u, &seq_tmp, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        CHECK(seq_tmp == NULL);
        in_frames[1].image = img_flip;

        in_frames[1].disposal = 99u;
        EXPECT_ERR(libimg_sequence_new(strict_ctx, &info, in_frames, 2u, &seq_tmp, &err),
                   LIBIMG_STATUS_INVALID_ARG, &err);
        CHECK(seq_tmp == NULL);
        in_frames[1].disposal = LIBIMG_DISPOSAL_BACKGROUND;

        in_frames[1].blend = 77u;
        EXPECT_ERR(libimg_sequence_new(strict_ctx, &info, in_frames, 2u, &seq_tmp, &err),
                   LIBIMG_STATUS_INVALID_ARG, &err);
        CHECK(seq_tmp == NULL);
        in_frames[1].blend = LIBIMG_BLEND_OVER;

        in_frames[1].reserved = 1u;
        EXPECT_ERR(libimg_sequence_new(strict_ctx, &info, in_frames, 2u, &seq_tmp, &err),
                   LIBIMG_STATUS_INVALID_ARG, &err);
        CHECK(seq_tmp == NULL);
        in_frames[1].reserved = 0u;

        /* max_frames and cumulative max_live_bytes enforcement. */
        tight_budget = libimg_budget_strict();
        tight_budget.max_frames = 1u;
        CHECK(libimg_context_new(&tight_budget, &tight_ctx, &err) == LIBIMG_STATUS_OK);
        EXPECT_ERR(libimg_sequence_new(tight_ctx, &info, in_frames, 2u, &seq_tmp, &err),
                   LIBIMG_STATUS_BUDGET_EXCEEDED, &err);
        CHECK(seq_tmp == NULL);
        /* Also verified before dereferencing past frames[0..2). */
        EXPECT_ERR(libimg_sequence_new(tight_ctx, &info, in_frames, 1000u, &seq_tmp, &err),
                   LIBIMG_STATUS_BUDGET_EXCEEDED, &err);
        libimg_context_free(tight_ctx);

        tight_budget = libimg_budget_strict();
        tight_budget.max_live_bytes = 16u * 12u * 4u + 16u; /* fits 1 frame, not 2 */
        CHECK(libimg_context_new(&tight_budget, &tight_ctx, &err) == LIBIMG_STATUS_OK);
        EXPECT_ERR(libimg_sequence_new(tight_ctx, &info, in_frames, 2u, &seq_tmp, &err),
                   LIBIMG_STATUS_BUDGET_EXCEEDED, &err);
        CHECK(seq_tmp == NULL);
        libimg_context_free(tight_ctx);

        /* Construct sequence and verify APNG round-trip (finite loop_count = 3). */
        CHECK(libimg_sequence_new(strict_ctx, &info, in_frames, 2u, &seq, &err) == LIBIMG_STATUS_OK);
        CHECK(seq != NULL && err == NULL);
        CHECK(libimg_sequence_width(seq) == 16u);
        CHECK(libimg_sequence_height(seq) == 12u);
        CHECK(libimg_sequence_loop_count(seq) == 3u);
        CHECK(libimg_sequence_len(seq) == 2u);

        /* Stale out_seq reset on error. */
        seq_tmp = seq;
        EXPECT_ERR(libimg_sequence_new(strict_ctx, &info, in_frames, 0u, &seq_tmp, &err),
                   LIBIMG_STATUS_INVALID_ARG, &err);
        CHECK(seq_tmp == NULL);

        /* libimg_sequence_frame validation + borrowed inspection. */
        out_frame.image = img;
        out_frame.delay_ms = 999u;
        EXPECT_ERR(libimg_sequence_frame(NULL, 0u, &out_frame, &err), LIBIMG_STATUS_NULL_ARG, &err);
        CHECK(out_frame.image == NULL && out_frame.delay_ms == 0u);
        EXPECT_ERR(libimg_sequence_frame(seq, 0u, NULL, &err), LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_sequence_frame(seq, 2u, &out_frame, &err), LIBIMG_STATUS_INVALID_ARG, &err);
        CHECK(out_frame.image == NULL);

        /* libimg_encode_frames validation. */
        seq_bytes = sample;
        seq_len = 555u;
        EXPECT_ERR(libimg_encode_frames(NULL, seq, "apng", &seq_bytes, &seq_len, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        CHECK(seq_bytes == NULL && seq_len == 0u);
        EXPECT_ERR(libimg_encode_frames(strict_ctx, NULL, "apng", &seq_bytes, &seq_len, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_encode_frames(strict_ctx, seq, NULL, &seq_bytes, &seq_len, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_encode_frames(strict_ctx, seq, "apng", NULL, &seq_len, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_encode_frames(strict_ctx, seq, "apng", &seq_bytes, NULL, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_encode_frames(strict_ctx, seq, bad_utf8, &seq_bytes, &seq_len, &err),
                   LIBIMG_STATUS_INVALID_UTF8, &err);
        EXPECT_ERR(libimg_encode_frames(strict_ctx, seq, "jpeg", &seq_bytes, &seq_len, &err),
                   LIBIMG_STATUS_UNSUPPORTED_FEATURE, &err);
        EXPECT_ERR(libimg_encode_frames(strict_ctx, seq, "nope", &seq_bytes, &seq_len, &err),
                   LIBIMG_STATUS_UNSUPPORTED_FEATURE, &err);

        /* APNG encode + decode_frames round-trip. */
        CHECK(libimg_encode_frames(strict_ctx, seq, "apng", &seq_bytes, &seq_len, &err) ==
              LIBIMG_STATUS_OK);
        CHECK(seq_bytes != NULL && seq_len > 0u && err == NULL);

        /* libimg_decode_frames validation. */
        seq_tmp = seq;
        EXPECT_ERR(libimg_decode_frames(NULL, seq_bytes, seq_len, &seq_tmp, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        CHECK(seq_tmp == NULL);
        EXPECT_ERR(libimg_decode_frames(strict_ctx, NULL, seq_len, &seq_tmp, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_decode_frames(strict_ctx, seq_bytes, 0u, &seq_tmp, &err),
                   LIBIMG_STATUS_INVALID_ARG, &err);
        EXPECT_ERR(libimg_decode_frames(strict_ctx, seq_bytes, (size_t)PTRDIFF_MAX + 1u,
                                        &seq_tmp, &err),
                   LIBIMG_STATUS_INVALID_ARG, &err);
        EXPECT_ERR(libimg_decode_frames(strict_ctx, seq_bytes, seq_len, NULL, &err),
                   LIBIMG_STATUS_NULL_ARG, &err);
        EXPECT_ERR(libimg_decode_frames(strict_ctx, bomb, bomb_len, &seq_tmp, &err),
                   LIBIMG_STATUS_BUDGET_EXCEEDED, &err);

        CHECK(libimg_decode_frames(strict_ctx, seq_bytes, seq_len, &seq_rt, &err) ==
              LIBIMG_STATUS_OK);
        CHECK(libimg_sequence_width(seq_rt) == 16u);
        CHECK(libimg_sequence_height(seq_rt) == 12u);
        CHECK(libimg_sequence_loop_count(seq_rt) == 3u);
        CHECK(libimg_sequence_len(seq_rt) == 2u);
        CHECK(libimg_sequence_frame(seq_rt, 0u, &out_frame, &err) == LIBIMG_STATUS_OK);
        CHECK(out_frame.image != NULL && out_frame.delay_ms == 40u && out_frame.reserved == 0u);
        CHECK(out_frame.disposal == LIBIMG_DISPOSAL_NONE && out_frame.blend == LIBIMG_BLEND_SOURCE);
        CHECK(libimg_image_len(out_frame.image) == libimg_image_len(img));
        CHECK(memcmp(libimg_image_data(out_frame.image), libimg_image_data(img),
                     libimg_image_len(img)) == 0);
        CHECK(libimg_sequence_frame(seq_rt, 1u, &out_frame, &err) == LIBIMG_STATUS_OK);
        CHECK(out_frame.delay_ms == 80u);
        CHECK(out_frame.disposal == LIBIMG_DISPOSAL_BACKGROUND &&
              out_frame.blend == LIBIMG_BLEND_OVER);
        CHECK(memcmp(libimg_image_data(out_frame.image), libimg_image_data(img_flip),
                     libimg_image_len(img_flip)) == 0);
        libimg_sequence_free(seq_rt);

        /* max_frames enforced on decode_frames as well. */
        tight_budget = libimg_budget_strict();
        tight_budget.max_frames = 1u;
        CHECK(libimg_context_new(&tight_budget, &tight_ctx, &err) == LIBIMG_STATUS_OK);
        EXPECT_ERR(libimg_decode_frames(tight_ctx, seq_bytes, seq_len, &seq_tmp, &err),
                   LIBIMG_STATUS_BUDGET_EXCEEDED, &err);
        libimg_context_free(tight_ctx);
        libimg_bytes_free(seq_bytes, seq_len);

        /* Multi-page TIFF encode + decode_frames round-trip. */
        CHECK(libimg_encode_frames(strict_ctx, seq, "tiff", &seq_bytes, &seq_len, &err) ==
              LIBIMG_STATUS_OK);
        CHECK(libimg_decode_frames(strict_ctx, seq_bytes, seq_len, &seq_rt, &err) ==
              LIBIMG_STATUS_OK);
        CHECK(libimg_sequence_len(seq_rt) == 2u);
        CHECK(libimg_sequence_frame(seq_rt, 1u, &out_frame, &err) == LIBIMG_STATUS_OK);
        CHECK(memcmp(libimg_image_data(out_frame.image), libimg_image_data(img_flip),
                     libimg_image_len(img_flip)) == 0);
        libimg_sequence_free(seq_rt);
        libimg_bytes_free(seq_bytes, seq_len);
        libimg_sequence_free(seq);

        /* Infinite loop_count sentinel (0) round-trip via GIF. */
        info.loop_count = LIBIMG_LOOP_INFINITE;
        in_frames[1].blend = LIBIMG_BLEND_SOURCE;
        CHECK(libimg_sequence_new(strict_ctx, &info, in_frames, 2u, &seq, &err) == LIBIMG_STATUS_OK);
        CHECK(libimg_sequence_loop_count(seq) == LIBIMG_LOOP_INFINITE);
        CHECK(libimg_encode_frames(strict_ctx, seq, "gif", &seq_bytes, &seq_len, &err) ==
              LIBIMG_STATUS_OK);
        CHECK(libimg_decode_frames(strict_ctx, seq_bytes, seq_len, &seq_rt, &err) ==
              LIBIMG_STATUS_OK);
        CHECK(libimg_sequence_len(seq_rt) == 2u);
        CHECK(libimg_sequence_loop_count(seq_rt) == LIBIMG_LOOP_INFINITE);
        libimg_sequence_free(seq_rt);
        libimg_bytes_free(seq_bytes, seq_len);
        libimg_sequence_free(seq);
        libimg_image_free(img_flip);
    }

    /* 9. Clean up all owned resources. */
    libimg_image_free(img);
    libimg_context_free(strict_ctx);
    libimg_context_free(def_ctx);
    free(expected_ops);
    free(bomb);
    free(sample);

    printf("C_API_SMOKE_OK\n");
    return 0;
}
