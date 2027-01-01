#![forbid(unsafe_code)]

//! Clean-room Bayer and 6×6 X-Trans RAW unpacking, hot-loadable camera TOML profiles,
//! DNG 1.4/1.7 read/write, DNG 1.3–1.6 `OpcodeList1/2/3` execution, dual-illuminant
//! DCP/LCP profiles, vendor camera RAW container decoders (`CR2`, `CR3`, `NEF`, `ARW`,
//! `ORF`, `RW2`, `RAF`), bilinear / Malvar-He-Cutler / RCD / X-Trans demosaicing,
//! and pure-image SmartRAW ISP stages for `libimg`.

pub mod burst;
pub mod camera;
pub mod dcp;
pub mod demosaic;
pub mod dng;
pub mod dng_opcodes;
pub mod formats;
pub mod smartraw;
pub mod unpack;
#[cfg(not(target_arch = "wasm32"))]
pub mod xmp;

pub use burst::{
    BurstFrame, BurstFrameF32, BurstMergeOptions, BurstMergeOutput, BurstMergeStats,
    MAX_BURST_ALIGN_RADIUS, MAX_BURST_BLOCK_SIZE, MAX_BURST_EV_ABS, MAX_BURST_FRAMES,
    merge_raw_burst, merge_raw_burst_f32,
};
pub use camera::{CameraProfile, CameraRegistry};
pub use dcp::{
    DCP_TIFF_MAGIC, DngCameraProfile, HsvLut, HsvLutEncoding, LensCorrectionProfile, MAX_DCP_BYTES,
    MAX_HSV_LUT_ENTRIES, MAX_TONE_CURVE_POINTS, ProfileToneCurve, ProfileToneCurveLut,
    ResolvedDcpTransform, TcaModel, cct_interpolation_weight, illuminant_cct_kelvin,
    xy_to_camera_neutral, xy_to_cct_kelvin,
};
pub use demosaic::{
    DemosaicAlgorithm, DevelopParams, apply_default_raw_tone_curve_rgba_f32_bytes,
    camera_wb_to_linear_srgb, demosaic_bayer, demosaic_bayer_with_simd, demosaic_cfa,
    demosaic_xtrans, demosaic_xtrans_with_bands, develop_raw, develop_raw_default,
    develop_raw_default_with_simd, develop_raw_pixels, develop_raw_pixels_with_simd,
    develop_raw_with_simd, normalize_mosaic_f32, normalize_mosaic_rect_f32_into,
};
pub use dng::{
    DngAnyImage, DngBandExecutors, DngCompression, DngEndianness, DngFloatMosaic, DngImage,
    DngLinearBuffer, DngLinearSamples, DngMetadata, DngPayload, DngSampleFormat, DngWriteOptions,
    MAX_MASKED_AREAS, decode_and_develop_dng, decode_and_develop_dng_default, decode_dng,
    decode_dng_any, decode_dng_any_source, decode_dng_any_source_with_bands,
    decode_dng_any_source_with_simd, decode_dng_any_with_simd, decode_dng_roi_source,
    decode_dng_source, decode_dng_source_with_bands, decode_dng_source_with_simd,
    decode_dng_with_simd, encode_dng, encode_dng_payload, encode_dng_simple,
    encode_dng_with_budget, looks_like_dng, preflight_dng_source,
};
pub use dng_opcodes::{
    DngOpcode, DngOpcodeLists, GainMapOpcode, MAX_GAIN_MAP_ENTRIES, MAX_MAP_POLY_DEGREE,
    MAX_MAP_TABLE_ENTRIES, MAX_OPCODE_LIST_BYTES, MAX_OPCODES_PER_LIST,
    MAX_SUPPORTED_OPCODE_VERSION, OpcodeAreaSpec, OpcodeEntry, OpcodeFlags, OpcodeImage,
    OpcodeList, OpcodePolicy, apply_opcode_list, apply_opcode_list_raw_u16,
    apply_opcode_list_rgba_f32, apply_opcode_list_with_simd, encode_opcode_list, parse_opcode_list,
    validate_opcode_list_header,
};
pub use formats::{
    CameraRawFormat, CameraRawImage, CameraRawMetadata, CameraRawPreflight, MAX_RAW_PREVIEWS,
    RawBandExecutor, RawBandTask, RawF32BandExecutor, RawF32BandTask, RawPreview,
    RawPreviewContainer, RawPreviewEntry, RawPreviewKind, RawPreviewSelection,
    SONY_DISPLAY_CURVE_LUT_LEN, arw_to_dng, arw_to_dng_with_options, cr2_to_dng,
    cr2_to_dng_with_options, cr3_to_dng, cr3_to_dng_with_options, decode_camera_raw,
    decode_camera_raw_roi_source, decode_camera_raw_source, decode_camera_raw_source_with_bands,
    decode_camera_raw_source_with_simd, decode_camera_raw_with_simd, decode_cr3_frame_source,
    erf_to_dng, erf_to_dng_with_options, extract_raw_preview, extract_raw_preview_entry,
    extract_raw_preview_with, has_non_tiff_camera_raw_magic, list_raw_previews,
    looks_like_camera_raw, may_be_camera_raw_prefix, mos_to_dng, mos_to_dng_with_options,
    mrw_to_dng, mrw_to_dng_with_options, nef_to_dng, nef_to_dng_with_options, orf_to_dng,
    orf_to_dng_with_options, pef_to_dng, pef_to_dng_with_options, preflight_camera_raw_prefix,
    preflight_camera_raw_source, raf_to_dng, raf_to_dng_with_options, raw_mosaic_to_dng,
    raw_to_dng_with_options, rw2_to_dng, rw2_to_dng_with_options, rwl_to_dng,
    rwl_to_dng_with_options, sniff_camera_raw, srw_to_dng, srw_to_dng_with_options,
    three_fr_to_dng, three_fr_to_dng_with_options,
};
pub use smartraw::{
    DefringeParams, HighlightRecoveryMode, HighlightRecoveryParams, HotPixelParams,
    RawDenoiseParams, RawToneMap, SmartRawOptions, SmartRawPreset, defringe_rgba_f32,
    denoise_cfa_plane, denoise_chroma_rgba_f32, denoise_rgba_f32, recover_highlights_rgba_f32,
    recover_highlights_rgba_f32_with_budget, suppress_hot_pixels_cfa,
};
pub use unpack::{
    CfaChannel, RawMosaicBuffer, RawPackFormat, RawUnpackParams, XTransPattern, bayer_channel_at,
    bayer_phase_index, pack_raw_bayer, shift_bayer_pattern, unpack_raw_bayer, unpack_raw_xtrans,
    validate_bayer_pattern, validate_cfa_pattern,
};
#[cfg(not(target_arch = "wasm32"))]
pub use xmp::{
    CrsMappingReport, MAX_CRS_CCT_KELVIN, MAX_CRS_TINT_ABS, MIN_CRS_CCT_KELVIN,
    apply_crs_to_develop_params, cct_tint_to_xy, crs_to_develop_params, develop_params_to_crs,
    xy_to_cct_tint,
};
#[cfg(not(target_arch = "wasm32"))]
pub mod color_match;
#[cfg(not(target_arch = "wasm32"))]
pub use color_match::{
    CalibrationIlluminant, ClarityStage, FittedSensorDcp, FittedStyleProfile, GrainStage,
    HalationStage, IlluminantCalibration, RawStyleApply, RawStylePair, STYLE_PROFILE_VERSION,
    SensorDcpOptions, SharpenStage, StyleApplyReport, StyleProfile, VignetteStage,
    develop_raw_with_style, develop_raw_with_style_with_simd, fit_sensor_dcp,
    fit_style_from_raw_pairs, fit_style_from_raw_pairs_with_simd, tone_curve_to_profile_tone_curve,
};
