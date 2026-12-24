#![forbid(unsafe_code)]

//! Clean-room Bayer RAW unpacking, hot-loadable camera TOML profiles, DNG 1.4/1.7 read/write,
//! and Malvar-He-Cutler / bilinear demosaicing for `libimg`.

pub mod camera;
pub mod demosaic;
pub mod dng;
pub mod unpack;

pub use camera::{CameraProfile, CameraRegistry};
pub use demosaic::{
    DemosaicAlgorithm, DevelopParams, camera_wb_to_linear_srgb, demosaic_bayer, develop_raw,
    develop_raw_pixels,
};
pub use dng::{
    DngCompression, DngEndianness, DngImage, DngMetadata, DngWriteOptions, decode_dng,
    decode_dng_roi_source, decode_dng_source, encode_dng, encode_dng_simple, looks_like_dng,
    preflight_dng_source,
};
pub use unpack::{
    CfaChannel, RawMosaicBuffer, RawPackFormat, RawUnpackParams, bayer_channel_at,
    bayer_phase_index, pack_raw_bayer, shift_bayer_pattern, unpack_raw_bayer,
    validate_bayer_pattern,
};
