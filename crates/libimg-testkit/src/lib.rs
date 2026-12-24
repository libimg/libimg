#![forbid(unsafe_code)]

//! Dev-only test utilities for `libimg` crates:
//! - [`generators`]: deterministic SplitMix64 PRNG, ramps, checkerboards, impulses, constant planes, odd/non-tile dims
//! - [`oracles`]: exact RGBA, RMSE/PSNR/max-abs assertions, differential `image` 0.25 & `zune-jpeg` 0.5 helpers
//! - [`fuzz`]: deterministic truncation, bit-flip, header-bomb builders, and budget abort assertions

pub mod containers;
pub mod fuzz;
pub mod generators;
pub mod oracles;

#[derive(Debug, thiserror::Error)]
pub enum TestkitError {
    #[error("dimension overflow or zero dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },
    #[error("differential image decode error: {0}")]
    ImageDecode(#[from] image::ImageError),
    #[error("zune-jpeg decode error: {0}")]
    ZuneJpeg(String),
}
