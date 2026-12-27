use libimg_core::{
    CodecOrigin, ImgResult, OpDescriptor, OpParameterKind, OpParameterSchema, OpRegistry,
};

fn simple_op(
    id: &str,
    category: &str,
    description: &str,
    halo_radius: u32,
    is_fusible: bool,
    parameters: Vec<OpParameterSchema>,
) -> OpDescriptor {
    OpDescriptor {
        id: id.to_owned(),
        category: category.to_owned(),
        description: description.to_owned(),
        halo_radius,
        is_fusible,
        supports_sparse_mask: true,
        origin: CodecOrigin::Builtin,
        parameters,
    }
}

/// Register built-in pointwise, color, spatial, and compositing operators into [`OpRegistry`].
pub fn register_builtin_ops(registry: &mut OpRegistry) -> ImgResult<()> {
    let descriptors = [
        simple_op(
            "add",
            "point",
            "Add constant RGBA offset per channel",
            0,
            true,
            vec![],
        ),
        simple_op(
            "mul",
            "point",
            "Multiply RGBA channels by constant factor",
            0,
            true,
            vec![],
        ),
        simple_op(
            "fma",
            "point",
            "Per-channel fused multiply-add (mul * x + add)",
            0,
            true,
            vec![],
        ),
        simple_op(
            "exposure",
            "color",
            "Adjust exposure in photographic EV stops (2^ev)",
            0,
            true,
            vec![OpParameterSchema {
                name: "ev".to_owned(),
                description: "Exposure compensation in EV".to_owned(),
                required: true,
                kind: OpParameterKind::Float {
                    min: -20.0,
                    max: 20.0,
                    default: 0.0,
                },
            }],
        ),
        simple_op(
            "white_balance",
            "color",
            "Scale RGB channels for white balance",
            0,
            true,
            vec![],
        ),
        simple_op(
            "clamp",
            "pointwise",
            "Clamp pixel channels to [min, max]",
            0,
            true,
            vec![],
        ),
        simple_op(
            "gamma",
            "tone",
            "Apply per-channel gamma power curve",
            0,
            true,
            vec![],
        ),
        simple_op(
            "levels",
            "tone",
            "Remap input levels, gamma, and output levels",
            0,
            true,
            vec![],
        ),
        simple_op(
            "invert",
            "point",
            "Invert RGB channels (1 - x) preserving alpha",
            0,
            true,
            vec![],
        ),
        simple_op(
            "threshold",
            "point",
            "Per-channel step threshold against low/high outputs",
            0,
            true,
            vec![],
        ),
        simple_op(
            "lut_1d",
            "point",
            "Interpolated 1D lookup table over normalized RGB",
            0,
            true,
            vec![],
        ),
        simple_op(
            "color_matrix_3x3",
            "color",
            "Apply 3x3 linear RGB color matrix",
            0,
            true,
            vec![],
        ),
        simple_op(
            "color_matrix_4x4",
            "color",
            "Apply 4x4 RGBA color matrix",
            0,
            true,
            vec![],
        ),
        simple_op(
            "srgb_to_linear",
            "color",
            "Convert sRGB RGB channels to linear light",
            0,
            true,
            vec![],
        ),
        simple_op(
            "linear_to_srgb",
            "color",
            "Convert linear RGB channels to sRGB",
            0,
            true,
            vec![],
        ),
        simple_op(
            "rgb_to_luma",
            "color",
            "Convert RGB to Rec.709 relative luminance",
            0,
            true,
            vec![],
        ),
        simple_op(
            "premul",
            "color",
            "Premultiply RGB channels by alpha",
            0,
            true,
            vec![],
        ),
        simple_op(
            "unpremul",
            "color",
            "Zero-safe unpremultiply RGB channels by alpha",
            0,
            true,
            vec![],
        ),
        simple_op("swizzle", "color", "Permute RGBA channels", 0, true, vec![]),
        simple_op(
            "depth_convert",
            "color",
            "Quantize or convert pixel sample precision",
            0,
            true,
            vec![],
        ),
        simple_op(
            "dither",
            "color",
            "Deterministic spatial hash dither",
            0,
            true,
            vec![],
        ),
        simple_op(
            "tone_map",
            "color",
            "Scene-referred tone mapping (Reinhard, ACES, AgX, Filmic) with chroma preservation",
            0,
            true,
            vec![],
        ),
        simple_op(
            "mask_lerp",
            "compose",
            "Linear interpolation toward a target RGBA color",
            0,
            true,
            vec![],
        ),
        simple_op(
            "porter_duff_over",
            "compose",
            "Premultiplied Porter-Duff Over composite",
            0,
            false,
            vec![],
        ),
        simple_op(
            "porter_duff_in",
            "compose",
            "Premultiplied Porter-Duff In composite",
            0,
            false,
            vec![],
        ),
        simple_op(
            "porter_duff_out",
            "compose",
            "Premultiplied Porter-Duff Out composite",
            0,
            false,
            vec![],
        ),
        simple_op(
            "porter_duff_screen",
            "compose",
            "Premultiplied Porter-Duff Screen composite",
            0,
            false,
            vec![],
        ),
        simple_op(
            "porter_duff_multiply",
            "compose",
            "Premultiplied Porter-Duff Multiply composite",
            0,
            false,
            vec![],
        ),
        simple_op(
            "box_blur",
            "spatial",
            "Separable box blur with BorderMode",
            16,
            false,
            vec![OpParameterSchema {
                name: "radius".to_owned(),
                description: "Blur radius in pixels".to_owned(),
                required: true,
                kind: OpParameterKind::Int {
                    min: 0,
                    max: 512,
                    default: 1,
                },
            }],
        ),
        simple_op(
            "gaussian_blur",
            "stencil",
            "Masked separable Gaussian blur (ReadThrough or DomainRestricted)",
            16,
            false,
            vec![OpParameterSchema {
                name: "sigma".to_owned(),
                description: "Gaussian standard deviation in pixels".to_owned(),
                required: true,
                kind: OpParameterKind::Float {
                    min: 0.0,
                    max: 256.0,
                    default: 1.5,
                },
            }],
        ),
        simple_op(
            "sobel",
            "spatial",
            "3x3 Sobel gradient magnitude edge filter",
            1,
            false,
            vec![],
        ),
        simple_op(
            "convolve_3x3",
            "spatial",
            "Arbitrary 3x3 RGBA convolution kernel",
            1,
            false,
            vec![],
        ),
        simple_op(
            "flip",
            "spatial",
            "Horizontal and/or vertical image flip",
            0,
            false,
            vec![],
        ),
        simple_op(
            "rotate90",
            "spatial",
            "90-degree clockwise image rotation",
            0,
            false,
            vec![],
        ),
        simple_op(
            "crop",
            "spatial",
            "Rectangular image crop",
            0,
            false,
            vec![],
        ),
        simple_op(
            "bilinear_resize",
            "spatial",
            "Bilinear image resampling",
            1,
            false,
            vec![],
        ),
        simple_op(
            "bicubic_resize",
            "spatial",
            "Bicubic (Catmull-Rom) image resampling",
            2,
            false,
            vec![],
        ),
        simple_op(
            "lanczos3_resize",
            "spatial",
            "Lanczos-3 windowed-sinc image resampling",
            3,
            false,
            vec![],
        ),
    ];

    for desc in descriptors {
        registry.register(desc)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_all_builtin_ops_and_exports_json_schema() {
        let mut reg = OpRegistry::new();
        register_builtin_ops(&mut reg).unwrap();
        for id in [
            "exposure",
            "clamp",
            "gamma",
            "color_matrix_3x3",
            "gaussian_blur",
            "srgb_to_linear",
            "lut_1d",
            "sobel",
            "bilinear_resize",
            "porter_duff_over",
        ] {
            assert!(reg.get(id).is_some(), "missing op descriptor {id}");
        }
        let schema = reg.to_json_schema();
        assert!(schema["properties"]["exposure"].is_object());
    }
}
