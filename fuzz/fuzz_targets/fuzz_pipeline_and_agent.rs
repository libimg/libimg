#![no_main]
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use arbitrary::{Arbitrary, Unstructured};
use libfuzzer_sys::{Corpus, fuzz_target};
use libimg::{ImgContext, Op};
use libimg_agent::{
    AgentContext, DAG_SCHEMA_VERSION, DagDocument, DagMaskSpec, DagNodeSpec, DagSinkSpec,
    DagSourceSpec, MAX_MCP_RESPONSE_BYTES, MaskRectSpec, dry_run_bytes, run_mcp_stdio,
};
use libimg_codec::DecodedImage;
use libimg_core::{DecodeCapabilities, ImageSpec, PixelFormat, ResourceBudget, SampleType};
use libimg_fuzz::{MAX_AGENT_FUZZ_INPUT_BYTES, assert_decoded_within_budget, pipeline_fuzz_budget};
use libimg_ir::mask::{AlphaPrecision, Mask, RectU32};
use libimg_ir::mask_ops::{from_rect, from_rects};
use libimg_ops::{BorderMode, SpatialOp};
use serde_json::{Map, Number, Value, json};
use tempfile::TempDir;

/// Minimal valid 4x4 RGB8 P6 PPM (11-byte header + 48 pixel bytes).
const TINY_PPM_A: &[u8] = b"P6\n4 4\n255\n\
\x00\x10\x20\x30\x40\x50\x60\x70\x80\x90\xa0\xb0\
\xc0\xd0\xe0\xf0\xff\x00\x11\x22\x33\x44\x55\x66\
\x77\x88\x99\xaa\xbb\xcc\xdd\xee\xff\x05\x0a\x0f\
\x1f\x2f\x3f\x4f\x5f\x6f\x7f\x8f\x9f\xaf\xbf\xcf";

/// Second minimal valid 4x4 RGB8 P6 PPM for `diff` calls.
const TINY_PPM_B: &[u8] = b"P6\n4 4\n255\n\
\x01\x10\x20\x30\x40\x50\x60\x70\x80\x90\xa0\xb0\
\xc0\xd0\xe0\xf0\xfe\x00\x11\x22\x33\x44\x55\x66\
\x77\x88\x99\xaa\xbb\xcc\xdd\xee\xff\x05\x0a\x0f\
\x1f\x2f\x3f\x4f\x5f\x6f\x7f\x8f\x9f\xaf\xbf\x00";

/// Allowlist of MCP tools guaranteed to perform zero filesystem access.
const PATH_FREE_TOOLS: &[&str] = &["ops"];
/// MCP tools whose filesystem-path arguments are covered by [`scrub_mcp_paths`].
/// Any other `tools/call` has its `arguments` cleared fail-closed;
/// `crates/libimg-agent/tests/fuzz_mcp_regressions.rs` checks `tools/list` parity.
const KNOWN_PATH_TAKING_TOOLS: &[&str] = &[
    "probe",
    "plan",
    "run",
    "convert",
    "preview",
    "diff",
    "fit_style",
    "apply_style",
    "geometry",
];

const DAG_OPS: &[&str] = &[
    "add",
    "mul",
    "fma",
    "clamp",
    "gamma",
    "levels",
    "exposure",
    "white_balance",
    "color_matrix_3x3",
    "color_matrix_4x4",
    "invert",
    "threshold",
    "lut_1d",
    "srgb_to_linear",
    "linear_to_srgb",
    "rgb_to_luma",
    "premul",
    "unpremul",
    "swizzle",
    "depth_convert",
    "dither",
    "mask_lerp",
    "gaussian_blur",
    "box_blur",
    "sobel",
    "convolve_3x3",
    "flip",
    "rotate90",
    "crop",
    "bilinear_resize",
    "porter_duff_over",
    "porter_duff_in",
    "porter_duff_out",
    "porter_duff_screen",
    "porter_duff_multiply",
    "geometry",
    "apply_style",
    "unknown_op",
];

const FAST_FORMATS: &[&str] = &[
    "png", "pnm", "qoi", "bmp", "tga", "hdr", "ico", "tiff", "webp", "exr", "gif", "jpeg", "dng",
    "raw", "bogus",
];

struct SharedContexts {
    budget: ResourceBudget,
    img: ImgContext,
    agent: AgentContext,
}

fn contexts() -> &'static SharedContexts {
    static CTXS: OnceLock<SharedContexts> = OnceLock::new();
    CTXS.get_or_init(|| {
        let budget = pipeline_fuzz_budget();
        let img = ImgContext::new(budget.clone()).expect("valid pipeline fuzz budget");
        let agent = AgentContext::new(budget.clone()).expect("valid agent fuzz budget");
        SharedContexts { budget, img, agent }
    })
}

fn arb_f32(u: &mut Unstructured<'_>) -> arbitrary::Result<f32> {
    let tag: u8 = u.arbitrary()?;
    Ok(match tag % 16 {
        0 => 0.0,
        1 => -0.0,
        2 => 1.0,
        3 => -1.0,
        4 => 0.5,
        5 => f32::NAN,
        6 => f32::INFINITY,
        7 => f32::NEG_INFINITY,
        8 => f32::MIN_POSITIVE,
        9 => f32::from_bits(1), // smallest positive subnormal
        10 => f32::MAX,
        11 => f32::MIN,
        12 | 13 => f32::from(u.arbitrary::<i16>()?) / 1000.0,
        _ => f32::from_bits(u.arbitrary::<u32>()?),
    })
}

fn arb_f32_3(u: &mut Unstructured<'_>) -> arbitrary::Result<[f32; 3]> {
    Ok([arb_f32(u)?, arb_f32(u)?, arb_f32(u)?])
}

fn arb_f32_4(u: &mut Unstructured<'_>) -> arbitrary::Result<[f32; 4]> {
    Ok([arb_f32(u)?, arb_f32(u)?, arb_f32(u)?, arb_f32(u)?])
}

fn arb_border(u: &mut Unstructured<'_>) -> arbitrary::Result<BorderMode> {
    Ok(match u.arbitrary::<u8>()? % 3 {
        0 => BorderMode::Clamp,
        1 => BorderMode::Zero,
        _ => BorderMode::Reflect,
    })
}

fn arb_sample_type(u: &mut Unstructured<'_>) -> arbitrary::Result<SampleType> {
    Ok(match u.arbitrary::<u8>()? % 4 {
        0 => SampleType::U8,
        1 => SampleType::U16,
        2 => SampleType::F16,
        _ => SampleType::F32,
    })
}

fn arb_pixel_format(u: &mut Unstructured<'_>) -> arbitrary::Result<PixelFormat> {
    Ok(match u.arbitrary::<u8>()? % 7 {
        0 => PixelFormat::GRAY8,
        1 => PixelFormat::GRAY16,
        2 => PixelFormat::RGB8,
        3 => PixelFormat::RGBA8,
        4 => PixelFormat::RGBA16,
        5 => PixelFormat::RGBA_F16,
        _ => PixelFormat::RGBA_F32,
    })
}

fn arb_dim(u: &mut Unstructured<'_>) -> arbitrary::Result<u32> {
    let tag: u8 = u.arbitrary()?;
    Ok(match tag % 8 {
        0 => 0,
        1 => 1,
        2 => u32::MAX,
        3 => 4096,
        4 => 129,
        _ => u32::from(u.arbitrary::<u8>()? % 48) + 1,
    })
}

fn arb_radius(u: &mut Unstructured<'_>) -> arbitrary::Result<u32> {
    let tag: u8 = u.arbitrary()?;
    Ok(match tag % 8 {
        0 => 0,
        1 => 513,
        2 => u32::MAX,
        3 => 512,
        _ => u32::from(u.arbitrary::<u8>()? % 8) + 1,
    })
}

#[derive(Debug)]
enum FuzzStep {
    Op(Op),
    Spatial(SpatialOp),
    Border(BorderMode),
    Exposure(f32),
    Gamma(f32),
    Levels(f32, f32, f32, f32, f32),
    Threshold(f32),
    Clamp(f32, f32),
    BoxBlur(u32),
    GaussianBlur(f32),
    Crop(u32, u32, u32, u32),
    Resize(u32, u32),
    Flip(bool, bool),
    Rotate90(u32),
    Sobel,
}

impl<'a> Arbitrary<'a> for FuzzStep {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let tag: u8 = u.arbitrary()?;
        Ok(match tag % 42 {
            0 => Self::Op(Op::Add {
                value: arb_f32_4(u)?,
            }),
            1 => Self::Op(Op::Mul {
                value: arb_f32_4(u)?,
            }),
            2 => Self::Op(Op::Fma {
                mul: arb_f32_4(u)?,
                add: arb_f32_4(u)?,
            }),
            3 => Self::Op(Op::Clamp {
                min: arb_f32_4(u)?,
                max: arb_f32_4(u)?,
            }),
            4 => Self::Op(Op::Gamma {
                gamma: arb_f32_4(u)?,
            }),
            5 => Self::Op(Op::Levels {
                in_min: arb_f32_4(u)?,
                in_max: arb_f32_4(u)?,
                gamma: arb_f32_4(u)?,
                out_min: arb_f32_4(u)?,
                out_max: arb_f32_4(u)?,
            }),
            6 => Self::Op(Op::Exposure { ev: arb_f32(u)? }),
            7 => Self::Op(Op::WhiteBalance {
                scales: arb_f32_3(u)?,
            }),
            8 => Self::Op(Op::ColorMatrix3x3 {
                matrix: [arb_f32_3(u)?, arb_f32_3(u)?, arb_f32_3(u)?],
            }),
            9 => Self::Op(Op::ColorMatrix4x4 {
                matrix: [arb_f32_4(u)?, arb_f32_4(u)?, arb_f32_4(u)?, arb_f32_4(u)?],
            }),
            10 => Self::Op(Op::Invert),
            11 => Self::Op(Op::Threshold {
                threshold: arb_f32_4(u)?,
                low: arb_f32_4(u)?,
                high: arb_f32_4(u)?,
                preserve_alpha: u.arbitrary()?,
            }),
            12 => {
                let len = (u.arbitrary::<u8>()? % 33) as usize;
                let mut table = Vec::with_capacity(len);
                for _ in 0..len {
                    table.push(arb_f32(u)?);
                }
                Self::Op(Op::Lut1D { table })
            }
            13 => Self::Op(Op::SrgbToLinear),
            14 => Self::Op(Op::LinearToSrgb),
            15 => Self::Op(Op::RgbToLuma),
            16 => Self::Op(Op::Premul),
            17 => Self::Op(Op::Unpremul),
            18 => Self::Op(Op::Swizzle {
                order: [
                    u.arbitrary()?,
                    u.arbitrary()?,
                    u.arbitrary()?,
                    u.arbitrary()?,
                ],
            }),
            19 => Self::Op(Op::DepthConvert {
                from: arb_sample_type(u)?,
                to: arb_sample_type(u)?,
            }),
            20 => Self::Op(Op::Dither {
                levels: u.arbitrary()?,
                seed: u.arbitrary()?,
            }),
            21 => Self::Op(Op::MaskLerp {
                target: arb_f32_4(u)?,
                amount: arb_f32(u)?,
            }),
            22 => Self::Spatial(SpatialOp::BoxBlur {
                radius: arb_radius(u)?,
                border: arb_border(u)?,
            }),
            23 => Self::Spatial(SpatialOp::SeparableGaussian {
                sigma: arb_f32(u)?,
                border: arb_border(u)?,
            }),
            24 => Self::Spatial(SpatialOp::Sobel {
                border: arb_border(u)?,
            }),
            25 => Self::Spatial(SpatialOp::Convolve3x3 {
                kernel: [arb_f32_3(u)?, arb_f32_3(u)?, arb_f32_3(u)?],
                border: arb_border(u)?,
            }),
            26 => Self::Spatial(SpatialOp::Flip {
                horizontal: u.arbitrary()?,
                vertical: u.arbitrary()?,
            }),
            27 => Self::Spatial(SpatialOp::Rotate90 {
                quarter_turns: u.arbitrary()?,
            }),
            28 => Self::Spatial(SpatialOp::Crop {
                x: arb_dim(u)?,
                y: arb_dim(u)?,
                width: arb_dim(u)?,
                height: arb_dim(u)?,
            }),
            29 => Self::Spatial(SpatialOp::BilinearResize {
                dst_width: arb_dim(u)?,
                dst_height: arb_dim(u)?,
                border: arb_border(u)?,
            }),
            30 => Self::Border(arb_border(u)?),
            31 => Self::Exposure(arb_f32(u)?),
            32 => Self::Gamma(arb_f32(u)?),
            33 => Self::Levels(
                arb_f32(u)?,
                arb_f32(u)?,
                arb_f32(u)?,
                arb_f32(u)?,
                arb_f32(u)?,
            ),
            34 => Self::Threshold(arb_f32(u)?),
            35 => Self::Clamp(arb_f32(u)?, arb_f32(u)?),
            36 => Self::BoxBlur(arb_radius(u)?),
            37 => Self::GaussianBlur(arb_f32(u)?),
            38 => Self::Crop(arb_dim(u)?, arb_dim(u)?, arb_dim(u)?, arb_dim(u)?),
            39 => Self::Resize(arb_dim(u)?, arb_dim(u)?),
            40 => Self::Flip(u.arbitrary()?, u.arbitrary()?),
            _ => {
                if u.arbitrary::<bool>()? {
                    Self::Rotate90(u.arbitrary()?)
                } else {
                    Self::Sobel
                }
            }
        })
    }
}

#[derive(Debug)]
enum FuzzMask {
    None,
    Empty {
        mismatch: bool,
        u16_prec: bool,
    },
    Full {
        mismatch: bool,
        u16_prec: bool,
    },
    Rect {
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        u16_prec: bool,
    },
    Rects {
        rects: Vec<(u32, u32, u32, u32)>,
        u16_prec: bool,
    },
}

impl<'a> Arbitrary<'a> for FuzzMask {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        Ok(match u.arbitrary::<u8>()? % 5 {
            0 => Self::None,
            1 => Self::Empty {
                mismatch: u.arbitrary()?,
                u16_prec: u.arbitrary()?,
            },
            2 => Self::Full {
                mismatch: u.arbitrary()?,
                u16_prec: u.arbitrary()?,
            },
            3 => Self::Rect {
                x: arb_dim(u)?,
                y: arb_dim(u)?,
                w: arb_dim(u)?,
                h: arb_dim(u)?,
                u16_prec: u.arbitrary()?,
            },
            _ => {
                let n = (u.arbitrary::<u8>()? % 4) as usize;
                let mut rects = Vec::with_capacity(n);
                for _ in 0..n {
                    rects.push((arb_dim(u)?, arb_dim(u)?, arb_dim(u)?, arb_dim(u)?));
                }
                Self::Rects {
                    rects,
                    u16_prec: u.arbitrary()?,
                }
            }
        })
    }
}

impl FuzzMask {
    fn build(&self, w: u32, h: u32, budget: &ResourceBudget) -> Option<Mask> {
        let prec = |b: bool| {
            if b {
                AlphaPrecision::U16
            } else {
                AlphaPrecision::U8
            }
        };
        match self {
            Self::None => None,
            Self::Empty { mismatch, u16_prec } => {
                let dims = if *mismatch { (w + 1, h) } else { (w, h) };
                Mask::new_empty(dims, prec(*u16_prec), budget).ok()
            }
            Self::Full { mismatch, u16_prec } => {
                let dims = if *mismatch { (w, h + 1) } else { (w, h) };
                Mask::new_full(dims, prec(*u16_prec), budget).ok()
            }
            Self::Rect {
                x,
                y,
                w: rw,
                h: rh,
                u16_prec,
            } => {
                let rect = RectU32::new(*x, *y, *rw, *rh).ok()?;
                from_rect((w, h), rect, prec(*u16_prec), budget).ok()
            }
            Self::Rects { rects, u16_prec } => {
                let built: Vec<RectU32> = rects
                    .iter()
                    .filter_map(|&(x, y, rw, rh)| RectU32::new(x, y, rw, rh).ok())
                    .collect();
                from_rects((w, h), &built, prec(*u16_prec), budget).ok()
            }
        }
    }
}

#[derive(Debug)]
struct FuzzPipeline<'a> {
    width: u32,
    height: u32,
    format: PixelFormat,
    mask: FuzzMask,
    steps: Vec<FuzzStep>,
    pixel_seed: &'a [u8],
}

impl<'a> Arbitrary<'a> for FuzzPipeline<'a> {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        // Keep width/height in 1..=24 (plus occasional 65 to cross the 64x64 canonical tile edge).
        let pick_edge = |u: &mut Unstructured<'_>| -> arbitrary::Result<u32> {
            let b: u8 = u.arbitrary()?;
            Ok(if b == 255 { 65 } else { u32::from(b % 24) + 1 })
        };
        let width = pick_edge(u)?;
        let height = pick_edge(u)?;
        let format = arb_pixel_format(u)?;
        let mask = FuzzMask::arbitrary(u)?;
        let count = (u.arbitrary::<u8>()? % 10) as usize;
        let mut steps = Vec::with_capacity(count);
        for _ in 0..count {
            if u.is_empty() {
                break;
            }
            steps.push(FuzzStep::arbitrary(u)?);
        }
        let pixel_seed = u.bytes(u.len().min(512))?;
        Ok(Self {
            width,
            height,
            format,
            mask,
            steps,
            pixel_seed,
        })
    }
}

fn arb_json_num(u: &mut Unstructured<'_>) -> arbitrary::Result<Value> {
    let tag: u8 = u.arbitrary()?;
    Ok(match tag % 6 {
        0 => Value::from(u.arbitrary::<i64>()?),
        1 => Value::from(u.arbitrary::<u64>()?),
        2 => Value::from(0),
        3 => Value::from(1),
        4 => {
            let v = f64::from(u.arbitrary::<i16>()?) / 100.0;
            Number::from_f64(v).map_or(Value::Null, Value::Number)
        }
        _ => {
            let v = f64::from_bits(u.arbitrary::<u64>()?);
            Number::from_f64(v).map_or(Value::Null, Value::Number)
        }
    })
}

fn arb_dag_mask(u: &mut Unstructured<'_>, depth: usize) -> arbitrary::Result<DagMaskSpec> {
    if depth >= 6 || u.is_empty() {
        return Ok(if u.arbitrary::<bool>().unwrap_or(false) {
            DagMaskSpec::Full
        } else {
            DagMaskSpec::Empty
        });
    }
    Ok(match u.arbitrary::<u8>()? % 10 {
        0 => DagMaskSpec::Full,
        1 => DagMaskSpec::Empty,
        2 => DagMaskSpec::Rect {
            x: arb_dim(u)?,
            y: arb_dim(u)?,
            width: arb_dim(u)?,
            height: arb_dim(u)?,
        },
        3 => {
            let n = (u.arbitrary::<u8>()? % 3) as usize;
            let mut rects = Vec::with_capacity(n);
            for _ in 0..n {
                rects.push(MaskRectSpec {
                    x: arb_dim(u)?,
                    y: arb_dim(u)?,
                    width: arb_dim(u)?,
                    height: arb_dim(u)?,
                });
            }
            DagMaskSpec::Rects { rects }
        }
        4 => DagMaskSpec::Union {
            lhs: Box::new(arb_dag_mask(u, depth + 1)?),
            rhs: Box::new(arb_dag_mask(u, depth + 1)?),
        },
        5 => DagMaskSpec::Intersect {
            lhs: Box::new(arb_dag_mask(u, depth + 1)?),
            rhs: Box::new(arb_dag_mask(u, depth + 1)?),
        },
        6 => DagMaskSpec::Difference {
            lhs: Box::new(arb_dag_mask(u, depth + 1)?),
            rhs: Box::new(arb_dag_mask(u, depth + 1)?),
        },
        7 => DagMaskSpec::Invert {
            inner: Box::new(arb_dag_mask(u, depth + 1)?),
        },
        8 => {
            let radius = arb_radius(u)?;
            let inner = Box::new(arb_dag_mask(u, depth + 1)?);
            if u.arbitrary::<bool>()? {
                DagMaskSpec::Dilate { inner, radius }
            } else {
                DagMaskSpec::Erode { inner, radius }
            }
        }
        _ => DagMaskSpec::FeatherGaussian {
            inner: Box::new(arb_dag_mask(u, depth + 1)?),
            sigma: arb_f32(u)?,
        },
    })
}

fn arb_dag_params(
    op: &str,
    u: &mut Unstructured<'_>,
) -> arbitrary::Result<BTreeMap<String, Value>> {
    let mut p = BTreeMap::new();
    match op {
        "exposure" => {
            p.insert("ev".to_owned(), arb_json_num(u)?);
        }
        "gamma" => {
            p.insert("gamma".to_owned(), arb_json_num(u)?);
        }
        "add" | "mul" => {
            p.insert(
                "value".to_owned(),
                json!([
                    arb_json_num(u)?,
                    arb_json_num(u)?,
                    arb_json_num(u)?,
                    arb_json_num(u)?
                ]),
            );
        }
        "clamp" => {
            p.insert("min".to_owned(), arb_json_num(u)?);
            p.insert("max".to_owned(), arb_json_num(u)?);
        }
        "box_blur" => {
            p.insert("radius".to_owned(), Value::from(arb_radius(u)?));
        }
        "gaussian_blur" => {
            p.insert("sigma".to_owned(), arb_json_num(u)?);
        }
        "crop" => {
            p.insert("x".to_owned(), Value::from(arb_dim(u)?));
            p.insert("y".to_owned(), Value::from(arb_dim(u)?));
            p.insert("width".to_owned(), Value::from(arb_dim(u)?));
            p.insert("height".to_owned(), Value::from(arb_dim(u)?));
        }
        "bilinear_resize" => {
            p.insert("dst_width".to_owned(), Value::from(arb_dim(u)?));
            p.insert("dst_height".to_owned(), Value::from(arb_dim(u)?));
        }
        "porter_duff_over"
        | "porter_duff_in"
        | "porter_duff_out"
        | "porter_duff_screen"
        | "porter_duff_multiply" => {
            if u.arbitrary::<bool>().unwrap_or(false) {
                p.insert("coverage".to_owned(), arb_json_num(u)?);
            }
        }
        "flip" => {
            p.insert("horizontal".to_owned(), Value::from(u.arbitrary::<bool>()?));
            p.insert("vertical".to_owned(), Value::from(u.arbitrary::<bool>()?));
        }
        "rotate90" => {
            p.insert(
                "quarter_turns".to_owned(),
                Value::from(u.arbitrary::<u32>()?),
            );
        }
        "dither" => {
            p.insert("levels".to_owned(), Value::from(u.arbitrary::<u16>()?));
            p.insert("seed".to_owned(), Value::from(u.arbitrary::<u64>()?));
        }
        "swizzle" => {
            p.insert(
                "order".to_owned(),
                json!([
                    u.arbitrary::<u8>()? % 6,
                    u.arbitrary::<u8>()? % 6,
                    u.arbitrary::<u8>()? % 6,
                    u.arbitrary::<u8>()? % 6
                ]),
            );
        }
        "lut_1d" => {
            let n = (u.arbitrary::<u8>()? % 8) as usize;
            let mut vals = Vec::with_capacity(n);
            for _ in 0..n {
                vals.push(arb_json_num(u)?);
            }
            p.insert("table".to_owned(), Value::Array(vals));
        }
        "geometry" => {
            if u.arbitrary::<bool>().unwrap_or(false) {
                p.insert("rotate_deg".to_owned(), arb_json_num(u)?);
            }
            if u.arbitrary::<bool>().unwrap_or(false) {
                p.insert("scale".to_owned(), arb_json_num(u)?);
            }
            if u.arbitrary::<bool>().unwrap_or(false) {
                p.insert("keystone_v".to_owned(), arb_json_num(u)?);
            }
            if u.arbitrary::<bool>().unwrap_or(false) {
                p.insert("auto_crop".to_owned(), Value::from(u.arbitrary::<bool>()?));
            }
            if u.arbitrary::<bool>().unwrap_or(false) {
                let s = match u.arbitrary::<u8>()? % 4 {
                    0 => "4:5",
                    1 => "1:1",
                    2 => "0:5",
                    _ => "",
                };
                p.insert("aspect".to_owned(), Value::from(s));
            }
        }
        "apply_style" => {
            if u.arbitrary::<bool>().unwrap_or(false) {
                p.insert("ev".to_owned(), arb_json_num(u)?);
            }
            if u.arbitrary::<bool>().unwrap_or(false) {
                p.insert("vignette".to_owned(), arb_json_num(u)?);
            }
            if u.arbitrary::<bool>().unwrap_or(false) {
                p.insert("clarity".to_owned(), arb_json_num(u)?);
            }
            if u.arbitrary::<bool>().unwrap_or(false) {
                p.insert("grain".to_owned(), arb_json_num(u)?);
            }
            if u.arbitrary::<bool>().unwrap_or(false) {
                p.insert("grain_seed".to_owned(), Value::from(u.arbitrary::<u64>()?));
            }
        }
        _ => {
            if u.arbitrary::<bool>().unwrap_or(false) {
                p.insert("extra".to_owned(), arb_json_num(u)?);
            }
        }
    }
    Ok(p)
}

#[derive(Debug)]
struct FuzzDag {
    doc: DagDocument,
    with_input_bytes: bool,
}

impl<'a> Arbitrary<'a> for FuzzDag {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let version = if u.arbitrary::<u8>()? % 8 == 0 {
            "libimg.dag@v999".to_owned()
        } else {
            DAG_SCHEMA_VERSION.to_owned()
        };
        let source = if u.arbitrary::<bool>()? {
            Some(DagSourceSpec {
                path: None,
                format: u.arbitrary::<bool>()?.then(|| {
                    FAST_FORMATS[u.arbitrary::<usize>().unwrap_or(0) % FAST_FORMATS.len()]
                        .to_owned()
                }),
                width: u.arbitrary::<bool>()?.then(|| arb_dim(u).unwrap_or(4)),
                height: u.arbitrary::<bool>()?.then(|| arb_dim(u).unwrap_or(4)),
                camera_profile: u
                    .arbitrary::<bool>()?
                    .then(|| "synthetic_apsc_14bit".to_owned()),
            })
        } else {
            None
        };
        let mask = if u.arbitrary::<bool>()? {
            Some(arb_dag_mask(u, 0)?)
        } else {
            None
        };
        let sink = if u.arbitrary::<bool>()? {
            Some(DagSinkSpec {
                path: None,
                format: Some(FAST_FORMATS[u.arbitrary::<usize>()? % FAST_FORMATS.len()].to_owned()),
            })
        } else {
            None
        };
        let n_nodes = (u.arbitrary::<u8>()? % 8) as usize;
        let mut nodes = Vec::with_capacity(n_nodes);
        for i in 0..n_nodes {
            if u.is_empty() {
                break;
            }
            let id_mode: u8 = u.arbitrary()?;
            let id = match id_mode % 10 {
                0 => String::new(),
                1 => "n0".to_owned(), // intentional duplicate ID
                2 => "source".to_owned(),
                _ => format!("n{i}"),
            };
            let n_in = (u.arbitrary::<u8>()? % 3) as usize;
            let mut inputs = Vec::with_capacity(n_in);
            for _ in 0..n_in {
                let target: u8 = u.arbitrary()?;
                inputs.push(match target % 4 {
                    0 => "source".to_owned(),
                    1 if i > 0 => format!("n{}", i - 1),
                    2 => format!("n{}", target as usize % n_nodes.max(1)), // potential cycle
                    _ => "missing".to_owned(),
                });
            }
            let op = DAG_OPS[u.arbitrary::<usize>()? % DAG_OPS.len()];
            let params = arb_dag_params(op, u)?;
            nodes.push(DagNodeSpec {
                id,
                inputs,
                op: op.to_owned(),
                params,
            });
        }
        let with_input_bytes = u.arbitrary().unwrap_or(false);
        Ok(Self {
            doc: DagDocument {
                version,
                name: None,
                source,
                mask,
                sink,
                nodes,
                sinks: Vec::new(),
                srcset: None,
            },
            with_input_bytes,
        })
    }
}

#[derive(Debug)]
struct FuzzMcpCall {
    jsonrpc_mode: u8,
    id_mode: u8,
    method_mode: u8,
    path_a: u8,
    path_b: u8,
    fmt_idx: u8,
    max_edge: u32,
    inline_b64: bool,
    abs_tol: f32,
    budget_override: [Option<u32>; 5],
    dag: Option<FuzzDag>,
}

impl<'a> Arbitrary<'a> for FuzzMcpCall {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let jsonrpc_mode = u.arbitrary()?;
        let id_mode = u.arbitrary()?;
        let method_mode = u.arbitrary()?;
        let path_a = u.arbitrary()?;
        let path_b = u.arbitrary()?;
        let fmt_idx = u.arbitrary()?;
        let max_edge = u.arbitrary()?;
        let inline_b64 = u.arbitrary()?;
        let abs_tol = arb_f32(u)?;
        let budget_override = [
            u.arbitrary()?,
            u.arbitrary()?,
            u.arbitrary()?,
            u.arbitrary()?,
            u.arbitrary()?,
        ];
        let dag = if matches!(method_mode % 13, 6 | 7) {
            Some(FuzzDag::arbitrary(u)?)
        } else {
            None
        };
        Ok(Self {
            jsonrpc_mode,
            id_mode,
            method_mode,
            path_a,
            path_b,
            fmt_idx,
            max_edge,
            inline_b64,
            abs_tol,
            budget_override,
            dag,
        })
    }
}

#[derive(Debug)]
enum FuzzPipelineOrAgent<'a> {
    Pipeline(FuzzPipeline<'a>),
    RawDag(&'a [u8]),
    StructuredDag(FuzzDag),
    StructuredMcp(FuzzMcpCall),
    RawMcp(&'a [u8]),
}

impl<'a> Arbitrary<'a> for FuzzPipelineOrAgent<'a> {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let tag: u8 = u.arbitrary()?;
        match tag % 5 {
            0 => Ok(Self::Pipeline(FuzzPipeline::arbitrary(u)?)),
            1 => Ok(Self::RawDag(u.arbitrary()?)),
            2 => Ok(Self::StructuredDag(FuzzDag::arbitrary(u)?)),
            3 => Ok(Self::StructuredMcp(FuzzMcpCall::arbitrary(u)?)),
            _ => Ok(Self::RawMcp(u.arbitrary()?)),
        }
    }

    fn arbitrary_take_rest(mut u: Unstructured<'a>) -> arbitrary::Result<Self> {
        let tag: u8 = u.arbitrary()?;
        match tag % 5 {
            0 => Ok(Self::Pipeline(FuzzPipeline::arbitrary(&mut u)?)),
            1 => Ok(Self::RawDag(u.take_rest())),
            2 => Ok(Self::StructuredDag(FuzzDag::arbitrary(&mut u)?)),
            3 => Ok(Self::StructuredMcp(FuzzMcpCall::arbitrary(&mut u)?)),
            _ => Ok(Self::RawMcp(u.take_rest())),
        }
    }

    fn size_hint(_depth: usize) -> (usize, Option<usize>) {
        (1, None)
    }
}

struct McpSandbox {
    _dir: TempDir,
    sample_a: PathBuf,
    sample_b: PathBuf,
    corrupt: PathBuf,
    missing: PathBuf,
    out_ppm: PathBuf,
    out_png: PathBuf,
    out_cube: PathBuf,
}

impl McpSandbox {
    fn create() -> Option<Self> {
        let dir = tempfile::tempdir().ok()?;
        let sample_a = dir.path().join("sample_a.ppm");
        let sample_b = dir.path().join("sample_b.ppm");
        let corrupt = dir.path().join("corrupt.bin");
        let missing = dir.path().join("missing.png");
        let out_ppm = dir.path().join("out.ppm");
        let out_png = dir.path().join("out.png");
        let out_cube = dir.path().join("out.cube");
        std::fs::write(&sample_a, TINY_PPM_A).ok()?;
        std::fs::write(&sample_b, TINY_PPM_B).ok()?;
        std::fs::write(&corrupt, b"\x89PNG\r\n\x1a\nBAD").ok()?;
        Some(Self {
            _dir: dir,
            sample_a,
            sample_b,
            corrupt,
            missing,
            out_ppm,
            out_png,
            out_cube,
        })
    }

    fn pick_input(&self, sel: u8) -> &Path {
        match sel % 4 {
            0 => &self.sample_a,
            1 => &self.sample_b,
            2 => &self.corrupt,
            _ => &self.missing,
        }
    }

    fn pick_output(&self, sel: u8) -> &Path {
        if sel & 1 == 0 {
            &self.out_ppm
        } else {
            &self.out_png
        }
    }
}

fn scrub_mcp_paths(val: &mut Value, sandbox: &McpSandbox, in_sink: bool) -> bool {
    match val {
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                match k.as_str() {
                    "output" if v.is_string() => {
                        *v = Value::String(sandbox.out_ppm.to_string_lossy().into_owned());
                    }
                    "cube" if v.is_string() => {
                        *v = Value::String(sandbox.out_cube.to_string_lossy().into_owned());
                    }
                    "path" if v.is_string() => {
                        let p = if in_sink {
                            &sandbox.out_ppm
                        } else {
                            sandbox.pick_input(v.as_str().map_or(0, |s| s.len() as u8))
                        };
                        *v = Value::String(p.to_string_lossy().into_owned());
                    }
                    "input" | "left" | "right" | "raw" | "target" | "profile" | "dcp"
                        if v.is_string() =>
                    {
                        let p = sandbox.pick_input(v.as_str().map_or(0, |s| s.len() as u8));
                        *v = Value::String(p.to_string_lossy().into_owned());
                    }
                    "pairs" => {
                        if let Some(items) = v.as_array_mut() {
                            items.truncate(2);
                            for item in items.iter_mut() {
                                if item.is_object() {
                                    if !scrub_mcp_paths(item, sandbox, false) {
                                        return false;
                                    }
                                } else {
                                    *item = Value::Null;
                                }
                            }
                        } else {
                            *v = Value::Null;
                        }
                    }
                    "extra_paths" => {
                        if let Some(items) = v.as_array_mut() {
                            items.truncate(4);
                            for item in items.iter_mut() {
                                if let Some(s) = item.as_str() {
                                    let p = sandbox.pick_input(s.len() as u8);
                                    *item = Value::String(p.to_string_lossy().into_owned());
                                } else {
                                    *item = Value::Null;
                                }
                            }
                        } else {
                            *v = Value::Null;
                        }
                    }
                    "out_dir" => {
                        *v = Value::Null;
                    }
                    "format" if v.as_str().is_some_and(|s| s.eq_ignore_ascii_case("avif")) => {
                        *v = Value::String("qoi".to_owned());
                    }
                    "formats" => {
                        if let Some(items) = v.as_array_mut() {
                            for item in items.iter_mut() {
                                if item
                                    .as_str()
                                    .is_some_and(|s| s.trim().eq_ignore_ascii_case("avif"))
                                {
                                    *item = Value::String("qoi".to_owned());
                                }
                            }
                        }
                    }
                    "dag" => {
                        // `DagDocument`, `DagSourceSpec`, and `DagSinkSpec` accept positional
                        // JSON arrays via serde `visit_seq`. Rewrite typed DAGs directly and
                        // null out arrays on fallback so `serde` `Content` cannot diverge.
                        if let Ok(mut doc) = serde_json::from_value::<DagDocument>(v.clone()) {
                            if let Some(ref mut src) = doc.source
                                && let Some(ref mut p) = src.path
                            {
                                *p = sandbox
                                    .pick_input(p.len() as u8)
                                    .to_string_lossy()
                                    .into_owned();
                            }
                            if let Some(ref mut sink) = doc.sink {
                                if sink.path.is_some() {
                                    sink.path =
                                        Some(sandbox.out_ppm.to_string_lossy().into_owned());
                                }
                                if sink
                                    .format
                                    .as_deref()
                                    .is_some_and(|f| f.eq_ignore_ascii_case("avif"))
                                {
                                    sink.format = Some("qoi".to_owned());
                                }
                            }
                            for sink in &mut doc.sinks {
                                sink.path = None;
                                if sink
                                    .format
                                    .as_deref()
                                    .is_some_and(|f| f.eq_ignore_ascii_case("avif"))
                                {
                                    sink.format = Some("qoi".to_owned());
                                }
                            }
                            if let Some(ref mut ss) = doc.srcset {
                                ss.out_dir = None;
                                for fmt in &mut ss.formats {
                                    if fmt.trim().eq_ignore_ascii_case("avif") {
                                        *fmt = "qoi".to_owned();
                                    }
                                }
                            }
                            let Ok(scrubbed) = serde_json::to_value(doc) else {
                                return false;
                            };
                            *v = scrubbed;
                        } else if v.is_array() {
                            *v = Value::Null;
                        } else if !scrub_mcp_paths(v, sandbox, false) {
                            return false;
                        }
                    }
                    "source" => {
                        if v.is_array() {
                            *v = Value::Null;
                        } else if !scrub_mcp_paths(v, sandbox, false) {
                            return false;
                        }
                    }
                    "sink" | "srcset" => {
                        if v.is_array() {
                            *v = Value::Null;
                        } else if !scrub_mcp_paths(v, sandbox, true) {
                            return false;
                        }
                    }
                    "sinks" => {
                        if let Some(items) = v.as_array_mut() {
                            for item in items.iter_mut() {
                                if item.is_array() {
                                    *item = Value::Null;
                                } else if !scrub_mcp_paths(item, sandbox, true) {
                                    return false;
                                }
                            }
                        } else {
                            *v = Value::Null;
                        }
                    }
                    _ => {
                        if !scrub_mcp_paths(v, sandbox, in_sink) {
                            return false;
                        }
                    }
                }
            }
            true
        }
        Value::Array(items) => items
            .iter_mut()
            .all(|item| scrub_mcp_paths(item, sandbox, in_sink)),
        _ => true,
    }
}

fn run_mcp_and_check(ctx: &AgentContext, input: &[u8]) {
    let mut out = Vec::new();
    run_mcp_stdio(ctx, Cursor::new(input), &mut out).expect("in-memory MCP stdio must not fail");
    for line in out.split_inclusive(|&b| b == b'\n') {
        assert!(
            line.len() <= MAX_MCP_RESPONSE_BYTES,
            "MCP response line {} bytes > MAX_MCP_RESPONSE_BYTES ({MAX_MCP_RESPONSE_BYTES})",
            line.len()
        );
        let text = std::str::from_utf8(line).expect("MCP response line must be valid UTF-8");
        let parsed: Value =
            serde_json::from_str(text.trim_end()).expect("MCP response line must be valid JSON");
        assert_eq!(parsed.get("jsonrpc").and_then(Value::as_str), Some("2.0"));
    }
}

fn exercise_pipeline(p: &FuzzPipeline<'_>, ctxs: &SharedContexts) {
    let Ok(spec) = ImageSpec::new(p.width, p.height, p.format) else {
        return;
    };
    let Ok(byte_len) = spec.buffer_bytes() else {
        return;
    };
    let mut data = vec![0u8; byte_len];
    if !p.pixel_seed.is_empty() {
        for (i, b) in data.iter_mut().enumerate() {
            *b = p.pixel_seed[i % p.pixel_seed.len()];
        }
    }
    let Ok(image) = DecodedImage::new(spec, DecodeCapabilities::default(), data) else {
        return;
    };
    let mask = p.mask.build(p.width, p.height, &ctxs.budget);
    let mut pipe = ctxs.img.pipeline(&image);
    if let Some(ref m) = mask {
        pipe = pipe.mask(m);
    }
    for step in &p.steps {
        pipe = match step {
            FuzzStep::Op(op) => pipe.op(op.clone()),
            FuzzStep::Spatial(op) => pipe.spatial(op.clone()),
            FuzzStep::Border(mode) => pipe.border(*mode),
            FuzzStep::Exposure(ev) => pipe.exposure(*ev),
            FuzzStep::Gamma(g) => pipe.gamma(*g),
            FuzzStep::Levels(a, b, c, d, e) => pipe.levels(*a, *b, *c, *d, *e),
            FuzzStep::Threshold(t) => pipe.threshold(*t),
            FuzzStep::Clamp(lo, hi) => pipe.clamp(*lo, *hi),
            FuzzStep::BoxBlur(r) => pipe.box_blur(*r),
            FuzzStep::GaussianBlur(s) => pipe.gaussian_blur(*s),
            FuzzStep::Crop(x, y, w, h) => pipe.crop(*x, *y, *w, *h),
            FuzzStep::Resize(w, h) => pipe.resize(*w, *h),
            FuzzStep::Flip(h, v) => pipe.flip(*h, *v),
            FuzzStep::Rotate90(q) => pipe.rotate90(*q),
            FuzzStep::Sobel => pipe.sobel(),
        };
    }
    if let Ok((out, _stats)) = pipe.run_with_stats() {
        assert_decoded_within_budget(&out, &ctxs.budget);
    }
}

fn exercise_dag_doc(doc: &DagDocument, with_input: bool, ctx: &AgentContext) {
    let _ = doc.to_canonical_json();
    let _ = doc.content_hash();
    let _ = doc.validate(ctx);
    let input = with_input.then_some(TINY_PPM_A);
    let _ = dry_run_bytes(doc, input, ctx);
}

fn exercise_structured_mcp(call: &FuzzMcpCall, ctx: &AgentContext) {
    let mut req = Map::new();
    match call.jsonrpc_mode % 6 {
        0 => {}
        1 => {
            req.insert("jsonrpc".to_owned(), Value::String("1.0".to_owned()));
        }
        2 => {
            req.insert("jsonrpc".to_owned(), Value::from(2));
        }
        _ => {
            req.insert("jsonrpc".to_owned(), Value::String("2.0".to_owned()));
        }
    }
    match call.id_mode % 6 {
        0 => {} // notification
        1 => {
            req.insert("id".to_owned(), Value::Null);
        }
        2 => {
            req.insert("id".to_owned(), Value::from(42));
        }
        3 => {
            req.insert("id".to_owned(), Value::String("x".repeat(2048)));
        }
        4 => {
            req.insert("id".to_owned(), json!({"nested": [1, 2, 3]}));
        }
        _ => {
            req.insert("id".to_owned(), Value::String("req-1".to_owned()));
        }
    }

    let mut sandbox: Option<McpSandbox> = None;
    let mode = call.method_mode % 13;
    if matches!(mode, 5..=10) {
        sandbox = McpSandbox::create();
        if sandbox.is_none() {
            return;
        }
    }

    let attach_budget = |args: &mut Map<String, Value>| {
        let keys = [
            "max_width",
            "max_height",
            "max_mem",
            "max_bytes_read",
            "timeout_ms",
        ];
        for (k, v) in keys.iter().zip(call.budget_override) {
            if let Some(n) = v {
                args.insert((*k).to_owned(), Value::from(n));
            }
        }
    };
    let fmt = FAST_FORMATS[call.fmt_idx as usize % FAST_FORMATS.len()];

    match mode {
        0 => {
            req.insert("method".to_owned(), Value::String("initialize".to_owned()));
        }
        1 => {
            req.insert("method".to_owned(), Value::String("ping".to_owned()));
        }
        2 => {
            req.insert("method".to_owned(), Value::String("tools/list".to_owned()));
        }
        3 => {
            req.insert(
                "method".to_owned(),
                Value::String("notifications/initialized".to_owned()),
            );
        }
        4 => {
            let kind = match call.path_a % 6 {
                0 => Value::Null,
                1 => Value::String("point".to_owned()),
                2 => Value::String("spatial".to_owned()),
                3 => Value::String("color".to_owned()),
                4 => Value::String("compose".to_owned()),
                _ => Value::String("invalid_kind".to_owned()),
            };
            req.insert("method".to_owned(), Value::String("tools/call".to_owned()));
            req.insert(
                "params".to_owned(),
                json!({
                    "name": "ops",
                    "arguments": { "kind": kind, "json_schema": call.inline_b64 }
                }),
            );
        }
        5 => {
            let sb = sandbox.as_ref().expect("sandbox created");
            let mut args = Map::new();
            args.insert(
                "path".to_owned(),
                Value::String(sb.pick_input(call.path_a).to_string_lossy().into_owned()),
            );
            attach_budget(&mut args);
            req.insert("method".to_owned(), Value::String("tools/call".to_owned()));
            req.insert(
                "params".to_owned(),
                json!({ "name": "probe", "arguments": args }),
            );
        }
        6 | 7 => {
            let sb = sandbox.as_ref().expect("sandbox created");
            let Some(ref fdag) = call.dag else { return };
            let Ok(dag_val) = serde_json::to_value(&fdag.doc) else {
                return;
            };
            let mut args = Map::new();
            args.insert("dag".to_owned(), dag_val);
            if fdag.with_input_bytes || mode == 7 {
                args.insert(
                    "input".to_owned(),
                    Value::String(sb.pick_input(call.path_a).to_string_lossy().into_owned()),
                );
            }
            if mode == 7 {
                args.insert(
                    "output".to_owned(),
                    Value::String(sb.pick_output(call.path_b).to_string_lossy().into_owned()),
                );
                args.insert("format".to_owned(), Value::String(fmt.to_owned()));
            }
            attach_budget(&mut args);
            let name = if mode == 6 { "plan" } else { "run" };
            req.insert("method".to_owned(), Value::String("tools/call".to_owned()));
            req.insert(
                "params".to_owned(),
                json!({ "name": name, "arguments": args }),
            );
        }
        8 => {
            let sb = sandbox.as_ref().expect("sandbox created");
            let mut args = Map::new();
            args.insert(
                "input".to_owned(),
                Value::String(sb.pick_input(call.path_a).to_string_lossy().into_owned()),
            );
            args.insert(
                "output".to_owned(),
                Value::String(sb.pick_output(call.path_b).to_string_lossy().into_owned()),
            );
            args.insert("format".to_owned(), Value::String(fmt.to_owned()));
            attach_budget(&mut args);
            req.insert("method".to_owned(), Value::String("tools/call".to_owned()));
            req.insert(
                "params".to_owned(),
                json!({ "name": "convert", "arguments": args }),
            );
        }
        9 => {
            let sb = sandbox.as_ref().expect("sandbox created");
            let mut args = Map::new();
            args.insert(
                "input".to_owned(),
                Value::String(sb.pick_input(call.path_a).to_string_lossy().into_owned()),
            );
            if call.path_b & 2 != 0 {
                args.insert(
                    "output".to_owned(),
                    Value::String(sb.pick_output(call.path_b).to_string_lossy().into_owned()),
                );
            }
            args.insert("max_edge".to_owned(), Value::from(call.max_edge));
            args.insert("format".to_owned(), Value::String(fmt.to_owned()));
            args.insert("inline_base64".to_owned(), Value::from(call.inline_b64));
            attach_budget(&mut args);
            req.insert("method".to_owned(), Value::String("tools/call".to_owned()));
            req.insert(
                "params".to_owned(),
                json!({ "name": "preview", "arguments": args }),
            );
        }
        10 => {
            let sb = sandbox.as_ref().expect("sandbox created");
            let mut args = Map::new();
            args.insert(
                "left".to_owned(),
                Value::String(sb.pick_input(call.path_a).to_string_lossy().into_owned()),
            );
            args.insert(
                "right".to_owned(),
                Value::String(sb.pick_input(call.path_b).to_string_lossy().into_owned()),
            );
            if let Some(n) = Number::from_f64(f64::from(call.abs_tol)) {
                args.insert("abs_tol".to_owned(), Value::Number(n));
            }
            attach_budget(&mut args);
            req.insert("method".to_owned(), Value::String("tools/call".to_owned()));
            req.insert(
                "params".to_owned(),
                json!({ "name": "diff", "arguments": args }),
            );
        }
        11 => {
            req.insert("method".to_owned(), Value::String("tools/call".to_owned()));
            req.insert(
                "params".to_owned(),
                json!({ "name": "nonexistent_tool", "arguments": {} }),
            );
        }
        _ => {
            req.insert("method".to_owned(), Value::String("m".repeat(5000)));
        }
    }

    if let Ok(mut line) = serde_json::to_vec(&Value::Object(req)) {
        line.push(b'\n');
        run_mcp_and_check(ctx, &line);
    }
}

fn exercise_raw_mcp(raw: &[u8], ctx: &AgentContext) {
    let mut sanitized = Vec::with_capacity(raw.len() + 16);
    let mut sandbox: Option<McpSandbox> = None;

    for raw_line in raw.split_inclusive(|&b| b == b'\n').take(16) {
        if let Ok(text) = std::str::from_utf8(raw_line)
            && let Ok(mut val) = serde_json::from_str::<Value>(text.trim())
        {
            let is_tools_call = val.get("method").and_then(Value::as_str) == Some("tools/call");
            let tool_name = val
                .get("params")
                .and_then(|p| p.get("name"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            let is_path_free = tool_name
                .as_deref()
                .is_some_and(|n| PATH_FREE_TOOLS.contains(&n));
            if is_tools_call && !is_path_free {
                if sandbox.is_none() {
                    sandbox = McpSandbox::create();
                }
                let Some(ref sb) = sandbox else {
                    return;
                };
                let is_known_path_tool = tool_name
                    .as_deref()
                    .is_some_and(|n| KNOWN_PATH_TAKING_TOOLS.contains(&n));
                if let Some(params) = val.get_mut("params") {
                    if params.is_array() {
                        *params = Value::Null;
                    } else if let Some(args) = params.get_mut("arguments") {
                        if !is_known_path_tool || args.is_array() {
                            *args = Value::Null;
                        } else if !scrub_mcp_paths(args, sb, false) {
                            continue;
                        }
                    }
                }
                if let Ok(rewritten) = serde_json::to_vec(&val) {
                    sanitized.extend_from_slice(&rewritten);
                    sanitized.push(b'\n');
                }
                continue;
            }
        }
        sanitized.extend_from_slice(raw_line);
        if !raw_line.ends_with(b"\n") {
            sanitized.push(b'\n');
        }
    }

    run_mcp_and_check(ctx, &sanitized);
}

fuzz_target!(|input: FuzzPipelineOrAgent<'_>| -> Corpus {
    let ctxs = contexts();
    match input {
        FuzzPipelineOrAgent::Pipeline(ref p) => exercise_pipeline(p, ctxs),
        FuzzPipelineOrAgent::RawDag(bytes) => {
            if bytes.len() > MAX_AGENT_FUZZ_INPUT_BYTES {
                return Corpus::Reject;
            }
            if let Ok(text) = std::str::from_utf8(bytes) {
                if let Ok(doc) = DagDocument::from_json_str(text) {
                    exercise_dag_doc(&doc, false, &ctxs.agent);
                    exercise_dag_doc(&doc, true, &ctxs.agent);
                }
                if let Ok(doc) = DagDocument::from_toml_str(text) {
                    exercise_dag_doc(&doc, false, &ctxs.agent);
                }
                if let Ok(doc) = DagDocument::from_str_auto(text) {
                    exercise_dag_doc(&doc, true, &ctxs.agent);
                }
            }
        }
        FuzzPipelineOrAgent::StructuredDag(ref fdag) => {
            exercise_dag_doc(&fdag.doc, fdag.with_input_bytes, &ctxs.agent);
        }
        FuzzPipelineOrAgent::StructuredMcp(ref call) => {
            exercise_structured_mcp(call, &ctxs.agent);
        }
        FuzzPipelineOrAgent::RawMcp(bytes) => {
            if bytes.len() > MAX_AGENT_FUZZ_INPUT_BYTES {
                return Corpus::Reject;
            }
            exercise_raw_mcp(bytes, &ctxs.agent);
        }
    }
    Corpus::Keep
});
