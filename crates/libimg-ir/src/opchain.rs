use libimg_core::{ImgError, ImgResult, ResourceBudget, SampleType};
pub use libimg_ops::{
    LocalToneMapParams, Op, PreparedToneMap, ToneMapCurve, ToneMapParams, register_builtin_ops,
};
use libimg_ops::{color, point};
use serde::{Deserialize, Serialize};

/// Maximum number of operations allowed in a single [`OpChain`] unless overridden by budget.
pub const MAX_OPCHAIN_LEN: usize = 4096;

/// Composable sequence of typed [`Op`] stages prior to algebraic compilation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OpChain {
    pub ops: Vec<Op>,
}

impl OpChain {
    pub fn new() -> Self {
        Self { ops: Vec::new() }
    }

    pub fn from_ops(ops: Vec<Op>) -> ImgResult<Self> {
        for op in &ops {
            op.validate()?;
        }
        Ok(Self { ops })
    }

    #[must_use]
    pub fn push(mut self, op: Op) -> Self {
        self.ops.push(op);
        self
    }

    pub fn try_push(&mut self, op: Op) -> ImgResult<&mut Self> {
        op.validate()?;
        self.ops.push(op);
        Ok(self)
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Compile this chain by validating every op, collapsing consecutive affine/matrix/clamp/gamma
    /// passes algebraically, and lowering into compact continuation-passing micro-stages.
    pub fn compile(&self) -> ImgResult<CompiledOpChain> {
        self.compile_with_budget(&ResourceBudget::default())
    }

    /// Compile with explicit [`ResourceBudget`] bounds check.
    pub fn compile_with_budget(&self, budget: &ResourceBudget) -> ImgResult<CompiledOpChain> {
        budget.validate()?;
        if self.ops.len() > MAX_OPCHAIN_LEN {
            return Err(ImgError::malformed_bounds(
                "OpChain exceeds maximum op count",
                None,
                MAX_OPCHAIN_LEN as u64,
                self.ops.len() as u64,
            ));
        }

        let mut stages: Vec<CompiledStage> = Vec::new();
        let mut luts: Vec<Vec<f32>> = Vec::new();
        for op in &self.ops {
            op.validate()?;
            push_and_collapse(&mut stages, &mut luts, op);
        }

        // Remove no-op identity stages produced by collapsing.
        stages.retain(|s| !s.is_identity());

        Ok(CompiledOpChain {
            stages,
            luts,
            raw_op_count: self.ops.len(),
        })
    }

    /// Evaluate the unfused reference chain pixel-by-pixel (useful for parity testing).
    pub fn eval_unfused_pixel(&self, x: u32, y: u32, mut px: [f32; 4]) -> ImgResult<[f32; 4]> {
        for op in &self.ops {
            op.validate()?;
            px = op.eval_pixel(x, y, px);
        }
        Ok(px)
    }
}

/// Compact continuation-passing micro-stage executed in-register over `[f32; 4]` chunks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CompiledStage {
    /// Diagonal scale + bias: `out[c] = mul[c] * in[c] + add[c]`.
    DiagFma { mul: [f32; 4], add: [f32; 4] },
    /// Full 4x4 affine transform: `out = matrix * in + bias`.
    Affine4x4 {
        matrix: [[f32; 4]; 4],
        bias: [f32; 4],
    },
    /// Per-channel clamp `[min, max]`.
    Clamp { min: [f32; 4], max: [f32; 4] },
    /// Per-channel power `max(x, 0)^gamma`.
    Gamma { gamma: [f32; 4] },
    /// Input remap + gamma + output remap.
    Levels {
        in_min: [f32; 4],
        inv_in_range: [f32; 4],
        gamma: [f32; 4],
        out_min: [f32; 4],
        out_range: [f32; 4],
    },
    /// Per-channel step threshold.
    Threshold {
        threshold: [f32; 4],
        low: [f32; 4],
        high: [f32; 4],
        preserve_alpha: bool,
    },
    /// Indexed 1D lookup table (table stored once on [`CompiledOpChain`]).
    Lut1D { lut_idx: usize },
    /// IEC 61966-2-1 sRGB -> linear EOTF.
    SrgbToLinear,
    /// IEC 61966-2-1 linear -> sRGB inverse EOTF.
    LinearToSrgb,
    /// Premultiply RGB by A.
    Premul,
    /// Unpremultiply RGB by A (zero-safe).
    Unpremul,
    /// Channel swizzle.
    Swizzle { order: [u8; 4] },
    /// Sample depth conversion / quantization.
    DepthConvert { from: SampleType, to: SampleType },
    /// Deterministic ordered/hash dither.
    Dither { levels: u16, seed: u64 },
    /// Precomputed scene-referred global tone map.
    ToneMap(PreparedToneMap),
}

impl CompiledStage {
    fn is_identity(&self) -> bool {
        match self {
            Self::DiagFma { mul, add } => *mul == [1.0; 4] && *add == [0.0; 4],
            Self::Affine4x4 { matrix, bias } => *bias == [0.0; 4] && *matrix == IDENTITY_4X4,
            Self::Gamma { gamma } => *gamma == [1.0; 4],
            Self::Swizzle { order } => *order == [0, 1, 2, 3],
            Self::DepthConvert { from, to } => from == to,
            Self::Clamp { .. }
            | Self::Levels { .. }
            | Self::Threshold { .. }
            | Self::Lut1D { .. }
            | Self::SrgbToLinear
            | Self::LinearToSrgb
            | Self::Premul
            | Self::Unpremul
            | Self::Dither { .. }
            | Self::ToneMap(_) => false,
        }
    }

    #[inline]
    fn as_affine(&self) -> Option<([[f32; 4]; 4], [f32; 4])> {
        match self {
            Self::DiagFma { mul, add } => Some((diag_matrix(*mul), *add)),
            Self::Affine4x4 { matrix, bias } => Some((*matrix, *bias)),
            Self::Swizzle { order } => Some((swizzle_matrix(*order), [0.0; 4])),
            _ => None,
        }
    }
}

const IDENTITY_4X4: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

#[inline]
const fn diag_matrix(mul: [f32; 4]) -> [[f32; 4]; 4] {
    [
        [mul[0], 0.0, 0.0, 0.0],
        [0.0, mul[1], 0.0, 0.0],
        [0.0, 0.0, mul[2], 0.0],
        [0.0, 0.0, 0.0, mul[3]],
    ]
}

#[inline]
fn swizzle_matrix(order: [u8; 4]) -> [[f32; 4]; 4] {
    let mut m = [[0.0f32; 4]; 4];
    for (r, &idx) in order.iter().enumerate() {
        m[r][idx as usize] = 1.0;
    }
    m
}

fn compose_affine(
    m1: [[f32; 4]; 4],
    b1: [f32; 4],
    m2: [[f32; 4]; 4],
    b2: [f32; 4],
) -> ([[f32; 4]; 4], [f32; 4]) {
    let mut out_m = [[0.0f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out_m[r][c] = m2[r][0] * m1[0][c]
                + m2[r][1] * m1[1][c]
                + m2[r][2] * m1[2][c]
                + m2[r][3] * m1[3][c];
        }
    }
    let mut out_b = [0.0f32; 4];
    for r in 0..4 {
        out_b[r] =
            m2[r][0] * b1[0] + m2[r][1] * b1[1] + m2[r][2] * b1[2] + m2[r][3] * b1[3] + b2[r];
    }
    (out_m, out_b)
}

fn is_diagonal_matrix(m: &[[f32; 4]; 4]) -> Option<[f32; 4]> {
    for (r, row) in m.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            if r != c && val != 0.0 {
                return None;
            }
        }
    }
    Some([m[0][0], m[1][1], m[2][2], m[3][3]])
}

fn op_to_stage(op: &Op, luts: &mut Vec<Vec<f32>>) -> CompiledStage {
    match op {
        Op::Add { value } => CompiledStage::DiagFma {
            mul: [1.0; 4],
            add: *value,
        },
        Op::Mul { value } => CompiledStage::DiagFma {
            mul: *value,
            add: [0.0; 4],
        },
        Op::Fma { mul, add } => CompiledStage::DiagFma {
            mul: *mul,
            add: *add,
        },
        Op::Clamp { min, max } => CompiledStage::Clamp {
            min: *min,
            max: *max,
        },
        Op::Gamma { gamma } => CompiledStage::Gamma { gamma: *gamma },
        Op::Levels {
            in_min,
            in_max,
            gamma,
            out_min,
            out_max,
        } => {
            let mut inv_in_range = [1.0f32; 4];
            let mut out_range = [0.0f32; 4];
            for c in 0..4 {
                inv_in_range[c] = 1.0 / (in_max[c] - in_min[c]);
                out_range[c] = out_max[c] - out_min[c];
            }
            CompiledStage::Levels {
                in_min: *in_min,
                inv_in_range,
                gamma: *gamma,
                out_min: *out_min,
                out_range,
            }
        }
        Op::Exposure { ev } => {
            let s = 2.0f32.powf(*ev);
            CompiledStage::DiagFma {
                mul: [s, s, s, 1.0],
                add: [0.0; 4],
            }
        }
        Op::WhiteBalance { scales } => CompiledStage::DiagFma {
            mul: [scales[0], scales[1], scales[2], 1.0],
            add: [0.0; 4],
        },
        Op::ColorMatrix3x3 { matrix } => CompiledStage::Affine4x4 {
            matrix: [
                [matrix[0][0], matrix[0][1], matrix[0][2], 0.0],
                [matrix[1][0], matrix[1][1], matrix[1][2], 0.0],
                [matrix[2][0], matrix[2][1], matrix[2][2], 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            bias: [0.0; 4],
        },
        Op::ColorMatrix4x4 { matrix } => CompiledStage::Affine4x4 {
            matrix: *matrix,
            bias: [0.0; 4],
        },
        Op::Invert => CompiledStage::DiagFma {
            mul: [-1.0, -1.0, -1.0, 1.0],
            add: [1.0, 1.0, 1.0, 0.0],
        },
        Op::Threshold {
            threshold,
            low,
            high,
            preserve_alpha,
        } => CompiledStage::Threshold {
            threshold: *threshold,
            low: *low,
            high: *high,
            preserve_alpha: *preserve_alpha,
        },
        Op::Lut1D { table } => {
            let lut_idx = luts.len();
            luts.push(table.clone());
            CompiledStage::Lut1D { lut_idx }
        }
        Op::SrgbToLinear => CompiledStage::SrgbToLinear,
        Op::LinearToSrgb => CompiledStage::LinearToSrgb,
        Op::RgbToLuma => CompiledStage::Affine4x4 {
            matrix: [
                [0.2126, 0.7152, 0.0722, 0.0],
                [0.2126, 0.7152, 0.0722, 0.0],
                [0.2126, 0.7152, 0.0722, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            bias: [0.0; 4],
        },
        Op::Premul => CompiledStage::Premul,
        Op::Unpremul => CompiledStage::Unpremul,
        Op::Swizzle { order } => CompiledStage::Swizzle { order: *order },
        Op::DepthConvert { from, to } => CompiledStage::DepthConvert {
            from: *from,
            to: *to,
        },
        Op::Dither { levels, seed } => CompiledStage::Dither {
            levels: *levels,
            seed: *seed,
        },
        Op::ToneMap {
            curve,
            exposure_ev,
            white_point,
            chroma_preserve,
        } => CompiledStage::ToneMap(PreparedToneMap::new(ToneMapParams {
            curve: *curve,
            exposure_ev: *exposure_ev,
            white_point: *white_point,
            chroma_preserve: *chroma_preserve,
        })),
        Op::MaskLerp { target, amount } => {
            let a = *amount;
            let inv = 1.0 - a;
            CompiledStage::DiagFma {
                mul: [inv, inv, inv, inv],
                add: [target[0] * a, target[1] * a, target[2] * a, target[3] * a],
            }
        }
    }
}

fn push_and_collapse(stages: &mut Vec<CompiledStage>, luts: &mut Vec<Vec<f32>>, op: &Op) {
    let next = op_to_stage(op, luts);
    if next.is_identity() {
        return;
    }

    if let Some(prev) = stages.last_mut() {
        // Collapse consecutive affine stages (DiagFma / Affine4x4 / Swizzle).
        if let (Some((m1, b1)), Some((m2, b2))) = (prev.as_affine(), next.as_affine()) {
            // Preserve fast Swizzle if both are pure swizzles.
            if let (CompiledStage::Swizzle { order: o1 }, CompiledStage::Swizzle { order: o2 }) =
                (*prev, next)
            {
                let composed = [
                    o1[o2[0] as usize],
                    o1[o2[1] as usize],
                    o1[o2[2] as usize],
                    o1[o2[3] as usize],
                ];
                *prev = CompiledStage::Swizzle { order: composed };
                return;
            }
            let (m, b) = compose_affine(m1, b1, m2, b2);
            if m.iter().flatten().all(|v| v.is_finite()) && b.iter().all(|v| v.is_finite()) {
                *prev = if let Some(diag) = is_diagonal_matrix(&m) {
                    CompiledStage::DiagFma { mul: diag, add: b }
                } else {
                    CompiledStage::Affine4x4 { matrix: m, bias: b }
                };
                return;
            }
        }

        // Collapse consecutive Clamp stages.
        if let (
            CompiledStage::Clamp { min: a1, max: b1 },
            CompiledStage::Clamp { min: a2, max: b2 },
        ) = (*prev, next)
        {
            let mut min = [0.0f32; 4];
            let mut max = [0.0f32; 4];
            for c in 0..4 {
                min[c] = point::clamp_f32(a1[c], a2[c], b2[c]);
                max[c] = point::clamp_f32(b1[c], a2[c], b2[c]);
            }
            *prev = CompiledStage::Clamp { min, max };
            return;
        }

        // Collapse consecutive Gamma stages: (x^g1)^g2 = x^(g1 * g2), guarding against
        // underflow to 0.0 (where 0^0 would evaluate to 1.0) and overflow to inf.
        if let (CompiledStage::Gamma { gamma: g1 }, CompiledStage::Gamma { gamma: g2 }) =
            (*prev, next)
        {
            let gamma = [g1[0] * g2[0], g1[1] * g2[1], g1[2] * g2[2], g1[3] * g2[3]];
            if gamma.iter().all(|g| g.is_finite() && *g > 0.0) {
                *prev = CompiledStage::Gamma { gamma };
                return;
            }
        }
    }

    stages.push(next);
}

/// Zero-JIT compiled continuation-passing micro-stage chain.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledOpChain {
    stages: Vec<CompiledStage>,
    luts: Vec<Vec<f32>>,
    raw_op_count: usize,
}

impl CompiledOpChain {
    pub fn empty() -> Self {
        Self {
            stages: Vec::new(),
            luts: Vec::new(),
            raw_op_count: 0,
        }
    }

    #[inline]
    pub fn stages(&self) -> &[CompiledStage] {
        &self.stages
    }

    #[inline]
    pub fn stage_count(&self) -> usize {
        self.stages.len()
    }

    #[inline]
    pub fn raw_op_count(&self) -> usize {
        self.raw_op_count
    }

    #[inline]
    pub fn is_identity(&self) -> bool {
        self.stages.is_empty()
    }

    /// Returns `true` if any compiled stage depends on pixel `(x, y)` coordinates (e.g. dither).
    #[inline]
    pub fn has_coord_dependent_stage(&self) -> bool {
        self.stages
            .iter()
            .any(|s| matches!(s, CompiledStage::Dither { .. }))
    }

    /// Evaluate a single compiled stage in place across `rgba` starting at `(x_start, y)`.
    pub fn eval_stage_span_inplace(
        &self,
        stage_index: usize,
        y: u32,
        x_start: u32,
        rgba: &mut [[f32; 4]],
    ) {
        let Some(stage) = self.stages.get(stage_index) else {
            return;
        };
        if rgba.is_empty() {
            return;
        }
        let mut offset = 0usize;
        while offset + 8 <= rgba.len() {
            let mut chunk = [
                rgba[offset],
                rgba[offset + 1],
                rgba[offset + 2],
                rgba[offset + 3],
                rgba[offset + 4],
                rgba[offset + 5],
                rgba[offset + 6],
                rgba[offset + 7],
            ];
            eval_stage_chunk8(stage, &self.luts, x_start + (offset as u32), y, &mut chunk);
            rgba[offset..offset + 8].copy_from_slice(&chunk);
            offset += 8;
        }
        for (i, px) in rgba[offset..].iter_mut().enumerate() {
            *px = eval_stage(stage, &self.luts, x_start + ((offset + i) as u32), y, *px);
        }
    }

    /// Evaluate all compiled stages in-register for a single pixel `(x, y)`.
    #[inline]
    pub fn eval_pixel(&self, x: u32, y: u32, mut px: [f32; 4]) -> [f32; 4] {
        for stage in &self.stages {
            px = eval_stage(stage, &self.luts, x, y, px);
        }
        px
    }

    /// Continuation-passing chunked span evaluation (8-pixel register tile, zero heap allocs).
    pub fn eval_span_inplace(&self, y: u32, x_start: u32, rgba: &mut [[f32; 4]]) {
        if self.stages.is_empty() || rgba.is_empty() {
            return;
        }
        if let [CompiledStage::Affine4x4 { matrix, bias }] = self.stages.as_slice() {
            let m = *matrix;
            let b = *bias;
            for px in rgba.iter_mut() {
                let x = *px;
                *px = [
                    m[0][0] * x[0] + m[0][1] * x[1] + m[0][2] * x[2] + m[0][3] * x[3] + b[0],
                    m[1][0] * x[0] + m[1][1] * x[1] + m[1][2] * x[2] + m[1][3] * x[3] + b[1],
                    m[2][0] * x[0] + m[2][1] * x[1] + m[2][2] * x[2] + m[2][3] * x[3] + b[2],
                    m[3][0] * x[0] + m[3][1] * x[1] + m[3][2] * x[2] + m[3][3] * x[3] + b[3],
                ];
            }
            return;
        }
        let mut offset = 0usize;
        while offset + 8 <= rgba.len() {
            let mut chunk = [
                rgba[offset],
                rgba[offset + 1],
                rgba[offset + 2],
                rgba[offset + 3],
                rgba[offset + 4],
                rgba[offset + 5],
                rgba[offset + 6],
                rgba[offset + 7],
            ];
            let base_x = x_start + (offset as u32);
            for stage in &self.stages {
                eval_stage_chunk8(stage, &self.luts, base_x, y, &mut chunk);
            }
            rgba[offset..offset + 8].copy_from_slice(&chunk);
            offset += 8;
        }
        for (i, px) in rgba[offset..].iter_mut().enumerate() {
            let x = x_start + ((offset + i) as u32);
            *px = self.eval_pixel(x, y, *px);
        }
    }

    /// Evaluate on a span and blend with exact-endpoint FMA `alpha.mul_add(out - orig, orig)`.
    pub fn eval_span_masked_alpha(
        &self,
        y: u32,
        x_start: u32,
        rgba: &mut [[f32; 4]],
        alpha: &[f32],
    ) {
        let len = rgba.len().min(alpha.len());
        if len == 0 || self.stages.is_empty() {
            return;
        }
        let mut offset = 0usize;
        while offset + 8 <= len {
            let orig = [
                rgba[offset],
                rgba[offset + 1],
                rgba[offset + 2],
                rgba[offset + 3],
                rgba[offset + 4],
                rgba[offset + 5],
                rgba[offset + 6],
                rgba[offset + 7],
            ];
            let mut chunk = orig;
            let base_x = x_start + (offset as u32);
            for stage in &self.stages {
                eval_stage_chunk8(stage, &self.luts, base_x, y, &mut chunk);
            }
            for k in 0..8 {
                let a = alpha[offset + k];
                if a <= 0.0 {
                    rgba[offset + k] = orig[k];
                } else if a >= 1.0 {
                    rgba[offset + k] = chunk[k];
                } else {
                    for c in 0..4 {
                        rgba[offset + k][c] = a.mul_add(chunk[k][c] - orig[k][c], orig[k][c]);
                    }
                }
            }
            offset += 8;
        }
        for i in offset..len {
            let a = alpha[i];
            if a <= 0.0 {
                continue;
            }
            let orig = rgba[i];
            let out = self.eval_pixel(x_start + (i as u32), y, orig);
            if a >= 1.0 {
                rgba[i] = out;
            } else {
                for c in 0..4 {
                    rgba[i][c] = a.mul_add(out[c] - orig[c], orig[c]);
                }
            }
        }
    }
}

#[inline]
fn eval_stage_chunk8(
    stage: &CompiledStage,
    luts: &[Vec<f32>],
    base_x: u32,
    y: u32,
    chunk: &mut [[f32; 4]; 8],
) {
    match stage {
        CompiledStage::DiagFma { mul, add } => {
            for px in chunk.iter_mut() {
                *px = point::eval_fma(*mul, *add, *px);
            }
        }
        CompiledStage::Affine4x4 { matrix, bias } => {
            for px in chunk.iter_mut() {
                let x = *px;
                for r in 0..4 {
                    px[r] = matrix[r][0] * x[0]
                        + matrix[r][1] * x[1]
                        + matrix[r][2] * x[2]
                        + matrix[r][3] * x[3]
                        + bias[r];
                }
            }
        }
        CompiledStage::Clamp { min, max } => {
            for px in chunk.iter_mut() {
                *px = point::eval_clamp(*min, *max, *px);
            }
        }
        CompiledStage::Gamma { gamma } => {
            for px in chunk.iter_mut() {
                *px = point::eval_gamma(*gamma, *px);
            }
        }
        CompiledStage::Levels {
            in_min,
            inv_in_range,
            gamma,
            out_min,
            out_range,
        } => {
            for px in chunk.iter_mut() {
                *px = point::eval_levels_precomputed(
                    *in_min,
                    *inv_in_range,
                    *gamma,
                    *out_min,
                    *out_range,
                    *px,
                );
            }
        }
        CompiledStage::Threshold {
            threshold,
            low,
            high,
            preserve_alpha,
        } => {
            for px in chunk.iter_mut() {
                *px = point::eval_threshold(*threshold, *low, *high, *preserve_alpha, *px);
            }
        }
        CompiledStage::Lut1D { lut_idx } => {
            let table = &luts[*lut_idx];
            for px in chunk.iter_mut() {
                *px = point::eval_lut1d(table, *px);
            }
        }
        CompiledStage::SrgbToLinear => {
            for px in chunk.iter_mut() {
                *px = color::eval_srgb_to_linear(*px);
            }
        }
        CompiledStage::LinearToSrgb => {
            for px in chunk.iter_mut() {
                *px = color::eval_linear_to_srgb(*px);
            }
        }
        CompiledStage::Premul => {
            for px in chunk.iter_mut() {
                *px = color::eval_premul(*px);
            }
        }
        CompiledStage::Unpremul => {
            for px in chunk.iter_mut() {
                *px = color::eval_unpremul(*px);
            }
        }
        CompiledStage::Swizzle { order } => {
            for px in chunk.iter_mut() {
                *px = color::eval_swizzle(*order, *px);
            }
        }
        CompiledStage::DepthConvert { from, to } => {
            for px in chunk.iter_mut() {
                *px = color::eval_depth_convert(*from, *to, *px);
            }
        }
        CompiledStage::Dither { levels, seed } => {
            for (k, px) in chunk.iter_mut().enumerate() {
                *px = color::eval_dither(base_x + k as u32, y, *levels, *seed, *px);
            }
        }
        CompiledStage::ToneMap(prep) => prep.eval_span_inplace(chunk),
    }
}

#[inline]
fn eval_stage(stage: &CompiledStage, luts: &[Vec<f32>], x: u32, y: u32, px: [f32; 4]) -> [f32; 4] {
    match stage {
        CompiledStage::DiagFma { mul, add } => point::eval_fma(*mul, *add, px),
        CompiledStage::Affine4x4 { matrix, bias } => {
            let mut out = [0.0f32; 4];
            for r in 0..4 {
                out[r] = matrix[r][0] * px[0]
                    + matrix[r][1] * px[1]
                    + matrix[r][2] * px[2]
                    + matrix[r][3] * px[3]
                    + bias[r];
            }
            out
        }
        CompiledStage::Clamp { min, max } => point::eval_clamp(*min, *max, px),
        CompiledStage::Gamma { gamma } => point::eval_gamma(*gamma, px),
        CompiledStage::Levels {
            in_min,
            inv_in_range,
            gamma,
            out_min,
            out_range,
        } => {
            point::eval_levels_precomputed(*in_min, *inv_in_range, *gamma, *out_min, *out_range, px)
        }
        CompiledStage::Threshold {
            threshold,
            low,
            high,
            preserve_alpha,
        } => point::eval_threshold(*threshold, *low, *high, *preserve_alpha, px),
        CompiledStage::Lut1D { lut_idx } => point::eval_lut1d(&luts[*lut_idx], px),
        CompiledStage::SrgbToLinear => color::eval_srgb_to_linear(px),
        CompiledStage::LinearToSrgb => color::eval_linear_to_srgb(px),
        CompiledStage::Premul => color::eval_premul(px),
        CompiledStage::Unpremul => color::eval_unpremul(px),
        CompiledStage::Swizzle { order } => color::eval_swizzle(*order, px),
        CompiledStage::DepthConvert { from, to } => color::eval_depth_convert(*from, *to, px),
        CompiledStage::Dither { levels, seed } => color::eval_dither(x, y, *levels, *seed, px),
        CompiledStage::ToneMap(prep) => prep.eval_pixel(px),
    }
}
