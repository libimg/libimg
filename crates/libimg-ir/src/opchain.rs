use libimg_core::{
    CodecOrigin, ImgError, ImgResult, OpDescriptor, OpParameterKind, OpParameterSchema, OpRegistry,
    ResourceBudget, SampleType,
};
use serde::{Deserialize, Serialize};

/// Maximum number of operations allowed in a single [`OpChain`] unless overridden by budget.
pub const MAX_OPCHAIN_LEN: usize = 4096;

/// Typed, zero-DSL image pixel operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    Add {
        value: [f32; 4],
    },
    Mul {
        value: [f32; 4],
    },
    Fma {
        mul: [f32; 4],
        add: [f32; 4],
    },
    Clamp {
        min: [f32; 4],
        max: [f32; 4],
    },
    Gamma {
        gamma: [f32; 4],
    },
    Levels {
        in_min: [f32; 4],
        in_max: [f32; 4],
        gamma: [f32; 4],
        out_min: [f32; 4],
        out_max: [f32; 4],
    },
    Exposure {
        ev: f32,
    },
    WhiteBalance {
        scales: [f32; 3],
    },
    ColorMatrix3x3 {
        matrix: [[f32; 3]; 3],
    },
    ColorMatrix4x4 {
        matrix: [[f32; 4]; 4],
    },
    Premul,
    Unpremul,
    Swizzle {
        order: [u8; 4],
    },
    DepthConvert {
        from: SampleType,
        to: SampleType,
    },
    Dither {
        levels: u16,
        seed: u64,
    },
    MaskLerp {
        target: [f32; 4],
        amount: f32,
    },
}

impl Op {
    /// Validate op parameters at boundary construction/compilation time.
    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::Add { value } | Self::Mul { value } | Self::Gamma { gamma: value } => {
                check_finite_4(*value, "op_vec4")?;
                if let Self::Gamma { gamma } = self {
                    for &g in gamma {
                        if g <= 0.0 {
                            return Err(ImgError::malformed(
                                "gamma exponent must be strictly positive",
                                None,
                            ));
                        }
                    }
                }
            }
            Self::Fma { mul, add } => {
                check_finite_4(*mul, "fma_mul")?;
                check_finite_4(*add, "fma_add")?;
            }
            Self::Clamp { min, max } => {
                check_finite_4(*min, "clamp_min")?;
                check_finite_4(*max, "clamp_max")?;
                for c in 0..4 {
                    if min[c] > max[c] {
                        return Err(ImgError::malformed(
                            format!("clamp min[{c}] exceeds max[{c}]"),
                            None,
                        ));
                    }
                }
            }
            Self::Levels {
                in_min,
                in_max,
                gamma,
                out_min,
                out_max,
            } => {
                check_finite_4(*in_min, "levels_in_min")?;
                check_finite_4(*in_max, "levels_in_max")?;
                check_finite_4(*gamma, "levels_gamma")?;
                check_finite_4(*out_min, "levels_out_min")?;
                check_finite_4(*out_max, "levels_out_max")?;
                for c in 0..4 {
                    let in_diff = in_max[c] - in_min[c];
                    if !in_diff.is_finite()
                        || in_diff.abs() <= f32::EPSILON
                        || !(1.0 / in_diff).is_finite()
                    {
                        return Err(ImgError::malformed(
                            format!(
                                "levels in_max[{c}] - in_min[{c}] has invalid or non-finite reciprocal"
                            ),
                            None,
                        ));
                    }
                    if !(out_max[c] - out_min[c]).is_finite() {
                        return Err(ImgError::malformed(
                            format!("levels out_max[{c}] - out_min[{c}] overflows f32"),
                            None,
                        ));
                    }
                    if gamma[c] <= 0.0 {
                        return Err(ImgError::malformed(
                            format!("levels gamma[{c}] must be strictly positive"),
                            None,
                        ));
                    }
                }
            }
            Self::Exposure { ev } => {
                if !ev.is_finite() || !2.0f32.powf(*ev).is_finite() {
                    return Err(ImgError::malformed(
                        "exposure ev must be finite and yield finite gain",
                        None,
                    ));
                }
            }
            Self::WhiteBalance { scales } => {
                for &s in scales {
                    if !s.is_finite() {
                        return Err(ImgError::malformed(
                            "white balance scale must be finite",
                            None,
                        ));
                    }
                }
            }
            Self::ColorMatrix3x3 { matrix } => {
                for row in matrix {
                    for &v in row {
                        if !v.is_finite() {
                            return Err(ImgError::malformed(
                                "color matrix 3x3 entry must be finite",
                                None,
                            ));
                        }
                    }
                }
            }
            Self::ColorMatrix4x4 { matrix } => {
                for row in matrix {
                    check_finite_4(*row, "color_matrix_4x4")?;
                }
            }
            Self::Premul | Self::Unpremul | Self::DepthConvert { .. } => {}
            Self::Swizzle { order } => {
                for &idx in order {
                    if idx >= 4 {
                        return Err(ImgError::malformed_bounds(
                            "swizzle index must be in 0..4",
                            None,
                            3,
                            u64::from(idx),
                        ));
                    }
                }
            }
            Self::Dither { levels, .. } => {
                if *levels < 2 {
                    return Err(ImgError::malformed("dither levels must be >= 2", None));
                }
            }
            Self::MaskLerp { target, amount } => {
                check_finite_4(*target, "mask_lerp_target")?;
                if !amount.is_finite()
                    || !(1.0 - *amount).is_finite()
                    || !target.iter().all(|t| (t * *amount).is_finite())
                {
                    return Err(ImgError::malformed(
                        "mask_lerp parameters produce non-finite intermediate values",
                        None,
                    ));
                }
            }
        }
        Ok(())
    }
}

fn check_finite_4(v: [f32; 4], label: &str) -> ImgResult<()> {
    for &x in &v {
        if !x.is_finite() {
            return Err(ImgError::malformed(
                format!("{label} contains non-finite float"),
                None,
            ));
        }
    }
    Ok(())
}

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
        for op in &self.ops {
            op.validate()?;
            push_and_collapse(&mut stages, op);
        }

        // Remove no-op identity stages produced by collapsing.
        stages.retain(|s| !s.is_identity());

        Ok(CompiledOpChain {
            stages,
            raw_op_count: self.ops.len(),
        })
    }

    /// Evaluate the unfused reference chain pixel-by-pixel (useful for parity testing).
    pub fn eval_unfused_pixel(&self, x: u32, y: u32, mut px: [f32; 4]) -> ImgResult<[f32; 4]> {
        for op in &self.ops {
            op.validate()?;
            px = eval_single_op(op, x, y, px);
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
            | Self::Premul
            | Self::Unpremul
            | Self::Dither { .. } => false,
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

fn op_to_stage(op: &Op) -> CompiledStage {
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

fn push_and_collapse(stages: &mut Vec<CompiledStage>, op: &Op) {
    let next = op_to_stage(op);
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
                min[c] = a1[c].clamp(a2[c], b2[c]);
                max[c] = b1[c].clamp(a2[c], b2[c]);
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
    raw_op_count: usize,
}

impl CompiledOpChain {
    pub fn empty() -> Self {
        Self {
            stages: Vec::new(),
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

    /// Evaluate all compiled stages in-register for a single pixel `(x, y)`.
    #[inline]
    pub fn eval_pixel(&self, x: u32, y: u32, mut px: [f32; 4]) -> [f32; 4] {
        for stage in &self.stages {
            px = eval_stage(stage, x, y, px);
        }
        px
    }

    /// Continuation-passing chunked span evaluation (8-pixel register tile, zero heap allocs).
    pub fn eval_span_inplace(&self, y: u32, x_start: u32, rgba: &mut [[f32; 4]]) {
        if self.stages.is_empty() || rgba.is_empty() {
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
                eval_stage_chunk8(stage, base_x, y, &mut chunk);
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
        if len == 0 {
            return;
        }
        if self.stages.is_empty() {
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
                eval_stage_chunk8(stage, base_x, y, &mut chunk);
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
fn eval_stage_chunk8(stage: &CompiledStage, base_x: u32, y: u32, chunk: &mut [[f32; 4]; 8]) {
    match stage {
        CompiledStage::DiagFma { mul, add } => {
            for px in chunk.iter_mut() {
                for c in 0..4 {
                    px[c] = mul[c].mul_add(px[c], add[c]);
                }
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
                for c in 0..4 {
                    px[c] = px[c].clamp(min[c], max[c]);
                }
            }
        }
        CompiledStage::Gamma { gamma } => {
            for px in chunk.iter_mut() {
                for c in 0..4 {
                    px[c] = px[c].max(0.0).powf(gamma[c]);
                }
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
                for c in 0..4 {
                    let t = ((px[c] - in_min[c]) * inv_in_range[c]).clamp(0.0, 1.0);
                    let g = t.powf(gamma[c]);
                    px[c] = g.mul_add(out_range[c], out_min[c]);
                }
            }
        }
        CompiledStage::Premul => {
            for px in chunk.iter_mut() {
                let a = px[3];
                px[0] *= a;
                px[1] *= a;
                px[2] *= a;
            }
        }
        CompiledStage::Unpremul => {
            for px in chunk.iter_mut() {
                let a = px[3];
                if a > 1e-7 {
                    let inv = 1.0 / a;
                    px[0] *= inv;
                    px[1] *= inv;
                    px[2] *= inv;
                } else {
                    px[0] = 0.0;
                    px[1] = 0.0;
                    px[2] = 0.0;
                }
            }
        }
        CompiledStage::Swizzle { order } => {
            for px in chunk.iter_mut() {
                let src = *px;
                *px = [
                    src[order[0] as usize],
                    src[order[1] as usize],
                    src[order[2] as usize],
                    src[order[3] as usize],
                ];
            }
        }
        CompiledStage::DepthConvert { from, to } => {
            for px in chunk.iter_mut() {
                *px = eval_depth_convert(*from, *to, *px);
            }
        }
        CompiledStage::Dither { levels, seed } => {
            for (k, px) in chunk.iter_mut().enumerate() {
                *px = eval_dither(base_x + k as u32, y, *levels, *seed, *px);
            }
        }
    }
}

#[inline]
fn eval_stage(stage: &CompiledStage, x: u32, y: u32, px: [f32; 4]) -> [f32; 4] {
    match stage {
        CompiledStage::DiagFma { mul, add } => [
            mul[0].mul_add(px[0], add[0]),
            mul[1].mul_add(px[1], add[1]),
            mul[2].mul_add(px[2], add[2]),
            mul[3].mul_add(px[3], add[3]),
        ],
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
        CompiledStage::Clamp { min, max } => [
            px[0].clamp(min[0], max[0]),
            px[1].clamp(min[1], max[1]),
            px[2].clamp(min[2], max[2]),
            px[3].clamp(min[3], max[3]),
        ],
        CompiledStage::Gamma { gamma } => [
            px[0].max(0.0).powf(gamma[0]),
            px[1].max(0.0).powf(gamma[1]),
            px[2].max(0.0).powf(gamma[2]),
            px[3].max(0.0).powf(gamma[3]),
        ],
        CompiledStage::Levels {
            in_min,
            inv_in_range,
            gamma,
            out_min,
            out_range,
        } => {
            let mut out = [0.0f32; 4];
            for c in 0..4 {
                let t = ((px[c] - in_min[c]) * inv_in_range[c]).clamp(0.0, 1.0);
                out[c] = t.powf(gamma[c]).mul_add(out_range[c], out_min[c]);
            }
            out
        }
        CompiledStage::Premul => [px[0] * px[3], px[1] * px[3], px[2] * px[3], px[3]],
        CompiledStage::Unpremul => {
            let a = px[3];
            if a > 1e-7 {
                let inv = 1.0 / a;
                [px[0] * inv, px[1] * inv, px[2] * inv, a]
            } else {
                [0.0, 0.0, 0.0, a]
            }
        }
        CompiledStage::Swizzle { order } => [
            px[order[0] as usize],
            px[order[1] as usize],
            px[order[2] as usize],
            px[order[3] as usize],
        ],
        CompiledStage::DepthConvert { from, to } => eval_depth_convert(*from, *to, px),
        CompiledStage::Dither { levels, seed } => eval_dither(x, y, *levels, *seed, px),
    }
}

fn eval_single_op(op: &Op, x: u32, y: u32, px: [f32; 4]) -> [f32; 4] {
    let stage = op_to_stage(op);
    eval_stage(&stage, x, y, px)
}

#[inline]
fn eval_depth_convert(from: SampleType, to: SampleType, px: [f32; 4]) -> [f32; 4] {
    if from == to {
        return px;
    }
    match to {
        SampleType::U8 => {
            let mut out = [0.0f32; 4];
            for c in 0..4 {
                out[c] = (px[c].clamp(0.0, 1.0) * 255.0).round() / 255.0;
            }
            out
        }
        SampleType::U16 => {
            let mut out = [0.0f32; 4];
            for c in 0..4 {
                out[c] = (px[c].clamp(0.0, 1.0) * 65535.0).round() / 65535.0;
            }
            out
        }
        SampleType::F16 | SampleType::F32 => px,
    }
}

#[inline]
fn eval_dither(x: u32, y: u32, levels: u16, seed: u64, px: [f32; 4]) -> [f32; 4] {
    let scale = f32::from(levels - 1);
    let inv_scale = 1.0 / scale;
    let mut h = seed
        ^ (u64::from(x).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ (u64::from(y).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    let u = ((h & 0xFFFF) as f32) / 65535.0 - 0.5;
    let mut out = [0.0f32; 4];
    for c in 0..4 {
        out[c] = (px[c].clamp(0.0, 1.0) * scale + u)
            .round()
            .clamp(0.0, scale)
            * inv_scale;
    }
    out
}

/// Register built-in fusible ops into an [`OpRegistry`] for runtime schema introspection.
pub fn register_builtin_ops(registry: &mut OpRegistry) -> ImgResult<()> {
    let descriptors = [
        OpDescriptor {
            id: "exposure".to_owned(),
            category: "color".to_owned(),
            description: "Adjust exposure in photographic EV stops (2^ev)".to_owned(),
            halo_radius: 0,
            is_fusible: true,
            supports_sparse_mask: true,
            origin: CodecOrigin::Builtin,
            parameters: vec![OpParameterSchema {
                name: "ev".to_owned(),
                description: "Exposure compensation in EV".to_owned(),
                required: true,
                kind: OpParameterKind::Float {
                    min: -20.0,
                    max: 20.0,
                    default: 0.0,
                },
            }],
        },
        OpDescriptor {
            id: "clamp".to_owned(),
            category: "pointwise".to_owned(),
            description: "Clamp pixel channels to [min, max]".to_owned(),
            halo_radius: 0,
            is_fusible: true,
            supports_sparse_mask: true,
            origin: CodecOrigin::Builtin,
            parameters: vec![],
        },
        OpDescriptor {
            id: "gamma".to_owned(),
            category: "tone".to_owned(),
            description: "Apply per-channel gamma power curve".to_owned(),
            halo_radius: 0,
            is_fusible: true,
            supports_sparse_mask: true,
            origin: CodecOrigin::Builtin,
            parameters: vec![],
        },
        OpDescriptor {
            id: "color_matrix_3x3".to_owned(),
            category: "color".to_owned(),
            description: "Apply 3x3 linear RGB color matrix".to_owned(),
            halo_radius: 0,
            is_fusible: true,
            supports_sparse_mask: true,
            origin: CodecOrigin::Builtin,
            parameters: vec![],
        },
        OpDescriptor {
            id: "gaussian_blur".to_owned(),
            category: "stencil".to_owned(),
            description: "Masked separable Gaussian blur (ReadThrough or DomainRestricted)"
                .to_owned(),
            halo_radius: 16,
            is_fusible: false,
            supports_sparse_mask: true,
            origin: CodecOrigin::Builtin,
            parameters: vec![OpParameterSchema {
                name: "sigma".to_owned(),
                description: "Gaussian standard deviation in pixels".to_owned(),
                required: true,
                kind: OpParameterKind::Float {
                    min: 0.0,
                    max: 128.0,
                    default: 1.5,
                },
            }],
        },
    ];
    for desc in descriptors {
        registry.register(desc)?;
    }
    Ok(())
}
