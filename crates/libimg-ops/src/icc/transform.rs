//! Compiled ICC.1 v2/v4 color transform pipelines: matrix-shaper, Gray shaper,
//! `A2B`/`B2A` LUT pipelines (`lut8`/`lut16`/`mAB`/`mBA`, incl. `CMYK -> RGB`),
//! rendering-intent / `wtpt` / `chad` adaptation, and tetrahedral/trilinear CLUT interpolation.

use std::sync::Arc;

use libimg_core::{ImgError, ImgResult};

use super::curve::{
    CompiledCurve, CurveSource, FINE_LUT_LEN, FINE_LUT_SEGMENTS, ToneCurve, eval_u16_table,
    interp_fine_prescaled, interp_uniform,
};
use super::math::{
    D50_XYZ, PCS_XYZ_FROM_NORM, bradford_adapt, clamp_nonneg, invert_mat3, is_mat3_identity,
    lab_v2_to_v4_norm, lab_v4_norm_to_xyz, lab_v4_to_v2_norm, mat3_from_cols, mat3_to_f32,
    mul_mat3, mul_mat3_vec_f32, pcs_xyz_norm_to_xyz, sanitize_unit, split_index_frac, xyz_close,
    xyz_to_lab_v4_norm, xyz_to_pcs_xyz_norm,
};
use super::parse::{
    LegacyLut, LutStore, LutTag, MAX_LUT_CHANNELS, MultiLut, ParsedProfile, PcsSpace,
};
use super::{
    ClutInterpolation, ColorTransformOptions, LiveBudget, ProfileColorSpace, RenderingIntent,
};

/// Fast RGB->RGB matrix-shaper specialization with pre-scaled LUT paths.
#[derive(Debug, Clone)]
pub(super) struct MatrixShaperRgb {
    pub in_curves: [CompiledCurve; 3],
    pub matrix: [[f32; 3]; 3],
    matrix_fine: [[f32; 3]; 3],
    pub out_curves: [CompiledCurve; 3],
    in_u8: [[f32; 256]; 3],
    out_u8: Option<[Arc<Vec<u8>>; 3]>,
}

impl MatrixShaperRgb {
    fn new(
        in_curves: [CompiledCurve; 3],
        combined: &[[f64; 3]; 3],
        out_curves: [CompiledCurve; 3],
        live: &mut LiveBudget<'_>,
    ) -> ImgResult<Self> {
        let matrix = mat3_to_f32(combined);
        let matrix_fine = scale_mat3_f32(&matrix, FINE_LUT_SEGMENTS as f32);
        let mut in_u8 = [[0.0f32; 256]; 3];
        for (curve, lut) in in_curves.iter().zip(&mut in_u8) {
            curve.fill_u8_lut(lut);
        }
        let out_u8 = if let (Some(or), Some(og), Some(ob)) = (
            out_curves[0].as_fine_lut(),
            out_curves[1].as_fine_lut(),
            out_curves[2].as_fine_lut(),
        ) {
            let ur = quantize_fine_u8(or, live)?;
            let ug = if out_curves[0].same_fine_lut(&out_curves[1]) {
                Arc::clone(&ur)
            } else {
                quantize_fine_u8(og, live)?
            };
            let ub = if out_curves[0].same_fine_lut(&out_curves[2]) {
                Arc::clone(&ur)
            } else if out_curves[1].same_fine_lut(&out_curves[2]) {
                Arc::clone(&ug)
            } else {
                quantize_fine_u8(ob, live)?
            };
            Some([ur, ug, ub])
        } else {
            None
        };
        Ok(Self {
            in_curves,
            matrix,
            matrix_fine,
            out_curves,
            in_u8,
            out_u8,
        })
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn eval(&self, r: f32, g: f32, b: f32) -> [f32; 3] {
        let lr = self.in_curves[0].eval(r);
        let lg = self.in_curves[1].eval(g);
        let lb = self.in_curves[2].eval(b);
        let lin = mul_mat3_vec_f32(&self.matrix, [lr, lg, lb]);
        [
            sanitize_unit(self.out_curves[0].eval(lin[0])),
            sanitize_unit(self.out_curves[1].eval(lin[1])),
            sanitize_unit(self.out_curves[2].eval(lin[2])),
        ]
    }

    #[inline]
    pub(super) fn apply_rgb_f32(&self, src: &[[f32; 3]], dst: &mut [[f32; 3]]) {
        if let (Some(ir), Some(ig), Some(ib), Some(or), Some(og), Some(ob)) = (
            self.in_curves[0].as_uniform_lut(),
            self.in_curves[1].as_uniform_lut(),
            self.in_curves[2].as_uniform_lut(),
            self.out_curves[0].as_fine_lut(),
            self.out_curves[1].as_fine_lut(),
            self.out_curves[2].as_fine_lut(),
        ) {
            let m = self.matrix_fine;
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                let lr = interp_uniform(ir, s[0]);
                let lg = interp_uniform(ig, s[1]);
                let lb = interp_uniform(ib, s[2]);
                *d = [
                    interp_fine_prescaled(or, m[0][0] * lr + m[0][1] * lg + m[0][2] * lb),
                    interp_fine_prescaled(og, m[1][0] * lr + m[1][1] * lg + m[1][2] * lb),
                    interp_fine_prescaled(ob, m[2][0] * lr + m[2][1] * lg + m[2][2] * lb),
                ];
            }
            return;
        }
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            *d = self.eval(s[0], s[1], s[2]);
        }
    }

    #[inline]
    pub(super) fn apply_rgba_f32(&self, src: &[[f32; 4]], dst: &mut [[f32; 4]]) {
        if let (Some(ir), Some(ig), Some(ib), Some(or), Some(og), Some(ob)) = (
            self.in_curves[0].as_uniform_lut(),
            self.in_curves[1].as_uniform_lut(),
            self.in_curves[2].as_uniform_lut(),
            self.out_curves[0].as_fine_lut(),
            self.out_curves[1].as_fine_lut(),
            self.out_curves[2].as_fine_lut(),
        ) {
            let m = self.matrix_fine;
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                let lr = interp_uniform(ir, s[0]);
                let lg = interp_uniform(ig, s[1]);
                let lb = interp_uniform(ib, s[2]);
                *d = [
                    interp_fine_prescaled(or, m[0][0] * lr + m[0][1] * lg + m[0][2] * lb),
                    interp_fine_prescaled(og, m[1][0] * lr + m[1][1] * lg + m[1][2] * lb),
                    interp_fine_prescaled(ob, m[2][0] * lr + m[2][1] * lg + m[2][2] * lb),
                    s[3],
                ];
            }
            return;
        }
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            let [r, g, b] = self.eval(s[0], s[1], s[2]);
            *d = [r, g, b, s[3]];
        }
    }

    #[inline]
    pub(super) fn apply_rgba_f32_in_place(&self, pixels: &mut [[f32; 4]]) {
        if let (Some(ir), Some(ig), Some(ib), Some(or), Some(og), Some(ob)) = (
            self.in_curves[0].as_uniform_lut(),
            self.in_curves[1].as_uniform_lut(),
            self.in_curves[2].as_uniform_lut(),
            self.out_curves[0].as_fine_lut(),
            self.out_curves[1].as_fine_lut(),
            self.out_curves[2].as_fine_lut(),
        ) {
            let m = self.matrix_fine;
            for px in pixels.iter_mut() {
                let lr = interp_uniform(ir, px[0]);
                let lg = interp_uniform(ig, px[1]);
                let lb = interp_uniform(ib, px[2]);
                *px = [
                    interp_fine_prescaled(or, m[0][0] * lr + m[0][1] * lg + m[0][2] * lb),
                    interp_fine_prescaled(og, m[1][0] * lr + m[1][1] * lg + m[1][2] * lb),
                    interp_fine_prescaled(ob, m[2][0] * lr + m[2][1] * lg + m[2][2] * lb),
                    px[3],
                ];
            }
            return;
        }
        for px in pixels.iter_mut() {
            let [r, g, b] = self.eval(px[0], px[1], px[2]);
            px[0] = r;
            px[1] = g;
            px[2] = b;
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn out_u8_arrays(&self) -> Option<[&[u8; FINE_LUT_LEN]; 3]> {
        let [r, g, b] = self.out_u8.as_ref()?;
        Some([
            r.as_slice().try_into().ok()?,
            g.as_slice().try_into().ok()?,
            b.as_slice().try_into().ok()?,
        ])
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn eval_u8(&self, r: u8, g: u8, b: u8) -> [u8; 3] {
        let lr = self.in_u8[0][usize::from(r)];
        let lg = self.in_u8[1][usize::from(g)];
        let lb = self.in_u8[2][usize::from(b)];
        if let Some([or, og, ob]) = self.out_u8_arrays() {
            let m = self.matrix_fine;
            return [
                lookup_u8_fine(or, m[0][0] * lr + m[0][1] * lg + m[0][2] * lb),
                lookup_u8_fine(og, m[1][0] * lr + m[1][1] * lg + m[1][2] * lb),
                lookup_u8_fine(ob, m[2][0] * lr + m[2][1] * lg + m[2][2] * lb),
            ];
        }
        let lin = mul_mat3_vec_f32(&self.matrix, [lr, lg, lb]);
        [
            (sanitize_unit(self.out_curves[0].eval(lin[0])) * 255.0).round() as u8,
            (sanitize_unit(self.out_curves[1].eval(lin[1])) * 255.0).round() as u8,
            (sanitize_unit(self.out_curves[2].eval(lin[2])) * 255.0).round() as u8,
        ]
    }

    #[inline]
    pub(super) fn apply_rgb_u8(&self, src: &[[u8; 3]], dst: &mut [[u8; 3]]) {
        if let Some([or, og, ob]) = self.out_u8_arrays() {
            let [ir, ig, ib] = &self.in_u8;
            let m = self.matrix_fine;
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                let lr = ir[usize::from(s[0])];
                let lg = ig[usize::from(s[1])];
                let lb = ib[usize::from(s[2])];
                *d = [
                    lookup_u8_fine(or, m[0][0] * lr + m[0][1] * lg + m[0][2] * lb),
                    lookup_u8_fine(og, m[1][0] * lr + m[1][1] * lg + m[1][2] * lb),
                    lookup_u8_fine(ob, m[2][0] * lr + m[2][1] * lg + m[2][2] * lb),
                ];
            }
            return;
        }
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            *d = self.eval_u8(s[0], s[1], s[2]);
        }
    }

    #[inline]
    pub(super) fn apply_rgba_u8(&self, src: &[[u8; 4]], dst: &mut [[u8; 4]]) {
        if let Some([or, og, ob]) = self.out_u8_arrays() {
            let [ir, ig, ib] = &self.in_u8;
            let m = self.matrix_fine;
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                let lr = ir[usize::from(s[0])];
                let lg = ig[usize::from(s[1])];
                let lb = ib[usize::from(s[2])];
                *d = [
                    lookup_u8_fine(or, m[0][0] * lr + m[0][1] * lg + m[0][2] * lb),
                    lookup_u8_fine(og, m[1][0] * lr + m[1][1] * lg + m[1][2] * lb),
                    lookup_u8_fine(ob, m[2][0] * lr + m[2][1] * lg + m[2][2] * lb),
                    s[3],
                ];
            }
            return;
        }
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            let [r, g, b] = self.eval_u8(s[0], s[1], s[2]);
            *d = [r, g, b, s[3]];
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn lookup_u8_fine(tbl: &[u8; FINE_LUT_LEN], scaled: f32) -> u8 {
    const BIAS: f32 = 12_582_912.0;
    const BIAS_BITS: u32 = 0x4b40_0000;
    let s = clamp_nonneg(scaled, FINE_LUT_SEGMENTS as f32);
    let idx = ((s + BIAS).to_bits().wrapping_sub(BIAS_BITS) as usize).min(FINE_LUT_SEGMENTS);
    tbl[idx]
}

#[inline]
fn scale_mat3_f32(m: &[[f32; 3]; 3], s: f32) -> [[f32; 3]; 3] {
    [
        [m[0][0] * s, m[0][1] * s, m[0][2] * s],
        [m[1][0] * s, m[1][1] * s, m[1][2] * s],
        [m[2][0] * s, m[2][1] * s, m[2][2] * s],
    ]
}

fn quantize_fine_u8(
    src: &[f32; FINE_LUT_LEN],
    live: &mut LiveBudget<'_>,
) -> ImgResult<Arc<Vec<u8>>> {
    let mut out = live.alloc_vec::<u8>(FINE_LUT_LEN)?;
    for &v in src {
        out.push((sanitize_unit(v) * 255.0 + 0.5) as u8);
    }
    Ok(Arc::new(out))
}

/// Fast Gray->RGB shaper (for XYZ or Lab Gray source to RGB matrix-shaper destination).
#[derive(Debug, Clone)]
pub(super) struct GrayShaperToRgb {
    in_curve: CompiledCurve,
    src_is_lab: bool,
    /// Linear RGB vector corresponding to unit D50 white (`dst_inv * abs_mat * D50`).
    white_to_rgb: [f32; 3],
    out_curves: [CompiledCurve; 3],
}

impl GrayShaperToRgb {
    #[inline]
    pub(super) fn eval(&self, g: f32) -> [f32; 3] {
        let v = self.in_curve.eval(g);
        let y = if self.src_is_lab {
            lab_v4_norm_to_xyz([v, 128.0 / 255.0, 128.0 / 255.0])[1]
        } else {
            v
        };
        [
            sanitize_unit(self.out_curves[0].eval(y * self.white_to_rgb[0])),
            sanitize_unit(self.out_curves[1].eval(y * self.white_to_rgb[1])),
            sanitize_unit(self.out_curves[2].eval(y * self.white_to_rgb[2])),
        ]
    }
}

/// Fast Gray->Gray shaper.
#[derive(Debug, Clone)]
pub(super) struct GrayShaperToGray {
    in_curve: CompiledCurve,
    src_is_lab: bool,
    dst_is_lab: bool,
    y_scale: f32,
    out_curve: CompiledCurve,
}

impl GrayShaperToGray {
    #[inline]
    pub(super) fn eval(&self, g: f32) -> f32 {
        let v = self.in_curve.eval(g);
        let y = if self.src_is_lab {
            lab_v4_norm_to_xyz([v, 128.0 / 255.0, 128.0 / 255.0])[1]
        } else {
            v
        } * self.y_scale;
        let dst_in = if self.dst_is_lab {
            xyz_to_lab_v4_norm([y * (D50_XYZ[0] as f32), y, y * (D50_XYZ[2] as f32)])[0]
        } else {
            y
        };
        sanitize_unit(self.out_curve.eval(dst_in))
    }
}

#[derive(Debug, Clone)]
struct CompiledClut {
    in_channels: usize,
    out_channels: usize,
    grid: [usize; MAX_LUT_CHANNELS],
    store: LutStore,
    interp: ClutInterpolation,
}

impl CompiledClut {
    #[inline]
    fn eval(&self, input: &[f32; MAX_LUT_CHANNELS]) -> [f32; MAX_LUT_CHANNELS] {
        match self.in_channels {
            1 => interp_clut_1d(&self.store, self.grid[0], self.out_channels, input[0]),
            3 => interp_clut_3d(
                &self.store,
                [self.grid[0], self.grid[1], self.grid[2]],
                self.out_channels,
                [input[0], input[1], input[2]],
                self.interp,
            ),
            4 => interp_clut_4d(
                &self.store,
                self.grid,
                self.out_channels,
                *input,
                self.interp,
            ),
            _ => [0.0; MAX_LUT_CHANNELS],
        }
    }
}

#[derive(Debug, Clone)]
struct CompiledLegacyLut {
    in_channels: usize,
    out_channels: usize,
    /// Applied only when input is PCSXYZ (ICC.1:2022 §10.10–10.11).
    pre_matrix: Option<[[f32; 3]; 3]>,
    in_identity: bool,
    out_identity: bool,
    in_curves: Vec<CompiledCurve>,
    clut: CompiledClut,
    out_curves: Vec<CompiledCurve>,
}

impl CompiledLegacyLut {
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn eval(&self, mut v: [f32; MAX_LUT_CHANNELS]) -> [f32; MAX_LUT_CHANNELS] {
        if let Some(ref m) = self.pre_matrix {
            let mv = mul_mat3_vec_f32(m, [v[0], v[1], v[2]]);
            v[0] = sanitize_unit(mv[0]);
            v[1] = sanitize_unit(mv[1]);
            v[2] = sanitize_unit(mv[2]);
        }
        if !self.in_identity {
            for (slot, curve) in v.iter_mut().zip(&self.in_curves).take(self.in_channels) {
                *slot = sanitize_unit(curve.eval(*slot));
            }
        }
        let mut out = self.clut.eval(&v);
        if !self.out_identity {
            for (slot, curve) in out.iter_mut().zip(&self.out_curves).take(self.out_channels) {
                *slot = sanitize_unit(curve.eval(*slot));
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
struct CompiledMultiLut {
    is_a_to_b: bool,
    b_curves: Vec<CompiledCurve>,
    matrix: Option<([[f32; 3]; 3], [f32; 3])>,
    m_curves: Option<Vec<CompiledCurve>>,
    clut: Option<CompiledClut>,
    a_curves: Option<Vec<CompiledCurve>>,
}

impl CompiledMultiLut {
    #[inline]
    fn eval(&self, mut v: [f32; MAX_LUT_CHANNELS]) -> [f32; MAX_LUT_CHANNELS] {
        if self.is_a_to_b {
            // A -> CLUT -> M -> Matrix -> B
            if let (Some(a_curves), Some(clut)) = (&self.a_curves, &self.clut) {
                for (slot, curve) in v.iter_mut().zip(a_curves) {
                    *slot = sanitize_unit(curve.eval(*slot));
                }
                v = clut.eval(&v);
            }
            if let (Some(m_curves), Some((mat, bias))) = (&self.m_curves, &self.matrix) {
                for (slot, curve) in v.iter_mut().zip(m_curves) {
                    *slot = sanitize_unit(curve.eval(*slot));
                }
                let mv = mul_mat3_vec_f32(mat, [v[0], v[1], v[2]]);
                v[0] = sanitize_unit(mv[0] + bias[0]);
                v[1] = sanitize_unit(mv[1] + bias[1]);
                v[2] = sanitize_unit(mv[2] + bias[2]);
            }
            for (slot, curve) in v.iter_mut().zip(&self.b_curves) {
                *slot = sanitize_unit(curve.eval(*slot));
            }
        } else {
            // B -> Matrix -> M -> CLUT -> A
            for (slot, curve) in v.iter_mut().zip(&self.b_curves) {
                *slot = sanitize_unit(curve.eval(*slot));
            }
            if let (Some((mat, bias)), Some(m_curves)) = (&self.matrix, &self.m_curves) {
                let mv = mul_mat3_vec_f32(mat, [v[0], v[1], v[2]]);
                v[0] = sanitize_unit(mv[0] + bias[0]);
                v[1] = sanitize_unit(mv[1] + bias[1]);
                v[2] = sanitize_unit(mv[2] + bias[2]);
                for (slot, curve) in v.iter_mut().zip(m_curves) {
                    *slot = sanitize_unit(curve.eval(*slot));
                }
            }
            if let (Some(clut), Some(a_curves)) = (&self.clut, &self.a_curves) {
                v = clut.eval(&v);
                for (slot, curve) in v.iter_mut().zip(a_curves) {
                    *slot = sanitize_unit(curve.eval(*slot));
                }
            }
        }
        v
    }
}

#[derive(Debug, Clone)]
enum CompiledLut {
    Legacy(CompiledLegacyLut),
    Multi(CompiledMultiLut),
}

impl CompiledLut {
    #[inline]
    fn eval(&self, v: [f32; MAX_LUT_CHANNELS]) -> [f32; MAX_LUT_CHANNELS] {
        match self {
            Self::Legacy(l) => l.eval(v),
            Self::Multi(m) => m.eval(v),
        }
    }
}

#[derive(Debug, Clone)]
enum SrcStage {
    RgbMatrix {
        curves: [CompiledCurve; 3],
        to_xyz: [[f32; 3]; 3],
    },
    GrayShaper {
        curve: CompiledCurve,
        is_lab: bool,
    },
    Lut {
        lut: CompiledLut,
        pcs: PcsSpace,
        v2_lab: bool,
    },
}

#[derive(Debug, Clone)]
enum DstStage {
    RgbMatrix {
        from_xyz: [[f32; 3]; 3],
        curves: [CompiledCurve; 3],
    },
    GrayShaper {
        curve: CompiledCurve,
        is_lab: bool,
    },
    Lut {
        lut: CompiledLut,
        pcs: PcsSpace,
        v2_lab: bool,
    },
}

/// General device -> PCS -> device pipeline supporting LUT tags and `CMYK -> RGB`.
#[derive(Debug, Clone)]
pub(super) struct LutPipeline {
    src: SrcStage,
    /// Optional XYZ-space adaptation matrix (e.g. ICC-absolute colorimetric white-point scaling).
    pcs_xyz_matrix: Option<[[f32; 3]; 3]>,
    dst: DstStage,
}

impl LutPipeline {
    /// Fast batch path for interleaved `RGB -> RGB` `f32` slices.
    pub(super) fn apply_rgb_f32(&self, src: &[[f32; 3]], dst: &mut [[f32; 3]]) {
        if self.pcs_xyz_matrix.is_none()
            && let (
                SrcStage::Lut {
                    lut: CompiledLut::Legacy(leg),
                    pcs,
                    v2_lab,
                },
                DstStage::RgbMatrix { from_xyz, curves },
            ) = (&self.src, &self.dst)
            && leg.pre_matrix.is_none()
            && leg.in_identity
            && leg.out_identity
            && leg.clut.grid[0] >= 2
            && let LutStore::U16(ref clut_vec) = leg.clut.store
            && let (Some(or), Some(og), Some(ob)) = (
                curves[0].as_fine_lut(),
                curves[1].as_fine_lut(),
                curves[2].as_fine_lut(),
            )
        {
            let clut = clut_vec.as_slice();
            let g = leg.clut.grid[0];
            let last = g - 1;
            let last_f = last as f32;
            let sy = g * 3;
            let sx = g * sy;
            let interp = leg.clut.interp;
            match pcs {
                PcsSpace::Xyz => {
                    let m =
                        scale_mat3_f32(from_xyz, PCS_XYZ_FROM_NORM * (FINE_LUT_SEGMENTS as f32));
                    for (s, d) in src.iter().zip(dst.iter_mut()) {
                        let (ix, dx) = split_index_frac(s[0] * last_f, last);
                        let (iy, dy) = split_index_frac(s[1] * last_f, last);
                        let (iz, dz) = split_index_frac(s[2] * last_f, last);
                        let p = interp_cube_3d_u16_3(
                            clut,
                            ix * sx + iy * sy + iz * 3,
                            [sx, sy, 3],
                            [dx, dy, dz],
                            interp,
                        );
                        *d = [
                            interp_fine_prescaled(
                                or,
                                m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2],
                            ),
                            interp_fine_prescaled(
                                og,
                                m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2],
                            ),
                            interp_fine_prescaled(
                                ob,
                                m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2],
                            ),
                        ];
                    }
                }
                PcsSpace::Lab => {
                    let m = scale_mat3_f32(from_xyz, FINE_LUT_SEGMENTS as f32);
                    let is_v2 = *v2_lab;
                    for (s, d) in src.iter().zip(dst.iter_mut()) {
                        let (ix, dx) = split_index_frac(s[0] * last_f, last);
                        let (iy, dy) = split_index_frac(s[1] * last_f, last);
                        let (iz, dz) = split_index_frac(s[2] * last_f, last);
                        let p = interp_cube_3d_u16_3(
                            clut,
                            ix * sx + iy * sy + iz * 3,
                            [sx, sy, 3],
                            [dx, dy, dz],
                            interp,
                        );
                        let lab = if is_v2 { lab_v2_to_v4_norm(p) } else { p };
                        let xyz = lab_v4_norm_to_xyz(lab);
                        *d = [
                            interp_fine_prescaled(
                                or,
                                m[0][0] * xyz[0] + m[0][1] * xyz[1] + m[0][2] * xyz[2],
                            ),
                            interp_fine_prescaled(
                                og,
                                m[1][0] * xyz[0] + m[1][1] * xyz[1] + m[1][2] * xyz[2],
                            ),
                            interp_fine_prescaled(
                                ob,
                                m[2][0] * xyz[0] + m[2][1] * xyz[1] + m[2][2] * xyz[2],
                            ),
                        ];
                    }
                }
            }
            return;
        }
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            let out = self.eval([
                sanitize_unit(s[0]),
                sanitize_unit(s[1]),
                sanitize_unit(s[2]),
                0.0,
            ]);
            *d = [out[0], out[1], out[2]];
        }
    }

    /// Fast batch path for interleaved `CMYK -> RGB` `f32` slices.
    pub(super) fn apply_cmyk_f32(&self, src: &[[f32; 4]], dst: &mut [[f32; 3]]) {
        if self.pcs_xyz_matrix.is_none()
            && let (
                SrcStage::Lut {
                    lut: CompiledLut::Legacy(leg),
                    pcs,
                    v2_lab,
                },
                DstStage::RgbMatrix { from_xyz, curves },
            ) = (&self.src, &self.dst)
            && leg.pre_matrix.is_none()
            && leg.in_channels == 4
            && leg.out_channels == 3
            && leg.clut.grid[0] >= 2
            && let LutStore::U16(ref clut_vec) = leg.clut.store
            && let (Some(or), Some(og), Some(ob)) = (
                curves[0].as_fine_lut(),
                curves[1].as_fine_lut(),
                curves[2].as_fine_lut(),
            )
        {
            fn as_u16(c: &CompiledCurve) -> Option<&[u16]> {
                match c {
                    CompiledCurve::TableU16 { data, offset, len } => {
                        Some(&data[*offset..*offset + *len])
                    }
                    _ => None,
                }
            }
            let in_tbl = [
                as_u16(&leg.in_curves[0]),
                as_u16(&leg.in_curves[1]),
                as_u16(&leg.in_curves[2]),
                as_u16(&leg.in_curves[3]),
            ];
            let out_tbl = [
                as_u16(&leg.out_curves[0]),
                as_u16(&leg.out_curves[1]),
                as_u16(&leg.out_curves[2]),
            ];
            let clut = clut_vec.as_slice();
            let g = leg.clut.grid[0];
            let last = g - 1;
            let last_f = last as f32;
            let sy = g * 3;
            let sm = g * sy;
            let sc = g * sm;
            let interp = leg.clut.interp;
            let is_lab = *pcs == PcsSpace::Lab;
            let is_v2 = *v2_lab;
            let scale = if is_lab {
                FINE_LUT_SEGMENTS as f32
            } else {
                PCS_XYZ_FROM_NORM * (FINE_LUT_SEGMENTS as f32)
            };
            let m = scale_mat3_f32(from_xyz, scale);
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                let uc = in_tbl[0].map_or(s[0], |t| eval_u16_table(t, s[0]));
                let um = in_tbl[1].map_or(s[1], |t| eval_u16_table(t, s[1]));
                let uy = in_tbl[2].map_or(s[2], |t| eval_u16_table(t, s[2]));
                let uk = in_tbl[3].map_or(s[3], |t| eval_u16_table(t, s[3]));
                let (ic, dc) = split_index_frac(uc * last_f, last);
                let (im, dm) = split_index_frac(um * last_f, last);
                let (iy, dy) = split_index_frac(uy * last_f, last);
                let (ik, dk) = split_index_frac(uk * last_f, last);
                let base0 = ic * sc + im * sm + iy * sy + ik * 3;
                let mut p = if interp == ClutInterpolation::Tetrahedral {
                    const INV: f32 = 1.0 / 65535.0;
                    let (i1, i2, w0, w1, w2, w3) = tetra_weights(sc, sm, sy, dc, dm, dy);
                    let a = &clut[base0..base0 + 6];
                    let b = &clut[base0 + i1..base0 + i1 + 6];
                    let c = &clut[base0 + i2..base0 + i2 + 6];
                    let p3 = base0 + sc + sm + sy;
                    let e = &clut[p3..p3 + 6];
                    let k0 = (1.0 - dk) * INV;
                    let k1 = dk * INV;
                    let mut out = [0.0f32; 3];
                    for ch in 0..3 {
                        let t0 = w0 * f32::from(a[ch])
                            + w1 * f32::from(b[ch])
                            + w2 * f32::from(c[ch])
                            + w3 * f32::from(e[ch]);
                        let t1 = w0 * f32::from(a[ch + 3])
                            + w1 * f32::from(b[ch + 3])
                            + w2 * f32::from(c[ch + 3])
                            + w3 * f32::from(e[ch + 3]);
                        out[ch] = t0 * k0 + t1 * k1;
                    }
                    out
                } else {
                    let frac = [dc, dm, dy];
                    let v0 = interp_cube_3d_u16_3(clut, base0, [sc, sm, sy], frac, interp);
                    let v1 = interp_cube_3d_u16_3(clut, base0 + 3, [sc, sm, sy], frac, interp);
                    [
                        v0[0] + (v1[0] - v0[0]) * dk,
                        v0[1] + (v1[1] - v0[1]) * dk,
                        v0[2] + (v1[2] - v0[2]) * dk,
                    ]
                };
                if let Some(t) = out_tbl[0] {
                    p[0] = eval_u16_table(t, p[0]);
                }
                if let Some(t) = out_tbl[1] {
                    p[1] = eval_u16_table(t, p[1]);
                }
                if let Some(t) = out_tbl[2] {
                    p[2] = eval_u16_table(t, p[2]);
                }
                let xyz = if is_lab {
                    let lab = if is_v2 { lab_v2_to_v4_norm(p) } else { p };
                    lab_v4_norm_to_xyz(lab)
                } else {
                    p
                };
                *d = [
                    interp_fine_prescaled(
                        or,
                        m[0][0] * xyz[0] + m[0][1] * xyz[1] + m[0][2] * xyz[2],
                    ),
                    interp_fine_prescaled(
                        og,
                        m[1][0] * xyz[0] + m[1][1] * xyz[1] + m[1][2] * xyz[2],
                    ),
                    interp_fine_prescaled(
                        ob,
                        m[2][0] * xyz[0] + m[2][1] * xyz[1] + m[2][2] * xyz[2],
                    ),
                ];
            }
            return;
        }
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            let out = self.eval([
                sanitize_unit(s[0]),
                sanitize_unit(s[1]),
                sanitize_unit(s[2]),
                sanitize_unit(s[3]),
            ]);
            *d = [out[0], out[1], out[2]];
        }
    }

    #[inline]
    pub(super) fn eval(&self, input: [f32; MAX_LUT_CHANNELS]) -> [f32; MAX_LUT_CHANNELS] {
        // Fast path: Lab LUT -> Lab LUT with no XYZ-space adaptation avoids Lab<->XYZ round-trip.
        if self.pcs_xyz_matrix.is_none()
            && let (
                SrcStage::Lut {
                    lut: s_lut,
                    pcs: PcsSpace::Lab,
                    v2_lab: s_v2,
                },
                DstStage::Lut {
                    lut: d_lut,
                    pcs: PcsSpace::Lab,
                    v2_lab: d_v2,
                },
            ) = (&self.src, &self.dst)
        {
            let raw = s_lut.eval(input);
            let mut lab = [raw[0], raw[1], raw[2]];
            if *s_v2 && !*d_v2 {
                lab = lab_v2_to_v4_norm(lab);
            } else if !*s_v2 && *d_v2 {
                lab = lab_v4_to_v2_norm(lab);
            }
            return d_lut.eval([lab[0], lab[1], lab[2], 0.0]);
        }

        let mut xyz = match &self.src {
            SrcStage::RgbMatrix { curves, to_xyz } => {
                let lin = [
                    curves[0].eval(input[0]),
                    curves[1].eval(input[1]),
                    curves[2].eval(input[2]),
                ];
                mul_mat3_vec_f32(to_xyz, lin)
            }
            SrcStage::GrayShaper { curve, is_lab } => {
                let v = curve.eval(input[0]);
                if *is_lab {
                    lab_v4_norm_to_xyz([v, 128.0 / 255.0, 128.0 / 255.0])
                } else {
                    [
                        v * (D50_XYZ[0] as f32),
                        v * (D50_XYZ[1] as f32),
                        v * (D50_XYZ[2] as f32),
                    ]
                }
            }
            SrcStage::Lut { lut, pcs, v2_lab } => {
                let raw = lut.eval(input);
                let p = [raw[0], raw[1], raw[2]];
                match pcs {
                    PcsSpace::Xyz => pcs_xyz_norm_to_xyz(p),
                    PcsSpace::Lab => {
                        let lab = if *v2_lab { lab_v2_to_v4_norm(p) } else { p };
                        lab_v4_norm_to_xyz(lab)
                    }
                }
            }
        };

        if let Some(ref m) = self.pcs_xyz_matrix {
            xyz = mul_mat3_vec_f32(m, xyz);
        }

        match &self.dst {
            DstStage::RgbMatrix { from_xyz, curves } => {
                let lin = mul_mat3_vec_f32(from_xyz, xyz);
                [
                    sanitize_unit(curves[0].eval(lin[0])),
                    sanitize_unit(curves[1].eval(lin[1])),
                    sanitize_unit(curves[2].eval(lin[2])),
                    0.0,
                ]
            }
            DstStage::GrayShaper { curve, is_lab } => {
                let v = if *is_lab {
                    xyz_to_lab_v4_norm(xyz)[0]
                } else {
                    xyz[1]
                };
                [sanitize_unit(curve.eval(v)), 0.0, 0.0, 0.0]
            }
            DstStage::Lut { lut, pcs, v2_lab } => {
                let p = match pcs {
                    PcsSpace::Xyz => xyz_to_pcs_xyz_norm(xyz),
                    PcsSpace::Lab => {
                        let lab = xyz_to_lab_v4_norm(xyz);
                        if *v2_lab { lab_v4_to_v2_norm(lab) } else { lab }
                    }
                };
                lut.eval([p[0], p[1], p[2], 0.0])
            }
        }
    }
}

/// Compiled transform execution backend.
#[derive(Debug, Clone)]
pub(super) enum CompiledKind {
    Identity,
    MatrixShaperRgb(Box<MatrixShaperRgb>),
    GrayShaperToRgb(Box<GrayShaperToRgb>),
    GrayShaperToGray(Box<GrayShaperToGray>),
    PipelineRgbToRgb(Box<LutPipeline>),
    PipelineGrayToRgb(Box<LutPipeline>),
    PipelineGrayToGray(Box<LutPipeline>),
    PipelineCmykToRgb(Box<LutPipeline>),
}

/// Compile a transform from `src` to `dst` under `options` and `live`.
pub(super) fn compile_transform(
    src: &ParsedProfile,
    dst: &ParsedProfile,
    options: ColorTransformOptions,
    live: &mut LiveBudget<'_>,
) -> ImgResult<CompiledKind> {
    let intent = options.rendering_intent;
    let abs_mat = compute_pcs_adaptation(src, dst, intent)?;
    let src_lut = src.select_a_to_b(intent);
    let dst_lut = dst.select_b_to_a(intent);

    match (src.color_space, dst.color_space) {
        (ProfileColorSpace::Rgb, ProfileColorSpace::Rgb) => {
            if src_lut.is_none() && dst_lut.is_none() {
                let src_to_xyz = rgb_to_xyz_d50(src)?;
                let dst_to_xyz = rgb_to_xyz_d50(dst)?;
                let dst_from_xyz = invert_mat3(&dst_to_xyz).ok_or_else(|| {
                    ImgError::malformed("destination ICC RGB colorant matrix is singular", None)
                })?;
                let combined = match abs_mat {
                    Some(ref a) => mul_mat3(&dst_from_xyz, &mul_mat3(a, &src_to_xyz)),
                    None => mul_mat3(&dst_from_xyz, &src_to_xyz),
                };
                let in_curves = compile_rgb_curves(src, true, live)?;
                let out_curves = compile_rgb_curves(dst, false, live)?;
                let ms = MatrixShaperRgb::new(in_curves, &combined, out_curves, live)?;
                Ok(CompiledKind::MatrixShaperRgb(Box::new(ms)))
            } else {
                let pipe = compile_pipeline(src, dst, src_lut, dst_lut, abs_mat, options, live)?;
                Ok(CompiledKind::PipelineRgbToRgb(Box::new(pipe)))
            }
        }
        (ProfileColorSpace::Gray, ProfileColorSpace::Rgb) => {
            if src_lut.is_none() && dst_lut.is_none() {
                let in_curve = compile_gray_curve(src, true, live)?;
                let dst_to_xyz = rgb_to_xyz_d50(dst)?;
                let dst_from_xyz = invert_mat3(&dst_to_xyz).ok_or_else(|| {
                    ImgError::malformed("destination ICC RGB colorant matrix is singular", None)
                })?;
                let m = match abs_mat {
                    Some(ref a) => mul_mat3(&dst_from_xyz, a),
                    None => dst_from_xyz,
                };
                let w = [
                    (m[0][0] * D50_XYZ[0] + m[0][1] * D50_XYZ[1] + m[0][2] * D50_XYZ[2]) as f32,
                    (m[1][0] * D50_XYZ[0] + m[1][1] * D50_XYZ[1] + m[1][2] * D50_XYZ[2]) as f32,
                    (m[2][0] * D50_XYZ[0] + m[2][1] * D50_XYZ[1] + m[2][2] * D50_XYZ[2]) as f32,
                ];
                let out_curves = compile_rgb_curves(dst, false, live)?;
                Ok(CompiledKind::GrayShaperToRgb(Box::new(GrayShaperToRgb {
                    in_curve,
                    src_is_lab: src.pcs == PcsSpace::Lab,
                    white_to_rgb: w,
                    out_curves,
                })))
            } else {
                let pipe = compile_pipeline(src, dst, src_lut, dst_lut, abs_mat, options, live)?;
                Ok(CompiledKind::PipelineGrayToRgb(Box::new(pipe)))
            }
        }
        (ProfileColorSpace::Gray, ProfileColorSpace::Gray) => {
            if src_lut.is_none() && dst_lut.is_none() {
                let in_curve = compile_gray_curve(src, true, live)?;
                let out_curve = compile_gray_curve(dst, false, live)?;
                let y_scale = abs_mat.map_or(1.0, |a| {
                    (a[1][0] * D50_XYZ[0] + a[1][1] * D50_XYZ[1] + a[1][2] * D50_XYZ[2]) as f32
                });
                Ok(CompiledKind::GrayShaperToGray(Box::new(GrayShaperToGray {
                    in_curve,
                    src_is_lab: src.pcs == PcsSpace::Lab,
                    dst_is_lab: dst.pcs == PcsSpace::Lab,
                    y_scale,
                    out_curve,
                })))
            } else {
                let pipe = compile_pipeline(src, dst, src_lut, dst_lut, abs_mat, options, live)?;
                Ok(CompiledKind::PipelineGrayToGray(Box::new(pipe)))
            }
        }
        (ProfileColorSpace::Cmyk, ProfileColorSpace::Rgb) => {
            if src_lut.is_none() {
                return Err(ImgError::malformed(
                    "CMYK ICC source profile has no A2B0/A2B1/A2B2 LUT tag",
                    None,
                ));
            }
            let pipe = compile_pipeline(src, dst, src_lut, dst_lut, abs_mat, options, live)?;
            Ok(CompiledKind::PipelineCmykToRgb(Box::new(pipe)))
        }
        (ProfileColorSpace::Rgb, ProfileColorSpace::Gray) => Err(ImgError::unsupported(
            "RGB-to-Gray ICC color transform is not supported",
            None,
        )),
        (s, d) => Err(ImgError::unsupported(
            format!("{s:?}-to-{d:?} ICC color transform is not supported"),
            None,
        )),
    }
}

fn compile_pipeline(
    src: &ParsedProfile,
    dst: &ParsedProfile,
    src_lut: Option<&Arc<LutTag>>,
    dst_lut: Option<&Arc<LutTag>>,
    abs_mat: Option<[[f64; 3]; 3]>,
    options: ColorTransformOptions,
    live: &mut LiveBudget<'_>,
) -> ImgResult<LutPipeline> {
    let src_stage = if let Some(lut) = src_lut {
        SrcStage::Lut {
            lut: compile_lut(lut, true, false, options.interpolation, live)?,
            pcs: src.pcs,
            v2_lab: lut.uses_v2_lab_encoding(),
        }
    } else {
        match src.color_space {
            ProfileColorSpace::Rgb => SrcStage::RgbMatrix {
                curves: compile_rgb_curves(src, true, live)?,
                to_xyz: mat3_to_f32(&rgb_to_xyz_d50(src)?),
            },
            ProfileColorSpace::Gray => SrcStage::GrayShaper {
                curve: compile_gray_curve(src, true, live)?,
                is_lab: src.pcs == PcsSpace::Lab,
            },
            ProfileColorSpace::Cmyk => {
                return Err(ImgError::malformed(
                    "CMYK ICC source profile has no A2B LUT tag",
                    None,
                ));
            }
        }
    };

    let dst_stage = if let Some(lut) = dst_lut {
        DstStage::Lut {
            lut: compile_lut(
                lut,
                false,
                dst.pcs == PcsSpace::Xyz,
                options.interpolation,
                live,
            )?,
            pcs: dst.pcs,
            v2_lab: lut.uses_v2_lab_encoding(),
        }
    } else {
        match dst.color_space {
            ProfileColorSpace::Rgb => {
                let to_xyz = rgb_to_xyz_d50(dst)?;
                let from_xyz = invert_mat3(&to_xyz).ok_or_else(|| {
                    ImgError::malformed("destination ICC RGB colorant matrix is singular", None)
                })?;
                DstStage::RgbMatrix {
                    from_xyz: mat3_to_f32(&from_xyz),
                    curves: compile_rgb_curves(dst, false, live)?,
                }
            }
            ProfileColorSpace::Gray => DstStage::GrayShaper {
                curve: compile_gray_curve(dst, false, live)?,
                is_lab: dst.pcs == PcsSpace::Lab,
            },
            ProfileColorSpace::Cmyk => {
                return Err(ImgError::unsupported(
                    "CMYK ICC destination transform is not supported",
                    None,
                ));
            }
        }
    };

    Ok(LutPipeline {
        src: src_stage,
        pcs_xyz_matrix: abs_mat.map(|m| mat3_to_f32(&m)),
        dst: dst_stage,
    })
}

/// Extract the D50-adapted RGB-to-XYZ matrix for a matrix-shaper RGB profile.
///
/// Per ICC.1:2022 §9.2.44, `rXYZ`/`gXYZ`/`bXYZ` are normally already adapted to PCS D50.
/// For legacy v2 profiles whose colorant sum deviates from D50 and matches an unadapted
/// `wtpt`, apply `chad` (if present) or Bradford adaptation from `wtpt` to D50.
fn rgb_to_xyz_d50(profile: &ParsedProfile) -> ImgResult<[[f64; 3]; 3]> {
    let (Some(r), Some(g), Some(b)) = (
        profile.red_colorant,
        profile.green_colorant,
        profile.blue_colorant,
    ) else {
        return Err(ImgError::malformed(
            "ICC RGB profile is missing rXYZ/gXYZ/bXYZ colorant tags",
            None,
        ));
    };
    let m = mat3_from_cols(r, g, b);
    if profile.major_version == 2 {
        let sum = [r[0] + g[0] + b[0], r[1] + g[1] + b[1], r[2] + g[2] + b[2]];
        if !xyz_close(sum, D50_XYZ, 0.01)
            && let Some(wp) = profile.media_white_point
            && xyz_close(sum, wp, 0.01)
        {
            let cat = if let Some(chad) = profile.chad {
                chad
            } else {
                bradford_adapt(wp, D50_XYZ).ok_or_else(|| {
                    ImgError::malformed(
                        "degenerate ICC v2 media white point for Bradford CAT",
                        None,
                    )
                })?
            };
            return Ok(mul_mat3(&cat, &m));
        }
    }
    Ok(m)
}

/// Compute the effective media white point for ICC-absolute colorimetric conversion.
///
/// Per ICC.1:2022 §6.3.2.2, `wtpt` defines the media white point relative to the PCS illuminant.
/// For v4 profiles carrying a `chad` tag, `wtpt` is already chromatically adapted to D50; for
/// v2 profiles carrying an unadapted `wtpt` and `chad`, `wtpt` is scaled directly per ICC.1.
fn media_white_for_absolute(profile: &ParsedProfile) -> [f64; 3] {
    profile.media_white_point.unwrap_or(D50_XYZ)
}

/// Compute the optional XYZ-space PCS adaptation matrix for `intent`.
///
/// For `Perceptual`, `RelativeColorimetric`, and `Saturation`, PCS values are already
/// media-relative D50 (`None`). For `AbsoluteColorimetric` (ICC.1:2022 §6.3.2.2), scale
/// `XYZ_dst_rel = (wtpt_src / wtpt_dst) * XYZ_src_rel` (since both sides share PCS illuminant
/// D50: `XYZ_abs = (wtpt_src / D50) * XYZ_src_rel`, `XYZ_dst_rel = (D50 / wtpt_dst) * XYZ_abs`).
fn compute_pcs_adaptation(
    src: &ParsedProfile,
    dst: &ParsedProfile,
    intent: RenderingIntent,
) -> ImgResult<Option<[[f64; 3]; 3]>> {
    if intent != RenderingIntent::AbsoluteColorimetric {
        return Ok(None);
    }
    let sw = media_white_for_absolute(src);
    let dw = media_white_for_absolute(dst);
    for i in 0..3 {
        if !sw[i].is_finite() || !dw[i].is_finite() || sw[i] <= 1e-6 || dw[i] <= 1e-6 {
            return Err(ImgError::malformed(
                "ICC media white point must be strictly positive for absolute colorimetric intent",
                None,
            ));
        }
    }
    let m = [
        [sw[0] / dw[0], 0.0, 0.0],
        [0.0, sw[1] / dw[1], 0.0],
        [0.0, 0.0, sw[2] / dw[2]],
    ];
    if is_mat3_identity(&m, 1e-9) {
        Ok(None)
    } else {
        Ok(Some(m))
    }
}

fn compile_rgb_curves(
    profile: &ParsedProfile,
    forward: bool,
    live: &mut LiveBudget<'_>,
) -> ImgResult<[CompiledCurve; 3]> {
    if let Some(tc) = profile.effective_cicp_transfer() {
        let c = compile_one(CurveSource::Cicp(tc), forward, live)?;
        return Ok([c.clone(), c.clone(), c]);
    }
    let (Some(r), Some(g), Some(b)) = (&profile.red_trc, &profile.green_trc, &profile.blue_trc)
    else {
        return Err(ImgError::malformed(
            "ICC RGB profile is missing rTRC/gTRC/bTRC tags",
            None,
        ));
    };
    let cr = compile_one(CurveSource::Tone(r), forward, live)?;
    let cg = if Arc::ptr_eq(r, g) || r == g {
        cr.clone()
    } else {
        compile_one(CurveSource::Tone(g), forward, live)?
    };
    let cb = if Arc::ptr_eq(r, b) || r == b {
        cr.clone()
    } else if Arc::ptr_eq(g, b) || g == b {
        cg.clone()
    } else {
        compile_one(CurveSource::Tone(b), forward, live)?
    };
    Ok([cr, cg, cb])
}

fn compile_gray_curve(
    profile: &ParsedProfile,
    forward: bool,
    live: &mut LiveBudget<'_>,
) -> ImgResult<CompiledCurve> {
    if let Some(tc) = profile.effective_cicp_transfer() {
        return compile_one(CurveSource::Cicp(tc), forward, live);
    }
    let Some(ref k) = profile.gray_trc else {
        return Err(ImgError::malformed(
            "ICC Gray profile is missing kTRC tag",
            None,
        ));
    };
    compile_one(CurveSource::Tone(k), forward, live)
}

#[inline]
fn compile_one(
    src: CurveSource<'_>,
    forward: bool,
    live: &mut LiveBudget<'_>,
) -> ImgResult<CompiledCurve> {
    if forward {
        CompiledCurve::compile_forward(src, live)
    } else {
        CompiledCurve::compile_inverse(src, live)
    }
}

fn compile_lut(
    lut: &LutTag,
    is_a_to_b: bool,
    input_is_pcs_xyz: bool,
    interp: ClutInterpolation,
    live: &mut LiveBudget<'_>,
) -> ImgResult<CompiledLut> {
    match lut {
        LutTag::Legacy(l) => {
            compile_legacy_lut(l, input_is_pcs_xyz, interp, live).map(CompiledLut::Legacy)
        }
        LutTag::Multi(m) => compile_multi_lut(m, is_a_to_b, interp, live).map(CompiledLut::Multi),
    }
}

fn compile_legacy_lut(
    l: &LegacyLut,
    input_is_pcs_xyz: bool,
    interp: ClutInterpolation,
    live: &mut LiveBudget<'_>,
) -> ImgResult<CompiledLegacyLut> {
    let pre_matrix = if input_is_pcs_xyz && l.in_channels == 3 && !is_mat3_identity(&l.matrix, 1e-9)
    {
        Some(mat3_to_f32(&l.matrix))
    } else {
        None
    };
    let in_curves = slice_lut_curves(&l.input_table, l.in_channels, l.num_in_entries, live)?;
    let out_curves = slice_lut_curves(&l.output_table, l.out_channels, l.num_out_entries, live)?;
    let mut grid = [1usize; MAX_LUT_CHANNELS];
    for slot in grid.iter_mut().take(l.in_channels) {
        *slot = l.grid_points;
    }
    Ok(CompiledLegacyLut {
        in_channels: l.in_channels,
        out_channels: l.out_channels,
        pre_matrix,
        in_identity: in_curves
            .iter()
            .all(|c| matches!(c, CompiledCurve::Identity)),
        out_identity: out_curves
            .iter()
            .all(|c| matches!(c, CompiledCurve::Identity)),
        in_curves,
        clut: CompiledClut {
            in_channels: l.in_channels,
            out_channels: l.out_channels,
            grid,
            store: l.clut.clone(),
            interp,
        },
        out_curves,
    })
}

fn slice_lut_curves(
    store: &LutStore,
    channels: usize,
    entries: usize,
    live: &mut LiveBudget<'_>,
) -> ImgResult<Vec<CompiledCurve>> {
    let mut out = live.alloc_vec::<CompiledCurve>(channels)?;
    for ch in 0..channels {
        let offset = ch * entries;
        let curve = match store {
            LutStore::U8(data) => {
                let s = &data[offset..offset + entries];
                if entries == 256 && s.iter().enumerate().all(|(i, &v)| usize::from(v) == i) {
                    CompiledCurve::Identity
                } else {
                    CompiledCurve::TableU8 {
                        data: Arc::clone(data),
                        offset,
                        len: entries,
                    }
                }
            }
            LutStore::U16(data) => {
                let s = &data[offset..offset + entries];
                let is_id = entries >= 2 && {
                    let denom = entries - 1;
                    s.iter()
                        .enumerate()
                        .all(|(i, &v)| usize::from(v) == (i * 65535 + denom / 2) / denom)
                };
                if is_id {
                    CompiledCurve::Identity
                } else {
                    CompiledCurve::TableU16 {
                        data: Arc::clone(data),
                        offset,
                        len: entries,
                    }
                }
            }
        };
        out.push(curve);
    }
    Ok(out)
}

fn compile_multi_lut(
    m: &MultiLut,
    is_a_to_b: bool,
    interp: ClutInterpolation,
    live: &mut LiveBudget<'_>,
) -> ImgResult<CompiledMultiLut> {
    let b_curves = compile_curve_vec(&m.b_curves, live)?;
    let matrix = m.matrix.map(|(mat, bias)| {
        (
            mat3_to_f32(&mat),
            [bias[0] as f32, bias[1] as f32, bias[2] as f32],
        )
    });
    let m_curves = m
        .m_curves
        .as_deref()
        .map(|cs| compile_curve_vec(cs, live))
        .transpose()?;
    let a_curves = m
        .a_curves
        .as_deref()
        .map(|cs| compile_curve_vec(cs, live))
        .transpose()?;
    let clut = m.clut.as_ref().map(|c| CompiledClut {
        in_channels: m.in_channels,
        out_channels: m.out_channels,
        grid: c.grid,
        store: c.store.clone(),
        interp,
    });
    Ok(CompiledMultiLut {
        is_a_to_b,
        b_curves,
        matrix,
        m_curves,
        clut,
        a_curves,
    })
}

fn compile_curve_vec(
    curves: &[Arc<ToneCurve>],
    live: &mut LiveBudget<'_>,
) -> ImgResult<Vec<CompiledCurve>> {
    let mut out = live.alloc_vec::<CompiledCurve>(curves.len())?;
    for (i, curve) in curves.iter().enumerate() {
        if let Some(prev) = curves[..i]
            .iter()
            .position(|p| Arc::ptr_eq(p, curve) || p == curve)
        {
            out.push(out[prev].clone());
        } else {
            out.push(CompiledCurve::compile_forward(
                CurveSource::Tone(curve),
                live,
            )?);
        }
    }
    Ok(out)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn grid_coord(u: f32, n: usize) -> (usize, usize, f32) {
    if n <= 1 {
        return (0, 0, 0.0);
    }
    let last = n - 1;
    let (i0, frac) = split_index_frac(u * (last as f32), last);
    (i0, 1, frac)
}

#[inline]
fn interp_clut_1d(store: &LutStore, n: usize, out_ch: usize, x: f32) -> [f32; MAX_LUT_CHANNELS] {
    let (i0, step, dx) = grid_coord(x, n);
    let b0 = i0 * out_ch;
    let b1 = (i0 + step) * out_ch;
    let mut out = [0.0f32; MAX_LUT_CHANNELS];
    for (c, slot) in out.iter_mut().enumerate().take(out_ch) {
        let v0 = store.sample_norm(b0 + c);
        let v1 = store.sample_norm(b1 + c);
        *slot = v0 + (v1 - v0) * dx;
    }
    out
}

/// Interpolate a 3D slice of `store` given explicit base offset and `(ox, oy, oz)` step strides.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn interp_cube_3d(
    store: &LutStore,
    base: usize,
    steps: [usize; 3],
    frac: [f32; 3],
    out_ch: usize,
    interp: ClutInterpolation,
) -> [f32; MAX_LUT_CHANNELS] {
    if out_ch == 3 {
        let r = match store {
            LutStore::U16(v) => interp_cube_3d_u16_3(v, base, steps, frac, interp),
            LutStore::U8(v) => interp_cube_3d_u8_3(v, base, steps, frac, interp),
        };
        return [r[0], r[1], r[2], 0.0];
    }
    let [ox, oy, oz] = steps;
    let [dx, dy, dz] = frac;
    let mut out = [0.0f32; MAX_LUT_CHANNELS];

    match interp {
        ClutInterpolation::Tetrahedral => {
            let (i1, i2, w0, w1, w2, w3) = tetra_weights(ox, oy, oz, dx, dy, dz);
            let p0 = base;
            let p1 = base + i1;
            let p2 = base + i2;
            let p3 = base + ox + oy + oz;
            for (c, slot) in out.iter_mut().enumerate().take(out_ch) {
                *slot = w0 * store.sample_norm(p0 + c)
                    + w1 * store.sample_norm(p1 + c)
                    + w2 * store.sample_norm(p2 + c)
                    + w3 * store.sample_norm(p3 + c);
            }
        }
        ClutInterpolation::Trilinear => {
            for (c, slot) in out.iter_mut().enumerate().take(out_ch) {
                let b = base + c;
                let c000 = store.sample_norm(b);
                let c001 = store.sample_norm(b + oz);
                let c010 = store.sample_norm(b + oy);
                let c011 = store.sample_norm(b + oy + oz);
                let c100 = store.sample_norm(b + ox);
                let c101 = store.sample_norm(b + ox + oz);
                let c110 = store.sample_norm(b + ox + oy);
                let c111 = store.sample_norm(b + ox + oy + oz);
                let c00 = c000 + (c001 - c000) * dz;
                let c01 = c010 + (c011 - c010) * dz;
                let c10 = c100 + (c101 - c100) * dz;
                let c11 = c110 + (c111 - c110) * dz;
                let c0 = c00 + (c01 - c00) * dy;
                let c1 = c10 + (c11 - c10) * dy;
                *slot = c0 + (c1 - c0) * dx;
            }
        }
    }
    out
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn tetra_weights(
    ox: usize,
    oy: usize,
    oz: usize,
    dx: f32,
    dy: f32,
    dz: f32,
) -> (usize, usize, f32, f32, f32, f32) {
    if dx >= dy {
        if dy >= dz {
            (ox, ox + oy, 1.0 - dx, dx - dy, dy - dz, dz)
        } else if dx >= dz {
            (ox, ox + oz, 1.0 - dx, dx - dz, dz - dy, dy)
        } else {
            (oz, ox + oz, 1.0 - dz, dz - dx, dx - dy, dy)
        }
    } else if dx >= dz {
        (oy, ox + oy, 1.0 - dy, dy - dx, dx - dz, dz)
    } else if dy >= dz {
        (oy, oy + oz, 1.0 - dy, dy - dz, dz - dx, dx)
    } else {
        (oz, oy + oz, 1.0 - dz, dz - dy, dy - dx, dx)
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn interp_cube_3d_u16_3(
    v: &[u16],
    base: usize,
    steps: [usize; 3],
    frac: [f32; 3],
    interp: ClutInterpolation,
) -> [f32; 3] {
    const INV: f32 = 1.0 / 65535.0;
    let [ox, oy, oz] = steps;
    let [dx, dy, dz] = frac;
    match interp {
        ClutInterpolation::Tetrahedral => {
            let (i1, i2, w0, w1, w2, w3) = tetra_weights(ox, oy, oz, dx, dy, dz);
            let a = &v[base..base + 3];
            let b = &v[base + i1..base + i1 + 3];
            let c = &v[base + i2..base + i2 + 3];
            let p3 = base + ox + oy + oz;
            let d = &v[p3..p3 + 3];
            [
                (w0 * f32::from(a[0])
                    + w1 * f32::from(b[0])
                    + w2 * f32::from(c[0])
                    + w3 * f32::from(d[0]))
                    * INV,
                (w0 * f32::from(a[1])
                    + w1 * f32::from(b[1])
                    + w2 * f32::from(c[1])
                    + w3 * f32::from(d[1]))
                    * INV,
                (w0 * f32::from(a[2])
                    + w1 * f32::from(b[2])
                    + w2 * f32::from(c[2])
                    + w3 * f32::from(d[2]))
                    * INV,
            ]
        }
        ClutInterpolation::Trilinear => {
            let c000 = &v[base..base + 3];
            let c001 = &v[base + oz..base + oz + 3];
            let c010 = &v[base + oy..base + oy + 3];
            let c011 = &v[base + oy + oz..base + oy + oz + 3];
            let c100 = &v[base + ox..base + ox + 3];
            let c101 = &v[base + ox + oz..base + ox + oz + 3];
            let c110 = &v[base + ox + oy..base + ox + oy + 3];
            let c111 = &v[base + ox + oy + oz..base + ox + oy + oz + 3];
            let mut out = [0.0f32; 3];
            for k in 0..3 {
                let (v000, v001) = (f32::from(c000[k]), f32::from(c001[k]));
                let (v010, v011) = (f32::from(c010[k]), f32::from(c011[k]));
                let (v100, v101) = (f32::from(c100[k]), f32::from(c101[k]));
                let (v110, v111) = (f32::from(c110[k]), f32::from(c111[k]));
                let c00 = v000 + (v001 - v000) * dz;
                let c01 = v010 + (v011 - v010) * dz;
                let c10 = v100 + (v101 - v100) * dz;
                let c11 = v110 + (v111 - v110) * dz;
                let c0 = c00 + (c01 - c00) * dy;
                let c1 = c10 + (c11 - c10) * dy;
                out[k] = (c0 + (c1 - c0) * dx) * INV;
            }
            out
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn interp_cube_3d_u8_3(
    v: &[u8],
    base: usize,
    steps: [usize; 3],
    frac: [f32; 3],
    interp: ClutInterpolation,
) -> [f32; 3] {
    const INV: f32 = 1.0 / 255.0;
    let [ox, oy, oz] = steps;
    let [dx, dy, dz] = frac;
    match interp {
        ClutInterpolation::Tetrahedral => {
            let (i1, i2, w0, w1, w2, w3) = tetra_weights(ox, oy, oz, dx, dy, dz);
            let a = &v[base..base + 3];
            let b = &v[base + i1..base + i1 + 3];
            let c = &v[base + i2..base + i2 + 3];
            let p3 = base + ox + oy + oz;
            let d = &v[p3..p3 + 3];
            [
                (w0 * f32::from(a[0])
                    + w1 * f32::from(b[0])
                    + w2 * f32::from(c[0])
                    + w3 * f32::from(d[0]))
                    * INV,
                (w0 * f32::from(a[1])
                    + w1 * f32::from(b[1])
                    + w2 * f32::from(c[1])
                    + w3 * f32::from(d[1]))
                    * INV,
                (w0 * f32::from(a[2])
                    + w1 * f32::from(b[2])
                    + w2 * f32::from(c[2])
                    + w3 * f32::from(d[2]))
                    * INV,
            ]
        }
        ClutInterpolation::Trilinear => {
            let c000 = &v[base..base + 3];
            let c001 = &v[base + oz..base + oz + 3];
            let c010 = &v[base + oy..base + oy + 3];
            let c011 = &v[base + oy + oz..base + oy + oz + 3];
            let c100 = &v[base + ox..base + ox + 3];
            let c101 = &v[base + ox + oz..base + ox + oz + 3];
            let c110 = &v[base + ox + oy..base + ox + oy + 3];
            let c111 = &v[base + ox + oy + oz..base + ox + oy + oz + 3];
            let mut out = [0.0f32; 3];
            for k in 0..3 {
                let (v000, v001) = (f32::from(c000[k]), f32::from(c001[k]));
                let (v010, v011) = (f32::from(c010[k]), f32::from(c011[k]));
                let (v100, v101) = (f32::from(c100[k]), f32::from(c101[k]));
                let (v110, v111) = (f32::from(c110[k]), f32::from(c111[k]));
                let c00 = v000 + (v001 - v000) * dz;
                let c01 = v010 + (v011 - v010) * dz;
                let c10 = v100 + (v101 - v100) * dz;
                let c11 = v110 + (v111 - v110) * dz;
                let c0 = c00 + (c01 - c00) * dy;
                let c1 = c10 + (c11 - c10) * dy;
                out[k] = (c0 + (c1 - c0) * dx) * INV;
            }
            out
        }
    }
}

#[inline]
fn interp_clut_3d(
    store: &LutStore,
    grid: [usize; 3],
    out_ch: usize,
    xyz: [f32; 3],
    interp: ClutInterpolation,
) -> [f32; MAX_LUT_CHANNELS] {
    let (ix, sx_step, dx) = grid_coord(xyz[0], grid[0]);
    let (iy, sy_step, dy) = grid_coord(xyz[1], grid[1]);
    let (iz, sz_step, dz) = grid_coord(xyz[2], grid[2]);
    let sz = out_ch;
    let sy = grid[2] * sz;
    let sx = grid[1] * sy;
    let base = ix * sx + iy * sy + iz * sz;
    interp_cube_3d(
        store,
        base,
        [sx_step * sx, sy_step * sy, sz_step * sz],
        [dx, dy, dz],
        out_ch,
        interp,
    )
}

/// 4D CMYK CLUT interpolation: blends two 3D `(C, M, Y)` slices (tetrahedral or trilinear)
/// linearly along the `K` axis, preserving the neutral `C = M = Y` diagonal.
#[inline]
fn interp_clut_4d(
    store: &LutStore,
    grid: [usize; 4],
    out_ch: usize,
    cmyk: [f32; 4],
    interp: ClutInterpolation,
) -> [f32; MAX_LUT_CHANNELS] {
    let (ic, sc_step, dc) = grid_coord(cmyk[0], grid[0]);
    let (im, sm_step, dm) = grid_coord(cmyk[1], grid[1]);
    let (iy, sy_step, dy) = grid_coord(cmyk[2], grid[2]);
    let (ik, sk_step, dk) = grid_coord(cmyk[3], grid[3]);
    let sk = out_ch;
    let sy = grid[3] * sk;
    let sm = grid[2] * sy;
    let sc = grid[1] * sm;
    let base0 = ic * sc + im * sm + iy * sy + ik * sk;
    let steps = [sc_step * sc, sm_step * sm, sy_step * sy];
    let frac = [dc, dm, dy];
    let v0 = interp_cube_3d(store, base0, steps, frac, out_ch, interp);
    if sk_step == 0 || dk == 0.0 {
        return v0;
    }
    let v1 = interp_cube_3d(store, base0 + sk, steps, frac, out_ch, interp);
    let mut out = [0.0f32; MAX_LUT_CHANNELS];
    for c in 0..out_ch {
        out[c] = v0[c] + (v1[c] - v0[c]) * dk;
    }
    out
}

// Appended at EOF so `wasm32` line numbers in `minimal`/`web_default` remain
// byte-identical (`+0 B`).

/// Compiled single-direction `device -> PCS XYZ (D50)` stage for soft-proofing.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub(super) struct PcsForward(SrcStage);

#[cfg(not(target_arch = "wasm32"))]
impl PcsForward {
    pub(super) fn compile(
        profile: &ParsedProfile,
        intent: RenderingIntent,
        interp: ClutInterpolation,
        live: &mut LiveBudget<'_>,
    ) -> ImgResult<Self> {
        let stage = if let Some(lut) = profile.select_a_to_b(intent) {
            SrcStage::Lut {
                lut: compile_lut(lut, true, false, interp, live)?,
                pcs: profile.pcs,
                v2_lab: lut.uses_v2_lab_encoding(),
            }
        } else {
            match profile.color_space {
                ProfileColorSpace::Rgb => SrcStage::RgbMatrix {
                    curves: compile_rgb_curves(profile, true, live)?,
                    to_xyz: mat3_to_f32(&rgb_to_xyz_d50(profile)?),
                },
                ProfileColorSpace::Gray => SrcStage::GrayShaper {
                    curve: compile_gray_curve(profile, true, live)?,
                    is_lab: profile.pcs == PcsSpace::Lab,
                },
                ProfileColorSpace::Cmyk => {
                    return Err(ImgError::malformed(
                        "CMYK ICC profile has no A2B LUT tag for soft-proofing",
                        None,
                    ));
                }
            }
        };
        Ok(Self(stage))
    }

    #[inline]
    pub(super) fn eval_xyz(&self, input: [f32; MAX_LUT_CHANNELS]) -> [f32; 3] {
        let xyz = match &self.0 {
            SrcStage::RgbMatrix { curves, to_xyz } => {
                let lin = [
                    curves[0].eval(sanitize_unit(input[0])),
                    curves[1].eval(sanitize_unit(input[1])),
                    curves[2].eval(sanitize_unit(input[2])),
                ];
                mul_mat3_vec_f32(to_xyz, lin)
            }
            SrcStage::GrayShaper { curve, is_lab } => {
                let v = curve.eval(sanitize_unit(input[0]));
                if *is_lab {
                    lab_v4_norm_to_xyz([v, 128.0 / 255.0, 128.0 / 255.0])
                } else {
                    [
                        v * (D50_XYZ[0] as f32),
                        v * (D50_XYZ[1] as f32),
                        v * (D50_XYZ[2] as f32),
                    ]
                }
            }
            SrcStage::Lut { lut, pcs, v2_lab } => {
                let raw = lut.eval(input.map(sanitize_unit));
                let p = [raw[0], raw[1], raw[2]];
                match pcs {
                    PcsSpace::Xyz => pcs_xyz_norm_to_xyz(p),
                    PcsSpace::Lab => {
                        let lab = if *v2_lab { lab_v2_to_v4_norm(p) } else { p };
                        lab_v4_norm_to_xyz(lab)
                    }
                }
            }
        };
        xyz.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 })
    }
}

/// Compiled single-direction `PCS XYZ (D50) -> device` stage for soft-proofing
/// (supports RGB, Gray, and CMYK `B2A*` LUT proofing profiles).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub(super) struct PcsInverse(DstStage);

#[cfg(not(target_arch = "wasm32"))]
impl PcsInverse {
    pub(super) fn compile(
        profile: &ParsedProfile,
        intent: RenderingIntent,
        interp: ClutInterpolation,
        live: &mut LiveBudget<'_>,
    ) -> ImgResult<Self> {
        let stage = if let Some(lut) = profile.select_b_to_a(intent) {
            DstStage::Lut {
                lut: compile_lut(lut, false, profile.pcs == PcsSpace::Xyz, interp, live)?,
                pcs: profile.pcs,
                v2_lab: lut.uses_v2_lab_encoding(),
            }
        } else {
            match profile.color_space {
                ProfileColorSpace::Rgb => {
                    let to_xyz = rgb_to_xyz_d50(profile)?;
                    let from_xyz = invert_mat3(&to_xyz).ok_or_else(|| {
                        ImgError::malformed("ICC RGB colorant matrix is singular", None)
                    })?;
                    DstStage::RgbMatrix {
                        from_xyz: mat3_to_f32(&from_xyz),
                        curves: compile_rgb_curves(profile, false, live)?,
                    }
                }
                ProfileColorSpace::Gray => DstStage::GrayShaper {
                    curve: compile_gray_curve(profile, false, live)?,
                    is_lab: profile.pcs == PcsSpace::Lab,
                },
                ProfileColorSpace::Cmyk => {
                    return Err(ImgError::malformed(
                        "CMYK ICC proofing profile has no B2A LUT tag",
                        None,
                    ));
                }
            }
        };
        Ok(Self(stage))
    }

    #[inline]
    pub(super) fn eval_device(&self, xyz: [f32; 3]) -> [f32; MAX_LUT_CHANNELS] {
        let xyz = xyz.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 });
        match &self.0 {
            DstStage::RgbMatrix { from_xyz, curves } => {
                let lin = mul_mat3_vec_f32(from_xyz, xyz);
                [
                    sanitize_unit(curves[0].eval(lin[0])),
                    sanitize_unit(curves[1].eval(lin[1])),
                    sanitize_unit(curves[2].eval(lin[2])),
                    0.0,
                ]
            }
            DstStage::GrayShaper { curve, is_lab } => {
                let v = if *is_lab {
                    xyz_to_lab_v4_norm(xyz)[0]
                } else {
                    xyz[1]
                };
                [sanitize_unit(curve.eval(v)), 0.0, 0.0, 0.0]
            }
            DstStage::Lut { lut, pcs, v2_lab } => {
                let p = match pcs {
                    PcsSpace::Xyz => xyz_to_pcs_xyz_norm(xyz),
                    PcsSpace::Lab => {
                        let lab = xyz_to_lab_v4_norm(xyz);
                        if *v2_lab { lab_v4_to_v2_norm(lab) } else { lab }
                    }
                };
                lut.eval([p[0], p[1], p[2], 0.0]).map(sanitize_unit)
            }
        }
    }

    /// Return unclipped linear RGB when this stage is an RGB matrix-shaper.
    #[inline]
    pub(super) fn eval_unclipped_rgb_linear(&self, xyz: [f32; 3]) -> Option<[f32; 3]> {
        match &self.0 {
            DstStage::RgbMatrix { from_xyz, .. } => Some(mul_mat3_vec_f32(from_xyz, xyz)),
            _ => None,
        }
    }
}

/// Compute diagonal `wtpt_src / wtpt_dst` scaling for ICC-absolute colorimetric
/// paper-white simulation (ICC.1:2022 §6.3.2.2).
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn compute_abs_xyz_scale(
    src: &ParsedProfile,
    dst: &ParsedProfile,
) -> ImgResult<[f32; 3]> {
    match compute_pcs_adaptation(src, dst, RenderingIntent::AbsoluteColorimetric)? {
        Some(m) => Ok([m[0][0] as f32, m[1][1] as f32, m[2][2] as f32]),
        None => Ok([1.0, 1.0, 1.0]),
    }
}

/// Shared 6-simplex tetrahedral barycentric offsets and weights for `crate::lut`
/// (appended at EOF to preserve `wasm32` line numbers and codegen).
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
pub(crate) fn tetra_weights_3d(
    ox: usize,
    oy: usize,
    oz: usize,
    dx: f32,
    dy: f32,
    dz: f32,
) -> (usize, usize, f32, f32, f32, f32) {
    tetra_weights(ox, oy, oz, dx, dy, dz)
}

#[cfg(not(target_arch = "wasm32"))]
const STAGE_DESC_WORDS: usize = 36;

#[cfg(not(target_arch = "wasm32"))]
fn append_curve_vec(
    curves: &[CompiledCurve],
    limit: usize,
    w: &mut super::softproof::ProgramWriter<'_>,
) -> ImgResult<([u32; 4], u32)> {
    let mut offs = [0u32; 4];
    let n = curves.len().min(limit).min(MAX_LUT_CHANNELS);
    for (slot, curve) in offs.iter_mut().zip(curves.iter()).take(n) {
        *slot = curve.append_program_curve(w)?;
    }
    Ok((offs, n as u32))
}

#[cfg(not(target_arch = "wasm32"))]
fn append_clut_store(
    store: &LutStore,
    w: &mut super::softproof::ProgramWriter<'_>,
) -> ImgResult<(u32, u32)> {
    match store {
        LutStore::U16(v) => {
            let key = (5u8, std::sync::Arc::as_ptr(v) as usize, 0, v.len());
            if let Some(off) = w.lookup(key) {
                return Ok((off, 1));
            }
            let n_words = v.len().div_ceil(2);
            let off = w.reserve(n_words)?;
            let (pairs, rem) = v.as_chunks::<2>();
            for &[a, b] in pairs {
                w.push(u32::from(a) | (u32::from(b) << 16));
            }
            if let Some(&a) = rem.first() {
                w.push(u32::from(a));
            }
            w.record(key, off);
            Ok((off, 1))
        }
        LutStore::U8(v) => {
            let key = (6u8, std::sync::Arc::as_ptr(v) as usize, 0, v.len());
            if let Some(off) = w.lookup(key) {
                return Ok((off, 2));
            }
            let n_words = v.len().div_ceil(4);
            let off = w.reserve(n_words)?;
            let (quads, rem) = v.as_chunks::<4>();
            for &q in quads {
                w.push(u32::from_le_bytes(q));
            }
            if !rem.is_empty() {
                let mut tail = [0u8; 4];
                tail[..rem.len()].copy_from_slice(rem);
                w.push(u32::from_le_bytes(tail));
            }
            w.record(key, off);
            Ok((off, 2))
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn write_mat_bias(desc: &mut [u32; STAGE_DESC_WORDS], mat: &[[f32; 3]; 3], bias: [f32; 3]) {
    for r in 0..3 {
        for c in 0..3 {
            desc[2 + r * 3 + c] = mat[r][c].to_bits();
        }
    }
    desc[11] = bias[0].to_bits();
    desc[12] = bias[1].to_bits();
    desc[13] = bias[2].to_bits();
}

#[cfg(not(target_arch = "wasm32"))]
fn append_lut_stage(
    kind: u32,
    lut: &CompiledLut,
    pcs: PcsSpace,
    v2_lab: bool,
    w: &mut super::softproof::ProgramWriter<'_>,
) -> ImgResult<u32> {
    let mut desc = [0u32; STAGE_DESC_WORDS];
    desc[0] = kind;
    let mut flags = u32::from(pcs == PcsSpace::Lab) | (u32::from(v2_lab) << 1);
    let mut a_len = 0u32;
    let mut m_len = 0u32;
    let mut b_len = 0u32;
    let mut clut_opt: Option<&CompiledClut> = None;
    match lut {
        CompiledLut::Legacy(leg) => {
            if let Some(ref m) = leg.pre_matrix {
                flags |= 1 << 4;
                write_mat_bias(&mut desc, m, [0.0; 3]);
            }
            if !leg.in_identity {
                let (offs, n) = append_curve_vec(&leg.in_curves, leg.in_channels, w)?;
                desc[14..18].copy_from_slice(&offs);
                a_len = n;
                flags |= 1 << 6;
            }
            if !leg.out_identity {
                let (offs, n) = append_curve_vec(&leg.out_curves, leg.out_channels, w)?;
                desc[22..26].copy_from_slice(&offs);
                b_len = n;
                flags |= 1 << 8;
            }
            clut_opt = Some(&leg.clut);
        }
        CompiledLut::Multi(ml) => {
            flags |= 1 << 2;
            if ml.is_a_to_b {
                flags |= 1 << 3;
            }
            if let (Some(ac), Some(clut)) = (&ml.a_curves, &ml.clut) {
                let (offs, n) = append_curve_vec(ac, MAX_LUT_CHANNELS, w)?;
                desc[14..18].copy_from_slice(&offs);
                a_len = n;
                flags |= 1 << 6;
                clut_opt = Some(clut);
            }
            if let (Some(mc), Some((mat, bias))) = (&ml.m_curves, &ml.matrix) {
                let (offs, n) = append_curve_vec(mc, MAX_LUT_CHANNELS, w)?;
                desc[18..22].copy_from_slice(&offs);
                m_len = n;
                flags |= (1 << 4) | (1 << 7);
                write_mat_bias(&mut desc, mat, *bias);
            }
            let (offs, n) = append_curve_vec(&ml.b_curves, MAX_LUT_CHANNELS, w)?;
            desc[22..26].copy_from_slice(&offs);
            b_len = n;
            flags |= 1 << 8;
        }
    }
    if let Some(clut) = clut_opt {
        let (data_off, fmt) = append_clut_store(&clut.store, w)?;
        flags |= 1 << 5;
        if clut.interp == ClutInterpolation::Trilinear {
            flags |= 1 << 9;
        }
        desc[27] = (clut.in_channels as u32) | ((clut.out_channels as u32) << 8) | (fmt << 16);
        for (i, &g) in clut.grid.iter().enumerate() {
            desc[28 + i] = u32::try_from(g)
                .map_err(|_| ImgError::overflow("softproof_clut_grid", Some(g as u64), None))?;
        }
        desc[32] = data_off;
    }
    desc[1] = flags;
    desc[26] = a_len | (m_len << 8) | (b_len << 16);
    let off = w.reserve(STAGE_DESC_WORDS)?;
    w.extend_slice(&desc);
    Ok(off)
}

#[cfg(not(target_arch = "wasm32"))]
impl PcsForward {
    pub(super) fn append_program_stage(
        &self,
        w: &mut super::softproof::ProgramWriter<'_>,
    ) -> ImgResult<u32> {
        match &self.0 {
            SrcStage::RgbMatrix { curves, to_xyz } => {
                let (offs, n) = append_curve_vec(curves, 3, w)?;
                let mut desc = [0u32; STAGE_DESC_WORDS];
                desc[0] = 0;
                write_mat_bias(&mut desc, to_xyz, [0.0; 3]);
                desc[14..18].copy_from_slice(&offs);
                desc[26] = n;
                let off = w.reserve(STAGE_DESC_WORDS)?;
                w.extend_slice(&desc);
                Ok(off)
            }
            SrcStage::GrayShaper { curve, is_lab } => {
                let c0 = curve.append_program_curve(w)?;
                let mut desc = [0u32; STAGE_DESC_WORDS];
                desc[0] = 1;
                desc[1] = u32::from(*is_lab);
                desc[14] = c0;
                desc[26] = 1;
                let off = w.reserve(STAGE_DESC_WORDS)?;
                w.extend_slice(&desc);
                Ok(off)
            }
            SrcStage::Lut { lut, pcs, v2_lab } => append_lut_stage(2, lut, *pcs, *v2_lab, w),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl PcsInverse {
    pub(super) fn append_program_stage(
        &self,
        w: &mut super::softproof::ProgramWriter<'_>,
    ) -> ImgResult<u32> {
        match &self.0 {
            DstStage::RgbMatrix { from_xyz, curves } => {
                let (offs, n) = append_curve_vec(curves, 3, w)?;
                let mut desc = [0u32; STAGE_DESC_WORDS];
                desc[0] = 3;
                write_mat_bias(&mut desc, from_xyz, [0.0; 3]);
                desc[14..18].copy_from_slice(&offs);
                desc[26] = n;
                let off = w.reserve(STAGE_DESC_WORDS)?;
                w.extend_slice(&desc);
                Ok(off)
            }
            DstStage::GrayShaper { curve, is_lab } => {
                let c0 = curve.append_program_curve(w)?;
                let mut desc = [0u32; STAGE_DESC_WORDS];
                desc[0] = 4;
                desc[1] = u32::from(*is_lab);
                desc[14] = c0;
                desc[26] = 1;
                let off = w.reserve(STAGE_DESC_WORDS)?;
                w.extend_slice(&desc);
                Ok(off)
            }
            DstStage::Lut { lut, pcs, v2_lab } => append_lut_stage(5, lut, *pcs, *v2_lab, w),
        }
    }
}
