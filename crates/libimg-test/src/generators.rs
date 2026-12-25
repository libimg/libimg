/// Canonical non-tile-aligned and degenerate-adjacent dimension matrix (`1x1`..`129x127`),
/// explicitly crossing `64x64` canonical tile edges and `1xN` / `Nx1` aspect extremes.
pub const ODD_DIMS: [(u32, u32); 7] = [
    (1, 1),
    (1, 17),
    (17, 1),
    (7, 13),
    (63, 65),
    (64, 64),
    (129, 127),
];

/// Deterministic SplitMix64 PRNG for reproducible test vectors across platforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    pub fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    /// Uniform `f32` in `[0.0, 1.0)` using 24-bit mantissa precision.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) / ((1u32 << 24) as f32)
    }

    /// Uniform `f32` in `[lo, hi)`.
    #[inline]
    pub fn next_f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.next_f32() * (hi - lo)
    }
}

/// Generate a constant `width x height` RGBA `f32` plane.
pub fn constant_rgba_f32(width: u32, height: u32, px: [f32; 4]) -> Vec<[f32; 4]> {
    let count = (width as usize) * (height as usize);
    vec![px; count]
}

/// Generate a normalized `[0.0, 1.0]` RGBA `f32` ramp (`R=x/(w-1)`, `G=y/(h-1)`, `B=0.5*(R+G)`, `A=alpha`).
pub fn ramp_rgba_f32(width: u32, height: u32, alpha: f32) -> Vec<[f32; 4]> {
    let w = width as usize;
    let h = height as usize;
    let denom_x = if width > 1 { (width - 1) as f32 } else { 1.0 };
    let denom_y = if height > 1 { (height - 1) as f32 } else { 1.0 };
    let mut out = Vec::with_capacity(w * h);
    for y in 0..height {
        let gy = (y as f32) / denom_y;
        for x in 0..width {
            let rx = (x as f32) / denom_x;
            out.push([rx, gy, 0.5 * (rx + gy), alpha]);
        }
    }
    out
}

/// Generate an exact analytical linear plane `v(x, y) = ax * x + ay * y + bias` across RGB with constant `alpha`.
/// Useful for exact Sobel (`Gx = 8*ax`, `Gy = 8*ay`), Laplacian (`0`), and bilinear linear-invariance checks.
pub fn linear_plane_rgba_f32(
    width: u32,
    height: u32,
    ax: f32,
    ay: f32,
    bias: f32,
    alpha: f32,
) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity((width as usize) * (height as usize));
    for y in 0..height {
        for x in 0..width {
            let v = ax * (x as f32) + ay * (y as f32) + bias;
            out.push([v, v * 0.5 + 0.1, v * 0.25 + 0.2, alpha]);
        }
    }
    out
}

/// Generate an RGBA `f32` checkerboard with `cell x cell` blocks alternating `a` and `b`.
pub fn checkerboard_rgba_f32(
    width: u32,
    height: u32,
    cell: u32,
    a: [f32; 4],
    b: [f32; 4],
) -> Vec<[f32; 4]> {
    let c = cell.max(1);
    let mut out = Vec::with_capacity((width as usize) * (height as usize));
    for y in 0..height {
        for x in 0..width {
            let parity = ((x / c) ^ (y / c)) & 1;
            out.push(if parity == 0 { a } else { b });
        }
    }
    out
}

/// Generate an RGBA `f32` impulse image (`bg` everywhere except `impulse` at `(ix, iy)`).
pub fn impulse_rgba_f32(
    width: u32,
    height: u32,
    ix: u32,
    iy: u32,
    impulse: [f32; 4],
    bg: [f32; 4],
) -> Vec<[f32; 4]> {
    let mut out = constant_rgba_f32(width, height, bg);
    if ix < width && iy < height {
        out[(iy as usize) * (width as usize) + (ix as usize)] = impulse;
    }
    out
}

/// Generate deterministic uniform `[0.0, 1.0)` RGBA `f32` pixels via SplitMix64.
pub fn random_rgba_f32(width: u32, height: u32, seed: u64) -> Vec<[f32; 4]> {
    let mut rng = SplitMix64::new(seed);
    let count = (width as usize) * (height as usize);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push([
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
        ]);
    }
    out
}

/// Generate deterministic premultiplied RGBA `f32` pixels (RGB <= A, A in `[0, 1)`).
pub fn random_premul_rgba_f32(width: u32, height: u32, seed: u64) -> Vec<[f32; 4]> {
    let mut rng = SplitMix64::new(seed);
    let count = (width as usize) * (height as usize);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let a = rng.next_f32();
        out.push([
            rng.next_f32() * a,
            rng.next_f32() * a,
            rng.next_f32() * a,
            a,
        ]);
    }
    out
}

/// Generate deterministic HDR RGBA `f32` pixels with RGB in `[lo, hi)` and A in `[0, 1)`.
pub fn random_hdr_rgba_f32(width: u32, height: u32, seed: u64, lo: f32, hi: f32) -> Vec<[f32; 4]> {
    let mut rng = SplitMix64::new(seed);
    let count = (width as usize) * (height as usize);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push([
            rng.next_f32_range(lo, hi),
            rng.next_f32_range(lo, hi),
            rng.next_f32_range(lo, hi),
            rng.next_f32(),
        ]);
    }
    out
}

/// Quantize RGBA `f32` pixels clamped to `[0.0, 1.0]` into interleaved `u8` RGBA bytes.
pub fn rgba_f32_to_u8(pixels: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() * 4);
    for px in pixels {
        for &c in px {
            let v = (c.clamp(0.0, 1.0) * 255.0).round() as u8;
            out.push(v);
        }
    }
    out
}

/// Convert interleaved `u8` RGBA bytes into normalized `[0.0, 1.0]` RGBA `f32` pixels.
pub fn rgba_u8_to_f32(bytes: &[u8]) -> Vec<[f32; 4]> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| {
            [
                f32::from(px[0]) / 255.0,
                f32::from(px[1]) / 255.0,
                f32::from(px[2]) / 255.0,
                f32::from(px[3]) / 255.0,
            ]
        })
        .collect()
}

/// Generate deterministic `u8` RGBA bytes via SplitMix64.
pub fn random_rgba_u8(width: u32, height: u32, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64::new(seed);
    let total = (width as usize) * (height as usize) * 4;
    let mut out = Vec::with_capacity(total);
    for _ in 0..total {
        out.push(rng.next_u8());
    }
    out
}

/// Generate a high-contrast `u8` RGBA checkerboard.
pub fn checkerboard_rgba_u8(width: u32, height: u32, cell: u32) -> Vec<u8> {
    let c = cell.max(1);
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            let parity = ((x / c) ^ (y / c)) & 1;
            if parity == 0 {
                out.extend_from_slice(&[240, 40, 80, 255]);
            } else {
                out.extend_from_slice(&[20, 200, 180, 200]);
            }
        }
    }
    out
}
