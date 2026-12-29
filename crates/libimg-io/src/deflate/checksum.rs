//! RFC 1950 Adler-32 and RFC 1952 / ISO 3309 (IEEE 802.3) CRC-32 checksums.

const ADLER_MOD: u32 = 65_521;
/// Largest chunk length `n` where `255 * n * (n + 1) / 2 + (n + 1) * (ADLER_MOD - 1) <= u32::MAX`.
const ADLER_NMAX: usize = 5_552;

/// Reflected IEEE 802.3 / ISO 3309 / RFC 1952 CRC-32 polynomial.
const CRC32_POLY: u32 = 0xEDB8_8320;

/// Streaming RFC 1950 Adler-32 checksum accumulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Adler32 {
    s1: u32,
    s2: u32,
}

impl Default for Adler32 {
    fn default() -> Self {
        Self::new()
    }
}

impl Adler32 {
    /// Create a new accumulator initialized to `s1 = 1, s2 = 0` (checksum `1`).
    pub const fn new() -> Self {
        Self { s1: 1, s2: 0 }
    }

    /// Reset the accumulator to its initial state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Feed `data` into the running Adler-32 checksum.
    pub fn update(&mut self, data: &[u8]) {
        let mut s1 = self.s1;
        let mut s2 = self.s2;
        for chunk in data.chunks(ADLER_NMAX) {
            // Dual 16-lane `u16` accumulators avoid horizontal reductions inside the inner loop
            // and auto-vectorize cleanly to baseline 128-bit SIMD (SSE2/NEON/simd128).
            // Batched by 23 blocks (368 B): `s1_lanes[i] <= 255 * 23 = 5,865` and
            // `s2_lanes[i] <= 255 * (22 * 23 / 2) = 64,515 <= u16::MAX`.
            let (blocks, tail) = chunk.as_chunks::<16>();
            let (batches, rem) = blocks.as_chunks::<23>();
            for batch in batches {
                let mut s1_lanes = [0u16; 16];
                let mut s2_lanes = [0u16; 16];
                for b in batch {
                    for i in 0..16 {
                        s2_lanes[i] = s2_lanes[i].wrapping_add(s1_lanes[i]);
                        s1_lanes[i] = s1_lanes[i].wrapping_add(u16::from(b[i]));
                    }
                }
                let mut sum1 = 0u32;
                let mut sum2_prior = 0u32;
                let mut sum2_rem = 0u32;
                for i in 0..16 {
                    sum1 += u32::from(s1_lanes[i]);
                    sum2_prior += u32::from(s2_lanes[i]);
                    sum2_rem += u32::from(s1_lanes[i]) * (16 - i as u32);
                }
                s2 += (s1 * 23 + sum2_prior) * 16 + sum2_rem;
                s1 += sum1;
            }
            if !rem.is_empty() {
                let mut s1_lanes = [0u16; 16];
                let mut s2_lanes = [0u16; 16];
                for b in rem {
                    for i in 0..16 {
                        s2_lanes[i] = s2_lanes[i].wrapping_add(s1_lanes[i]);
                        s1_lanes[i] = s1_lanes[i].wrapping_add(u16::from(b[i]));
                    }
                }
                let mut sum1 = 0u32;
                let mut sum2_prior = 0u32;
                let mut sum2_rem = 0u32;
                for i in 0..16 {
                    sum1 += u32::from(s1_lanes[i]);
                    sum2_prior += u32::from(s2_lanes[i]);
                    sum2_rem += u32::from(s1_lanes[i]) * (16 - i as u32);
                }
                s2 += (s1 * (rem.len() as u32) + sum2_prior) * 16 + sum2_rem;
                s1 += sum1;
            }
            for &b in tail {
                s1 += u32::from(b);
                s2 += s1;
            }
            s1 %= ADLER_MOD;
            s2 %= ADLER_MOD;
        }
        self.s1 = s1;
        self.s2 = s2;
    }

    /// Feed `data` into the running Adler-32 checksum, dispatching to the isolated `libimg-simd`
    /// kernel when `simd_enabled` is `true` and the `simd` feature is compiled in.
    #[inline]
    pub fn update_with_simd(&mut self, data: &[u8], simd_enabled: bool) {
        #[cfg(feature = "simd")]
        if simd_enabled && data.len() >= 64 && libimg_simd::has_hw_adler32() {
            let next = libimg_simd::adler32_update(self.finalize(), data);
            self.s1 = next & 0xFFFF;
            self.s2 = next >> 16;
            return;
        }
        let _ = simd_enabled;
        self.update(data);
    }

    /// Return the current 32-bit Adler-32 digest (`(s2 << 16) | s1`).
    pub const fn finalize(&self) -> u32 {
        (self.s2 << 16) | self.s1
    }
}

/// Compute the RFC 1950 Adler-32 checksum of `data`.
pub fn adler32(data: &[u8]) -> u32 {
    let mut h = Adler32::new();
    h.update(data);
    h.finalize()
}

const fn make_crc32_base_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 {
                (c >> 1) ^ CRC32_POLY
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const fn make_crc32_slice16_tables() -> [[u32; 256]; 16] {
    let mut tables = [[0u32; 256]; 16];
    tables[0] = make_crc32_base_table();
    let mut slice = 1usize;
    while slice < 16 {
        let mut i = 0usize;
        while i < 256 {
            let prev = tables[slice - 1][i];
            tables[slice][i] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            i += 1;
        }
        slice += 1;
    }
    tables
}

#[cfg(not(target_arch = "wasm32"))]
static CRC32_TABLES: [[u32; 256]; 16] = make_crc32_slice16_tables();

#[cfg(target_arch = "wasm32")]
static CRC32_TABLES: std::sync::OnceLock<[[u32; 256]; 16]> = std::sync::OnceLock::new();

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn crc32_tables() -> &'static [[u32; 256]; 16] {
    #[cfg(not(target_arch = "wasm32"))]
    {
        &CRC32_TABLES
    }
    #[cfg(target_arch = "wasm32")]
    {
        // Populate lazily on wasm32 so 16 KiB of incompressible table data stays out of `.wasm`.
        CRC32_TABLES.get_or_init(make_crc32_slice16_tables)
    }
}

/// Streaming RFC 1952 / ISO 3309 (IEEE 802.3) CRC-32 checksum accumulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Crc32 {
    state: u32,
    amount: u64,
}

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32 {
    /// Create a new CRC-32 accumulator initialized to zero bytes (digest `0`).
    pub const fn new() -> Self {
        Self {
            state: 0xFFFF_FFFF,
            amount: 0,
        }
    }

    /// Reset the accumulator to its initial state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Feed `data` into the running CRC-32 checksum.
    pub fn update(&mut self, data: &[u8]) {
        let mut crc = self.state;
        let t = crc32_tables();
        let (blocks, tail) = data.as_chunks::<16>();
        for b in blocks {
            let c0 = crc ^ u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let c1 = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            let c2 = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
            let c3 = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
            // Fold the 12 `crc`-independent bytes before `c0` so the loop-carried `crc` dependency
            // only waits on the final 4 table lookups instead of all 16 serialized XORs.
            let x1 = (t[11][(c1 & 0xFF) as usize] ^ t[10][((c1 >> 8) & 0xFF) as usize])
                ^ (t[9][((c1 >> 16) & 0xFF) as usize] ^ t[8][(c1 >> 24) as usize]);
            let x2 = (t[7][(c2 & 0xFF) as usize] ^ t[6][((c2 >> 8) & 0xFF) as usize])
                ^ (t[5][((c2 >> 16) & 0xFF) as usize] ^ t[4][(c2 >> 24) as usize]);
            let x3 = (t[3][(c3 & 0xFF) as usize] ^ t[2][((c3 >> 8) & 0xFF) as usize])
                ^ (t[1][((c3 >> 16) & 0xFF) as usize] ^ t[0][(c3 >> 24) as usize]);
            let x0 = (t[15][(c0 & 0xFF) as usize] ^ t[14][((c0 >> 8) & 0xFF) as usize])
                ^ (t[13][((c0 >> 16) & 0xFF) as usize] ^ t[12][(c0 >> 24) as usize]);
            crc = ((x1 ^ x2) ^ x3) ^ x0;
        }
        for &b in tail {
            crc = (crc >> 8) ^ t[0][((crc as u8) ^ b) as usize];
        }
        self.state = crc;
        self.amount = self.amount.wrapping_add(data.len() as u64);
    }

    /// Feed `data` into the running CRC-32 checksum, dispatching to the isolated `libimg-simd`
    /// carryless-multiplication kernel when `simd_enabled` is `true` and the `simd` feature is
    /// compiled in.
    #[inline]
    pub fn update_with_simd(&mut self, data: &[u8], simd_enabled: bool) {
        #[cfg(feature = "simd")]
        if simd_enabled && data.len() >= 64 && libimg_simd::has_hw_crc32() {
            self.state = !libimg_simd::crc32_update(self.finalize(), data);
            self.amount = self.amount.wrapping_add(data.len() as u64);
            return;
        }
        let _ = simd_enabled;
        self.update(data);
    }

    /// Return the current 32-bit CRC-32 digest.
    pub const fn finalize(&self) -> u32 {
        !self.state
    }

    /// Return the total number of bytes fed into this accumulator (wrapping at `2^64`).
    pub const fn amount(&self) -> u64 {
        self.amount
    }

    /// Combine `self` (covering bytes `A`) with `other` (covering bytes `B`) so `self`
    /// equals the CRC-32 and byte count of `A || B`.
    pub fn combine(&mut self, other: &Self) {
        let mut len = other.amount;
        if len == 0 {
            return;
        }
        let mut odd = [0u32; 32];
        let mut even = [0u32; 32];
        odd[0] = CRC32_POLY;
        for (i, slot) in odd[1..].iter_mut().enumerate() {
            *slot = 1u32 << i;
        }
        // Square from 1 zero bit -> 2 zero bits -> 4 zero bits; first loop step reaches 1 byte.
        gf2_matrix_square(&mut even, &odd);
        gf2_matrix_square(&mut odd, &even);

        let mut crc1 = self.finalize();
        while len != 0 {
            gf2_matrix_square(&mut even, &odd);
            if (len & 1) != 0 {
                crc1 = gf2_matrix_times(&even, crc1);
            }
            len >>= 1;
            if len == 0 {
                break;
            }
            gf2_matrix_square(&mut odd, &even);
            if (len & 1) != 0 {
                crc1 = gf2_matrix_times(&odd, crc1);
            }
            len >>= 1;
        }
        self.state = !(crc1 ^ other.finalize());
        self.amount = self.amount.wrapping_add(other.amount);
    }
}

fn gf2_matrix_times(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut idx = 0usize;
    while vec != 0 {
        if (vec & 1) != 0 {
            sum ^= mat[idx];
        }
        vec >>= 1;
        idx += 1;
    }
    sum
}

fn gf2_matrix_square(out: &mut [u32; 32], mat: &[u32; 32]) {
    for (dst, &col) in out.iter_mut().zip(mat.iter()) {
        *dst = gf2_matrix_times(mat, col);
    }
}

/// Compute the RFC 1952 / ISO 3309 (IEEE 802.3) CRC-32 checksum of `data`.
pub fn crc32(data: &[u8]) -> u32 {
    let mut h = Crc32::new();
    h.update(data);
    h.finalize()
}

// Appended at EOF so `wasm32` panic-location line numbers remain byte-identical (`+0 B`).
#[cfg(not(target_arch = "wasm32"))]
impl Adler32 {
    /// Feed a single byte into the running Adler-32 checksum without chunk-loop overhead.
    #[inline]
    pub(super) fn update_byte(&mut self, byte: u8) {
        let mut s1 = self.s1 + u32::from(byte);
        if s1 >= ADLER_MOD {
            s1 -= ADLER_MOD;
        }
        let mut s2 = self.s2 + s1;
        if s2 >= ADLER_MOD {
            s2 -= ADLER_MOD;
        }
        self.s1 = s1;
        self.s2 = s2;
    }

    /// Feed `count` consecutive `0x00` bytes into the running Adler-32 checksum in `O(1)` time.
    #[inline]
    pub(super) fn update_zeros(&mut self, count: usize) {
        let m = u64::from(ADLER_MOD);
        let n = (count as u64) % m;
        self.s2 = ((u64::from(self.s2) + u64::from(self.s1) * n) % m) as u32;
    }
}
