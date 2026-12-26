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
            #[cfg(not(target_arch = "wasm32"))]
            {
                let (blocks, tail) = chunk.as_chunks::<16>();
                for block in blocks {
                    let mut sum1 = 0u32;
                    let mut sum2 = 0u32;
                    for (i, &b) in block.iter().enumerate() {
                        let v = u32::from(b);
                        sum1 += v;
                        sum2 += v * (16 - i as u32);
                    }
                    s2 += s1 * 16 + sum2;
                    s1 += sum1;
                }
                for &b in tail {
                    s1 += u32::from(b);
                    s2 += s1;
                }
            }
            #[cfg(target_arch = "wasm32")]
            for &b in chunk {
                s1 += u32::from(b);
                s2 += s1;
            }
            s1 %= ADLER_MOD;
            s2 %= ADLER_MOD;
        }
        self.s1 = s1;
        self.s2 = s2;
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

#[cfg(not(target_arch = "wasm32"))]
const fn make_crc32_slice4_tables() -> [[u32; 256]; 4] {
    let mut tables = [[0u32; 256]; 4];
    tables[0] = make_crc32_base_table();
    let mut slice = 1usize;
    while slice < 4 {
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
static CRC32_TABLES: [[u32; 256]; 4] = make_crc32_slice4_tables();

#[cfg(target_arch = "wasm32")]
static CRC32_TABLE: [u32; 256] = make_crc32_base_table();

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
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (blocks, tail) = data.as_chunks::<4>();
            for block in blocks {
                let c = crc ^ u32::from_le_bytes(*block);
                crc = CRC32_TABLES[3][(c & 0xFF) as usize]
                    ^ CRC32_TABLES[2][((c >> 8) & 0xFF) as usize]
                    ^ CRC32_TABLES[1][((c >> 16) & 0xFF) as usize]
                    ^ CRC32_TABLES[0][(c >> 24) as usize];
            }
            for &b in tail {
                crc = (crc >> 8) ^ CRC32_TABLES[0][((crc as u8) ^ b) as usize];
            }
        }
        #[cfg(target_arch = "wasm32")]
        for &b in data {
            crc = (crc >> 8) ^ CRC32_TABLE[((crc as u8) ^ b) as usize];
        }
        self.state = crc;
        self.amount = self.amount.wrapping_add(data.len() as u64);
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
