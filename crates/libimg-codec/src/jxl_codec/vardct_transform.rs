//! Strict clean-room ISO/IEC 18181-1 Annex G VarDCT `AcStrategy` descriptors,
//! natural coefficient orders, default dequantization matrices, and inverse
//! transforms (`DCT2x2`, `DCT4x4`, `DCT4x8`/`8x4`, `DCT8..256`, `Identity`/Hornuss,
//! and `AFV0..3`).

use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

use libimg_core::{ImgError, ImgResult, ResourceBudget};

use super::bits::try_alloc_filled;

pub(super) const NUM_ORDERS: usize = 13;
pub(super) const NUM_QUANT_KINDS: usize = 17;
pub(super) const NUM_ACS: usize = 27;

/// Canonical `(cx, cy)` in 8×8 blocks (with `cy >= cx`) for each of the 13
/// ISO/IEC 18181-1 §G.1.3 coefficient `order_id`s.
pub(super) const ORDER_DIMS: [(usize, usize); NUM_ORDERS] = [
    (1, 1),   // 0: DCT8
    (1, 1),   // 1: Identity, DCT2x2, DCT4x4, DCT4x8/8x4, AFV0..3
    (2, 2),   // 2: DCT16x16
    (4, 4),   // 3: DCT32x32
    (1, 2),   // 4: DCT16x8 / DCT8x16
    (1, 4),   // 5: DCT32x8 / DCT8x32
    (2, 4),   // 6: DCT32x16 / DCT16x32
    (8, 8),   // 7: DCT64x64
    (4, 8),   // 8: DCT64x32 / DCT32x64
    (16, 16), // 9: DCT128x128
    (8, 16),  // 10: DCT128x64 / DCT64x128
    (32, 32), // 11: DCT256x256
    (16, 32), // 12: DCT256x128 / DCT128x256
];

/// Descriptor for one of the 27 ISO/IEC 18181-1 Table G.1 `AcStrategy` IDs.
#[derive(Debug, Clone, Copy)]
pub(super) struct AcsInfo {
    pub(super) cx: u8,
    pub(super) cy: u8,
    pub(super) log2_blocks: u8,
    pub(super) order_id: u8,
    pub(super) quant_kind: u8,
    pub(super) transposed: bool,
}

const fn acs(cx: u8, cy: u8, order_id: u8, quant_kind: u8, transposed: bool) -> AcsInfo {
    let nb = (cx as u32) * (cy as u32);
    AcsInfo {
        cx,
        cy,
        log2_blocks: nb.trailing_zeros() as u8,
        order_id,
        quant_kind,
        transposed,
    }
}

/// ISO/IEC 18181-1 Table G.1 `AcStrategy` table (indexed by raw ID `0..27`).
pub(super) const ACS_TABLE: [AcsInfo; NUM_ACS] = [
    acs(1, 1, 0, 0, false),     // 0: DCT8
    acs(1, 1, 1, 1, false),     // 1: IDENTITY (Hornuss)
    acs(1, 1, 1, 2, false),     // 2: DCT2X2
    acs(1, 1, 1, 3, false),     // 3: DCT4X4
    acs(2, 2, 2, 4, false),     // 4: DCT16X16
    acs(4, 4, 3, 5, false),     // 5: DCT32X32
    acs(1, 2, 4, 6, false),     // 6: DCT16X8
    acs(2, 1, 4, 6, true),      // 7: DCT8X16
    acs(1, 4, 5, 7, false),     // 8: DCT32X8
    acs(4, 1, 5, 7, true),      // 9: DCT8X32
    acs(2, 4, 6, 8, false),     // 10: DCT32X16
    acs(4, 2, 6, 8, true),      // 11: DCT16X32
    acs(1, 1, 1, 9, false),     // 12: DCT4X8
    acs(1, 1, 1, 9, true),      // 13: DCT8X4
    acs(1, 1, 1, 10, false),    // 14: AFV0
    acs(1, 1, 1, 10, false),    // 15: AFV1
    acs(1, 1, 1, 10, false),    // 16: AFV2
    acs(1, 1, 1, 10, false),    // 17: AFV3
    acs(8, 8, 7, 11, false),    // 18: DCT64X64
    acs(4, 8, 8, 12, false),    // 19: DCT64X32
    acs(8, 4, 8, 12, true),     // 20: DCT32X64
    acs(16, 16, 9, 13, false),  // 21: DCT128X128
    acs(8, 16, 10, 14, false),  // 22: DCT128X64
    acs(16, 8, 10, 14, true),   // 23: DCT64X128
    acs(32, 32, 11, 15, false), // 24: DCT256X256
    acs(16, 32, 12, 16, false), // 25: DCT256X128
    acs(32, 16, 12, 16, true),  // 26: DCT128X256
];

/// ISO/IEC 18181-1 §G.1.3 `x_qm_scale` / `b_qm_scale` multiplier `0.8^(s - 2)`.
pub(super) const QM_SCALE: [f32; 8] = [1.5625, 1.25, 1.0, 0.8, 0.64, 0.512, 0.4096, 0.32768];

/// Compute the canonical natural coefficient order for `order_id` (`0..13`).
/// For `order_id == 1` (the special 8×8 transforms), returns the identity map
/// `0..64` because their inverse transforms are indexed directly by natural slot.
/// For plain DCTs, returns flat row-major indices `y * (cx * 8) + x` in the
/// canonical `(cy * 8) × (cx * 8)` block (`cy >= cx`).
pub(super) fn compute_natural_order(
    order_id: usize,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u32>> {
    let (cx, cy) = ORDER_DIMS[order_id];
    let w = cx * 8;
    let h = cy * 8;
    let total = w * h;
    let mut out = try_alloc_filled(total, 0u32, budget)?;
    if order_id == 1 {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = i as u32;
        }
        return Ok(out);
    }
    let mut pos = 0usize;
    for y in 0..cy {
        for x in 0..cx {
            out[pos] = (y * w + x) as u32;
            pos += 1;
        }
    }
    // `cx` and `cy` are powers of two with `cy >= cx`, so `gcd(cx, cy) == cx`
    // and `d = y + x * (cy / cx)`.
    let ratio = cy / cx;
    let max_d = (h - 1) + (w - 1) * ratio;
    for d in 1..=max_d {
        let x_max = (d / ratio).min(w - 1);
        let x_min = d.saturating_sub(h - 1).div_ceil(ratio);
        if d % 2 == 0 {
            // `y` ascending => `x` descending.
            for x in (x_min..=x_max).rev() {
                let y = d - x * ratio;
                if y >= cy || x >= cx {
                    out[pos] = (y * w + x) as u32;
                    pos += 1;
                }
            }
        } else {
            // `y` descending => `x` ascending.
            for x in x_min..=x_max {
                let y = d - x * ratio;
                if y >= cy || x >= cx {
                    out[pos] = (y * w + x) as u32;
                    pos += 1;
                }
            }
        }
    }
    debug_assert_eq!(pos, total);
    Ok(out)
}

// --- ISO/IEC 18181-1 §G.1.3 default DCT distance-band inverse weights (1 / dequant) ---

const BANDS_DCT8: [[f64; 6]; 3] = [
    [
        3150.0,
        3150.0,
        2250.0,
        1_607.142_857,
        1_147.959_184,
        382.653_061,
    ],
    [
        560.0,
        560.0,
        430.769_231,
        331.360_947,
        254.893_036,
        196.071_566,
    ],
    [
        512.0,
        170.666_667,
        85.333_333,
        85.333_333,
        42.666_667,
        14.222_222,
    ],
];
const BANDS_DCT16: [[f64; 7]; 3] = [
    [
        8996.8987, 3911.5547, 2617.7446, 1819.0227, 1112.547, 585.0044, 223.6084,
    ],
    [
        3191.4894, 1906.2219, 1054.6417, 727.7115, 535.612, 407.8607, 296.3774,
    ],
    [
        1157.5034, 379.1192, 157.9664, 104.8306, 73.4578, 29.5525, 4.9912,
    ],
];
const BANDS_DCT32: [[f64; 8]; 3] = [
    [
        15718.3472, 7762.1693, 3920.2908, 2062.0081, 1472.8635, 989.7002, 696.4485, 548.3861,
    ],
    [
        7305.7401, 4049.3159, 2296.4389, 1475.2899, 984.9361, 685.4124, 488.9487, 384.0267,
    ],
    [
        3803.5509, 936.6611, 307.9781, 101.8593, 65.7352, 46.9537, 33.5383, 25.7988,
    ],
];
const BANDS_DCT16X8: [[f64; 7]; 3] = [
    [
        7240.7786, 4259.2786, 2505.4596, 2087.8833, 1739.9029, 1449.9197, 966.6143,
    ],
    [
        1448.1581, 965.4372, 643.6253, 429.0834, 357.5695, 297.9746, 248.3123,
    ],
    [
        506.8554, 211.1893, 175.9912, 117.3275, 78.2184, 31.2874, 6.8016,
    ],
];
const BANDS_DCT32X8: [[f64; 8]; 3] = [
    [
        16283.2032, 5854.5796, 2225.3116, 1091.7922, 590.158, 347.1522, 182.7115, 81.7116,
    ],
    [
        5089.1556, 3855.2778, 2848.1055, 2185.1378, 1357.2301, 904.8201, 603.2135, 377.0087,
    ],
    [
        3397.7712, 2571.4835, 1911.7781, 1122.3318, 590.7007, 295.3506, 147.6754, 67.8825,
    ],
];
const BANDS_DCT32X16: [[f64; 8]; 3] = [
    [
        13844.9101, 7023.8465, 4236.3389, 2982.7889, 2430.7271, 1991.4191, 1624.3231, 1015.2037,
    ],
    [
        4798.9872, 2978.4041, 1620.717, 905.3539, 713.2857, 515.8536, 419.6526, 347.6269,
    ],
    [
        1807.2318, 821.471, 373.3965, 219.6449, 129.203, 76.0017, 54.2869, 36.1914,
    ],
];
const BANDS_DCT64: [[f64; 8]; 3] = [
    [
        23966.0645, 11835.1384, 6648.9596, 4029.3834, 3384.8526, 2801.5815, 1971.464, 1485.2781,
    ],
    [
        8380.1973, 6425.5586, 4713.2257, 3474.2847, 2584.4429, 1933.0223, 1484.8752, 1166.2386,
    ],
    [
        4493.0326, 2042.2839, 928.3115, 515.7284, 303.37, 178.4529, 127.4661, 84.9778,
    ],
];
const BANDS_DCT64X32: [[f64; 8]; 3] = [
    [
        15358.8874, 7584.637, 4261.0358, 2582.2605, 2169.2083, 1795.4144, 1263.4275, 951.8514,
    ],
    [
        5597.3674, 4291.8076, 3148.0933, 2320.5703, 1726.2204, 1291.1189, 991.789, 778.9632,
    ],
    [
        2919.9745, 1327.2555, 603.2983, 335.1656, 197.1565, 115.9744, 82.8387, 55.226,
    ],
];

const BANDS_DCT4_B: [f64; 4] = [112.0, 89.6, 71.68, 47.786_667];

/// Default `DCT4X8` (4 rows × 8 cols) inverse weights (`1 / dequant`) per channel.
const INV_W_DCT4X8: [[[f32; 8]; 4]; 3] = [
    [
        [
            2198.0505, 1791.8005, 1460.6345, 1190.6759, 993.0919, 836.4551, 704.5241, 597.9225,
        ],
        [
            1364.4543, 1308.4065, 1173.0023, 1027.6736, 891.1776, 765.3387, 653.5279, 564.3323,
        ],
        [
            885.7099, 869.7491, 825.4466, 761.3914, 687.0446, 612.7639, 545.4796, 481.8871,
        ],
        [
            597.9224, 591.469, 572.8876, 544.2646, 508.3953, 468.1523, 426.0459, 384.0305,
        ],
    ],
    [
        [
            764.3656, 626.6376, 513.7263, 421.1599, 343.7257, 279.9888, 228.0707, 195.7555,
        ],
        [
            480.8064, 461.5934, 415.0808, 358.0751, 302.0122, 251.7869, 208.4873, 190.3147,
        ],
        [
            299.7996, 293.3559, 275.5916, 250.236, 221.3261, 198.1095, 187.188, 176.211,
        ],
        [
            195.7555, 194.7226, 191.7158, 186.9846, 180.8718, 173.7442, 165.9417, 157.7512,
        ],
    ],
    [
        [
            527.1077, 401.2899, 305.5043, 232.5821, 177.2091, 135.0662, 102.9455, 77.9572,
        ],
        [
            278.9569, 263.7704, 227.9863, 187.0703, 149.3098, 117.3535, 91.4074, 69.91,
        ],
        [
            147.8632, 143.6698, 132.2647, 116.3973, 98.934, 81.6435, 65.5741, 51.9147,
        ],
        [
            77.9572, 76.3792, 71.9205, 65.2992, 57.4267, 49.1616, 41.162, 33.8476,
        ],
    ],
];

/// Natural-order slot `k` at interleaved `(y = 2*u + qy, x = 2*v + qx)` for `DCT4X4`.
const DCT4X4_SLOT: [[u8; 8]; 8] = [
    [0, 2, 3, 8, 10, 19, 21, 34],
    [1, 4, 9, 11, 20, 22, 35, 36],
    [5, 6, 12, 17, 23, 32, 37, 47],
    [7, 13, 18, 24, 33, 38, 48, 49],
    [14, 15, 25, 30, 39, 45, 50, 56],
    [16, 26, 31, 40, 46, 51, 57, 58],
    [27, 28, 41, 43, 52, 54, 59, 61],
    [29, 42, 44, 53, 55, 60, 62, 63],
];

/// Natural-order slot `k` at 3-level Haar `(y, x)` for `DCT2X2`.
const DCT2X2_SLOT: [[u8; 8]; 8] = [
    [0, 2, 3, 8, 10, 19, 23, 32],
    [1, 4, 9, 11, 20, 22, 33, 38],
    [5, 6, 12, 17, 21, 34, 37, 47],
    [7, 13, 18, 24, 35, 36, 48, 49],
    [14, 15, 27, 28, 39, 45, 52, 54],
    [16, 26, 29, 42, 46, 51, 55, 60],
    [25, 30, 41, 43, 50, 56, 59, 61],
    [31, 40, 44, 53, 57, 58, 62, 63],
];

/// Natural-order slot `k` at interleaved `(y = 2*u + qy, x = v)` for `DCT4X8`.
const DCT4X8_SLOT: [[u8; 8]; 8] = [
    [0, 1, 5, 6, 14, 15, 27, 28],
    [2, 4, 7, 13, 16, 26, 29, 42],
    [3, 8, 12, 17, 25, 30, 41, 43],
    [9, 11, 18, 24, 31, 40, 44, 53],
    [10, 19, 23, 32, 39, 45, 52, 54],
    [20, 22, 33, 38, 46, 51, 55, 60],
    [21, 34, 37, 47, 50, 56, 59, 61],
    [35, 36, 48, 49, 57, 58, 62, 63],
];

/// `IDENTITY` (Hornuss) pixel `(py, px)` for each natural-order slot `k`
/// (`0, 1, 2, 4` are the 2×2 quadrant-DC slots, marked `255`).
const ID_SLOT_TO_PX: [(u8, u8); 64] = [
    (255, 255),
    (255, 255),
    (255, 255),
    (1, 0),
    (255, 255),
    (0, 1),
    (0, 5),
    (4, 1),
    (1, 4),
    (5, 0),
    (2, 0),
    (5, 4),
    (0, 0),
    (4, 5),
    (0, 2),
    (0, 6),
    (4, 2),
    (0, 4),
    (4, 0),
    (2, 4),
    (6, 0),
    (3, 0),
    (6, 4),
    (2, 1),
    (4, 4),
    (1, 2),
    (4, 6),
    (0, 3),
    (0, 7),
    (4, 3),
    (1, 6),
    (5, 2),
    (2, 5),
    (6, 1),
    (3, 4),
    (7, 0),
    (7, 4),
    (3, 1),
    (6, 5),
    (2, 2),
    (5, 6),
    (1, 3),
    (4, 7),
    (1, 7),
    (5, 3),
    (2, 6),
    (6, 2),
    (3, 5),
    (7, 1),
    (7, 5),
    (3, 2),
    (6, 6),
    (2, 3),
    (5, 7),
    (2, 7),
    (6, 3),
    (3, 6),
    (7, 2),
    (7, 6),
    (3, 3),
    (6, 7),
    (3, 7),
    (7, 3),
    (7, 7),
];

/// `AFV0` top-left 4×4 corner orthonormal basis: `(natural_slot, inv_norm[3], basis[16])`.
const AFV_CORNER: [(u8, [f32; 3], [f32; 16]); 15] = [
    (
        3,
        [256.0, 50.0, 12.0],
        [
            0.0,
            -0.707_106_77,
            0.0,
            0.0,
            0.707_106_77,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
    ),
    (
        5,
        [256.0, 50.0, 12.0],
        [
            0.876_902_94,
            0.220_651_8,
            -0.101_400_5,
            -0.101_400_5,
            0.220_651_8,
            -0.101_400_5,
            -0.101_400_5,
            -0.101_400_5,
            -0.101_400_5,
            -0.101_400_5,
            -0.101_400_5,
            -0.101_400_5,
            -0.101_400_5,
            -0.101_400_5,
            -0.101_400_5,
            -0.101_400_5,
        ],
    ),
    (
        10,
        [414.0, 58.0, 21.039_69],
        [
            0.0,
            0.0,
            0.301_792_95,
            0.257_923_63,
            0.0,
            0.162_723_4,
            0.095_200_23,
            0.0,
            0.301_792_95,
            0.095_200_23,
            -0.162_723_4,
            -0.353_123_84,
            0.257_923_63,
            0.0,
            -0.353_123_84,
            -0.603_585_9,
        ],
    ),
    (
        12,
        [256.0, 50.0, 12.0],
        [
            -0.410_537_75,
            0.623_548_57,
            -0.064_350_72,
            -0.064_350_72,
            0.623_548_57,
            -0.064_350_72,
            -0.064_350_72,
            -0.064_350_72,
            -0.064_350_72,
            -0.064_350_72,
            -0.064_350_72,
            -0.064_350_72,
            -0.064_350_72,
            -0.064_350_72,
            -0.064_350_72,
            -0.064_350_72,
        ],
    ),
    (
        14,
        [414.0, 58.0, 22.0],
        [
            0.0,
            0.0,
            0.406_700_76,
            0.444_448_17,
            0.0,
            0.0,
            0.195_744,
            0.292_91,
            -0.406_700_76,
            -0.195_744,
            0.0,
            0.113_790_74,
            -0.444_448_17,
            -0.292_91,
            -0.113_790_74,
            0.0,
        ],
    ),
    (
        21,
        [414.0, 58.0, 19.905_69],
        [
            0.0,
            0.0,
            -0.142_660_84,
            -0.341_644_67,
            0.0,
            0.736_749_77,
            0.246_271_07,
            -0.085_740_19,
            -0.142_660_84,
            0.246_271_07,
            0.148_833_99,
            -0.047_686_8,
            -0.341_644_67,
            -0.085_740_19,
            -0.047_686_8,
            -0.142_660_84,
        ],
    ),
    (
        23,
        [414.0, 58.0, 18.488_59],
        [
            0.0,
            0.0,
            0.408_248_3,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.408_248_3,
            -0.408_248_3,
            0.0,
            0.0,
            -0.408_248_3,
            0.0,
            0.408_248_3,
            0.408_248_3,
            0.0,
        ],
    ),
    (
        25,
        [414.0, 58.0, 17.753_29],
        [
            0.0,
            0.0,
            -0.451_755_67,
            0.158_545_03,
            0.0,
            -0.040_385_15,
            0.007_418_23,
            0.393_510_34,
            -0.451_755_67,
            0.007_418_23,
            0.110_741_66,
            0.082_981_63,
            0.158_545_03,
            0.393_510_34,
            0.082_981_63,
            -0.451_755_67,
        ],
    ),
    (
        27,
        [414.0, 58.0, 17.133_79],
        [
            0.0,
            0.0,
            -0.212_557_48,
            0.308_549_7,
            0.0,
            0.470_670_22,
            -0.162_120_52,
            0.0,
            -0.212_557_48,
            -0.162_120_52,
            -0.470_670_22,
            -0.146_429_18,
            0.308_549_7,
            0.0,
            -0.146_429_18,
            0.425_114_96,
        ],
    ),
    (
        37,
        [414.0, 58.0, 15.129_07],
        [
            0.0,
            0.0,
            -0.138_135_4,
            0.330_228_27,
            0.0,
            0.087_551_15,
            -0.079_467_07,
            -0.461_337_48,
            -0.138_135_4,
            -0.079_467_07,
            0.497_246_47,
            0.125_380_6,
            0.330_228_27,
            -0.461_337_48,
            0.125_380_6,
            -0.138_135_4,
        ],
    ),
    (
        39,
        [414.0, 58.0, 15.428_57],
        [
            0.0,
            0.0,
            0.174_786_7,
            0.081_261_12,
            0.0,
            0.0,
            -0.367_539_8,
            -0.307_882_22,
            -0.174_786_7,
            0.367_539_8,
            0.0,
            0.482_668_9,
            -0.081_261_12,
            0.307_882_22,
            -0.482_668_9,
            0.0,
        ],
    ),
    (
        41,
        [414.0, 58.0, 17.066_3],
        [
            0.0,
            0.0,
            -0.304_684_73,
            0.511_261_64,
            0.0,
            0.0,
            -0.290_480_14,
            -0.065_787_01,
            0.304_684_73,
            0.290_480_14,
            0.0,
            -0.238_897_74,
            -0.511_261_64,
            0.065_787_01,
            0.238_897_74,
            0.0,
        ],
    ),
    (
        50,
        [414.0, 58.0, 14.056_15],
        [
            0.0,
            0.0,
            -0.174_376_03,
            0.070_279_07,
            0.0,
            -0.292_102_66,
            0.362_381_73,
            0.0,
            -0.174_376_03,
            0.362_381_73,
            0.292_102_66,
            -0.432_660_8,
            0.070_279_07,
            0.0,
            -0.432_660_8,
            0.348_752_05,
        ],
    ),
    (
        52,
        [414.0, 58.0, 12.966_55],
        [
            0.0,
            0.0,
            -0.211_056,
            0.185_671_8,
            0.0,
            0.0,
            0.492_158_6,
            -0.385_250_15,
            0.211_056,
            -0.492_158_6,
            0.0,
            0.174_194_13,
            -0.185_671_8,
            0.385_250_15,
            -0.174_194_13,
            0.0,
        ],
    ),
    (
        59,
        [414.0, 58.0, 11.264_01],
        [
            0.0,
            0.0,
            0.113_549_88,
            -0.074_175_05,
            0.0,
            0.194_028_94,
            -0.435_190_5,
            0.219_186_86,
            0.113_549_88,
            -0.435_190_5,
            0.555_044_35,
            -0.254_682_78,
            -0.074_175_05,
            0.219_186_86,
            -0.254_682_78,
            0.113_549_88,
        ],
    ),
];

const fn make_mask(bits: &[u8]) -> u64 {
    let mut m = 0u64;
    let mut i = 0;
    while i < bits.len() {
        m |= 1u64 << bits[i];
        i += 1;
    }
    m
}

/// Sign-flip masks for `AFV1` (flip X), `AFV2` (flip Y), and `AFV3` (flip X ^ Y).
const AFV_NEG_X: u64 = make_mask(&[
    4, 8, 11, 13, 17, 22, 24, 26, 30, 34, 36, 38, 40, 42, 43, 47, 49, 51, 53, 56, 58, 60, 61, 63,
]);
const AFV_NEG_Y: u64 = make_mask(&[
    6, 9, 11, 17, 18, 24, 28, 31, 32, 35, 36, 40, 43, 44, 47, 48, 49, 53, 54, 57, 58, 61, 62, 63,
]);

fn eval_dct_band(bands: &[f64], dn: f64) -> f64 {
    if bands.len() == 1 {
        return bands[0];
    }
    let t = (dn * (bands.len() - 1) as f64).clamp(0.0, (bands.len() - 1) as f64);
    let k = (t as usize).min(bands.len() - 2);
    let f = t - k as f64;
    ((1.0 - f) * bands[k].ln() + f * bands[k + 1].ln()).exp()
}

fn build_dct_dequant(
    rows: usize,
    cols: usize,
    bands: [&[f64]; 3],
    inv_scale: f64,
    qm: [f32; 3],
    budget: &ResourceBudget,
) -> ImgResult<[Vec<f32>; 3]> {
    let n = rows * cols;
    let mut out = [
        try_alloc_filled(n, 0.0f32, budget)?,
        try_alloc_filled(n, 0.0f32, budget)?,
        try_alloc_filled(n, 0.0f32, budget)?,
    ];
    let rm1 = (rows - 1) as f64;
    let cm1 = (cols - 1) as f64;
    for y in 0..rows {
        let dy = y as f64 / rm1;
        for x in 0..cols {
            let dn = (x as f64 / cm1).hypot(dy) * FRAC_1_SQRT_2;
            let idx = y * cols + x;
            for c in 0..3 {
                let iw = eval_dct_band(bands[c], dn) * inv_scale;
                out[c][idx] = (1.0 / iw) as f32 * qm[c];
            }
        }
    }
    Ok(out)
}

fn dct4_inv_w(c: usize, u: usize, v: usize) -> f32 {
    match c {
        0 => 2200.0,
        1 => 392.0,
        _ => {
            if u == 0 && v == 0 {
                112.0
            } else {
                let dn = (v as f64 / 3.0).hypot(u as f64 / 3.0) * FRAC_1_SQRT_2;
                eval_dct_band(&BANDS_DCT4_B, dn) as f32
            }
        }
    }
}

/// Lazily materialized, `ResourceBudget`-guarded ISO/IEC 18181-1 §G.1.3 default
/// dequantization matrices (pre-multiplied by `[x_qm_scale, 1.0, b_qm_scale]`).
pub(super) struct DequantCache {
    qm: [f32; 3],
    mats: [Option<[Vec<f32>; 3]>; NUM_QUANT_KINDS],
}

impl DequantCache {
    pub(super) fn new_default(x_qm_scale: u32, b_qm_scale: u32) -> Self {
        Self {
            qm: [
                QM_SCALE[(x_qm_scale as usize) & 7],
                1.0,
                QM_SCALE[(b_qm_scale as usize) & 7],
            ],
            mats: core::array::from_fn(|_| None),
        }
    }

    pub(super) fn get(&mut self, qk: usize, budget: &ResourceBudget) -> ImgResult<&[Vec<f32>; 3]> {
        if qk >= NUM_QUANT_KINDS {
            return Err(ImgError::malformed("invalid JXL quant kind", None));
        }
        if self.mats[qk].is_none() {
            let qm = self.qm;
            let m = match qk {
                0 => build_dct_dequant(
                    8,
                    8,
                    [&BANDS_DCT8[0], &BANDS_DCT8[1], &BANDS_DCT8[2]],
                    1.0,
                    qm,
                    budget,
                )?,
                1 => {
                    // IDENTITY (Hornuss)
                    let dc = [3160.0f32, 864.0, 200.0];
                    let ac = [280.0f32, 60.0, 18.0];
                    let mut out = [
                        try_alloc_filled(64, qm[0] / ac[0], budget)?,
                        try_alloc_filled(64, qm[1] / ac[1], budget)?,
                        try_alloc_filled(64, qm[2] / ac[2], budget)?,
                    ];
                    for c in 0..3 {
                        for k in [1usize, 2, 4] {
                            out[c][k] = qm[c] / dc[c];
                        }
                    }
                    out
                }
                2 => {
                    // DCT2X2 (3-level Haar)
                    let w = [
                        [3840.0f32, 2560.0, 1280.0, 640.0, 480.0, 300.0],
                        [960.0, 640.0, 320.0, 180.0, 140.0, 120.0],
                        [640.0, 320.0, 128.0, 64.0, 32.0, 16.0],
                    ];
                    let mut out = [
                        try_alloc_filled(64, 0.0f32, budget)?,
                        try_alloc_filled(64, 0.0f32, budget)?,
                        try_alloc_filled(64, 0.0f32, budget)?,
                    ];
                    for (y, row) in DCT2X2_SLOT.iter().enumerate() {
                        for (x, &k) in row.iter().enumerate() {
                            if x == 0 && y == 0 {
                                continue;
                            }
                            let wi = if y < 2 && x < 2 {
                                usize::from(y == 1 && x == 1)
                            } else if y < 4 && x < 4 {
                                2 + usize::from(y >= 2 && x >= 2)
                            } else {
                                4 + usize::from(y >= 4 && x >= 4)
                            };
                            for c in 0..3 {
                                out[c][k as usize] = qm[c] / w[c][wi];
                            }
                        }
                    }
                    out
                }
                3 => {
                    // DCT4X4
                    let mut out = [
                        try_alloc_filled(64, 0.0f32, budget)?,
                        try_alloc_filled(64, 0.0f32, budget)?,
                        try_alloc_filled(64, 0.0f32, budget)?,
                    ];
                    for (y, row) in DCT4X4_SLOT.iter().enumerate() {
                        for (x, &k) in row.iter().enumerate() {
                            for c in 0..3 {
                                out[c][k as usize] = qm[c] / dct4_inv_w(c, y >> 1, x >> 1);
                            }
                        }
                    }
                    out
                }
                4 => build_dct_dequant(
                    16,
                    16,
                    [&BANDS_DCT16[0], &BANDS_DCT16[1], &BANDS_DCT16[2]],
                    1.0,
                    qm,
                    budget,
                )?,
                5 => build_dct_dequant(
                    32,
                    32,
                    [&BANDS_DCT32[0], &BANDS_DCT32[1], &BANDS_DCT32[2]],
                    1.0,
                    qm,
                    budget,
                )?,
                6 => build_dct_dequant(
                    16,
                    8,
                    [&BANDS_DCT16X8[0], &BANDS_DCT16X8[1], &BANDS_DCT16X8[2]],
                    1.0,
                    qm,
                    budget,
                )?,
                7 => build_dct_dequant(
                    32,
                    8,
                    [&BANDS_DCT32X8[0], &BANDS_DCT32X8[1], &BANDS_DCT32X8[2]],
                    1.0,
                    qm,
                    budget,
                )?,
                8 => build_dct_dequant(
                    32,
                    16,
                    [&BANDS_DCT32X16[0], &BANDS_DCT32X16[1], &BANDS_DCT32X16[2]],
                    1.0,
                    qm,
                    budget,
                )?,
                9 => {
                    // DCT4X8 / DCT8X4
                    let mut out = [
                        try_alloc_filled(64, 0.0f32, budget)?,
                        try_alloc_filled(64, 0.0f32, budget)?,
                        try_alloc_filled(64, 0.0f32, budget)?,
                    ];
                    for (y, row) in DCT4X8_SLOT.iter().enumerate() {
                        for (x, &k) in row.iter().enumerate() {
                            for c in 0..3 {
                                out[c][k as usize] = qm[c] / INV_W_DCT4X8[c][y >> 1][x];
                            }
                        }
                    }
                    out
                }
                10 => {
                    // AFV0..3: DC (k=1,2) + 15 corner + top-right DCT4x4 + bottom DCT4x8
                    let dc = [3072.0f32, 1024.0, 384.0];
                    let mut out = [
                        try_alloc_filled(64, 0.0f32, budget)?,
                        try_alloc_filled(64, 0.0f32, budget)?,
                        try_alloc_filled(64, 0.0f32, budget)?,
                    ];
                    for c in 0..3 {
                        out[c][1] = qm[c] / dc[c];
                        out[c][2] = qm[c] / dc[c];
                    }
                    for &(k, iw, _) in &AFV_CORNER {
                        for c in 0..3 {
                            out[c][k as usize] = qm[c] / iw[c];
                        }
                    }
                    for u in 0..4 {
                        for v in 0..4 {
                            if u == 0 && v == 0 {
                                continue;
                            }
                            let k = DCT4X4_SLOT[2 * u][2 * v + 1] as usize;
                            for c in 0..3 {
                                out[c][k] = qm[c] / dct4_inv_w(c, u, v);
                            }
                        }
                    }
                    for u in 0..4 {
                        for v in 0..8 {
                            if u == 0 && v == 0 {
                                continue;
                            }
                            let k = DCT4X8_SLOT[2 * u + 1][v] as usize;
                            for c in 0..3 {
                                out[c][k] = qm[c] / INV_W_DCT4X8[c][u][v];
                            }
                        }
                    }
                    out
                }
                11 => build_dct_dequant(
                    64,
                    64,
                    [&BANDS_DCT64[0], &BANDS_DCT64[1], &BANDS_DCT64[2]],
                    1.0,
                    qm,
                    budget,
                )?,
                12 => build_dct_dequant(
                    64,
                    32,
                    [&BANDS_DCT64X32[0], &BANDS_DCT64X32[1], &BANDS_DCT64X32[2]],
                    1.0,
                    qm,
                    budget,
                )?,
                13 => build_dct_dequant(
                    128,
                    128,
                    [&BANDS_DCT64[0], &BANDS_DCT64[1], &BANDS_DCT64[2]],
                    2.0,
                    qm,
                    budget,
                )?,
                14 => build_dct_dequant(
                    128,
                    64,
                    [&BANDS_DCT64X32[0], &BANDS_DCT64X32[1], &BANDS_DCT64X32[2]],
                    2.0,
                    qm,
                    budget,
                )?,
                15 => build_dct_dequant(
                    256,
                    256,
                    [&BANDS_DCT64[0], &BANDS_DCT64[1], &BANDS_DCT64[2]],
                    4.0,
                    qm,
                    budget,
                )?,
                16 => build_dct_dequant(
                    256,
                    128,
                    [&BANDS_DCT64X32[0], &BANDS_DCT64X32[1], &BANDS_DCT64X32[2]],
                    4.0,
                    qm,
                    budget,
                )?,
                _ => {
                    return Err(ImgError::malformed(
                        format!("invalid JXL VarDCT quant kind {qk}"),
                        None,
                    ));
                }
            };
            self.mats[qk] = Some(m);
        }
        self.mats[qk]
            .as_ref()
            .ok_or_else(|| ImgError::malformed("missing JXL VarDCT dequant matrix", None))
    }

    /// Borrow a previously populated dequantization matrix without mutation (for
    /// shared read-only access across sequential and parallel group workers).
    #[inline]
    pub(super) fn get_cached(&self, qk: usize) -> ImgResult<&[Vec<f32>; 3]> {
        self.mats
            .get(qk)
            .and_then(Option::as_ref)
            .ok_or_else(|| ImgError::malformed("missing JXL VarDCT dequant matrix", None))
    }
}

// --- Precomputed Lee O(N log N) DCT/IDCT twiddles (power-of-two N in 1..=256) ---

/// Lee (1984) `f32` twiddles `0.5 / cos((i + 0.5) * pi / N)` for `N = 4, 8, 16, 32`,
/// matching `libimg-simd` bit-for-bit (FMA-free).
const INV_2COS_4_F32: [f32; 2] = [0.541_196_1, 1.306_563];
const INV_2COS_8_F32: [f32; 4] = [0.509_795_6, 0.601_344_9, 0.899_976_2, 2.562_915_6];
const INV_2COS_16_F32: [f32; 8] = [
    0.502_419_3,
    0.522_498_6,
    0.566_944_06,
    0.646_821_8,
    0.788_154_6,
    1.060_677_7,
    1.722_447_1,
    5.101_148_6,
];
const INV_2COS_32_F32: [f32; 16] = [
    0.500_603,
    0.505_470_96,
    0.515_447_3,
    0.531_042_6,
    0.553_103_9,
    0.582_935,
    0.622_504_1,
    0.674_808_3,
    0.744_536_3,
    0.839_349_6,
    0.972_568_2,
    1.169_439_9,
    1.484_164_6,
    2.057_781,
    3.407_608_4,
    10.190_008,
];

#[inline]
fn idct_lee_4_f32(x: [f32; 4]) -> [f32; 4] {
    let k = core::f32::consts::FRAC_1_SQRT_2;
    let eb = x[2] * k;
    let ev0 = x[0] + eb;
    let ev1 = x[0] - eb;
    let ob = (x[1] + x[3]) * k;
    let od0 = (x[1] + ob) * INV_2COS_4_F32[0];
    let od1 = (x[1] - ob) * INV_2COS_4_F32[1];
    [ev0 + od0, ev1 + od1, ev1 - od1, ev0 - od0]
}

#[inline]
fn idct_lee_8_f32(x: [f32; 8]) -> [f32; 8] {
    let ev = idct_lee_4_f32([x[0], x[2], x[4], x[6]]);
    let od = idct_lee_4_f32([x[1], x[1] + x[3], x[3] + x[5], x[5] + x[7]]);
    let o0 = od[0] * INV_2COS_8_F32[0];
    let o1 = od[1] * INV_2COS_8_F32[1];
    let o2 = od[2] * INV_2COS_8_F32[2];
    let o3 = od[3] * INV_2COS_8_F32[3];
    [
        ev[0] + o0,
        ev[1] + o1,
        ev[2] + o2,
        ev[3] + o3,
        ev[3] - o3,
        ev[2] - o2,
        ev[1] - o1,
        ev[0] - o0,
    ]
}

#[inline]
fn idct_lee_16_f32(x: [f32; 16]) -> [f32; 16] {
    let ev = idct_lee_8_f32([x[0], x[2], x[4], x[6], x[8], x[10], x[12], x[14]]);
    let od = idct_lee_8_f32([
        x[1],
        x[1] + x[3],
        x[3] + x[5],
        x[5] + x[7],
        x[7] + x[9],
        x[9] + x[11],
        x[11] + x[13],
        x[13] + x[15],
    ]);
    let mut out = [0.0f32; 16];
    for i in 0..8 {
        let o = od[i] * INV_2COS_16_F32[i];
        out[i] = ev[i] + o;
        out[15 - i] = ev[i] - o;
    }
    out
}

#[inline]
fn idct_lee_32_f32(x: [f32; 32]) -> [f32; 32] {
    let mut ev_in = [0.0f32; 16];
    let mut od_in = [0.0f32; 16];
    ev_in[0] = x[0];
    od_in[0] = x[1];
    for i in 1..16 {
        ev_in[i] = x[2 * i];
        od_in[i] = x[2 * i - 1] + x[2 * i + 1];
    }
    let ev = idct_lee_16_f32(ev_in);
    let od = idct_lee_16_f32(od_in);
    let mut out = [0.0f32; 32];
    for i in 0..16 {
        let o = od[i] * INV_2COS_32_F32[i];
        out[i] = ev[i] + o;
        out[31 - i] = ev[i] - o;
    }
    out
}

#[inline]
fn idct_1d_4_f32(v: [f32; 4]) -> [f32; 4] {
    let s = core::f32::consts::SQRT_2;
    idct_lee_4_f32([v[0], v[1] * s, v[2] * s, v[3] * s])
}

#[inline]
fn idct_1d_8_f32(v: [f32; 8]) -> [f32; 8] {
    let s = core::f32::consts::SQRT_2;
    idct_lee_8_f32([
        v[0],
        v[1] * s,
        v[2] * s,
        v[3] * s,
        v[4] * s,
        v[5] * s,
        v[6] * s,
        v[7] * s,
    ])
}

#[inline]
fn idct_1d_16_f32(mut v: [f32; 16]) -> [f32; 16] {
    let s = core::f32::consts::SQRT_2;
    for slot in &mut v[1..] {
        *slot *= s;
    }
    idct_lee_16_f32(v)
}

#[inline]
fn idct_1d_32_f32(mut v: [f32; 32]) -> [f32; 32] {
    let s = core::f32::consts::SQRT_2;
    for slot in &mut v[1..] {
        *slot *= s;
    }
    idct_lee_32_f32(v)
}

#[inline]
fn idct_4x4_f32(block: &mut [f32; 16]) {
    for c in 0..4 {
        let col = idct_1d_4_f32([block[c], block[4 + c], block[8 + c], block[12 + c]]);
        block[c] = col[0];
        block[4 + c] = col[1];
        block[8 + c] = col[2];
        block[12 + c] = col[3];
    }
    for r in 0..4 {
        let b = r * 4;
        let row = idct_1d_4_f32([block[b], block[b + 1], block[b + 2], block[b + 3]]);
        block[b..b + 4].copy_from_slice(&row);
    }
}

#[inline]
fn idct_4x8_f32(block: &mut [f32; 32]) {
    for c in 0..8 {
        let col = idct_1d_4_f32([block[c], block[8 + c], block[16 + c], block[24 + c]]);
        block[c] = col[0];
        block[8 + c] = col[1];
        block[16 + c] = col[2];
        block[24 + c] = col[3];
    }
    for r in 0..4 {
        let b = r * 8;
        let row = idct_1d_8_f32([
            block[b],
            block[b + 1],
            block[b + 2],
            block[b + 3],
            block[b + 4],
            block[b + 5],
            block[b + 6],
            block[b + 7],
        ]);
        block[b..b + 8].copy_from_slice(&row);
    }
}

/// In-place 8×8 separable inverse DCT-II, dispatching to `libimg-simd` when enabled.
#[inline]
pub(super) fn idct_8x8_f32(block: &mut [f32; 64], simd: bool) {
    #[cfg(feature = "simd")]
    if simd {
        libimg_simd::jxl_idct_8x8_f32(block);
        return;
    }
    let _ = simd;
    for c in 0..8 {
        let col = idct_1d_8_f32([
            block[c],
            block[8 + c],
            block[16 + c],
            block[24 + c],
            block[32 + c],
            block[40 + c],
            block[48 + c],
            block[56 + c],
        ]);
        for (r, &val) in col.iter().enumerate() {
            block[r * 8 + c] = val;
        }
    }
    for r in 0..8 {
        let b = r * 8;
        let row = idct_1d_8_f32([
            block[b],
            block[b + 1],
            block[b + 2],
            block[b + 3],
            block[b + 4],
            block[b + 5],
            block[b + 6],
            block[b + 7],
        ]);
        block[b..b + 8].copy_from_slice(&row);
    }
}

fn idct_2d_small_f32(block: &mut [f32], rows: usize, cols: usize) {
    match rows {
        8 => {
            for c in 0..cols {
                let mut v = [0.0f32; 8];
                for (r, slot) in v.iter_mut().enumerate() {
                    *slot = block[r * cols + c];
                }
                let out = idct_1d_8_f32(v);
                for (r, &val) in out.iter().enumerate() {
                    block[r * cols + c] = val;
                }
            }
        }
        16 => {
            for c in 0..cols {
                let mut v = [0.0f32; 16];
                for (r, slot) in v.iter_mut().enumerate() {
                    *slot = block[r * cols + c];
                }
                let out = idct_1d_16_f32(v);
                for (r, &val) in out.iter().enumerate() {
                    block[r * cols + c] = val;
                }
            }
        }
        _ => {
            for c in 0..cols {
                let mut v = [0.0f32; 32];
                for (r, slot) in v.iter_mut().enumerate() {
                    *slot = block[r * cols + c];
                }
                let out = idct_1d_32_f32(v);
                for (r, &val) in out.iter().enumerate() {
                    block[r * cols + c] = val;
                }
            }
        }
    }
    match cols {
        8 => {
            for r in 0..rows {
                let row = &mut block[r * 8..r * 8 + 8];
                let mut v = [0.0f32; 8];
                v.copy_from_slice(row);
                row.copy_from_slice(&idct_1d_8_f32(v));
            }
        }
        16 => {
            for r in 0..rows {
                let row = &mut block[r * 16..r * 16 + 16];
                let mut v = [0.0f32; 16];
                v.copy_from_slice(row);
                row.copy_from_slice(&idct_1d_16_f32(v));
            }
        }
        _ => {
            for r in 0..rows {
                let row = &mut block[r * 32..r * 32 + 32];
                let mut v = [0.0f32; 32];
                v.copy_from_slice(row);
                row.copy_from_slice(&idct_1d_32_f32(v));
            }
        }
    }
}

/// Precomputed `1 / (2 * cos((i + 0.5) * pi / N))` and LF resampling scales.
pub(super) struct DctTables {
    /// `inv_2cos[N/2 + i]` for `N = 2, 4, 8, 16, 32, 64, 128, 256`, `i in 0..N/2`.
    inv_2cos: [f64; 256],
    /// `lf_scale[m + u]` for `m = 1, 2, 4, 8, 16, 32`, `u in 0..m`.
    lf_scale: [f32; 64],
}

impl DctTables {
    pub(super) fn new() -> Self {
        let mut inv_2cos = [0.0f64; 256];
        let mut n = 2usize;
        while n <= 256 {
            let h = n / 2;
            for i in 0..h {
                inv_2cos[h + i] = 0.5 / ((i as f64 + 0.5) * PI / n as f64).cos();
            }
            n *= 2;
        }
        let mut lf_scale = [1.0f32; 64];
        let mut m = 2usize;
        while m <= 32 {
            for u in 1..m {
                let s = 8.0 * (PI * u as f64 / (16.0 * m as f64)).sin()
                    / (PI * u as f64 / (2.0 * m as f64)).sin();
                lf_scale[m + u] = s as f32;
            }
            m *= 2;
        }
        Self { inv_2cos, lf_scale }
    }

    fn idct_lee_f64(&self, x: &mut [f64], tmp: &mut [f64]) {
        let n = x.len();
        if n <= 1 {
            return;
        }
        if n == 2 {
            let a = x[0];
            let b = x[1] * FRAC_1_SQRT_2;
            x[0] = a + b;
            x[1] = a - b;
            return;
        }
        let h = n >> 1;
        let (even, odd) = tmp[..n].split_at_mut(h);
        even[0] = x[0];
        odd[0] = x[1];
        for i in 1..h {
            even[i] = x[2 * i];
            odd[i] = x[2 * i - 1] + x[2 * i + 1];
        }
        let (xe, xo) = x.split_at_mut(h);
        self.idct_lee_f64(even, xe);
        self.idct_lee_f64(odd, xo);
        let tw = &self.inv_2cos[h..n];
        for i in 0..h {
            let e = even[i];
            let o = odd[i] * tw[i];
            x[i] = e + o;
            x[n - 1 - i] = e - o;
        }
    }

    fn fdct_lee_f64(&self, x: &mut [f64], tmp: &mut [f64]) {
        let n = x.len();
        if n <= 1 {
            return;
        }
        let h = n >> 1;
        let tw = &self.inv_2cos[h..n];
        let (even, odd) = tmp[..n].split_at_mut(h);
        for i in 0..h {
            even[i] = x[i] + x[n - 1 - i];
            odd[i] = (x[i] - x[n - 1 - i]) * tw[i];
        }
        let (xe, xo) = x.split_at_mut(h);
        self.fdct_lee_f64(even, xe);
        self.fdct_lee_f64(odd, xo);
        for i in 0..h - 1 {
            x[2 * i] = even[i];
            x[2 * i + 1] = odd[i] + odd[i + 1];
        }
        x[n - 2] = even[h - 1];
        x[n - 1] = odd[h - 1];
    }

    /// In-place 1D inverse DCT-II in `f64` for large transforms (`N in {64, 128, 256}`),
    /// reusing caller-supplied scratch buffers.
    #[inline]
    fn idct1d_f64_scratch(&self, v: &mut [f32], buf: &mut [f64; 256], tmp: &mut [f64; 256]) {
        let n = v.len();
        buf[0] = f64::from(v[0]);
        for i in 1..n {
            buf[i] = f64::from(v[i]) * SQRT_2;
        }
        self.idct_lee_f64(&mut buf[..n], &mut tmp[..n]);
        for i in 0..n {
            v[i] = buf[i] as f32;
        }
    }

    /// In-place 2D inverse DCT-II on a `rows × cols` row-major buffer (`rows, cols <= 256`).
    /// Uses FMA-free `f32` Lee butterflies (with optional `libimg-simd` dispatch) for
    /// `rows, cols in {8, 16, 32}`, and `f64` Lee with reused scratch for `64..=256` to
    /// preserve 16-bit precision at large `1 / (2 cos)` twiddles.
    #[inline]
    pub(super) fn idct2d(&self, block: &mut [f32], rows: usize, cols: usize, simd: bool) {
        if rows == 8
            && cols == 8
            && let Ok(arr) = <&mut [f32; 64]>::try_from(&mut block[..64])
        {
            idct_8x8_f32(arr, simd);
            return;
        }
        if matches!(rows, 8 | 16 | 32) && matches!(cols, 8 | 16 | 32) {
            #[cfg(feature = "simd")]
            if simd {
                libimg_simd::jxl_idct_2d_f32(block, rows, cols);
                return;
            }
            idct_2d_small_f32(block, rows, cols);
            return;
        }
        self.idct2d_large_f64(block, rows, cols);
    }

    fn idct2d_large_f64(&self, block: &mut [f32], rows: usize, cols: usize) {
        let mut buf = [0.0f64; 256];
        let mut tmp = [0.0f64; 256];
        for r in 0..rows {
            let row = &mut block[r * cols..(r + 1) * cols];
            if row[1..].iter().all(|&v| v == 0.0) {
                let dc = row[0];
                row.fill(dc);
            } else {
                self.idct1d_f64_scratch(row, &mut buf, &mut tmp);
            }
        }
        let mut col = [0.0f32; 256];
        for c in 0..cols {
            for r in 0..rows {
                col[r] = block[r * cols + c];
            }
            self.idct1d_f64_scratch(&mut col[..rows], &mut buf, &mut tmp);
            for r in 0..rows {
                block[r * cols + c] = col[r];
            }
        }
    }

    /// Populate the top-left `lf_rows × lf_cols` LF coefficients of a canonical
    /// `rows × cols` DCT block (`lf_rows, lf_cols <= 32`) via forward DCT-II and
    /// ISO/IEC 18181-1 §G.2.4 `DCTResampleScale`.
    pub(super) fn fill_lf_dct(
        &self,
        lf: &mut [f32],
        lf_rows: usize,
        lf_cols: usize,
        block: &mut [f32],
        cols: usize,
    ) {
        if lf_rows == 1 && lf_cols == 1 {
            block[0] = lf[0];
            return;
        }
        let mut buf = [0.0f64; 32];
        let mut tmp = [0.0f64; 32];
        if lf_cols > 1 {
            let s0 = 1.0 / lf_cols as f64;
            let s1 = SQRT_2 * s0;
            for r in 0..lf_rows {
                for c in 0..lf_cols {
                    buf[c] = f64::from(lf[r * lf_cols + c]);
                }
                self.fdct_lee_f64(&mut buf[..lf_cols], &mut tmp[..lf_cols]);
                lf[r * lf_cols] = (buf[0] * s0) as f32;
                for c in 1..lf_cols {
                    lf[r * lf_cols + c] = (buf[c] * s1) as f32;
                }
            }
        }
        if lf_rows > 1 {
            let s0 = 1.0 / lf_rows as f64;
            let s1 = SQRT_2 * s0;
            for c in 0..lf_cols {
                for r in 0..lf_rows {
                    buf[r] = f64::from(lf[r * lf_cols + c]);
                }
                self.fdct_lee_f64(&mut buf[..lf_rows], &mut tmp[..lf_rows]);
                lf[c] = (buf[0] * s0) as f32;
                for r in 1..lf_rows {
                    lf[r * lf_cols + c] = (buf[r] * s1) as f32;
                }
            }
        }
        for r in 0..lf_rows {
            let sr = self.lf_scale[lf_rows + r];
            for c in 0..lf_cols {
                block[r * cols + c] = lf[r * lf_cols + c] * sr * self.lf_scale[lf_cols + c];
            }
        }
    }

    /// Inverse transform for the special 8×8 `order_id == 1` strategies
    /// (`IDENTITY=1`, `DCT2X2=2`, `DCT4X4=3`, `DCT4X8=12`, `DCT8X4=13`, `AFV0..3=14..17`).
    /// `coeffs` is indexed by canonical natural-order slot `0..64` (`coeffs[0]` = LF DC).
    pub(super) fn inverse_special_8x8(&self, acs_id: u8, coeffs: &[f32; 64]) -> [[f32; 8]; 8] {
        let mut out = [[0.0f32; 8]; 8];
        match acs_id {
            1 => {
                // IDENTITY (Hornuss): 2x2 IDCT of 4 quadrant DCs + zero-mean 4x4 residuals.
                let dcs = idct2x2(coeffs[0], coeffs[2], coeffs[1], coeffs[4]);
                for (k, &(py, px)) in ID_SLOT_TO_PX.iter().enumerate() {
                    if py != 255 {
                        out[py as usize][px as usize] = coeffs[k];
                    }
                }
                for qy in 0..2 {
                    for qx in 0..2 {
                        let mut sum = 0.0f32;
                        for y in 0..4 {
                            for x in 0..4 {
                                sum += out[qy * 4 + y][qx * 4 + x];
                            }
                        }
                        let off = dcs[qy][qx] - sum * (1.0 / 16.0);
                        for y in 0..4 {
                            for x in 0..4 {
                                out[qy * 4 + y][qx * 4 + x] += off;
                            }
                        }
                    }
                }
            }
            2 => {
                // DCT2X2: 3-level inverse 2x2 Haar transform.
                let mut g = [[0.0f32; 8]; 8];
                for y in 0..8 {
                    for x in 0..8 {
                        g[y][x] = coeffs[DCT2X2_SLOT[y][x] as usize];
                    }
                }
                let d2 = idct2x2(g[0][0], g[0][1], g[1][0], g[1][1]);
                let mut d1 = [[0.0f32; 4]; 4];
                for qy in 0..2 {
                    for qx in 0..2 {
                        let b =
                            idct2x2(d2[qy][qx], g[qy][2 + qx], g[2 + qy][qx], g[2 + qy][2 + qx]);
                        d1[qy * 2][qx * 2] = b[0][0];
                        d1[qy * 2][qx * 2 + 1] = b[0][1];
                        d1[qy * 2 + 1][qx * 2] = b[1][0];
                        d1[qy * 2 + 1][qx * 2 + 1] = b[1][1];
                    }
                }
                for qy in 0..4 {
                    for qx in 0..4 {
                        let b =
                            idct2x2(d1[qy][qx], g[qy][4 + qx], g[4 + qy][qx], g[4 + qy][4 + qx]);
                        out[qy * 2][qx * 2] = b[0][0];
                        out[qy * 2][qx * 2 + 1] = b[0][1];
                        out[qy * 2 + 1][qx * 2] = b[1][0];
                        out[qy * 2 + 1][qx * 2 + 1] = b[1][1];
                    }
                }
            }
            3 => {
                // DCT4X4: 2x2 IDCT of 4 quadrant DCs, then four 4x4 IDCTs.
                let dcs = idct2x2(coeffs[0], coeffs[2], coeffs[1], coeffs[4]);
                for qy in 0..2 {
                    for qx in 0..2 {
                        let mut sub = [0.0f32; 16];
                        for u in 0..4 {
                            for v in 0..4 {
                                sub[u * 4 + v] =
                                    coeffs[DCT4X4_SLOT[2 * u + qy][2 * v + qx] as usize];
                            }
                        }
                        sub[0] = dcs[qy][qx];
                        idct_4x4_f32(&mut sub);
                        for y in 0..4 {
                            for x in 0..4 {
                                out[qy * 4 + y][qx * 4 + x] = sub[y * 4 + x];
                            }
                        }
                    }
                }
            }
            12 | 13 => {
                // DCT4X8 (and transposed DCT8X4).
                let d0 = coeffs[0] + coeffs[2];
                let d1 = coeffs[0] - coeffs[2];
                for (qy, dc) in [(0usize, d0), (1usize, d1)] {
                    let mut sub = [0.0f32; 32];
                    for u in 0..4 {
                        for v in 0..8 {
                            sub[u * 8 + v] = coeffs[DCT4X8_SLOT[2 * u + qy][v] as usize];
                        }
                    }
                    sub[0] = dc;
                    idct_4x8_f32(&mut sub);
                    for y in 0..4 {
                        for x in 0..8 {
                            if acs_id == 13 {
                                out[x][qy * 4 + y] = sub[y * 8 + x];
                            } else {
                                out[qy * 4 + y][x] = sub[y * 8 + x];
                            }
                        }
                    }
                }
            }
            14..=17 => {
                // AFV0..3: 4x4 corner basis + 4x4 IDCT + 4x8 IDCT, with flip/sign symmetry.
                let flip_x = (acs_id - 14) & 1 != 0;
                let flip_y = (acs_id - 14) & 2 != 0;
                let neg =
                    (if flip_x { AFV_NEG_X } else { 0 }) ^ (if flip_y { AFV_NEG_Y } else { 0 });
                let mut c = *coeffs;
                if neg != 0 {
                    for (k, v) in c.iter_mut().enumerate() {
                        if (neg >> k) & 1 != 0 {
                            *v = -*v;
                        }
                    }
                }
                let dc_top = c[0] + c[2];
                let dc_bot = c[0] - c[2];
                let dc_tl = dc_top + c[1];
                let dc_tr = dc_top - c[1];
                let mut tl = [dc_tl; 16];
                for &(k, _, ref basis) in &AFV_CORNER {
                    let ck = c[k as usize];
                    if ck != 0.0 {
                        for i in 0..16 {
                            tl[i] += ck * basis[i];
                        }
                    }
                }
                let mut tr = [0.0f32; 16];
                for u in 0..4 {
                    for v in 0..4 {
                        tr[u * 4 + v] = c[DCT4X4_SLOT[2 * u][2 * v + 1] as usize];
                    }
                }
                tr[0] = dc_tr;
                idct_4x4_f32(&mut tr);

                let mut bot = [0.0f32; 32];
                for u in 0..4 {
                    for v in 0..8 {
                        bot[u * 8 + v] = c[DCT4X8_SLOT[2 * u + 1][v] as usize];
                    }
                }
                bot[0] = dc_bot;
                idct_4x8_f32(&mut bot);

                let mut base = [[0.0f32; 8]; 8];
                for y in 0..4 {
                    for x in 0..4 {
                        base[y][x] = tl[y * 4 + x];
                        base[y][4 + x] = tr[y * 4 + x];
                    }
                    for x in 0..8 {
                        base[4 + y][x] = bot[y * 8 + x];
                    }
                }
                for (y, orow) in out.iter_mut().enumerate() {
                    let sy = if flip_y { 7 - y } else { y };
                    for (x, slot) in orow.iter_mut().enumerate() {
                        let sx = if flip_x { 7 - x } else { x };
                        *slot = base[sy][sx];
                    }
                }
            }
            _ => {}
        }
        out
    }
}

#[inline]
fn idct2x2(c00: f32, c01: f32, c10: f32, c11: f32) -> [[f32; 2]; 2] {
    let r00 = c00 + c01;
    let r01 = c00 - c01;
    let r10 = c10 + c11;
    let r11 = c10 - c11;
    [[r00 + r10, r01 + r11], [r00 - r10, r01 - r11]]
}
