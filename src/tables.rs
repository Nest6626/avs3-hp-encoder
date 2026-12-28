//! Normative lookup tables for AVS3 High Profile (T/AI 109.2-2021):
//! - Appendix B Level Limits (Tables B.2 - B.23)
//! - Table 48 Frame Rate Codes
//! - Table 86 Chroma QP Mapping (Section 9.5.2)

use crate::types::{align_up, clip3, AVS3_MINI_SIZE};

/* =========================================================================
 * Appendix B High Profile Level Limits (Tables B.2 - B.23)
 * ========================================================================= */

#[derive(Debug, Clone, Copy)]
pub struct LevelLimit {
    pub level_id: u8,
    pub name: &'static str,
    pub max_width: usize,
    pub max_height: usize,
    pub max_fps: i32,
    pub max_patches: usize,
    pub max_luma_sample_rate: u64,
    pub max_bit_rate: u64,      // bits per second
    pub max_bits_per_frame: u32,
    pub bbv_buffer_bits: u32,   // multiple of 16384 bits
    pub dpb_sample_budget: u64, // 0 means fixed 16 frames
}

pub static AVS3_LEVEL_LIMITS: &[LevelLimit] = &[
    LevelLimit { level_id: 0x10, name: "2.0.15",   max_width: 352,  max_height: 288,  max_fps: 15,  max_patches: 16,  max_luma_sample_rate: 1_520_640,     max_bit_rate: 1_500_000,   max_bits_per_frame: 1_500_000,  bbv_buffer_bits: 1_507_328,   dpb_sample_budget: 0 },
    LevelLimit { level_id: 0x12, name: "2.0.30",   max_width: 352,  max_height: 288,  max_fps: 30,  max_patches: 16,  max_luma_sample_rate: 3_041_280,     max_bit_rate: 2_000_000,   max_bits_per_frame: 2_000_000,  bbv_buffer_bits: 2_015_232,   dpb_sample_budget: 0 },
    LevelLimit { level_id: 0x14, name: "2.0.60",   max_width: 352,  max_height: 288,  max_fps: 60,  max_patches: 16,  max_luma_sample_rate: 6_082_560,     max_bit_rate: 2_500_000,   max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 2_506_752,   dpb_sample_budget: 0 },

    LevelLimit { level_id: 0x20, name: "4.0.30",   max_width: 720,  max_height: 576,  max_fps: 30,  max_patches: 32,  max_luma_sample_rate: 12_441_600,    max_bit_rate: 6_000_000,   max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 6_012_928,   dpb_sample_budget: 0 },
    LevelLimit { level_id: 0x22, name: "4.0.60",   max_width: 720,  max_height: 576,  max_fps: 60,  max_patches: 32,  max_luma_sample_rate: 24_883_200,    max_bit_rate: 10_000_000,  max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 10_010_624,  dpb_sample_budget: 0 },

    LevelLimit { level_id: 0x40, name: "6.0.30",   max_width: 2048, max_height: 1152, max_fps: 30,  max_patches: 64,  max_luma_sample_rate: 66_846_720,    max_bit_rate: 12_000_000,  max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 12_009_472,  dpb_sample_budget: 14_622_720 },
    LevelLimit { level_id: 0x42, name: "6.2.30",   max_width: 2048, max_height: 1152, max_fps: 30,  max_patches: 64,  max_luma_sample_rate: 66_846_720,    max_bit_rate: 30_000_000,  max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 30_015_488,  dpb_sample_budget: 14_622_720 },
    LevelLimit { level_id: 0x41, name: "6.4.30",   max_width: 2048, max_height: 1152, max_fps: 30,  max_patches: 64,  max_luma_sample_rate: 66_846_720,    max_bit_rate: 12_000_000,  max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 12_009_472,  dpb_sample_budget: 16_711_680 },
    LevelLimit { level_id: 0x43, name: "6.6.30",   max_width: 2048, max_height: 1152, max_fps: 30,  max_patches: 64,  max_luma_sample_rate: 66_846_720,    max_bit_rate: 30_000_000,  max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 30_015_488,  dpb_sample_budget: 16_711_680 },
    LevelLimit { level_id: 0x44, name: "6.0.60",   max_width: 2048, max_height: 1152, max_fps: 60,  max_patches: 64,  max_luma_sample_rate: 133_693_440,   max_bit_rate: 20_000_000,  max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 20_004_864,  dpb_sample_budget: 14_622_720 },
    LevelLimit { level_id: 0x46, name: "6.2.60",   max_width: 2048, max_height: 1152, max_fps: 60,  max_patches: 64,  max_luma_sample_rate: 133_693_440,   max_bit_rate: 50_000_000,  max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 50_003_968,  dpb_sample_budget: 14_622_720 },
    LevelLimit { level_id: 0x45, name: "6.4.60",   max_width: 2048, max_height: 1152, max_fps: 60,  max_patches: 64,  max_luma_sample_rate: 133_693_440,   max_bit_rate: 20_000_000,  max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 20_004_864,  dpb_sample_budget: 16_711_680 },
    LevelLimit { level_id: 0x47, name: "6.6.60",   max_width: 2048, max_height: 1152, max_fps: 60,  max_patches: 64,  max_luma_sample_rate: 133_693_440,   max_bit_rate: 50_000_000,  max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 50_003_968,  dpb_sample_budget: 16_711_680 },
    LevelLimit { level_id: 0x48, name: "6.0.120",  max_width: 2048, max_height: 1152, max_fps: 120, max_patches: 64,  max_luma_sample_rate: 267_386_880,   max_bit_rate: 25_000_000,  max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 25_001_984,  dpb_sample_budget: 14_622_720 },
    LevelLimit { level_id: 0x4A, name: "6.2.120",  max_width: 2048, max_height: 1152, max_fps: 120, max_patches: 64,  max_luma_sample_rate: 267_386_880,   max_bit_rate: 100_000_000, max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 100_007_936, dpb_sample_budget: 14_622_720 },
    LevelLimit { level_id: 0x49, name: "6.4.120",  max_width: 2048, max_height: 1152, max_fps: 120, max_patches: 64,  max_luma_sample_rate: 267_386_880,   max_bit_rate: 25_000_000,  max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 25_001_984,  dpb_sample_budget: 16_711_680 },
    LevelLimit { level_id: 0x4B, name: "6.6.120",  max_width: 2048, max_height: 1152, max_fps: 120, max_patches: 64,  max_luma_sample_rate: 267_386_880,   max_bit_rate: 100_000_000, max_bits_per_frame: 2_500_000,  bbv_buffer_bits: 100_007_936, dpb_sample_budget: 16_711_680 },

    LevelLimit { level_id: 0x50, name: "8.0.30",   max_width: 4096, max_height: 2304, max_fps: 30,  max_patches: 128, max_luma_sample_rate: 283_115_520,   max_bit_rate: 25_000_000,  max_bits_per_frame: 10_000_000, bbv_buffer_bits: 25_001_984,  dpb_sample_budget: 58_490_880 },
    LevelLimit { level_id: 0x52, name: "8.2.30",   max_width: 4096, max_height: 2304, max_fps: 30,  max_patches: 128, max_luma_sample_rate: 283_115_520,   max_bit_rate: 100_000_000, max_bits_per_frame: 10_000_000, bbv_buffer_bits: 100_007_936, dpb_sample_budget: 58_490_880 },
    LevelLimit { level_id: 0x51, name: "8.4.30",   max_width: 4096, max_height: 2304, max_fps: 30,  max_patches: 128, max_luma_sample_rate: 283_115_520,   max_bit_rate: 25_000_000,  max_bits_per_frame: 10_000_000, bbv_buffer_bits: 25_001_984,  dpb_sample_budget: 66_846_720 },
    LevelLimit { level_id: 0x53, name: "8.6.30",   max_width: 4096, max_height: 2304, max_fps: 30,  max_patches: 128, max_luma_sample_rate: 283_115_520,   max_bit_rate: 100_000_000, max_bits_per_frame: 10_000_000, bbv_buffer_bits: 100_007_936, dpb_sample_budget: 66_846_720 },
    LevelLimit { level_id: 0x54, name: "8.0.60",   max_width: 4096, max_height: 2304, max_fps: 60,  max_patches: 128, max_luma_sample_rate: 566_231_040,   max_bit_rate: 40_000_000,  max_bits_per_frame: 10_000_000, bbv_buffer_bits: 40_009_728,  dpb_sample_budget: 58_490_880 },
    LevelLimit { level_id: 0x56, name: "8.2.60",   max_width: 4096, max_height: 2304, max_fps: 60,  max_patches: 128, max_luma_sample_rate: 566_231_040,   max_bit_rate: 160_000_000, max_bits_per_frame: 10_000_000, bbv_buffer_bits: 160_006_144, dpb_sample_budget: 58_490_880 },
    LevelLimit { level_id: 0x55, name: "8.4.60",   max_width: 4096, max_height: 2304, max_fps: 60,  max_patches: 128, max_luma_sample_rate: 566_231_040,   max_bit_rate: 40_000_000,  max_bits_per_frame: 10_000_000, bbv_buffer_bits: 40_009_728,  dpb_sample_budget: 66_846_720 },
    LevelLimit { level_id: 0x57, name: "8.6.60",   max_width: 4096, max_height: 2304, max_fps: 60,  max_patches: 128, max_luma_sample_rate: 566_231_040,   max_bit_rate: 160_000_000, max_bits_per_frame: 10_000_000, bbv_buffer_bits: 160_006_144, dpb_sample_budget: 66_846_720 },
    LevelLimit { level_id: 0x58, name: "8.0.120",  max_width: 4096, max_height: 2304, max_fps: 120, max_patches: 128, max_luma_sample_rate: 1_132_462_080, max_bit_rate: 60_000_000,  max_bits_per_frame: 10_000_000, bbv_buffer_bits: 60_014_592,  dpb_sample_budget: 58_490_880 },
    LevelLimit { level_id: 0x5A, name: "8.2.120",  max_width: 4096, max_height: 2304, max_fps: 120, max_patches: 128, max_luma_sample_rate: 1_132_462_080, max_bit_rate: 240_000_000, max_bits_per_frame: 10_000_000, bbv_buffer_bits: 240_009_216, dpb_sample_budget: 58_490_880 },
    LevelLimit { level_id: 0x59, name: "8.4.120",  max_width: 4096, max_height: 2304, max_fps: 120, max_patches: 128, max_luma_sample_rate: 1_132_462_080, max_bit_rate: 60_000_000,  max_bits_per_frame: 10_000_000, bbv_buffer_bits: 60_014_592,  dpb_sample_budget: 66_846_720 },
    LevelLimit { level_id: 0x5B, name: "8.6.120",  max_width: 4096, max_height: 2304, max_fps: 120, max_patches: 128, max_luma_sample_rate: 1_132_462_080, max_bit_rate: 240_000_000, max_bits_per_frame: 10_000_000, bbv_buffer_bits: 240_009_216, dpb_sample_budget: 66_846_720 },

    LevelLimit { level_id: 0x60, name: "10.0.30",  max_width: 8192, max_height: 4608, max_fps: 30,  max_patches: 128, max_luma_sample_rate: 1_069_547_520, max_bit_rate: 60_000_000,  max_bits_per_frame: 30_000_000, bbv_buffer_bits: 60_014_592,  dpb_sample_budget: 226_492_416 },
    LevelLimit { level_id: 0x62, name: "10.2.30",  max_width: 8192, max_height: 4608, max_fps: 30,  max_patches: 128, max_luma_sample_rate: 1_069_547_520, max_bit_rate: 240_000_000, max_bits_per_frame: 30_000_000, bbv_buffer_bits: 240_009_216, dpb_sample_budget: 226_492_416 },
    LevelLimit { level_id: 0x61, name: "10.4.30",  max_width: 8192, max_height: 4608, max_fps: 30,  max_patches: 128, max_luma_sample_rate: 1_069_547_520, max_bit_rate: 60_000_000,  max_bits_per_frame: 30_000_000, bbv_buffer_bits: 60_014_592,  dpb_sample_budget: 301_989_888 },
    LevelLimit { level_id: 0x63, name: "10.6.30",  max_width: 8192, max_height: 4608, max_fps: 30,  max_patches: 128, max_luma_sample_rate: 1_069_547_520, max_bit_rate: 240_000_000, max_bits_per_frame: 30_000_000, bbv_buffer_bits: 240_009_216, dpb_sample_budget: 301_989_888 },
    LevelLimit { level_id: 0x64, name: "10.0.60",  max_width: 8192, max_height: 4608, max_fps: 60,  max_patches: 128, max_luma_sample_rate: 2_139_095_040, max_bit_rate: 120_000_000, max_bits_per_frame: 30_000_000, bbv_buffer_bits: 120_012_800, dpb_sample_budget: 226_492_416 },
    LevelLimit { level_id: 0x66, name: "10.2.60",  max_width: 8192, max_height: 4608, max_fps: 60,  max_patches: 128, max_luma_sample_rate: 2_139_095_040, max_bit_rate: 480_000_000, max_bits_per_frame: 30_000_000, bbv_buffer_bits: 480_002_048, dpb_sample_budget: 226_492_416 },
    LevelLimit { level_id: 0x65, name: "10.4.60",  max_width: 8192, max_height: 4608, max_fps: 60,  max_patches: 128, max_luma_sample_rate: 2_139_095_040, max_bit_rate: 120_000_000, max_bits_per_frame: 30_000_000, bbv_buffer_bits: 120_012_800, dpb_sample_budget: 301_989_888 },
    LevelLimit { level_id: 0x67, name: "10.6.60",  max_width: 8192, max_height: 4608, max_fps: 60,  max_patches: 128, max_luma_sample_rate: 2_139_095_040, max_bit_rate: 480_000_000, max_bits_per_frame: 30_000_000, bbv_buffer_bits: 480_002_048, dpb_sample_budget: 301_989_888 },
    LevelLimit { level_id: 0x68, name: "10.0.120", max_width: 8192, max_height: 4608, max_fps: 120, max_patches: 128, max_luma_sample_rate: 4_278_190_080, max_bit_rate: 240_000_000, max_bits_per_frame: 30_000_000, bbv_buffer_bits: 240_009_216, dpb_sample_budget: 226_492_416 },
    LevelLimit { level_id: 0x6A, name: "10.2.120", max_width: 8192, max_height: 4608, max_fps: 120, max_patches: 128, max_luma_sample_rate: 4_278_190_080, max_bit_rate: 800_000_000, max_bits_per_frame: 30_000_000, bbv_buffer_bits: 800_014_336, dpb_sample_budget: 226_492_416 },
    LevelLimit { level_id: 0x69, name: "10.4.120", max_width: 8192, max_height: 4608, max_fps: 120, max_patches: 128, max_luma_sample_rate: 4_278_190_080, max_bit_rate: 240_000_000, max_bits_per_frame: 30_000_000, bbv_buffer_bits: 240_009_216, dpb_sample_budget: 301_989_888 },
    LevelLimit { level_id: 0x6B, name: "10.6.120", max_width: 8192, max_height: 4608, max_fps: 120, max_patches: 128, max_luma_sample_rate: 4_278_190_080, max_bit_rate: 800_000_000, max_bits_per_frame: 30_000_000, bbv_buffer_bits: 800_014_336, dpb_sample_budget: 301_989_888 },
];

pub fn find_level_by_id(level_id: u8) -> Option<&'static LevelLimit> {
    AVS3_LEVEL_LIMITS.iter().find(|l| l.level_id == level_id)
}

pub fn level_max_dpb(lvl: &LevelLimit, coded_w: usize, coded_h: usize) -> usize {
    if lvl.dpb_sample_budget == 0 {
        return 16;
    }
    let frame_samples = (coded_w as u64) * (coded_h as u64);
    if frame_samples == 0 {
        return 16;
    }
    let dpb = lvl.dpb_sample_budget / frame_samples;
    if dpb > 16 {
        16
    } else {
        dpb as usize
    }
}

pub fn select_level_id(
    width: usize,
    height: usize,
    fps: i32,
    num_patches: usize,
    bitrate_bps: u64,
) -> u8 {
    select_level_id_with_bbv(width, height, fps, num_patches, bitrate_bps, 0)
}

pub fn select_level_id_with_bbv(
    width: usize,
    height: usize,
    fps: i32,
    num_patches: usize,
    bitrate_bps: u64,
    bbv_bits: u32,
) -> u8 {
    let coded_w = align_up(width, AVS3_MINI_SIZE);
    let coded_h = align_up(height, AVS3_MINI_SIZE);
    let sample_rate = (coded_w as u64) * (coded_h as u64) * (fps.max(1) as u64);

    for l in AVS3_LEVEL_LIMITS {
        if coded_w <= l.max_width
            && coded_h <= l.max_height
            && fps <= l.max_fps
            && num_patches <= l.max_patches
            && sample_rate <= l.max_luma_sample_rate
            && bitrate_bps <= l.max_bit_rate
            && bbv_bits <= l.bbv_buffer_bits
            && level_max_dpb(l, coded_w, coded_h) >= 2
        {
            return l.level_id;
        }
    }
    0x6B // 10.6.120 fallback
}

/* =========================================================================
 * Table 48 Frame Rate Code Helpers
 * ========================================================================= */

pub fn frame_rate_code_to_fps(code: u8) -> i32 {
    match code {
        1 | 2 => 24,
        3 => 25,
        4 | 5 => 30,
        6 => 50,
        7 | 8 => 60,
        9 => 100,
        10 | 14 => 120,
        11 => 200,
        12 => 240,
        13 => 300,
        _ => 30,
    }
}

pub fn fps_to_frame_rate_code(fps: i32) -> u8 {
    if fps <= 24 {
        2
    } else if fps <= 25 {
        3
    } else if fps <= 30 {
        5
    } else if fps <= 50 {
        6
    } else if fps <= 60 {
        8
    } else if fps <= 100 {
        9
    } else {
        10
    }
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Map a rational frame rate `num/den` to `(rounded_fps, Table 48 frame_rate_code)`.
pub fn fps_ratio_to_frame_rate_code(num: u32, den: u32) -> (i32, u8) {
    if num == 0 || den == 0 {
        return (30, 5);
    }
    let g = gcd_u32(num, den);
    let rn = num / g;
    let rd = den / g;
    match (rn, rd) {
        (24000, 1001) => (24, 1),
        (24, 1) => (24, 2),
        (25, 1) => (25, 3),
        (30000, 1001) => (30, 4),
        (30, 1) => (30, 5),
        (50, 1) => (50, 6),
        (60000, 1001) => (60, 7),
        (60, 1) => (60, 8),
        (100, 1) => (100, 9),
        (120, 1) => (120, 10),
        (200, 1) => (200, 11),
        (240, 1) => (240, 12),
        (300, 1) => (300, 13),
        _ => {
            let fps = ((num as u64 + (den as u64) / 2) / (den as u64)).max(1) as i32;
            (fps, fps_to_frame_rate_code(fps))
        }
    }
}

/* =========================================================================
 * Table 86 Chroma QP Mapping (Section 9.5.2)
 * ========================================================================= */

pub static AVS3_CHROMA_QP_MAP: [i8; 21] = [
    42, 43, 43, 44, 44, 45, 45, 46, 46, 47, 47, 48, 48, 48, 49, 49, 49, 50, 50, 50, 51,
];

#[inline]
pub fn derive_chroma_qp(qp_y: i32, chroma_delta: i32, bit_depth: i32) -> i32 {
    let qp_bd_offset = 8 * (bit_depth - 8);
    let max_qp = 63 + qp_bd_offset;
    let x = clip3(-16, 63, qp_y - qp_bd_offset + chroma_delta);
    let qpc_prime = if x < 43 {
        x
    } else {
        AVS3_CHROMA_QP_MAP[(x - 43) as usize] as i32
    };
    clip3(0, max_qp, qpc_prime + qp_bd_offset)
}

/* =========================================================================
 * Table 124 ESAO Chroma Band Counts (Section 9.11.2.3, EsaoTableUV)
 * ========================================================================= */

pub static AVS3_ESAO_TABLE_UV: [usize; 96] = [
    2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
    34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
    66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94, 96,
    98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120,
    122, 124, 128, 132, 136, 140, 144, 148, 152, 156, 160, 164, 168, 172,
    176, 180, 184, 188, 192, 196, 200, 204, 208, 212, 216, 220, 224, 228,
    232, 236, 240, 244, 248, 256, 264, 272,
];

/* =========================================================================
 * AWP P-Picture Angular Tables (Section 7.2.6 p.140, Table 76 pp.178-179)
 * ========================================================================= */

/// `maxValue` for `awp_index` in P-pictures indexed `[log2(W)-3][log2(H)-3]` (`W,H in {8,16,32,64}`).
pub static AVS3_AWP_MAX_VAL_P: [[u8; 4]; 4] = [
    [6, 12, 22, 22],
    [12, 18, 24, 24],
    [21, 25, 27, 27],
    [22, 24, 27, 28],
];

static AWP_8X8: [u8; 6] = [8, 13, 14, 15, 16, 22];
static AWP_8X16: [u8; 12] = [4, 5, 6, 12, 13, 14, 15, 18, 20, 21, 22, 24];
static AWP_8X32: [u8; 22] = [
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 24, 25, 26,
];
static AWP_16X8: [u8; 12] = [3, 4, 6, 12, 13, 14, 15, 18, 20, 24, 26, 27];
static AWP_16X16: [u8; 18] = [
    2, 3, 4, 5, 6, 8, 12, 13, 14, 15, 16, 18, 20, 21, 22, 24, 26, 27,
];
static AWP_16X32: [u8; 24] = [
    0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 24, 25, 26, 27,
];
static AWP_32X8: [u8; 21] = [
    0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 22, 24, 26, 27,
];
static AWP_32X16: [u8; 25] = [
    0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25, 26, 27,
];
static AWP_32X32: [u8; 27] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25, 26, 27,
];
static AWP_64X8: [u8; 22] = [
    0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 22, 23, 24, 26, 27,
];
static AWP_64X16: [u8; 24] = [
    0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 22, 23, 24, 25, 26, 27,
];
static AWP_64X32: [u8; 27] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 27,
];
static AWP_64X64: [u8; 28] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27,
];

/// P-picture `awpWxH` angle lookup table indexed `[log2(W)-3][log2(H)-3]`.
/// `AwpIndex = (AVS3_AWP_IDX_P[wi][hi][awp_index] as u8) << 1`.
pub static AVS3_AWP_IDX_P: [[&[u8]; 4]; 4] = [
    [&AWP_8X8, &AWP_8X16, &AWP_8X32, &AWP_8X32],
    [&AWP_16X8, &AWP_16X16, &AWP_16X32, &AWP_16X32],
    [&AWP_32X8, &AWP_32X16, &AWP_32X32, &AWP_32X32],
    [&AWP_64X8, &AWP_64X16, &AWP_64X32, &AWP_64X64],
];

/* =========================================================================
 * Affine Interpolation Filters (Table 112 1/16-pel Luma, Table 114 1/32-pel Chroma)
 * ========================================================================= */

pub static AVS3_LUMA_FILTER_16: [[i32; 8]; 16] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [0, 1, -3, 63, 4, -2, 1, 0],
    [-1, 2, -5, 62, 8, -3, 1, 0],
    [-1, 3, -8, 60, 13, -4, 1, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 52, 26, -8, 3, -1],
    [-1, 3, -9, 47, 31, -10, 4, -1],
    [-1, 4, -11, 45, 34, -10, 4, -1],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [-1, 4, -10, 34, 45, -11, 4, -1],
    [-1, 4, -10, 31, 47, -9, 3, -1],
    [-1, 3, -8, 26, 52, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
    [0, 1, -4, 13, 60, -8, 3, -1],
    [0, 1, -3, 8, 62, -5, 2, -1],
    [0, 1, -2, 4, 63, -3, 1, 0],
];

pub static AVS3_CHROMA_FILTER_32: [[i32; 4]; 32] = [
    [0, 64, 0, 0],
    [-1, 63, 2, 0],
    [-2, 62, 4, 0],
    [-2, 60, 7, -1],
    [-2, 58, 10, -2],
    [-3, 57, 12, -2],
    [-4, 56, 14, -2],
    [-4, 55, 15, -2],
    [-4, 54, 16, -2],
    [-5, 53, 18, -2],
    [-6, 52, 20, -2],
    [-6, 49, 24, -3],
    [-6, 46, 28, -4],
    [-5, 44, 29, -4],
    [-4, 42, 30, -4],
    [-4, 39, 33, -4],
    [-4, 36, 36, -4],
    [-4, 33, 39, -4],
    [-4, 30, 42, -4],
    [-4, 29, 44, -5],
    [-4, 28, 46, -6],
    [-3, 24, 49, -6],
    [-2, 20, 52, -6],
    [-2, 18, 53, -5],
    [-2, 16, 54, -4],
    [-2, 15, 55, -4],
    [-2, 14, 56, -4],
    [-2, 12, 57, -3],
    [-2, 10, 58, -2],
    [-1, 7, 60, -2],
    [0, 4, 62, -2],
    [0, 2, 63, -1],
];

/* =========================================================================
 * DMVR 21-Point Search Positions (Table 110, Section 9.8.2.4.2 p.332)
 * ========================================================================= */

/// `(arrayPosX[index], arrayPosY[index])` for `index in 0..21`.
pub static AVS3_DMVR_SEARCH_POS: [(i32, i32); 21] = [
    (0, 0),
    (0, 1),
    (0, -1),
    (1, 0),
    (-1, 0),
    (0, 2),
    (1, 1),
    (2, 0),
    (1, -1),
    (0, -2),
    (-1, -1),
    (-2, 0),
    (-1, 1),
    (1, 2),
    (2, 1),
    (-1, 2),
    (-2, 1),
    (1, -2),
    (2, -1),
    (-1, -2),
    (-2, -1),
];

/* =========================================================================
 * OBMC Blending Weight Tables (Tables 118 & 119, Section 9.8.3.5.3 pp.357-360)
 * ========================================================================= */

static OBMC_W0_2: [i32; 2] = [59, 63];
static OBMC_W0_4: [i32; 4] = [58, 60, 63, 64];
static OBMC_W0_8: [i32; 8] = [57, 58, 60, 61, 62, 63, 64, 64];
static OBMC_W0_16: [i32; 16] = [56, 57, 58, 59, 59, 60, 61, 61, 62, 62, 63, 63, 64, 64, 64, 64];
static OBMC_W0_32: [i32; 32] = [
    56, 57, 57, 57, 58, 58, 59, 59, 59, 60, 60, 60, 61, 61, 61, 62,
    62, 62, 62, 63, 63, 63, 63, 63, 63, 64, 64, 64, 64, 64, 64, 64,
];
static OBMC_W0_64: [i32; 64] = [
    56, 56, 56, 57, 57, 57, 57, 57, 58, 58, 58, 58, 58, 59, 59, 59,
    59, 59, 60, 60, 60, 60, 60, 60, 61, 61, 61, 61, 61, 61, 61, 62,
    62, 62, 62, 62, 62, 62, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    63, 63, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
];

static OBMC_W1_2: [i32; 2] = [49, 62];
static OBMC_W1_4: [i32; 4] = [45, 53, 60, 64];
static OBMC_W1_8: [i32; 8] = [42, 47, 51, 55, 59, 61, 63, 64];
static OBMC_W1_16: [i32; 16] = [41, 44, 46, 48, 50, 52, 54, 56, 58, 59, 61, 62, 63, 63, 64, 64];
static OBMC_W1_32: [i32; 32] = [
    41, 42, 43, 44, 45, 46, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
    57, 58, 59, 60, 60, 61, 61, 62, 62, 63, 63, 63, 64, 64, 64, 64,
];
static OBMC_W1_64: [i32; 64] = [
    40, 41, 41, 42, 43, 43, 44, 44, 45, 46, 46, 47, 47, 48, 48, 49,
    49, 50, 51, 51, 52, 52, 53, 53, 54, 54, 55, 55, 55, 56, 56, 57,
    57, 58, 58, 58, 59, 59, 59, 60, 60, 60, 61, 61, 61, 62, 62, 62,
    62, 62, 63, 63, 63, 63, 63, 63, 64, 64, 64, 64, 64, 64, 64, 64,
];

/// Table 118 OBMC blending weights (`PictureObmcBlendingSetIndex == 0`),
/// indexed by `log2(curSize) - 1` (`0..=5` for `curSize in {2, 4, 8, 16, 32, 64}`).
pub static AVS3_OBMC_WEIGHT_TAB0: [&[i32]; 6] = [
    &OBMC_W0_2,
    &OBMC_W0_4,
    &OBMC_W0_8,
    &OBMC_W0_16,
    &OBMC_W0_32,
    &OBMC_W0_64,
];

/// Table 119 OBMC blending weights (`PictureObmcBlendingSetIndex == 1`),
/// indexed by `log2(curSize) - 1` (`0..=5` for `curSize in {2, 4, 8, 16, 32, 64}`).
pub static AVS3_OBMC_WEIGHT_TAB1: [&[i32]; 6] = [
    &OBMC_W1_2,
    &OBMC_W1_4,
    &OBMC_W1_8,
    &OBMC_W1_16,
    &OBMC_W1_32,
    &OBMC_W1_64,
];

/// Look up OBMC blending weight slice for `blending_set_idx` (`0` = Table 118, `1` = Table 119)
/// and `cur_size` in `{2, 4, 8, 16, 32, 64}`.
#[inline]
pub fn obmc_weight_table(blending_set_idx: u8, cur_size: usize) -> &'static [i32] {
    let idx = match cur_size {
        2 => 0,
        4 => 1,
        8 => 2,
        16 => 3,
        32 => 4,
        _ => 5,
    };
    if blending_set_idx == 0 {
        AVS3_OBMC_WEIGHT_TAB0[idx]
    } else {
        AVS3_OBMC_WEIGHT_TAB1[idx]
    }
}

/* =========================================================================
 * Weighted Quantization Matrices (Appendix D p.415, Sec 9.2.7.2 pp.198-199)
 * ========================================================================= */

pub const AVS3_WQ_DEFAULT_4X4: [[u8; 4]; 4] = [
    [64, 64, 64, 68],
    [64, 64, 68, 72],
    [64, 68, 76, 80],
    [72, 76, 84, 96],
];

pub const AVS3_WQ_DEFAULT_8X8: [[u8; 8]; 8] = [
    [64, 64, 64, 64, 68, 68, 72, 76],
    [64, 64, 64, 68, 72, 76, 84, 92],
    [64, 64, 68, 72, 76, 80, 88, 100],
    [64, 68, 72, 80, 84, 92, 100, 112],
    [68, 72, 80, 84, 92, 104, 112, 128],
    [76, 80, 84, 92, 104, 116, 132, 152],
    [96, 100, 104, 116, 124, 140, 164, 188],
    [104, 108, 116, 128, 152, 172, 192, 216],
];

pub const AVS3_WQ_PARAM_DEFAULT: [u8; 6] = [64, 49, 53, 58, 58, 64];
pub const AVS3_WQ_PARAM_BASE1: [u8; 6] = [67, 71, 71, 80, 80, 106];
pub const AVS3_WQ_PARAM_BASE2: [u8; 6] = [64, 49, 53, 58, 58, 64];

/// Build normative parametric `4x4` and `8x8` weighting quantization matrices
/// per T/AI 109.2-2021 Section 9.2.7.2 (`param_index` in `0..=2`, `model` in `0..=2`).
pub fn build_wq_parametric_matrices(
    param_index: u8,
    model: u8,
    delta1: &[i16; 6],
    delta2: &[i16; 6],
) -> ([[u8; 4]; 4], [[u8; 8]; 8]) {
    let mut p = [0u8; 6];
    for i in 0..6 {
        let v = match param_index {
            1 => i32::from(delta1[i]) + i32::from(AVS3_WQ_PARAM_BASE1[i]),
            2 => i32::from(delta2[i]) + i32::from(AVS3_WQ_PARAM_BASE2[i]),
            _ => i32::from(AVS3_WQ_PARAM_DEFAULT[i]),
        };
        p[i] = clip3(1, 255, v) as u8;
    }

    let wq_m8x8 = match model {
        1 => [
            [p[0], p[0], p[0], p[4], p[4], p[4], p[5], p[5]],
            [p[0], p[0], p[4], p[4], p[4], p[4], p[5], p[5]],
            [p[0], p[3], p[2], p[2], p[2], p[1], p[5], p[5]],
            [p[3], p[3], p[2], p[2], p[1], p[5], p[5], p[5]],
            [p[3], p[3], p[2], p[1], p[5], p[5], p[5], p[5]],
            [p[3], p[3], p[1], p[5], p[5], p[5], p[5], p[5]],
            [p[5], p[5], p[5], p[5], p[5], p[5], p[5], p[5]],
            [p[5], p[5], p[5], p[5], p[5], p[5], p[5], p[5]],
        ],
        2 => [
            [p[0], p[0], p[0], p[4], p[4], p[3], p[5], p[5]],
            [p[0], p[0], p[4], p[4], p[3], p[2], p[5], p[5]],
            [p[0], p[4], p[4], p[3], p[2], p[1], p[5], p[5]],
            [p[4], p[4], p[3], p[2], p[1], p[5], p[5], p[5]],
            [p[4], p[3], p[2], p[1], p[5], p[5], p[5], p[5]],
            [p[3], p[2], p[1], p[5], p[5], p[5], p[5], p[5]],
            [p[5], p[5], p[5], p[5], p[5], p[5], p[5], p[5]],
            [p[5], p[5], p[5], p[5], p[5], p[5], p[5], p[5]],
        ],
        _ => [
            [p[0], p[0], p[0], p[4], p[4], p[4], p[5], p[5]],
            [p[0], p[0], p[3], p[3], p[3], p[3], p[5], p[5]],
            [p[0], p[3], p[2], p[2], p[1], p[1], p[5], p[5]],
            [p[4], p[3], p[2], p[2], p[1], p[5], p[5], p[5]],
            [p[4], p[3], p[1], p[1], p[5], p[5], p[5], p[5]],
            [p[4], p[3], p[1], p[5], p[5], p[5], p[5], p[5]],
            [p[5], p[5], p[5], p[5], p[5], p[5], p[5], p[5]],
            [p[5], p[5], p[5], p[5], p[5], p[5], p[5], p[5]],
        ],
    };

    let wq_m4x4 = match model {
        1 => [
            [p[0], p[4], p[4], p[5]],
            [p[3], p[2], p[2], p[5]],
            [p[3], p[2], p[1], p[5]],
            [p[5], p[5], p[5], p[5]],
        ],
        2 => [
            [p[0], p[4], p[3], p[5]],
            [p[4], p[3], p[2], p[5]],
            [p[3], p[2], p[1], p[5]],
            [p[5], p[5], p[5], p[5]],
        ],
        _ => [
            [p[0], p[4], p[3], p[5]],
            [p[4], p[2], p[1], p[5]],
            [p[3], p[1], p[1], p[5]],
            [p[5], p[5], p[5], p[5]],
        ],
    };

    (wq_m4x4, wq_m8x8)
}
