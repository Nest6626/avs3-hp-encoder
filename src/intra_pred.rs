//! Clean-room AVS3 High Profile (T/AI 109.2-2021) Intra Prediction
//! Sections 9.5.6.3, 9.7.1 (EIPM 66 modes + MIPF + Chroma DM/DC/Hor/Ver/Bi/TSCPM).

use crate::types::{
    avs3_log2, clip3, clip_pel, Avs3Pic, Pel, PredMode, TreeComp, CHROMA_BI, CHROMA_DC, CHROMA_DM,
    CHROMA_HOR, CHROMA_TSCPM, CHROMA_TSCPM_L, CHROMA_TSCPM_LT, CHROMA_TSCPM_T, CHROMA_VER, COMP_U,
    COMP_V, INTRA_BI, INTRA_DC, INTRA_HOR, INTRA_PCM, INTRA_PLANE, INTRA_VER, NUM_INTRA_MODES,
};

pub const INTRA_REF_NEG: usize = 2;
pub const INTRA_REF_POS: usize = 256;
pub const INTRA_REF_LEN: usize = INTRA_REF_NEG + INTRA_REF_POS;

/// Padded reference samples around a block (Sections 9.7.1.1 - 9.7.1.3).
/// `r[i]` for `i in -2..=255` is stored at `r_buf[(INTRA_REF_NEG as isize + i) as usize]`.
/// `c[j]` for `j in -2..=255` is stored at `c_buf[(INTRA_REF_NEG as isize + j) as usize]`.
#[derive(Debug, Clone)]
pub struct IntraRef {
    pub r_buf: [Pel; INTRA_REF_LEN],
    pub c_buf: [Pel; INTRA_REF_LEN],
    pub avail_top: bool,
    pub avail_left: bool,
    pub avail_top_left: bool,
    pub w: usize,
    pub h: usize,
    pub bit_depth: i32,
}

impl Default for IntraRef {
    fn default() -> Self {
        Self {
            r_buf: [0; INTRA_REF_LEN],
            c_buf: [0; INTRA_REF_LEN],
            avail_top: false,
            avail_left: false,
            avail_top_left: false,
            w: 0,
            h: 0,
            bit_depth: 8,
        }
    }
}

/* =========================================================================
 * Normative Tables (Tables 101, 102, 105)
 * ========================================================================= */

pub(crate) const DIR_XY_FLAG: [u8; 66] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
];

pub(crate) const DIR_XY_SIGN: [i8; 66] = [
    0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, -1, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1
];

pub(crate) const DIV_DXY: [[u16; 2]; 66] = [
    [   0, 0], /*  0 */
    [   0, 0], /*  1 */
    [   0, 0], /*  2 */
    [  11, 2], /*  3 */
    [   2, 0], /*  4 */
    [  11, 3], /*  5 */
    [   1, 0], /*  6 */
    [  93, 7], /*  7 */
    [   1, 1], /*  8 */
    [  93, 8], /*  9 */
    [   1, 2], /* 10 */
    [   1, 3], /* 11 */
    [   0, 0], /* 12 */
    [   1, 3], /* 13 */
    [   1, 2], /* 14 */
    [  93, 8], /* 15 */
    [   1, 1], /* 16 */
    [  93, 7], /* 17 */
    [   1, 0], /* 18 */
    [  11, 3], /* 19 */
    [   2, 0], /* 20 */
    [  11, 2], /* 21 */
    [   4, 0], /* 22 */
    [   8, 0], /* 23 */
    [   0, 0], /* 24 */
    [   8, 0], /* 25 */
    [   4, 0], /* 26 */
    [  11, 2], /* 27 */
    [   2, 0], /* 28 */
    [  11, 3], /* 29 */
    [   1, 0], /* 30 */
    [  93, 7], /* 31 */
    [   1, 1], /* 32 */
    [   0, 0], /* 33 */
    [ 585, 8], /* 34 */
    [ 205, 7], /* 35 */
    [  73, 6], /* 36 */
    [ 449, 9], /* 37 */
    [   5, 3], /* 38 */
    [   7, 4], /* 39 */
    [   5, 4], /* 40 */
    [   3, 4], /* 41 */
    [   1, 4], /* 42 */
    [   1, 5], /* 43 */
    [   1, 5], /* 44 */
    [   1, 4], /* 45 */
    [   3, 4], /* 46 */
    [   5, 4], /* 47 */
    [   7, 4], /* 48 */
    [   5, 3], /* 49 */
    [ 449, 9], /* 50 */
    [  73, 6], /* 51 */
    [ 205, 7], /* 52 */
    [ 585, 8], /* 53 */
    [ 819, 8], /* 54 */
    [1365, 8], /* 55 */
    [  16, 0], /* 56 */
    [  32, 0], /* 57 */
    [  32, 0], /* 58 */
    [  16, 0], /* 59 */
    [1365, 8], /* 60 */
    [ 819, 8], /* 61 */
    [ 585, 8], /* 62 */
    [ 205, 7], /* 63 */
    [  73, 6], /* 64 */
    [ 449, 9], /* 65 */
];

pub(crate) const DIV_DYX: [[u16; 2]; 66] = [
    [   0, 0], /*  0 */
    [   0, 0], /*  1 */
    [   0, 0], /*  2 */
    [  93, 8], /*  3 */
    [   1, 1], /*  4 */
    [  93, 7], /*  5 */
    [   1, 0], /*  6 */
    [  11, 3], /*  7 */
    [   2, 0], /*  8 */
    [  11, 2], /*  9 */
    [   4, 0], /* 10 */
    [   8, 0], /* 11 */
    [   0, 0], /* 12 */
    [   8, 0], /* 13 */
    [   4, 0], /* 14 */
    [  11, 2], /* 15 */
    [   2, 0], /* 16 */
    [  11, 3], /* 17 */
    [   1, 0], /* 18 */
    [  93, 7], /* 19 */
    [   1, 1], /* 20 */
    [  93, 8], /* 21 */
    [   1, 2], /* 22 */
    [   1, 3], /* 23 */
    [   0, 0], /* 24 */
    [   1, 3], /* 25 */
    [   1, 2], /* 26 */
    [  93, 8], /* 27 */
    [   1, 1], /* 28 */
    [  93, 7], /* 29 */
    [   1, 0], /* 30 */
    [  11, 3], /* 31 */
    [   2, 0], /* 32 */
    [   0, 0], /* 33 */
    [   7, 4], /* 34 */
    [   5, 3], /* 35 */
    [ 449, 9], /* 36 */
    [  73, 6], /* 37 */
    [ 205, 7], /* 38 */
    [ 585, 8], /* 39 */
    [ 819, 8], /* 40 */
    [1365, 8], /* 41 */
    [  16, 0], /* 42 */
    [  32, 0], /* 43 */
    [  32, 0], /* 44 */
    [  16, 0], /* 45 */
    [1365, 8], /* 46 */
    [ 819, 8], /* 47 */
    [ 585, 8], /* 48 */
    [ 205, 7], /* 49 */
    [  73, 6], /* 50 */
    [ 449, 9], /* 51 */
    [   5, 3], /* 52 */
    [   7, 4], /* 53 */
    [   5, 4], /* 54 */
    [   3, 4], /* 55 */
    [   1, 4], /* 56 */
    [   1, 5], /* 57 */
    [   1, 5], /* 58 */
    [   1, 4], /* 59 */
    [   3, 4], /* 60 */
    [   5, 4], /* 61 */
    [   7, 4], /* 62 */
    [   5, 3], /* 63 */
    [ 449, 9], /* 64 */
    [  73, 6], /* 65 */
];

pub(crate) const MIPF_FILTER: [[[i8; 4]; 32]; 4] = [
    [ // filterIndex = 0
        [ 32,  64,  32,   0],
        [ 31,  63,  33,   1],
        [ 30,  62,  34,   2],
        [ 29,  61,  35,   3],
        [ 28,  60,  36,   4],
        [ 27,  59,  37,   5],
        [ 26,  58,  38,   6],
        [ 25,  57,  39,   7],
        [ 24,  56,  40,   8],
        [ 23,  55,  41,   9],
        [ 22,  54,  42,  10],
        [ 21,  53,  43,  11],
        [ 20,  52,  44,  12],
        [ 19,  51,  45,  13],
        [ 18,  50,  46,  14],
        [ 17,  49,  47,  15],
        [ 16,  48,  48,  16],
        [ 15,  47,  49,  17],
        [ 14,  46,  50,  18],
        [ 13,  45,  51,  19],
        [ 12,  44,  52,  20],
        [ 11,  43,  53,  21],
        [ 10,  42,  54,  22],
        [  9,  41,  55,  23],
        [  8,  40,  56,  24],
        [  7,  39,  57,  25],
        [  6,  38,  58,  26],
        [  5,  37,  59,  27],
        [  4,  36,  60,  28],
        [  3,  35,  61,  29],
        [  2,  34,  62,  30],
        [  1,  33,  63,  31],
    ],
    [ // filterIndex = 1
        [ 23,  82,  21,   2],
        [ 21,  82,  23,   2],
        [ 19,  82,  25,   2],
        [ 18,  81,  27,   2],
        [ 16,  80,  30,   2],
        [ 15,  79,  32,   2],
        [ 13,  78,  35,   2],
        [ 12,  77,  37,   2],
        [ 11,  75,  40,   2],
        [ 10,  74,  42,   2],
        [  9,  72,  45,   2],
        [  8,  70,  47,   3],
        [  7,  68,  50,   3],
        [  6,  67,  52,   3],
        [  6,  64,  54,   4],
        [  5,  62,  57,   4],
        [  4,  60,  60,   4],
        [  4,  57,  62,   5],
        [  4,  54,  64,   6],
        [  3,  52,  67,   6],
        [  3,  50,  68,   7],
        [  3,  47,  70,   8],
        [  2,  45,  72,   9],
        [  2,  42,  74,  10],
        [  2,  40,  75,  11],
        [  2,  37,  77,  12],
        [  2,  35,  78,  13],
        [  2,  32,  79,  15],
        [  2,  30,  80,  16],
        [  2,  27,  81,  18],
        [  2,  25,  82,  19],
        [  2,  23,  82,  21],
    ],
    [ // filterIndex = 2
        [ 11, 106,  12,  -1],
        [  9, 105,  15,  -1],
        [  7, 105,  18,  -2],
        [  6, 103,  21,  -2],
        [  4, 102,  25,  -3],
        [  2, 100,  29,  -3],
        [  1,  99,  32,  -4],
        [  0,  96,  36,  -4],
        [ -1,  94,  39,  -4],
        [ -2,  92,  43,  -5],
        [ -3,  89,  47,  -5],
        [ -4,  86,  51,  -5],
        [ -4,  83,  55,  -6],
        [ -5,  80,  59,  -6],
        [ -5,  77,  62,  -6],
        [ -6,  74,  66,  -6],
        [ -6,  70,  70,  -6],
        [ -6,  66,  74,  -6],
        [ -6,  62,  77,  -5],
        [ -6,  59,  80,  -5],
        [ -6,  55,  83,  -4],
        [ -5,  51,  86,  -4],
        [ -5,  47,  89,  -3],
        [ -5,  43,  92,  -2],
        [ -4,  39,  94,  -1],
        [ -4,  36,  96,   0],
        [ -4,  32,  99,   1],
        [ -3,  29, 100,   2],
        [ -3,  25, 102,   4],
        [ -2,  21, 103,   6],
        [ -2,  18, 105,   7],
        [ -1,  15, 105,   9],
    ],
    [ // filterIndex = 3
        [  0,  64,   0,   0],
        [ -1,  63,   2,   0],
        [ -2,  62,   4,   0],
        [ -2,  60,   7,  -1],
        [ -2,  58,  10,  -2],
        [ -3,  57,  12,  -2],
        [ -4,  56,  14,  -2],
        [ -4,  55,  15,  -2],
        [ -4,  54,  16,  -2],
        [ -5,  53,  18,  -2],
        [ -6,  52,  20,  -2],
        [ -6,  49,  24,  -3],
        [ -6,  46,  28,  -4],
        [ -5,  44,  29,  -4],
        [ -4,  42,  30,  -4],
        [ -4,  39,  33,  -4],
        [ -4,  36,  36,  -4],
        [ -4,  33,  39,  -4],
        [ -4,  30,  42,  -4],
        [ -4,  29,  44,  -5],
        [ -4,  28,  46,  -6],
        [ -3,  24,  49,  -6],
        [ -2,  20,  52,  -6],
        [ -2,  18,  53,  -5],
        [ -2,  16,  54,  -4],
        [ -2,  15,  55,  -4],
        [ -2,  14,  56,  -4],
        [ -2,  12,  57,  -3],
        [ -2,  10,  58,  -2],
        [ -1,   7,  60,  -2],
        [  0,   4,  62,  -2],
        [  0,   2,  63,  -1],
    ],
];

const TSCPM_TAB: [i32; 64] = [
    65536, 32768, 21845, 16384, 13107, 10922,  9362,  8192,
     7281,  6553,  5957,  5461,  5041,  4681,  4369,  4096,
     3855,  3640,  3449,  3276,  3120,  2978,  2849,  2730,
     2621,  2520,  2427,  2340,  2259,  2184,  2114,  2048,
     1985,  1927,  1872,  1820,  1771,  1724,  1680,  1638,
     1598,  1560,  1524,  1489,  1456,  1424,  1394,  1365,
     1337,  1310,  1285,  1260,  1236,  1213,  1191,  1170,
     1149,  1129,  1110,  1092,  1074,  1057,  1040,  1024,
];

pub(crate) const FILTER_BIT: [u8; 4] = [7, 7, 7, 6];
pub(crate) const FILTER_OFFSET: [i32; 4] = [64, 64, 64, 32];

const IB_MULT: [i32; 5] = [13, 17, 5, 11, 23];
const IB_SHIFT: [i32; 5] = [7, 10, 11, 15, 19];
const BILINEAR_WT: [i32; 3] = [21, 13, 7];

/* =========================================================================
 * Availability Helpers (Section 9.5.4)
 * ========================================================================= */

#[inline]
fn is_luma_sample_avail(pic: &Avs3Pic, sx: isize, sy: isize, patch_id: u16) -> bool {
    if sx < 0 || sy < 0 || (sx as usize) >= pic.coded_w || (sy as usize) >= pic.coded_h {
        return false;
    }
    let scu_idx = ((sy as usize) >> 2) * pic.scu_w + ((sx as usize) >> 2);
    pic.scu_hot[scu_idx].is_avail(patch_id)
}

#[inline]
fn is_chroma_sample_avail(pic: &Avs3Pic, cx: isize, cy: isize, patch_id: u16) -> bool {
    is_luma_sample_avail(pic, cx << 1, cy << 1, patch_id)
}

/* =========================================================================
 * MPM & Syntax Mapping Helpers (Sections 9.5.6.3.2, 9.5.6.3.4, 7.2.6)
 * ========================================================================= */

/// Derive the 2 sorted MPMs (`mpm[0] < mpm[1]`) for a luma block at `(x, y)`.
/// Assumes `PictureFimcEnableFlag == 0` (Section 9.5.6.3.2).
pub fn derive_mpm(pic: &Avs3Pic, x: usize, y: usize, patch_id: u16) -> [u8; 2] {
    let mut mode_a = INTRA_DC;
    let mut mode_b = INTRA_DC;
    if x > 0 && x <= pic.coded_w && y < pic.coded_h {
        let scu_a = (y >> 2) * pic.scu_w + ((x - 1) >> 2);
        let h = pic.scu_hot[scu_a];
        if h.is_avail(patch_id) && h.pred_mode() == PredMode::Intra as u8 {
            mode_a = h.intra_mode;
        }
    }
    if y > 0 && y <= pic.coded_h && x < pic.coded_w {
        let scu_b = ((y - 1) >> 2) * pic.scu_w + (x >> 2);
        let h = pic.scu_hot[scu_b];
        if h.is_avail(patch_id) && h.pred_mode() == PredMode::Intra as u8 {
            mode_b = h.intra_mode;
        }
    }

    if mode_a != mode_b {
        if mode_a < mode_b {
            [mode_a, mode_b]
        } else {
            [mode_b, mode_a]
        }
    } else if mode_a == INTRA_DC {
        [INTRA_DC, INTRA_BI]
    } else {
        [INTRA_DC, mode_a]
    }
}

/// Map EIPM luma mode (`0..65`, != 33) -> `(intra_luma_pred_mode_index 0..33, luma_eipm_index 0..1)`
/// per Section 9.5.6.3.2 Steps 2 & 3.
pub fn luma_mode_to_syntax(mode: u8, mpm: [u8; 2]) -> (i32, i32) {
    debug_assert!((mode as usize) < NUM_INTRA_MODES);
    debug_assert!(mpm[0] < mpm[1]);

    if mode == mpm[0] {
        return (0, 0);
    }
    if mode == mpm[1] {
        return (1, 0);
    }

    let mut raw = mode as i32;
    if raw < mpm[0] as i32 {
        raw += 2;
    } else if raw < mpm[1] as i32 {
        raw += 1;
    }
    if raw <= 33 {
        (raw, 0)
    } else {
        (raw - 32, 1)
    }
}

/// Inverse (decoder) luma EIPM mapping per Section 9.5.6.3.2 Steps 2 & 3.
pub fn syntax_to_luma_mode(mode_idx: i32, eipm_idx: i32, mpm: [u8; 2]) -> u8 {
    if mode_idx == 0 {
        return mpm[0];
    }
    if mode_idx == 1 {
        return mpm[1];
    }
    let raw = mode_idx + eipm_idx * 32;
    if raw - 2 < mpm[0] as i32 {
        (raw - 2) as u8
    } else if raw - 1 > mpm[0] as i32 && raw - 1 < mpm[1] as i32 {
        (raw - 1) as u8
    } else {
        raw as u8
    }
}

/// Determine the luma EIPM mode associated with a chroma block for DM mode & redundancy
/// check (Section 7.2.6, p. 144).
pub fn get_chroma_dm_luma_mode(
    pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    tree_comp: TreeComp,
    cu_luma_mode: u8,
) -> u8 {
    if tree_comp == TreeComp::Chroma {
        let br_x = (x + w - 1).min(pic.coded_w - 1);
        let br_y = (y + h - 1).min(pic.coded_h - 1);
        let scu = (br_y >> 2) * pic.scu_w + (br_x >> 2);
        let hot = pic.scu_hot[scu];
        if hot.pred_mode() == PredMode::Intra as u8 {
            return hot.intra_mode;
        }
        return INTRA_DC;
    }
    cu_luma_mode
}

#[inline]
fn chroma_redundant_target(luma_mode: u8) -> Option<u8> {
    match luma_mode {
        INTRA_DC => Some(CHROMA_DC),
        INTRA_HOR => Some(CHROMA_HOR),
        INTRA_VER => Some(CHROMA_VER),
        INTRA_BI => Some(CHROMA_BI),
        _ => None,
    }
}

/// Returns `true` if `luma_mode` is 0 (DC), 2 (BI), 12 (VER), or 24 (HOR) (Section 9.5.6.3.4).
#[inline]
pub fn chroma_is_redundant(luma_mode: u8) -> bool {
    chroma_redundant_target(luma_mode).is_some()
}

/// Map Table 92 `chroma_mode` -> `Some((chroma_idx, chroma_eipm_idx))` per Section 9.5.6.3.4
/// (assumes `PmcEnableFlag == 0`). Returns `None` if redundant with DM or unsupported.
pub fn chroma_mode_to_syntax(
    chroma_mode: u8,
    luma_mode: u8,
    tscpm_enable: bool,
) -> Option<(i32, i32)> {
    if (CHROMA_TSCPM..=CHROMA_TSCPM_T).contains(&chroma_mode) {
        if !tscpm_enable {
            return None;
        }
        return Some((1, (chroma_mode - CHROMA_TSCPM) as i32));
    }
    if chroma_mode > CHROMA_BI {
        return None;
    }

    let mut idx = if let Some(pred_c) = chroma_redundant_target(luma_mode) {
        if chroma_mode == pred_c {
            return None;
        }
        if chroma_mode == CHROMA_DM {
            0
        } else if chroma_mode < pred_c {
            chroma_mode as i32
        } else {
            chroma_mode as i32 - 1
        }
    } else {
        chroma_mode as i32
    };

    if tscpm_enable && idx != 0 {
        idx += 1;
    }
    Some((idx, 0))
}

/// Inverse (decoder) chroma mode mapping per Section 9.5.6.3.4 (`PmcEnableFlag == 0`).
pub fn syntax_to_chroma_mode(
    chroma_idx: i32,
    chroma_eipm_idx: i32,
    luma_mode: u8,
    tscpm_enable: bool,
) -> u8 {
    if tscpm_enable && chroma_idx == 1 {
        return CHROMA_TSCPM + chroma_eipm_idx as u8;
    }
    let mut idx = chroma_idx;
    if tscpm_enable && idx != 0 {
        idx -= 1;
    }
    if let Some(pred_c) = chroma_redundant_target(luma_mode) {
        if idx == 0 {
            CHROMA_DM
        } else if idx < pred_c as i32 {
            idx as u8
        } else {
            (idx + 1) as u8
        }
    } else {
        idx as u8
    }
}

/* =========================================================================
 * Reference Sample Construction (Sections 9.7.1.1 - 9.7.1.3)
 * ========================================================================= */

fn finalize_ref_padding(ref_s: &mut IntraRef) {
    let w = ref_s.w;
    let h = ref_s.h;
    let neg = INTRA_REF_NEG;

    /* Corner sync */
    ref_s.c_buf[neg] = ref_s.r_buf[neg];

    /* Negative extensions for angular 4-tap filter (9.7.1.4.2 f / 9.7.1.5.2 a.7) */
    ref_s.r_buf[neg - 1] = ref_s.c_buf[neg + 1];
    ref_s.r_buf[neg - 2] = ref_s.c_buf[neg + 2];
    ref_s.c_buf[neg - 1] = ref_s.r_buf[neg + 1];
    ref_s.c_buf[neg - 2] = ref_s.r_buf[neg + 2];

    /* Padding beyond 2*w and 2*h (9.7.1.1) */
    let r_last = ref_s.r_buf[neg + 2 * w];
    for slot in &mut ref_s.r_buf[neg + 2 * w + 1..INTRA_REF_LEN] {
        *slot = r_last;
    }
    let c_last = ref_s.c_buf[neg + 2 * h];
    for slot in &mut ref_s.c_buf[neg + 2 * h + 1..INTRA_REF_LEN] {
        *slot = c_last;
    }
}

/// Fetch and pad luma reference samples for block `(x, y, w, h)` (Section 9.7.1.2).
pub fn get_luma_ref(
    pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> IntraRef {
    debug_assert!((4..=64).contains(&w) && (4..=64).contains(&h));

    let neg = INTRA_REF_NEG;
    let mid = (1u16) << (pic.bit_depth - 1);
    let mut ref_s = IntraRef {
        r_buf: [mid; INTRA_REF_LEN],
        c_buf: [mid; INTRA_REF_LEN],
        avail_top: false,
        avail_left: false,
        avail_top_left: false,
        w,
        h,
        bit_depth: pic.bit_depth,
    };

    let xi = x as isize;
    let yi = y as isize;

    /* Step b): top [1..=w] available iff all samples in (x..x+w-1, y-1) are available */
    let mut avail_top = true;
    for i in 0..w {
        if !is_luma_sample_avail(pic, xi + i as isize, yi - 1, patch_id) {
            avail_top = false;
            break;
        }
    }
    ref_s.avail_top = avail_top;
    if avail_top {
        let top_row = pic.y_row(yi - 1);
        ref_s.r_buf[neg + 1..neg + 1 + w].copy_from_slice(&top_row[x..x + w]);
    }

    /* Step c): top-right [w+1..=2*w] per-sample availability */
    for i in (w + 1)..=(2 * w) {
        if is_luma_sample_avail(pic, xi + i as isize - 1, yi - 1, patch_id) {
            ref_s.r_buf[neg + i] = pic.y_pixel(xi + i as isize - 1, yi - 1);
        } else {
            ref_s.r_buf[neg + i] = ref_s.r_buf[neg + i - 1];
        }
    }

    /* Step d): left [1..=h] available iff all samples in (x-1, y..y+h-1) are available */
    let mut avail_left = true;
    for j in 0..h {
        if !is_luma_sample_avail(pic, xi - 1, yi + j as isize, patch_id) {
            avail_left = false;
            break;
        }
    }
    ref_s.avail_left = avail_left;
    if avail_left {
        for j in 1..=h {
            ref_s.c_buf[neg + j] = pic.y_pixel(xi - 1, yi + j as isize - 1);
        }
    }

    /* Step e): bottom-left [h+1..=2*h] per-sample availability */
    for j in (h + 1)..=(2 * h) {
        if is_luma_sample_avail(pic, xi - 1, yi + j as isize - 1, patch_id) {
            ref_s.c_buf[neg + j] = pic.y_pixel(xi - 1, yi + j as isize - 1);
        } else {
            ref_s.c_buf[neg + j] = ref_s.c_buf[neg + j - 1];
        }
    }

    /* Step f): top-left r[0] */
    let avail_tl = is_luma_sample_avail(pic, xi - 1, yi - 1, patch_id);
    ref_s.avail_top_left = avail_tl;
    if avail_tl {
        ref_s.r_buf[neg] = pic.y_pixel(xi - 1, yi - 1);
    } else if avail_top {
        ref_s.r_buf[neg] = ref_s.r_buf[neg + 1];
    } else if avail_left {
        ref_s.r_buf[neg] = ref_s.c_buf[neg + 1];
    } else {
        ref_s.r_buf[neg] = mid;
    }

    finalize_ref_padding(&mut ref_s);
    ref_s
}

/// Fetch and pad chroma reference samples for `comp` (`COMP_U` or `COMP_V`) at `(cx, cy, cw, ch)`
/// (Section 9.7.1.3).
pub fn get_chroma_ref(
    pic: &Avs3Pic,
    comp: usize,
    cx: usize,
    cy: usize,
    cw: usize,
    ch: usize,
    patch_id: u16,
) -> IntraRef {
    debug_assert!(comp == COMP_U || comp == COMP_V);
    debug_assert!((4..=64).contains(&cw) && (4..=64).contains(&ch));

    let neg = INTRA_REF_NEG;
    let mid = (1u16) << (pic.bit_depth - 1);
    let mut ref_s = IntraRef {
        r_buf: [mid; INTRA_REF_LEN],
        c_buf: [mid; INTRA_REF_LEN],
        avail_top: false,
        avail_left: false,
        avail_top_left: false,
        w: cw,
        h: ch,
        bit_depth: pic.bit_depth,
    };

    let cxi = cx as isize;
    let cyi = cy as isize;
    let get_px = |px: isize, py: isize| -> Pel {
        if comp == COMP_U {
            pic.u_pixel(px, py)
        } else {
            pic.v_pixel(px, py)
        }
    };

    let mut avail_top = true;
    for i in 0..cw {
        if !is_chroma_sample_avail(pic, cxi + i as isize, cyi - 1, patch_id) {
            avail_top = false;
            break;
        }
    }
    ref_s.avail_top = avail_top;
    if avail_top {
        let top_row = if comp == COMP_U {
            pic.u_row(cyi - 1)
        } else {
            pic.v_row(cyi - 1)
        };
        ref_s.r_buf[neg + 1..neg + 1 + cw].copy_from_slice(&top_row[cx..cx + cw]);
    }

    for i in (cw + 1)..=(2 * cw) {
        if is_chroma_sample_avail(pic, cxi + i as isize - 1, cyi - 1, patch_id) {
            ref_s.r_buf[neg + i] = get_px(cxi + i as isize - 1, cyi - 1);
        } else {
            ref_s.r_buf[neg + i] = ref_s.r_buf[neg + i - 1];
        }
    }

    let mut avail_left = true;
    for j in 0..ch {
        if !is_chroma_sample_avail(pic, cxi - 1, cyi + j as isize, patch_id) {
            avail_left = false;
            break;
        }
    }
    ref_s.avail_left = avail_left;
    if avail_left {
        for j in 1..=ch {
            ref_s.c_buf[neg + j] = get_px(cxi - 1, cyi + j as isize - 1);
        }
    }

    for j in (ch + 1)..=(2 * ch) {
        if is_chroma_sample_avail(pic, cxi - 1, cyi + j as isize - 1, patch_id) {
            ref_s.c_buf[neg + j] = get_px(cxi - 1, cyi + j as isize - 1);
        } else {
            ref_s.c_buf[neg + j] = ref_s.c_buf[neg + j - 1];
        }
    }

    let avail_tl = is_chroma_sample_avail(pic, cxi - 1, cyi - 1, patch_id);
    ref_s.avail_top_left = avail_tl;
    if avail_tl {
        ref_s.r_buf[neg] = get_px(cxi - 1, cyi - 1);
    } else if avail_top {
        ref_s.r_buf[neg] = ref_s.r_buf[neg + 1];
    } else if avail_left {
        ref_s.r_buf[neg] = ref_s.c_buf[neg + 1];
    } else {
        ref_s.r_buf[neg] = mid;
    }

    finalize_ref_padding(&mut ref_s);
    ref_s
}

/* =========================================================================
 * Core Prediction Kernels (Shared by Luma & Chroma)
 * ========================================================================= */

fn pred_ver(ref_s: &IntraRef, pred: &mut [Pel], stride: usize) {
    let neg = INTRA_REF_NEG;
    let w = ref_s.w;
    let h = ref_s.h;
    let src_row = &ref_s.r_buf[neg + 1..neg + 1 + w];
    for y in 0..h {
        pred[y * stride..y * stride + w].copy_from_slice(src_row);
    }
}

fn pred_hor(ref_s: &IntraRef, pred: &mut [Pel], stride: usize) {
    let neg = INTRA_REF_NEG;
    let w = ref_s.w;
    let h = ref_s.h;
    for y in 0..h {
        let val = ref_s.c_buf[neg + y + 1];
        pred[y * stride..y * stride + w].fill(val);
    }
}

fn pred_dc(ref_s: &IntraRef, pred: &mut [Pel], stride: usize) {
    let neg = INTRA_REF_NEG;
    let w = ref_s.w;
    let h = ref_s.h;

    let dc: i32 = if ref_s.avail_top && ref_s.avail_left {
        let sum_r: i32 = ref_s.r_buf[neg + 1..neg + 1 + w]
            .iter()
            .map(|&v| v as i32)
            .sum();
        let sum_c: i32 = ref_s.c_buf[neg + 1..neg + 1 + h]
            .iter()
            .map(|&v| v as i32)
            .sum();
        let wh = (w + h) as i32;
        ((sum_r + sum_c + (wh >> 1)) * (4096 / wh)) >> 12
    } else if ref_s.avail_top {
        let sum_r: i32 = ref_s.r_buf[neg + 1..neg + 1 + w]
            .iter()
            .map(|&v| v as i32)
            .sum();
        (sum_r + (w as i32 >> 1)) >> avs3_log2(w)
    } else if ref_s.avail_left {
        let sum_c: i32 = ref_s.c_buf[neg + 1..neg + 1 + h]
            .iter()
            .map(|&v| v as i32)
            .sum();
        (sum_c + (h as i32 >> 1)) >> avs3_log2(h)
    } else {
        1 << (ref_s.bit_depth - 1)
    };

    let dc_pel = dc as Pel;
    for y in 0..h {
        pred[y * stride..y * stride + w].fill(dc_pel);
    }
}

fn pred_plane(ref_s: &IntraRef, pred: &mut [Pel], stride: usize) {
    let neg = INTRA_REF_NEG;
    let w = ref_s.w;
    let h = ref_s.h;
    let log2_w = avs3_log2(w);
    let log2_h = avs3_log2(h);
    let bd = ref_s.bit_depth;

    debug_assert!((2..=6).contains(&log2_w) && (2..=6).contains(&log2_h));

    let imh = IB_MULT[log2_w - 2];
    let ish = IB_SHIFT[log2_w - 2];
    let imv = IB_MULT[log2_h - 2];
    let isv = IB_SHIFT[log2_h - 2];

    let half_w = w >> 1;
    let mut ih = 0i32;
    for i in 0..half_w {
        let rp = ref_s.r_buf[neg + half_w + 1 + i] as i32;
        let rm = ref_s.r_buf[neg + half_w - 1 - i] as i32;
        ih += (i as i32 + 1) * (rp - rm);
    }

    let half_h = h >> 1;
    let mut iv = 0i32;
    for i in 0..half_h {
        let cp = ref_s.c_buf[neg + half_h + 1 + i] as i32;
        let cm = ref_s.c_buf[neg + half_h - 1 - i] as i32;
        iv += (i as i32 + 1) * (cp - cm);
    }

    let ia = (ref_s.r_buf[neg + w] as i32 + ref_s.c_buf[neg + h] as i32) << 4;
    let ib = ((ih << 5) * imh + (1 << (ish - 1))) >> ish;
    let ic = ((iv << 5) * imv + (1 << (isv - 1))) >> isv;

    let half_w_m1 = half_w as i32 - 1;
    let half_h_m1 = half_h as i32 - 1;
    if crate::simd::intra_plane_try_avx2(ia, ib, ic, half_w_m1, half_h_m1, w, h, bd, pred, stride) {
        return;
    }
    pred_plane_scalar(ia, ib, ic, half_w_m1, half_h_m1, w, h, bd, pred, stride);
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn pred_plane_scalar(
    ia: i32,
    ib: i32,
    ic: i32,
    half_w_m1: i32,
    half_h_m1: i32,
    w: usize,
    h: usize,
    bd: i32,
    pred: &mut [Pel],
    stride: usize,
) {
    for y in 0..h {
        let y_term = ia + (y as i32 - half_h_m1) * ic + 16;
        let dst = &mut pred[y * stride..y * stride + w];
        for (x, slot) in dst.iter_mut().enumerate() {
            let val = (y_term + (x as i32 - half_w_m1) * ib) >> 5;
            *slot = clip_pel(val, bd);
        }
    }
}

fn pred_bilinear(ref_s: &IntraRef, pred: &mut [Pel], stride: usize) {
    let neg = INTRA_REF_NEG;
    let w = ref_s.w;
    let h = ref_s.h;
    let log2_w = avs3_log2(w);
    let log2_h = avs3_log2(h);

    let ia = ref_s.r_buf[neg + w] as i32;
    let ib = ref_s.c_buf[neg + h] as i32;
    let ic = if w == h {
        (ia + ib + 1) >> 1
    } else {
        let max_dim = w.max(h);
        let min_dim = w.min(h);
        let ratio_idx = avs3_log2(max_dim / min_dim) - 1;
        debug_assert!(ratio_idx <= 2);
        let weight = BILINEAR_WT[ratio_idx];
        let ishift = avs3_log2(min_dim);
        (((ia << log2_w) + (ib << log2_h)) * weight + (1 << (ishift + 5))) >> (ishift + 6)
    };

    if crate::simd::intra_bilinear_try_avx2(ref_s, ia, ib, ic, pred, stride) {
        return;
    }
    pred_bilinear_scalar(ref_s, ia, ib, ic, pred, stride);
}

pub(crate) fn pred_bilinear_scalar(
    ref_s: &IntraRef,
    ia: i32,
    ib: i32,
    ic: i32,
    pred: &mut [Pel],
    stride: usize,
) {
    let neg = INTRA_REF_NEG;
    let w = ref_s.w;
    let h = ref_s.h;
    let log2_w = avs3_log2(w);
    let log2_h = avs3_log2(h);
    let log2_wh = log2_w + log2_h;
    let bd = ref_s.bit_depth;

    let c_xy = (ic << 1) - ia - ib;
    let rnd = 1i32 << log2_wh;
    let sh = log2_wh + 1;

    for y in 0..h {
        let cy_val = ref_s.c_buf[neg + y + 1] as i32;
        let d_ia_c = ia - cy_val;
        let yi = y as i32;
        let dst = &mut pred[y * stride..y * stride + w];
        for (x, slot) in dst.iter_mut().enumerate() {
            let rx_val = ref_s.r_buf[neg + x + 1] as i32;
            let xi = x as i32;
            let sum = ((d_ia_c * (xi + 1)) << log2_h)
                + (((ib - rx_val) * (yi + 1)) << log2_w)
                + ((rx_val + cy_val) << log2_wh)
                + c_xy * xi * yi
                + rnd;
            *slot = clip_pel(sum >> sh, bd);
        }
    }
}

/// Normative angular prediction (Section 9.7.1.4.2 f for luma, 9.7.1.5.2 a.7 for chroma).
/// Preserves M1 verified MIPF rule: luma uses boundary threshold `y == 0` / `x == 0`,
/// chroma DM angular uses `y <= 1` / `x <= 1` consistently for both `xySign < 0` and `xySign > 0`.
fn pred_angular(
    ref_s: &IntraRef,
    mode: u8,
    mipf_enable: bool,
    is_chroma: bool,
    pred: &mut [Pel],
    stride: usize,
) {
    if crate::simd::intra_angular_try_avx2(ref_s, mode, mipf_enable, is_chroma, pred, stride) {
        return;
    }
    pred_angular_scalar(ref_s, mode, mipf_enable, is_chroma, pred, stride);
}

pub(crate) fn pred_angular_scalar(
    ref_s: &IntraRef,
    mode: u8,
    mipf_enable: bool,
    is_chroma: bool,
    pred: &mut [Pel],
    stride: usize,
) {
    let neg = INTRA_REF_NEG as isize;
    let w = ref_s.w;
    let h = ref_s.h;
    let bd = ref_s.bit_depth;
    let area = w * h;
    let small_blk = if is_chroma { area <= 32 } else { area <= 64 };

    let m = mode as usize;
    let xy_axis = DIR_XY_FLAG[m];
    let xy_sign = DIR_XY_SIGN[m];
    let imx = DIV_DXY[m][0] as i32;
    let isx = DIV_DXY[m][1] as u32;
    let imy = DIV_DYX[m][0] as i32;
    let isy = DIV_DYX[m][1] as u32;

    let fi_near: usize = if mipf_enable {
        if small_blk { 3 } else { 2 }
    } else {
        0
    };
    let fi_far: usize = if mipf_enable {
        if small_blk { 2 } else { 1 }
    } else {
        0
    };
    let near_lim: usize = if is_chroma { 1 } else { 0 };

    if xy_sign < 0 {
        if xy_axis == 0 {
            /* Reference top pixels r[] */
            for y in 0..h {
                let disp = (y as i32 + 1) * imx;
                let i_disp = disp >> isx;
                let offset = (((disp << 5) >> isx) - (i_disp << 5)) as usize;
                let fi = if y <= near_lim { fi_near } else { fi_far };
                let flt = MIPF_FILTER[fi][offset];
                let f_off = FILTER_OFFSET[fi];
                let f_bit = FILTER_BIT[fi];
                let f0 = flt[0] as i32;
                let f1 = flt[1] as i32;
                let f2 = flt[2] as i32;
                let f3 = flt[3] as i32;
                let dst = &mut pred[y * stride..y * stride + w];

                for (x, slot) in dst.iter_mut().enumerate() {
                    let idx = (neg + x as isize + i_disp as isize) as usize;
                    let val = (ref_s.r_buf[idx] as i32 * f0
                        + ref_s.r_buf[idx + 1] as i32 * f1
                        + ref_s.r_buf[idx + 2] as i32 * f2
                        + ref_s.r_buf[idx + 3] as i32 * f3
                        + f_off)
                        >> f_bit;
                    *slot = if mipf_enable {
                        clip_pel(val, bd)
                    } else {
                        val as Pel
                    };
                }
            }
        } else {
            /* xy_axis == 1: Reference left pixels c[] */
            for x in 0..w {
                let disp = (x as i32 + 1) * imy;
                let i_disp = disp >> isy;
                let offset = (((disp << 5) >> isy) - (i_disp << 5)) as usize;
                let fi = if x <= near_lim { fi_near } else { fi_far };
                let flt = MIPF_FILTER[fi][offset];
                let f_off = FILTER_OFFSET[fi];
                let f_bit = FILTER_BIT[fi];
                let f0 = flt[0] as i32;
                let f1 = flt[1] as i32;
                let f2 = flt[2] as i32;
                let f3 = flt[3] as i32;

                for y in 0..h {
                    let idx = (neg + y as isize + i_disp as isize) as usize;
                    let val = (ref_s.c_buf[idx] as i32 * f0
                        + ref_s.c_buf[idx + 1] as i32 * f1
                        + ref_s.c_buf[idx + 2] as i32 * f2
                        + ref_s.c_buf[idx + 3] as i32 * f3
                        + f_off)
                        >> f_bit;
                    pred[y * stride + x] = if mipf_enable {
                        clip_pel(val, bd)
                    } else {
                        val as Pel
                    };
                }
            }
        }
    } else {
        /* xy_sign > 0: Reference top r[] or left c[] depending on iYy <= -1 */
        for y in 0..h {
            let disp_x = (y as i32 + 1) * imx;
            let i_disp_x = disp_x >> isx;
            let offset_x = (((disp_x << 5) >> isx) - (i_disp_x << 5)) as usize;
            let dst = &mut pred[y * stride..y * stride + w];

            for (x, slot) in dst.iter_mut().enumerate() {
                let disp_y = (x as i32 + 1) * imy;
                let i_disp_y = disp_y >> isy;
                let i_yy = y as isize - i_disp_y as isize;

                let fi = if xy_axis == 0 {
                    if y <= near_lim { fi_near } else { fi_far }
                } else {
                    if x <= near_lim { fi_near } else { fi_far }
                };
                let f_off = FILTER_OFFSET[fi];
                let f_bit = FILTER_BIT[fi];

                let val = if i_yy <= -1 {
                    let ix = x as isize - i_disp_x as isize;
                    let base = (neg + ix - 1) as usize;
                    let flt = MIPF_FILTER[fi][offset_x];
                    (ref_s.r_buf[base + 3] as i32 * flt[0] as i32
                        + ref_s.r_buf[base + 2] as i32 * flt[1] as i32
                        + ref_s.r_buf[base + 1] as i32 * flt[2] as i32
                        + ref_s.r_buf[base] as i32 * flt[3] as i32
                        + f_off)
                        >> f_bit
                } else {
                    let offset_y = (((disp_y << 5) >> isy) - (i_disp_y << 5)) as usize;
                    let base = (neg + i_yy - 1) as usize;
                    let flt = MIPF_FILTER[fi][offset_y];
                    (ref_s.c_buf[base + 3] as i32 * flt[0] as i32
                        + ref_s.c_buf[base + 2] as i32 * flt[1] as i32
                        + ref_s.c_buf[base + 1] as i32 * flt[2] as i32
                        + ref_s.c_buf[base] as i32 * flt[3] as i32
                        + f_off)
                        >> f_bit
                };
                *slot = if mipf_enable {
                    clip_pel(val, bd)
                } else {
                    val as Pel
                };
            }
        }
    }
}

/* =========================================================================
 * TSCPM Chroma Prediction (Section 9.7.1.5.2 f, modes 5..8, M3 optional)
 * ========================================================================= */

fn pred_chroma_tscpm(
    ref_s: &IntraRef,
    luma_ref: &IntraRef,
    pic: &Avs3Pic,
    cx: usize,
    cy: usize,
    chroma_mode: u8,
    pred: &mut [Pel],
    stride: usize,
) {
    let neg = INTRA_REF_NEG;
    let row = &ref_s.r_buf[neg..];
    let col = &ref_s.c_buf[neg..];
    let r = &luma_ref.r_buf[neg..];
    let c = &luma_ref.c_buf[neg..];
    let kw = ref_s.w;
    let kh = ref_s.h;
    let bd = ref_s.bit_depth;

    let mut alpha = 0i32;
    let mut beta = 1i32 << (bd - 1);
    let mut i_shift = 0u32;

    let no_ref = (!ref_s.avail_top && !ref_s.avail_left)
        || (chroma_mode == CHROMA_TSCPM_T && !ref_s.avail_top)
        || (chroma_mode == CHROMA_TSCPM_L && !ref_s.avail_left);

    if !no_ref {
        let mut xv = [0i32; 4];
        let mut yv = [0i32; 4];
        i_shift = 16;

        if chroma_mode == CHROMA_TSCPM {
            if ref_s.avail_top && ref_s.avail_left {
                let (pa0, pl0) = (0usize, 0usize);
                let pa1 = if kw >= kh { kw - kw / kh } else { kw - 1 };
                let pl1 = if kw >= kh { kh - 1 } else { kh - kh / kw };
                xv[0] = (r[2 * pa0] as i32 + 2 * r[2 * pa0 + 1] as i32 + r[2 * pa0 + 2] as i32 + 2) >> 2;
                yv[0] = row[pa0 + 1] as i32;
                xv[1] = (r[2 * pa1] as i32 + 2 * r[2 * pa1 + 1] as i32 + r[2 * pa1 + 2] as i32 + 2) >> 2;
                yv[1] = row[pa1 + 1] as i32;
                xv[2] = (c[2 * pl0 + 1] as i32 + c[2 * pl0 + 2] as i32 + 1) >> 1;
                yv[2] = col[pl0 + 1] as i32;
                xv[3] = (c[2 * pl1 + 1] as i32 + c[2 * pl1 + 2] as i32 + 1) >> 1;
                yv[3] = col[pl1 + 1] as i32;
            } else if ref_s.avail_top {
                let pos = [0, kw / 4, (2 * kw) / 4, (3 * kw) / 4];
                xv[0] = (3 * r[2 * pos[0] + 1] as i32 + r[2 * pos[0] + 2] as i32 + 2) >> 2;
                yv[0] = row[pos[0] + 1] as i32;
                for k in 1..4 {
                    xv[k] = (r[2 * pos[k]] as i32 + 2 * r[2 * pos[k] + 1] as i32 + r[2 * pos[k] + 2] as i32 + 2) >> 2;
                    yv[k] = row[pos[k] + 1] as i32;
                }
            } else {
                let pos = [0, kh / 4, (2 * kh) / 4, (3 * kh) / 4];
                for k in 0..4 {
                    xv[k] = (c[2 * pos[k] + 1] as i32 + c[2 * pos[k] + 2] as i32 + 1) >> 1;
                    yv[k] = col[pos[k] + 1] as i32;
                }
            }
        } else if chroma_mode == CHROMA_TSCPM_LT {
            if ref_s.avail_top && ref_s.avail_left {
                let (pa0, pa1) = ((3 * kw) / 8, (5 * kw) / 8);
                let (pl0, pl1) = ((3 * kh) / 8, (5 * kh) / 8);
                xv[0] = (r[2 * pa0] as i32 + 2 * r[2 * pa0 + 1] as i32 + r[2 * pa0 + 2] as i32 + 2) >> 2;
                yv[0] = row[pa0 + 1] as i32;
                xv[1] = (r[2 * pa1] as i32 + 2 * r[2 * pa1 + 1] as i32 + r[2 * pa1 + 2] as i32 + 2) >> 2;
                yv[1] = row[pa1 + 1] as i32;
                xv[2] = (c[2 * pl0 + 1] as i32 + c[2 * pl0 + 2] as i32 + 1) >> 1;
                yv[2] = col[pl0 + 1] as i32;
                xv[3] = (c[2 * pl1 + 1] as i32 + c[2 * pl1 + 2] as i32 + 1) >> 1;
                yv[3] = col[pl1 + 1] as i32;
            } else if ref_s.avail_top {
                let pos = [kw / 8, (3 * kw) / 8, (5 * kw) / 8, (7 * kw) / 8];
                xv[0] = if pos[0] == 0 {
                    (3 * r[2 * pos[0] + 1] as i32 + r[2 * pos[0] + 2] as i32 + 2) >> 2
                } else {
                    (r[2 * pos[0]] as i32
                        + 2 * r[2 * pos[0] + 1] as i32
                        + r[2 * pos[0] + 2] as i32
                        + 2)
                        >> 2
                };
                yv[0] = row[pos[0] + 1] as i32;
                for k in 1..4 {
                    xv[k] = (r[2 * pos[k]] as i32 + 2 * r[2 * pos[k] + 1] as i32 + r[2 * pos[k] + 2] as i32 + 2) >> 2;
                    yv[k] = row[pos[k] + 1] as i32;
                }
            } else {
                let pos = [kh / 8, (3 * kh) / 8, (5 * kh) / 8, (7 * kh) / 8];
                for k in 0..4 {
                    xv[k] = (c[2 * pos[k] + 1] as i32 + c[2 * pos[k] + 2] as i32 + 1) >> 1;
                    yv[k] = col[pos[k] + 1] as i32;
                }
            }
        } else if chroma_mode == CHROMA_TSCPM_T {
            let pos = [0, kw / 4, (2 * kw) / 4, (3 * kw) / 4];
            xv[0] = (3 * r[2 * pos[0] + 1] as i32 + r[2 * pos[0] + 2] as i32 + 2) >> 2;
            yv[0] = row[pos[0] + 1] as i32;
            for k in 1..4 {
                xv[k] = (r[2 * pos[k]] as i32 + 2 * r[2 * pos[k] + 1] as i32 + r[2 * pos[k] + 2] as i32 + 2) >> 2;
                yv[k] = row[pos[k] + 1] as i32;
            }
        } else {
            /* CHROMA_TSCPM_L */
            let pos = [0, kh / 4, (2 * kh) / 4, (3 * kh) / 4];
            for k in 0..4 {
                xv[k] = (c[2 * pos[k] + 1] as i32 + c[2 * pos[k] + 2] as i32 + 1) >> 1;
                yv[k] = col[pos[k] + 1] as i32;
            }
        }

        let mut min_idx = [0usize, 2];
        let mut max_idx = [1usize, 3];
        if xv[min_idx[0]] > xv[min_idx[1]] {
            min_idx.swap(0, 1);
        }
        if xv[max_idx[0]] > xv[max_idx[1]] {
            max_idx.swap(0, 1);
        }
        if xv[min_idx[0]] > xv[max_idx[1]] {
            core::mem::swap(&mut min_idx, &mut max_idx);
        }
        if xv[min_idx[1]] > xv[max_idx[0]] {
            core::mem::swap(&mut min_idx[1], &mut max_idx[0]);
        }

        let x_min = (xv[min_idx[0]] + xv[min_idx[1]] + 1) >> 1;
        let y_min = (yv[min_idx[0]] + yv[min_idx[1]] + 1) >> 1;
        let x_max = (xv[max_idx[0]] + xv[max_idx[1]] + 1) >> 1;
        let y_max = (yv[max_idx[0]] + yv[max_idx[1]] + 1) >> 1;
        let diff_x = x_max - x_min;
        let diff_y = y_max - y_min;

        if diff_x > 64 {
            let sh = if bd > 8 { bd - 6 } else { 2 };
            let add = 1i32 << (sh - 1);
            let tidx = clip3(0, 63, ((diff_x + add) >> sh) - 1) as usize;
            alpha = (((diff_y as i64) * (TSCPM_TAB[tidx] as i64) + add as i64) >> sh) as i32;
            beta = y_min - (((alpha as i64) * (x_min as i64)) >> i_shift) as i32;
        } else if diff_x > 0 {
            alpha = diff_y * TSCPM_TAB[(diff_x - 1) as usize];
            beta = y_min - (((alpha as i64) * (x_min as i64)) >> i_shift) as i32;
        } else {
            alpha = 0;
            beta = y_min;
        }
    }

    /* Step 1: full-res chroma prediction from collocated reconstructed luma */
    let mut pred_full = [0 as Pel; 64 * 64];
    let lw = kw << 1;
    let lh = kh << 1;
    let luma_x0 = cx << 1;
    let luma_y0 = cy << 1;
    for ly in 0..lh {
        let lrow = &pic.y_row((luma_y0 + ly) as isize)[luma_x0..luma_x0 + lw];
        let prow = &mut pred_full[ly * lw..ly * lw + lw];
        for lx in 0..lw {
            let val = (((alpha as i64) * (lrow[lx] as i64)) >> i_shift) as i32 + beta;
            prow[lx] = clip_pel(val, bd);
        }
    }

    /* Step 2: normative 4:2:0 downsampling (Section 9.7.1.5.2 f.1) */
    for y in 0..kh {
        let p0 = &pred_full[(2 * y) * lw..(2 * y + 1) * lw];
        let p1 = &pred_full[(2 * y + 1) * lw..(2 * y + 2) * lw];
        let dst = &mut pred[y * stride..y * stride + kw];

        dst[0] = ((p0[0] as i32 + p1[0] as i32 + 1) >> 1) as Pel;
        for x in 1..kw {
            let sum = p0[2 * x - 1] as i32
                + 2 * p0[2 * x] as i32
                + p0[2 * x + 1] as i32
                + p1[2 * x - 1] as i32
                + 2 * p1[2 * x] as i32
                + p1[2 * x + 1] as i32
                + 4;
            dst[x] = (sum >> 3) as Pel;
        }
    }
}

/* =========================================================================
 * Public Luma & Chroma Intra Prediction API
 * ========================================================================= */

/// Luma intra prediction (all 66 EIPM modes `0..65` + MIPF) using pre-fetched refs.
pub fn pred_luma_with_ref(
    ref_s: &IntraRef,
    mode: u8,
    mipf_enable: bool,
    pred: &mut [Pel],
    pred_stride: usize,
) {
    debug_assert!((mode as usize) < NUM_INTRA_MODES);

    match mode {
        INTRA_DC => pred_dc(ref_s, pred, pred_stride),
        INTRA_PLANE => pred_plane(ref_s, pred, pred_stride),
        INTRA_BI => pred_bilinear(ref_s, pred, pred_stride),
        INTRA_VER => pred_ver(ref_s, pred, pred_stride),
        INTRA_HOR => pred_hor(ref_s, pred, pred_stride),
        INTRA_PCM => {
            for y in 0..ref_s.h {
                pred[y * pred_stride..y * pred_stride + ref_s.w].fill(0);
            }
        }
        _ => pred_angular(ref_s, mode, mipf_enable, false, pred, pred_stride),
    }
}

/// One-shot luma intra prediction (fetches reference samples internally).
#[allow(clippy::too_many_arguments)]
pub fn pred_luma(
    pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
    mode: u8,
    mipf_enable: bool,
    pred: &mut [Pel],
    pred_stride: usize,
) {
    let ref_s = get_luma_ref(pic, x, y, w, h, patch_id);
    pred_luma_with_ref(&ref_s, mode, mipf_enable, pred, pred_stride);
}

/// Chroma intra prediction (DM, DC, HOR, VER, BI, and TSCPM 5..8) using pre-fetched refs.
#[allow(clippy::too_many_arguments)]
pub fn pred_chroma_with_ref(
    ref_s: &IntraRef,
    luma_ref: Option<&IntraRef>,
    pic: Option<&Avs3Pic>,
    cx: usize,
    cy: usize,
    chroma_mode: u8,
    luma_mode: u8,
    mipf_enable: bool,
    pred: &mut [Pel],
    pred_stride: usize,
) {
    match chroma_mode {
        CHROMA_DM => match luma_mode {
            INTRA_DC => pred_dc(ref_s, pred, pred_stride),
            INTRA_PLANE => pred_plane(ref_s, pred, pred_stride),
            INTRA_BI => pred_bilinear(ref_s, pred, pred_stride),
            INTRA_VER => pred_ver(ref_s, pred, pred_stride),
            INTRA_HOR => pred_hor(ref_s, pred, pred_stride),
            INTRA_PCM => {
                for y in 0..ref_s.h {
                    pred[y * pred_stride..y * pred_stride + ref_s.w].fill(0);
                }
            }
            _ => pred_angular(ref_s, luma_mode, mipf_enable, true, pred, pred_stride),
        },
        CHROMA_DC => pred_dc(ref_s, pred, pred_stride),
        CHROMA_HOR => pred_hor(ref_s, pred, pred_stride),
        CHROMA_VER => pred_ver(ref_s, pred, pred_stride),
        CHROMA_BI => pred_bilinear(ref_s, pred, pred_stride),
        CHROMA_TSCPM..=CHROMA_TSCPM_T => {
            let lr = luma_ref.expect("TSCPM requires luma_ref");
            let p = pic.expect("TSCPM requires pic");
            pred_chroma_tscpm(ref_s, lr, p, cx, cy, chroma_mode, pred, pred_stride);
        }
        _ => {
            debug_assert!(false, "Unsupported chroma intra mode");
            pred_dc(ref_s, pred, pred_stride);
        }
    }
}

/// One-shot chroma intra prediction (fetches reference samples internally).
#[allow(clippy::too_many_arguments)]
pub fn pred_chroma(
    pic: &Avs3Pic,
    comp: usize,
    cx: usize,
    cy: usize,
    cw: usize,
    ch: usize,
    patch_id: u16,
    chroma_mode: u8,
    luma_mode: u8,
    mipf_enable: bool,
    pred: &mut [Pel],
    pred_stride: usize,
) {
    let ref_s = get_chroma_ref(pic, comp, cx, cy, cw, ch, patch_id);
    if (CHROMA_TSCPM..=CHROMA_TSCPM_T).contains(&chroma_mode) {
        let luma_ref = get_luma_ref(pic, cx << 1, cy << 1, cw << 1, ch << 1, patch_id);
        pred_chroma_with_ref(
            &ref_s,
            Some(&luma_ref),
            Some(pic),
            cx,
            cy,
            chroma_mode,
            luma_mode,
            mipf_enable,
            pred,
            pred_stride,
        );
    } else {
        pred_chroma_with_ref(
            &ref_s,
            None,
            None,
            cx,
            cy,
            chroma_mode,
            luma_mode,
            mipf_enable,
            pred,
            pred_stride,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mpm_and_syntax_roundtrip() {
        for ma in 0u8..66 {
            for mb in 0u8..66 {
                let mpm = if ma != mb {
                    if ma < mb { [ma, mb] } else { [mb, ma] }
                } else if ma == 0 {
                    [0, 2]
                } else {
                    [0, ma]
                };
                assert!(mpm[0] < mpm[1]);
                for m in 0u8..66 {
                    let (midx, eidx) = luma_mode_to_syntax(m, mpm);
                    assert!((0..=33).contains(&midx));
                    assert!(eidx == 0 || eidx == 1);
                    if midx <= 1 {
                        assert_eq!(eidx, 0);
                    }
                    assert_eq!(syntax_to_luma_mode(midx, eidx, mpm), m);
                }
            }
        }

        for lm in 0u8..66 {
            let red = chroma_is_redundant(lm);
            assert_eq!(red, matches!(lm, 0 | 2 | 12 | 24));
            for tscpm in [false, true] {
                let max_cm = if tscpm { CHROMA_TSCPM_T } else { CHROMA_BI };
                for cm in 0..=max_cm {
                    let res = chroma_mode_to_syntax(cm, lm, tscpm);
                    let is_red_mode = (lm == 0 && cm == 1)
                        || (lm == 24 && cm == 2)
                        || (lm == 12 && cm == 3)
                        || (lm == 2 && cm == 4);
                    if is_red_mode {
                        assert!(res.is_none());
                    } else {
                        let (cidx, ceidx) = res.unwrap();
                        let max_idx = (if tscpm { 5 } else { 4 }) - i32::from(red);
                        assert!((0..=max_idx).contains(&cidx));
                        assert!((0..=3).contains(&ceidx));
                        assert_eq!(syntax_to_chroma_mode(cidx, ceidx, lm, tscpm), cm);
                    }
                }
            }
        }
    }

    #[test]
    fn test_intra_pred_flat_clipping_and_chroma_mipf() {
        let sizes = [4usize, 8, 16, 32, 64];
        let mut pred = vec![0 as Pel; 64 * 64];

        for bd in [8i32, 10] {
            let max_val = (1i32 << bd) - 1;
            let mut pic = Avs3Pic::new(256, 256, 128, bd, true);
            for h in &mut pic.scu_hot {
                h.set_coded(true);
            }

            /* Flat-field invariance across all 65 non-PCM luma modes */
            for fv in [0u16, 1u16 << (bd - 1), max_val as u16] {
                for y in 0..256 {
                    pic.y_row_mut(y as isize)[..256].fill(fv);
                }
                for &w in &sizes {
                    for &h in &sizes {
                        if w > h * 8 || h > w * 8 {
                            continue;
                        }
                        let ref_s = get_luma_ref(&pic, 64, 64, w, h, 0);
                        assert!(ref_s.avail_top && ref_s.avail_left && ref_s.avail_top_left);
                        for m in 0u8..66 {
                            if m == INTRA_PCM {
                                continue;
                            }
                            pred_luma_with_ref(&ref_s, m, true, &mut pred, w);
                            if m == INTRA_BI && w != h {
                                let tol = if bd == 8 { 4 } else { 16 };
                                for &p in &pred[..w * h] {
                                    assert!((p as i32 - fv as i32).abs() <= tol);
                                }
                                continue;
                            }
                            let expected = if m == INTRA_DC && w != h {
                                let wh = (w + h) as i32;
                                (((wh * fv as i32 + (wh >> 1)) * (4096 / wh)) >> 12) as Pel
                            } else {
                                fv
                            };
                            for &p in &pred[..w * h] {
                                assert_eq!(p, expected);
                            }
                        }
                    }
                }
            }

            /* Sharp-step clipping + all chroma modes incl. TSCPM */
            for y in 0..256 {
                let row = pic.y_row_mut(y as isize);
                for (x, slot) in row[..256].iter_mut().enumerate() {
                    *slot = if ((x + y) & 1) != 0 { max_val as Pel } else { 0 };
                }
            }
            for y in 0..128 {
                let urow = pic.u_row_mut(y as isize);
                for (x, slot) in urow[..128].iter_mut().enumerate() {
                    *slot = if (x & 2) != 0 { max_val as Pel } else { 0 };
                }
                let vrow = pic.v_row_mut(y as isize);
                vrow[..128].fill(if (y & 2) != 0 { max_val as Pel } else { 0 });
            }
            let cref = get_chroma_ref(&pic, COMP_U, 32, 32, 8, 8, 0);
            for cm in 0..=CHROMA_TSCPM_T {
                let lm = if cm == CHROMA_DM { 50 } else { 0 };
                pred_chroma(&pic, COMP_U, 32, 32, 8, 8, 0, cm, lm, true, &mut pred, 8);
                assert!(pred[..64].iter().all(|&v| v <= max_val as Pel));
            }
            for lm in 0u8..66 {
                if lm == INTRA_PCM {
                    continue;
                }
                pred_chroma_with_ref(&cref, None, None, 32, 32, CHROMA_DM, lm, true, &mut pred, 8);
                assert!(pred[..64].iter().all(|&v| v <= max_val as Pel));
            }

            /* Availability, patch boundary, and CHROMA_NOT_SPLIT bottom-right SCU */
            let ref0 = get_luma_ref(&pic, 0, 0, 16, 16, 0);
            assert!(!ref0.avail_top && !ref0.avail_left && !ref0.avail_top_left);
            assert_eq!(ref0.r_buf[INTRA_REF_NEG], 1u16 << (bd - 1));

            for sy in 0..pic.scu_h {
                for sx in 32..pic.scu_w {
                    pic.scu_hot[sy * pic.scu_w + sx].patch_id = 1;
                }
            }
            let refp = get_luma_ref(&pic, 128, 16, 16, 16, 1);
            assert!(refp.avail_top && !refp.avail_left && !refp.avail_top_left);
            assert_eq!(refp.r_buf[INTRA_REF_NEG], refp.r_buf[INTRA_REF_NEG + 1]);

            let scu_tl = pic.scu_idx(16, 16);
            let scu_br = pic.scu_idx(20, 20);
            pic.scu_hot[scu_tl].set_pred_mode(PredMode::Intra as u8);
            pic.scu_hot[scu_tl].intra_mode = 12;
            pic.scu_hot[scu_br].set_pred_mode(PredMode::Intra as u8);
            pic.scu_hot[scu_br].intra_mode = 47;
            assert_eq!(
                get_chroma_dm_luma_mode(&pic, 16, 16, 8, 8, TreeComp::Chroma, 12),
                47
            );
        }

        /* Verify M1 #25 Chroma DM angular MIPF y<=1 / x<=1 for BOTH xySign<0 (lm=11) & xySign>0 (lm=57) */
        let mut ref_c = IntraRef {
            avail_top: true,
            avail_left: true,
            avail_top_left: true,
            w: 4,
            h: 4,
            bit_depth: 8,
            ..Default::default()
        };
        /* Exact Frame 0 U(16..21, 27) ref for lm=11 (xyAxis=0, xySign=-1) */
        let top_vals = [94u16, 105, 113, 125, 134, 138, 136, 132, 130];
        for (i, &v) in top_vals.iter().enumerate() {
            ref_c.r_buf[INTRA_REF_NEG + i] = v;
        }
        /* Exact Frame 1 U(19, 23..30) ref for lm=57 (xyAxis=1, xySign=+1) */
        let left_vals = [72u16, 70, 70, 73, 129, 128, 128, 128, 128];
        for (j, &v) in left_vals.iter().enumerate() {
            ref_c.c_buf[INTRA_REF_NEG + j] = v;
        }
        finalize_ref_padding(&mut ref_c);

        /* lm=11, y=1, x=2 => offset=8, fi=3 (y<=1) => pred=128 (NOT 127 from fi=2) */
        pred_chroma_with_ref(&ref_c, None, None, 16, 28, CHROMA_DM, 11, true, &mut pred, 4);
        assert_eq!(pred[1 * 4 + 2], 128);

        /* lm=57, x=1, y=2 => offset=2, fi=3 (x<=1) => pred=71 (NOT 76 from fi=2) */
        /* lm=57, x=1, y=3 => offset=2, fi=3 (x<=1) => pred=126 (NOT 122 from fi=2) */
        pred_chroma_with_ref(&ref_c, None, None, 20, 24, CHROMA_DM, 57, true, &mut pred, 4);
        assert_eq!(pred[2 * 4 + 1], 71);
        assert_eq!(pred[3 * 4 + 1], 126);
    }

    #[test]
    fn test_tscpm_lt_top_only_pos0_filter() {
        /* 16x16 luma / 8x8 chroma block at x=0 (avail_top=true, avail_left=false), CHROMA_TSCPM_LT:
         * pos = [1, 3, 5, 7], so pos[0] = 1 > 0 MUST use (r[2] + 2*r[3] + r[4] + 2) >> 2. */
        let mut pic = Avs3Pic::new(32, 32, 128, 8, true);
        for sy in 0..4 {
            for sx in 0..pic.scu_w {
                pic.scu_hot[sy * pic.scu_w + sx].set_coded(true);
            }
        }
        /* Top luma row y=15: make r[2]=10, r[3]=50, r[4]=90 => centered avg = 50 (3*50+90 -> 60) */
        for x in 0..32 {
            let off = pic.y_offset(x as isize, 15);
            pic.y_buf[off] = match x + 1 {
                2 => 10,
                3 => 50,
                4 => 90,
                _ => 100,
            };
        }
        /* Recon luma inside block (0..16, 16..32) = 50 everywhere */
        for y in 16..32 {
            for x in 0..16 {
                let off = pic.y_offset(x as isize, y as isize);
                pic.y_buf[off] = 50;
            }
        }
        /* Top chroma row cy=7: row[2]=200 (at pos[0]=1 => +1=2), others 100 */
        for cx in 0..16 {
            let off = pic.c_offset(cx as isize, 7);
            pic.u_buf[off] = if cx + 1 == 2 { 200 } else { 100 };
        }
        let ref_u = get_chroma_ref(&pic, COMP_U, 0, 8, 8, 8, 0);
        let ref_y = get_luma_ref(&pic, 0, 16, 16, 16, 0);
        assert!(ref_u.avail_top && !ref_u.avail_left);

        let mut pred = [0 as Pel; 64];
        pred_chroma_with_ref(&ref_u, Some(&ref_y), Some(&pic), 0, 8, CHROMA_TSCPM_LT, 0, true, &mut pred, 8);
        /* With symmetric (10 + 100 + 90 + 2)>>2 = 50 vs rest 100: xMin=75, yMin=150, diffX=25, diffY=-50,
         * alpha = -50*2621 = -131050, beta = 150 - ((-131050*75)>>16) = 300,
         * pred[0] = ((-131050*50)>>16) + 300 = 200 (vs 225 under 3*r[3]+r[4]). */
        assert_eq!(pred[0], 200);
    }
}
