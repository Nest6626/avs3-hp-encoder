//! LCU, Coding Tree, and Coding Unit CABAC Syntax Binarization for AVS3 High Profile
//! (T/AI 109.2-2021 Tables 33, 34, 35, 60, 62; Sections 7.1.4-7.1.6, 8.3.3.2, 8.3.4, 9.5.6.3).

use crate::maec::{
    MaecEncoder, CTX_ABVR_IDX, CTX_ADV_PRED, CTX_AFFINE_AMVR, CTX_AFFINE_CAND, CTX_AFFINE_FLAG,
    CTX_AFFINE_UMVE, CTX_ALF_LCU_ENABLE, CTX_AMVR_IDX, CTX_AWP_CAND0, CTX_AWP_CAND1, CTX_AWP_FLAG,
    CTX_AWP_MVR_FLAG, CTX_BET_DIR, CTX_BET_SPLIT, CTX_BET_TYPE, CTX_BGC_FLAG, CTX_BGC_IDX,
    CTX_BV_X, CTX_BV_Y, CTX_CBVP_IDX, CTX_CCSAO_LCU_ENABLE, CTX_CHROMA_EIPM, CTX_CTP_U, CTX_CTP_V,
    CTX_CTP_Y, CTX_CTP_ZERO, CTX_CU_QP_DELTA_ABS, CTX_CU_SUBTYPE, CTX_DIRECT_FLAG,
    CTX_ESAO_LCU_ENABLE, CTX_EXTEND_MVR, CTX_IBC_FLAG, CTX_INTER_DIR, CTX_INTRA_CHROMA_MODE,
    CTX_INTRA_CU_FLAG,
    CTX_INTRA_LUMA_MODE, CTX_ISC_EVS_UPS_NUM, CTX_ISC_IBC_FLAG, CTX_ISC_MATCH_TYPE,
    CTX_ISC_NEXT_REM, CTX_ISC_PIXEL_MATCH_TYPE, CTX_ISC_STR_LEN_PREFIX, CTX_ISC_SUBTYPE_FLAG,
    CTX_ISC_SV_ABOVE_FLAG, CTX_ISC_SV_RECENT_FLAG, CTX_ISC_SV_RECENT_IDX, CTX_ISC_SV_X_NZ,
    CTX_ISC_SV_Y_ABS, CTX_ISC_UPS_MAX_LEN, CTX_ISC_UPS_PRESENT, CTX_LCU_QP_DELTA, CTX_LUMA_EIPM,
    CTX_MVD_X, CTX_MVD_Y, CTX_QT_SPLIT, CTX_REF_IDX, CTX_ROOT_CU_CONS, CTX_SBT_CU, CTX_SBT_DIR,
    CTX_SBT_QUAD, CTX_SKIP_FLAG, CTX_SMVD_FLAG, CTX_UMVE_DIR, CTX_UMVE_MV, CTX_UMVE_STEP,
};
use crate::srcc::srcc_encode_block;
use crate::tables::AVS3_AWP_MAX_VAL_P;
use crate::types::{
    avs3_log2, Avs3PatchHdr, Avs3Pic, Avs3PicHdr, Avs3Sqh, Coeff, ConsPred, CuInfo, InterDir,
    IscEvsCu, IscPart, Mv, PicType, PredMode, SplitMode, TreeComp, CHROMA_BI, CHROMA_DC, CHROMA_DM,
    CHROMA_HOR, CHROMA_TSCPM, CHROMA_TSCPM_T, CHROMA_VER, COMP_U, COMP_V, COMP_Y, INTRA_BI,
    INTRA_DC, INTRA_HOR, INTRA_VER, NUM_INTRA_MODES,
};

/* =========================================================================
 * SBT Info Bit Packing Convention for CuInfo::sbt_info (M3)
 * ========================================================================= */

#[inline]
pub const fn sbt_info_pack(quad: u8, dir: u8, pos: u8) -> u8 {
    1 | ((quad & 1) << 1) | ((dir & 1) << 2) | ((pos & 1) << 3)
}

#[inline]
pub const fn sbt_is_enabled(info: u8) -> bool {
    (info & 1) != 0
}

#[inline]
pub const fn sbt_quad(info: u8) -> u8 {
    (info >> 1) & 1
}

#[inline]
pub const fn sbt_dir(info: u8) -> u8 {
    (info >> 2) & 1
}

#[inline]
pub const fn sbt_pos(info: u8) -> u8 {
    (info >> 3) & 1
}

/* =========================================================================
 * Coding Tree Split Allowance & CUDQP State
 * ========================================================================= */

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SplitAllow {
    pub allow_no_split: bool,
    pub allow_qt: bool,
    pub allow_bt_ver: bool,
    pub allow_bt_hor: bool,
    pub allow_eqt_ver: bool,
    pub allow_eqt_hor: bool,
    pub is_boundary: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudqpState {
    pub num_delta_qp: i32,
    pub group_x: usize,
    pub group_y: usize,
}

/* =========================================================================
 * Normative Mode-to-Syntax Helpers (Sections 9.5.6.3.2, 9.5.6.3.4, 7.2.6)
 * ========================================================================= */

/// Map EIPM luma mode (`0..66`, != 33) -> `(intra_luma_pred_mode_index 0..33, luma_eipm_index 0..1)`.
#[inline]
pub fn luma_mode_to_syntax(mode: u8, mpm: [u8; 2]) -> (usize, u32) {
    debug_assert!((mode as usize) < NUM_INTRA_MODES);
    debug_assert!(mpm[0] < mpm[1]);
    if mode == mpm[0] {
        return (0, 0);
    }
    if mode == mpm[1] {
        return (1, 0);
    }
    let mut raw = mode as usize;
    if mode < mpm[0] {
        raw += 2;
    } else if mode < mpm[1] {
        raw += 1;
    }
    // raw is in 2..=65
    if raw <= 33 {
        (raw, 0)
    } else {
        (raw - 32, 1)
    }
}

/// Inverse (decoder) luma mode syntax mapping (Section 9.5.6.3.2 Steps 2 & 3).
#[inline]
pub fn syntax_to_luma_mode(mode_idx: usize, eipm_idx: u32, mpm: [u8; 2]) -> u8 {
    if mode_idx == 0 {
        return mpm[0];
    }
    if mode_idx == 1 {
        return mpm[1];
    }
    let ipm = mode_idx + (eipm_idx as usize) * 32;
    let m0 = mpm[0] as usize;
    let m1 = mpm[1] as usize;
    if ipm - 2 < m0 {
        (ipm - 2) as u8
    } else if ipm - 1 > m0 && ipm - 1 < m1 {
        (ipm - 1) as u8
    } else {
        ipm as u8
    }
}

#[inline]
const fn chroma_redundant_target(luma_mode: u8) -> Option<u8> {
    match luma_mode {
        INTRA_DC => Some(CHROMA_DC),   // 0  -> 1
        INTRA_HOR => Some(CHROMA_HOR), // 24 -> 2
        INTRA_VER => Some(CHROMA_VER), // 12 -> 3
        INTRA_BI => Some(CHROMA_BI),   // 2  -> 4
        _ => None,
    }
}

/// Determine the luma EIPM mode associated with a chroma block (Section 7.2.6 p.144).
#[inline]
pub fn get_chroma_dm_luma_mode(
    pic: Option<&Avs3Pic>,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    tree_comp: TreeComp,
    cu_luma_mode: u8,
) -> u8 {
    if tree_comp == TreeComp::Chroma {
        if let Some(p) = pic {
            if p.has_maps() {
                let br_sx = (x + w - 1) >> 2;
                let br_sy = (y + h - 1) >> 2;
                let h_scu = p.scu_hot[br_sy * p.scu_w + br_sx];
                if h_scu.pred_mode() == PredMode::Intra as u8 {
                    return h_scu.intra_mode;
                }
            }
        }
        return INTRA_DC;
    }
    cu_luma_mode
}

/// Map Table 92 chroma mode -> `(intra_chroma_pred_mode_index, chroma_eipm_index)` (PmcEnableFlag == 0).
pub fn chroma_mode_to_syntax(
    chroma_mode: u8,
    luma_mode: u8,
    tscpm_enable: bool,
) -> Option<(usize, usize)> {
    if (CHROMA_TSCPM..=CHROMA_TSCPM_T).contains(&chroma_mode) {
        if !tscpm_enable {
            return None;
        }
        return Some((1, (chroma_mode - CHROMA_TSCPM) as usize));
    }
    if chroma_mode > CHROMA_BI {
        return None;
    }

    let mut idx = match chroma_redundant_target(luma_mode) {
        None => chroma_mode as usize,
        Some(pred_c) => {
            if chroma_mode == pred_c {
                return None; // Redundant with DM (0)
            }
            if chroma_mode == CHROMA_DM || chroma_mode < pred_c {
                chroma_mode as usize
            } else {
                (chroma_mode - 1) as usize
            }
        }
    };

    if tscpm_enable && idx != 0 {
        idx += 1;
    }
    Some((idx, 0))
}

/// Inverse (decoder) chroma mode syntax mapping (Section 9.5.6.3.4, PmcEnableFlag == 0).
pub fn syntax_to_chroma_mode(
    chroma_idx: usize,
    chroma_eipm_idx: usize,
    luma_mode: u8,
    tscpm_enable: bool,
) -> u8 {
    if tscpm_enable && chroma_idx == 1 {
        return CHROMA_TSCPM + (chroma_eipm_idx as u8);
    }
    let idx = if tscpm_enable && chroma_idx != 0 {
        chroma_idx - 1
    } else {
        chroma_idx
    };
    match chroma_redundant_target(luma_mode) {
        None => idx as u8,
        Some(pred_c) => {
            if idx == 0 || idx < (pred_c as usize) {
                idx as u8
            } else {
                (idx + 1) as u8
            }
        }
    }
}

/* =========================================================================
 * Neighbor Lookup Helpers (Section 9.5.4 & 8.3.3.2)
 * ========================================================================= */

#[inline]
fn scu_exists(pic: Option<&Avs3Pic>, sx: isize, sy: isize, patch_id: u16) -> bool {
    let p = match pic {
        Some(p) if p.has_maps() => p,
        _ => return false,
    };
    if sx < 0 || sy < 0 || (sx as usize) >= p.scu_w || (sy as usize) >= p.scu_h {
        return false;
    }
    let idx = (sy as usize) * p.scu_w + (sx as usize);
    p.scu_hot[idx].is_avail(patch_id)
}

fn get_left_cu_height(pic: Option<&Avs3Pic>, x0: usize, y0: usize, patch_id: u16) -> Option<usize> {
    let sx = (x0 >> 2) as isize - 1;
    let sy = (y0 >> 2) as isize;
    if !scu_exists(pic, sx, sy, patch_id) {
        return None;
    }
    let p = pic?;
    let sx = sx as usize;
    let sy = sy as usize;
    let scu_w = p.scu_w;
    let idx = sy * scu_w + sx;
    let h = p.scu_hot[idx].cu_h();
    if h != 0 {
        return Some(h);
    }
    let scu_h = p.scu_h;
    let id = p.scu_cu_id[idx];
    if id == 0 {
        return None;
    }
    let mut y_up = sy;
    while y_up > 0
        && p.scu_hot[(y_up - 1) * scu_w + sx].is_coded()
        && p.scu_cu_id[(y_up - 1) * scu_w + sx] == id
    {
        y_up -= 1;
    }
    let mut y_dn = sy + 1;
    while y_dn < scu_h
        && p.scu_hot[y_dn * scu_w + sx].is_coded()
        && p.scu_cu_id[y_dn * scu_w + sx] == id
    {
        y_dn += 1;
    }
    Some((y_dn - y_up) * 4)
}

fn get_top_cu_width(pic: Option<&Avs3Pic>, x0: usize, y0: usize, patch_id: u16) -> Option<usize> {
    let sx = (x0 >> 2) as isize;
    let sy = (y0 >> 2) as isize - 1;
    if !scu_exists(pic, sx, sy, patch_id) {
        return None;
    }
    let p = pic?;
    let sx = sx as usize;
    let sy = sy as usize;
    let scu_w = p.scu_w;
    let idx = sy * scu_w + sx;
    let w = p.scu_hot[idx].cu_w();
    if w != 0 {
        return Some(w);
    }
    let id = p.scu_cu_id[idx];
    if id == 0 {
        return None;
    }
    let mut x_lt = sx;
    while x_lt > 0
        && p.scu_hot[sy * scu_w + (x_lt - 1)].is_coded()
        && p.scu_cu_id[sy * scu_w + (x_lt - 1)] == id
    {
        x_lt -= 1;
    }
    let mut x_rt = sx + 1;
    while x_rt < scu_w
        && p.scu_hot[sy * scu_w + x_rt].is_coded()
        && p.scu_cu_id[sy * scu_w + x_rt] == id
    {
        x_rt += 1;
    }
    Some((x_rt - x_lt) * 4)
}

fn get_split_nbr_ctx(
    pic: Option<&Avs3Pic>,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> usize {
    let mut c = 0usize;
    if let Some(lh) = get_left_cu_height(pic, x0, y0, patch_id) {
        if lh < h {
            c += 1;
        }
    }
    if let Some(tw) = get_top_cu_width(pic, x0, y0, patch_id) {
        if tw < w {
            c += 1;
        }
    }
    c
}

#[inline]
fn get_nbr_pred_mode(pic: Option<&Avs3Pic>, sx: isize, sy: isize, patch_id: u16) -> Option<u8> {
    if !scu_exists(pic, sx, sy, patch_id) {
        return None;
    }
    let p = pic?;
    Some(p.scu_hot[(sy as usize) * p.scu_w + (sx as usize)].pred_mode())
}

/* =========================================================================
 * Binarization Helpers (Section 8.3.4)
 * ========================================================================= */

/// Section 8.3.4.2 Table 63: 0-prefixed, 1-terminated Truncated Unary.
fn encode_tu(
    ae: &mut MaecEncoder,
    val: usize,
    max_val: usize,
    ctx_base: usize,
    max_ctx_inc: usize,
    last_ctx_bin: usize,
) {
    debug_assert!(val <= max_val);
    for b in 0..val {
        if b <= last_ctx_bin {
            ae.encode_bin(0, ctx_base + b.min(max_ctx_inc));
        } else {
            ae.encode_ep(0);
        }
    }
    if val < max_val {
        let b = val;
        if b <= last_ctx_bin {
            ae.encode_bin(1, ctx_base + b.min(max_ctx_inc));
        } else {
            ae.encode_ep(1);
        }
    }
}

/// Section 8.3.4.2 Table 63: All-bypass 0-prefixed, 1-terminated Truncated Unary.
#[inline]
fn encode_tu_ep(ae: &mut MaecEncoder, val: usize, max_val: usize) {
    debug_assert!(val <= max_val);
    let term = usize::from(val < max_val);
    let nbits = val + term;
    if ae.is_rdo {
        ae.frac_bits_q8 += (nbits as u32) << 8;
        return;
    }
    if nbits <= 32 {
        if nbits > 0 {
            ae.encode_ep_bins(term as u32, nbits as u32);
        }
    } else {
        for _ in 0..val {
            ae.encode_ep(0);
        }
        if term != 0 {
            ae.encode_ep(1);
        }
    }
}

/// Section 8.3.4.3 Table 64: 0-prefixed, 1-terminated Unary.
fn encode_unary(ae: &mut MaecEncoder, val: usize, ctx_bin0: usize, ctx_rest: usize) {
    for b in 0..val {
        ae.encode_bin(0, if b == 0 { ctx_bin0 } else { ctx_rest });
    }
    ae.encode_bin(1, if val == 0 { ctx_bin0 } else { ctx_rest });
}

/// Section 8.1 Table 58: k-th order Exp-Golomb Bypass (`k = 0, 2, 5, ...`).
#[inline]
fn encode_egk_ep(ae: &mut MaecEncoder, val: u32, k: u32) {
    debug_assert!(k <= 16);
    let q = (val >> k) + 1;
    let m = 31 - q.leading_zeros();
    let total_bits = 2 * m + 1 + k;
    if ae.is_rdo {
        ae.frac_bits_q8 += total_bits << 8;
        return;
    }
    let rem = val - (((1u32 << m) - 1) << k);
    if total_bits <= 32 {
        let code = (1u32 << (k + m)) | rem;
        ae.encode_ep_bins(code, total_bits);
    } else if k + m < 32 {
        ae.encode_ep_bins(0, m);
        ae.encode_ep_bins((1u32 << (k + m)) | rem, k + m + 1);
    } else {
        ae.encode_ep_bins(0, m);
        ae.encode_ep(1);
        ae.encode_ep_bins(rem, k + m);
    }
}

/// Section 8.1 Table 58: 0th-order Exp-Golomb Bypass.
fn encode_eg0_ep(ae: &mut MaecEncoder, val: u32) {
    encode_egk_ep(ae, val, 0);
}

/// Section 8.1 Table 58: 2nd-order Exp-Golomb Bypass (`k = 2`).
fn encode_eg2_ep(ae: &mut MaecEncoder, val: u32) {
    encode_egk_ep(ae, val, 2);
}

/// Section 8.3.4.23 Table 84 / Table 58: 5th-order Exp-Golomb Bypass (`k = 5`).
fn encode_eg5_ep(ae: &mut MaecEncoder, val: u32) {
    encode_egk_ep(ae, val, 5);
}

/* =========================================================================
 * Section 7.1.5 Table 34: Coding Tree Split Allowance & Semantics
 * ========================================================================= */

/// Compute normative Table 34 split allowances for a `coding_unit_tree` node.
#[allow(clippy::too_many_arguments)]
pub fn get_allowed_splits(
    sqh: &Avs3Sqh,
    pic_type: PicType,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    split_depth: i32,
    qt_allowed: bool,
) -> SplitAllow {
    let pic_w = sqh.pic_width_in_luma;
    let pic_h = sqh.pic_height_in_luma;
    let is_boundary = (x0 + w > pic_w) || (y0 + h > pic_h);
    let right_boundary = (x0 + w > pic_w) && (y0 + h <= pic_h);
    let bottom_boundary = (x0 + w <= pic_w) && (y0 + h > pic_h);

    let mut allow = SplitAllow {
        is_boundary,
        ..SplitAllow::default()
    };

    if is_boundary {
        if pic_type == PicType::I && w > 64 && h > 64 {
            allow.allow_qt = true;
            allow.allow_no_split = true;
        } else if (w == 64 && h > 64) || (h == 64 && w > 64) {
            allow.allow_bt_hor = true;
            allow.allow_bt_ver = true;
        } else if !right_boundary && !bottom_boundary {
            allow.allow_qt = true;
        } else if right_boundary {
            allow.allow_bt_ver = true;
        } else if bottom_boundary {
            allow.allow_bt_hor = true;
        }
    } else {
        let max_part_ratio = sqh.max_part_ratio as usize;
        let min_qt = sqh.min_qt_size;
        let max_bt = sqh.max_bt_size;
        let min_bt = sqh.min_cu_size;
        let max_eqt = sqh.max_eqt_size;
        let min_eqt = sqh.min_cu_size;

        if (w == 64 && h > 64) || (h == 64 && w > 64) {
            allow.allow_bt_hor = true;
            allow.allow_bt_ver = true;
            allow.allow_no_split = true;
        } else if split_depth >= sqh.max_split_times {
            allow.allow_no_split = true;
        } else if pic_type == PicType::I && w == 128 && h == 128 {
            allow.allow_qt = true;
            allow.allow_no_split = true;
        } else {
            if w <= h * max_part_ratio && h <= w * max_part_ratio {
                allow.allow_no_split = true;
            }
            if w > min_qt && qt_allowed {
                allow.allow_qt = true;
            }
            if w <= max_bt && h <= max_bt && w > min_bt && h < max_part_ratio * w {
                allow.allow_bt_ver = true;
            }
            if w <= max_bt && h <= max_bt && h > min_bt && w < max_part_ratio * h {
                allow.allow_bt_hor = true;
            }
            if w <= max_eqt
                && h <= max_eqt
                && h >= min_eqt * 2
                && w >= min_eqt * 4
                && h * 4 <= max_part_ratio * w
            {
                allow.allow_eqt_ver = true;
            }
            if w <= max_eqt
                && h <= max_eqt
                && w >= min_eqt * 2
                && h >= min_eqt * 4
                && w * 4 <= max_part_ratio * h
            {
                allow.allow_eqt_hor = true;
            }
        }
    }
    allow
}

/// Normative `ChildSizeOccur4` predicate (Section 7.2.5).
#[inline]
pub const fn child_size_occur4(w: usize, h: usize, split: SplitMode) -> bool {
    match split {
        SplitMode::Qt => w == 8 || h == 8,
        SplitMode::BtVer => w == 8,
        SplitMode::BtHor => h == 8,
        SplitMode::EqtVer => w == 16 || h == 8,
        SplitMode::EqtHor => h == 16 || w == 8,
        SplitMode::None => false,
    }
}

/// Returns `true` iff `root_cu_constraint` MUST be coded at this tree node (Table 34).
#[inline]
pub const fn need_cons_pred_mode(
    pic_type: PicType,
    parent_cons: ConsPred,
    w: usize,
    h: usize,
    split: SplitMode,
) -> bool {
    if !matches!(parent_cons, ConsPred::None) || matches!(pic_type, PicType::I) {
        return false;
    }
    let area = w * h;
    match split {
        SplitMode::Qt | SplitMode::BtVer | SplitMode::BtHor => area == 64,
        SplitMode::EqtVer | SplitMode::EqtHor => area == 128,
        SplitMode::None => false,
    }
}

/// Update CUDQP group state upon entering a `coding_unit_tree` node (Table 34 lines 431-439).
pub fn cudqp_on_node(
    cudqp: &mut CudqpState,
    ph: &Avs3PicHdr,
    pht: Option<&Avs3PatchHdr>,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
) {
    let fixed_qp = ph.fixed_picture_qp_flag != 0 || pht.is_some_and(|p| p.fixed_patch_qp_flag != 0);
    if !fixed_qp && ph.cu_delta_qp_flag != 0 && (w * h >= ph.cu_qp_group_area) {
        cudqp.num_delta_qp = 0;
        cudqp.group_x = x0;
        cudqp.group_y = y0;
    }
}

/* =========================================================================
 * Section 7.1.4 Table 33: LCU Header & Termination
 * ========================================================================= */

/// Encode LCU-level header before `coding_unit_tree` (Table 33).
#[allow(clippy::too_many_arguments)]
pub fn cabac_encode_lcu_hdr(
    ae: &mut MaecEncoder,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pht: Option<&Avs3PatchHdr>,
    lcu_qp_delta: i32,
    prev_delta_qp: Option<&mut i32>,
    alf_lcu_en: Option<&[u8; 3]>,
    esao_lcu_en: Option<&[u8; 3]>,
    esao_lcu_set: Option<&[u8; 3]>,
) {
    let fixed_qp = ph.fixed_picture_qp_flag != 0 || pht.is_some_and(|p| p.fixed_patch_qp_flag != 0);
    if !fixed_qp {
        if ph.cu_delta_qp_flag == 0 {
            // Section 8.3.4.5 & 8.3.3.2.2: lcu_qp_delta
            let syn_val = if lcu_qp_delta > 0 {
                (2 * lcu_qp_delta - 1) as usize
            } else {
                (-2 * lcu_qp_delta) as usize
            };
            let prev_dq = prev_delta_qp.as_deref().copied().unwrap_or(0);
            for b in 0..=syn_val {
                let bit = if b == syn_val { 1u32 } else { 0u32 };
                let inc = if b == 0 {
                    if prev_dq == 0 { 0 } else { 1 }
                } else if b == 1 {
                    2
                } else {
                    3
                };
                ae.encode_bin(bit, CTX_LCU_QP_DELTA + inc);
            }
        }
        if let Some(pdq) = prev_delta_qp {
            *pdq = lcu_qp_delta;
        }
    }

    // Optional M3 ESAO LCU flags (Table 33)
    if sqh.esao_enable_flag != 0 {
        if let Some(en) = esao_lcu_en {
            for c in 0..3 {
                ae.encode_bin(if en[c] != 0 { 1 } else { 0 }, CTX_ESAO_LCU_ENABLE);
                if en[c] != 0 {
                    if let Some(set_idx) = esao_lcu_set {
                        // Table 62: esao_lcu_set_index TU maxVal=1, bypass (Sec 8.3.3.1)
                        ae.encode_ep(if set_idx[c] != 0 { 0 } else { 1 });
                    }
                }
            }
        }
    }

    // Optional M3 ALF LCU flags (Table 33)
    if sqh.alf_enable_flag != 0 {
        if let Some(en) = alf_lcu_en {
            for c in 0..3 {
                if ph.picture_alf_enable_flag[c] != 0 {
                    ae.encode_bin(if en[c] != 0 { 1 } else { 0 }, CTX_ALF_LCU_ENABLE);
                }
            }
        }
    }
}

/// Encode per-LCU ESAO, CCSAO, and ALF/EALF enable flags right before `coding_unit_tree`
/// (T/AI 109.2-2021 Table 33 pp.59–60, Table 60 ctx 398, 399 & 9, Table 62, Sec 8.3.3.1).
pub fn cabac_encode_lcu_loop_filter_flags(
    ae: &mut MaecEncoder,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    lcu_idx: usize,
) {
    // Table 33 p.59: ESAO per-LCU control flags
    if sqh.esao_enable_flag != 0 {
        for comp in 0..3 {
            if ph.esao.pic_enable[comp] && ph.esao.lcu_ctrl[comp] {
                let en = ph.esao.lcu_enable[comp]
                    .get(lcu_idx)
                    .copied()
                    .unwrap_or(0)
                    != 0;
                ae.encode_bin(u32::from(en), CTX_ESAO_LCU_ENABLE);
                if en && ph.esao.set_num[comp].clamp(1, 2) > 1 {
                    let set_idx = ph.esao.lcu_set_idx[comp]
                        .get(lcu_idx)
                        .copied()
                        .unwrap_or(0);
                    debug_assert!(set_idx <= 1);
                    // Table 62 TU maxVal=1 (0 -> "1", 1 -> "0"), bypass (Sec 8.3.3.1)
                    encode_tu_ep(ae, set_idx as usize, 1);
                }
            }
        }
    }

    // Table 33 p.59: CCSAO per-LCU control flags (compIndex = 1..3 -> c = 0..2 for Cb/Cr)
    if sqh.ccsao_enable_flag != 0 {
        for c in 0..2 {
            if ph.ccsao.pic_enable[c] && ph.ccsao.lcu_ctrl[c] {
                let en = ph.ccsao.lcu_enable[c]
                    .get(lcu_idx)
                    .copied()
                    .unwrap_or(0)
                    != 0;
                ae.encode_bin(u32::from(en), CTX_CCSAO_LCU_ENABLE);
                let set_num = ph.ccsao.set_num[c].clamp(1, 4) as usize;
                if en && set_num > 1 {
                    let set_idx = ph.ccsao.lcu_set_idx[c]
                        .get(lcu_idx)
                        .copied()
                        .unwrap_or(0) as usize;
                    debug_assert!(set_idx < set_num);
                    // Table 62 & Sec 8.3.3.1: bypass TU up to set_num - 1
                    encode_tu_ep(ae, set_idx, set_num - 1);
                }
            }
        }
    }

    // Table 33 p.60: ALF/EALF per-LCU enable flags
    if sqh.alf_enable_flag != 0 {
        for comp in 0..3 {
            let pic_en = ph.alf.pic_enable[comp] || ph.picture_alf_enable_flag[comp] != 0;
            if pic_en {
                let en = ph.alf.lcu_enable[comp]
                    .get(lcu_idx)
                    .copied()
                    .unwrap_or(0)
                    != 0;
                ae.encode_bin(u32::from(en), CTX_ALF_LCU_ENABLE);
            }
        }
    }
}

/// Encode `aec_lcu_stuffing_bit` at the end of each LCU (false for non-last, true for last in patch).
#[inline]
pub fn cabac_encode_lcu_end(ae: &mut MaecEncoder, is_last_lcu: bool) {
    ae.encode_terminate(if is_last_lcu { 1 } else { 0 });
}

/* =========================================================================
 * Section 7.1.5 Table 34: Coding Tree Split Binarization
 * ========================================================================= */

/// Encode `coding_unit_tree` split decision + optional `root_cu_constraint`.
#[allow(clippy::too_many_arguments)]
pub fn cabac_encode_split(
    ae: &mut MaecEncoder,
    sqh: &Avs3Sqh,
    pic: Option<&Avs3Pic>,
    pic_type: PicType,
    patch_id: u16,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    split_depth: i32,
    qt_allowed: bool,
    split: SplitMode,
    parent_cons: ConsPred,
    child_cons: ConsPred,
) {
    let allow = get_allowed_splits(sqh, pic_type, x0, y0, w, h, split_depth, qt_allowed);

    let allow_bt = allow.allow_bt_ver || allow.allow_bt_hor;
    let allow_eqt = allow.allow_eqt_ver || allow.allow_eqt_hor;

    let qt_flag = split == SplitMode::Qt;
    let bet_flag = !matches!(split, SplitMode::None | SplitMode::Qt);
    let bet_type = matches!(split, SplitMode::EqtHor | SplitMode::EqtVer);
    let bet_dir = matches!(split, SplitMode::BtVer | SplitMode::EqtVer); // VER=1, HOR=0

    debug_assert!(
        (split == SplitMode::None && allow.allow_no_split)
            || (split == SplitMode::Qt && allow.allow_qt)
            || (split == SplitMode::BtVer && allow.allow_bt_ver)
            || (split == SplitMode::BtHor && allow.allow_bt_hor)
            || (split == SplitMode::EqtVer && allow.allow_eqt_ver)
            || (split == SplitMode::EqtHor && allow.allow_eqt_hor),
        "requested split {:?} not allowed at ({x0},{y0}) {w}x{h}",
        split
    );

    // qt_split_flag (Sec 8.3.3.2.3)
    if allow.allow_qt && (allow.allow_no_split || allow_bt || allow_eqt) {
        let ctx_inc = if pic_type == PicType::I && w == 128 {
            3
        } else {
            get_split_nbr_ctx(pic, x0, y0, w, h, patch_id)
        };
        ae.encode_bin(if qt_flag { 1 } else { 0 }, CTX_QT_SPLIT + ctx_inc);
    }

    // bet_split_flag / bet_split_type_flag / bet_split_dir_flag
    if !qt_flag {
        if allow.allow_no_split && (allow_bt || allow_eqt) {
            // Sec 8.3.3.2.4
            let mut ctx_inc = get_split_nbr_ctx(pic, x0, y0, w, h, patch_id);
            let area = w * h;
            if area <= 256 {
                ctx_inc += 6;
            } else if area <= 1024 {
                ctx_inc += 3;
            }
            ae.encode_bin(if bet_flag { 1 } else { 0 }, CTX_BET_SPLIT + ctx_inc);
        }

        if bet_flag {
            if allow_bt && allow_eqt {
                // Sec 8.3.3.2.5
                let ctx_inc = get_split_nbr_ctx(pic, x0, y0, w, h, patch_id);
                ae.encode_bin(if bet_type { 1 } else { 0 }, CTX_BET_TYPE + ctx_inc);
            }
            if (!bet_type && allow.allow_bt_hor && allow.allow_bt_ver)
                || (bet_type && allow.allow_eqt_hor && allow.allow_eqt_ver)
            {
                // Sec 8.3.3.2.6
                let ctx_inc = if w == 128 && h == 64 {
                    4
                } else if w == 64 && h == 128 {
                    3
                } else if h > w {
                    2
                } else if w > h {
                    1
                } else {
                    0
                };
                ae.encode_bin(if bet_dir { 1 } else { 0 }, CTX_BET_DIR + ctx_inc);
            }
        }
    }

    // root_cu_constraint (Table 34 lines 394-400)
    if need_cons_pred_mode(pic_type, parent_cons, w, h, split) {
        debug_assert!(matches!(child_cons, ConsPred::Intra | ConsPred::Inter));
        ae.encode_bin(
            if child_cons == ConsPred::Intra { 1 } else { 0 },
            CTX_ROOT_CU_CONS,
        );
    }
}

/* =========================================================================
 * Granular CU Syntax Encoders (Section 7.1.6 / 8.3.3.2 / 8.3.4)
 * ========================================================================= */

pub fn cabac_encode_intra_luma_mode(
    ae: &mut MaecEncoder,
    sqh: &Avs3Sqh,
    luma_mode: u8,
    mpm: [u8; 2],
) {
    let (mode_idx, eipm_idx) = luma_mode_to_syntax(luma_mode, mpm);

    // Table 81 & Table 61 (Sec 8.3.4.19 & 8.3.3.2.18)
    if mode_idx < 2 {
        ae.encode_bin(1, CTX_INTRA_LUMA_MODE);
        ae.encode_bin(mode_idx as u32, CTX_INTRA_LUMA_MODE + 6);
    } else {
        let rem = (mode_idx - 2) as u32; // 0..31
        ae.encode_bin(0, CTX_INTRA_LUMA_MODE);
        for i in 0..5usize {
            let bit = (rem >> (4 - i)) & 1;
            ae.encode_bin(bit, CTX_INTRA_LUMA_MODE + 1 + i);
        }
        if sqh.eipm_enable_flag != 0 {
            ae.encode_bin(eipm_idx, CTX_LUMA_EIPM);
        }
    }
}

/// Read-only zero-mutation Q8 bit-cost cache for Intra Luma mode screening (Sec 8.3.4.19).
///
/// All 8 contexts used by [`cabac_encode_intra_luma_mode`] (`CTX_INTRA_LUMA_MODE + 0..=6` and
/// `CTX_LUMA_EIPM`) are strictly distinct and coded at most once per mode, so precomputing their
/// `(cost0_q8, cost1_q8)` pairs yields 100% bit-exact Q8 costs without mutating MAEC state or
/// pushing to `undo_log`.
#[derive(Debug, Clone, Copy)]
pub struct IntraLumaModeCostCache {
    c_intra: [(u32, u32); 7],
    c_eipm: (u32, u32),
    eipm_enable: bool,
    mpm: [u8; 2],
}

impl IntraLumaModeCostCache {
    #[inline]
    pub fn new(ae: &MaecEncoder, sqh: &Avs3Sqh, mpm: [u8; 2]) -> Self {
        let mut c_intra = [(0u32, 0u32); 7];
        ae.fill_ctx_pair_costs_q8(CTX_INTRA_LUMA_MODE, &mut c_intra);
        let c_eipm = ae.est_bin_pair_cost_q8(CTX_LUMA_EIPM);
        Self {
            c_intra,
            c_eipm,
            eipm_enable: sqh.eipm_enable_flag != 0,
            mpm,
        }
    }

    #[inline(always)]
    pub fn bits_q8(&self, luma_mode: u8) -> u32 {
        let (mode_idx, eipm_idx) = luma_mode_to_syntax(luma_mode, self.mpm);
        if mode_idx < 2 {
            self.c_intra[0].1
                + if mode_idx == 0 {
                    self.c_intra[6].0
                } else {
                    self.c_intra[6].1
                }
        } else {
            let rem = (mode_idx - 2) as u32;
            let mut bits = self.c_intra[0].0;
            bits += if (rem & 16) != 0 { self.c_intra[1].1 } else { self.c_intra[1].0 };
            bits += if (rem & 8) != 0 { self.c_intra[2].1 } else { self.c_intra[2].0 };
            bits += if (rem & 4) != 0 { self.c_intra[3].1 } else { self.c_intra[3].0 };
            bits += if (rem & 2) != 0 { self.c_intra[4].1 } else { self.c_intra[4].0 };
            bits += if (rem & 1) != 0 { self.c_intra[5].1 } else { self.c_intra[5].0 };
            if self.eipm_enable {
                bits += if eipm_idx != 0 {
                    self.c_eipm.1
                } else {
                    self.c_eipm.0
                };
            }
            bits
        }
    }
}

pub fn cabac_encode_intra_chroma_mode(
    ae: &mut MaecEncoder,
    sqh: &Avs3Sqh,
    chroma_mode: u8,
    dm_luma_mode: u8,
) {
    let tscpm = sqh.tscpm_enable_flag != 0;
    let pmc = sqh.pmc_enable_flag != 0;
    let (chroma_idx, chroma_eipm_idx) = chroma_mode_to_syntax(chroma_mode, dm_luma_mode, tscpm)
        .expect("invalid or redundant chroma intra mode");

    let max_val = if tscpm || pmc { 5usize } else { 4usize };
    debug_assert!(chroma_idx <= max_val);

    // Table 63 TU (0-prefixed 1-terminated) with Sec 8.3.3.2.7 contexts
    let limit = chroma_idx.min(max_val - 1);
    for b in 0..=limit {
        let bit = if b == chroma_idx { 1u32 } else { 0u32 };
        let inc = if b == 0 {
            0
        } else if b == 1 && (tscpm || pmc) {
            2
        } else {
            1
        };
        ae.encode_bin(bit, CTX_INTRA_CHROMA_MODE + inc);
    }

    if (tscpm || pmc) && chroma_idx == 1 && (sqh.enhanced_tscpm_enable_flag != 0 || pmc) {
        // Table 62 & Sec 8.3.3.1: TU maxVal=3, bin0 ctx 35, bin>=1 bypass
        encode_tu(ae, chroma_eipm_idx, 3, CTX_CHROMA_EIPM, 0, 0);
    }
}

fn encode_mvd_comp(ae: &mut MaecEncoder, diff: i32, ctx_base: usize) {
    let abs_v = diff.unsigned_abs();
    // Section 8.3.4.17 Table 79 & 8.3.3.2.15
    match abs_v {
        0 => ae.encode_bin(0, ctx_base),
        1 => {
            ae.encode_bin(1, ctx_base);
            ae.encode_bin(0, ctx_base + 1);
        }
        2 => {
            ae.encode_bin(1, ctx_base);
            ae.encode_bin(1, ctx_base + 1);
            ae.encode_bin(0, ctx_base + 2);
        }
        _ => {
            ae.encode_bin(1, ctx_base);
            ae.encode_bin(1, ctx_base + 1);
            ae.encode_bin(1, ctx_base + 2);
            // bin 3 (bypass): 0 if odd, 1 if even; followed by EG0((abs_v - 3) / 2)
            let rem = abs_v - 3;
            ae.encode_ep(rem & 1);
            encode_eg0_ep(ae, rem >> 1);
        }
    }

    if abs_v > 0 {
        ae.encode_ep(if diff < 0 { 1 } else { 0 });
    }
}

pub fn cabac_encode_mvd(ae: &mut MaecEncoder, mvd: Mv) {
    encode_mvd_comp(ae, mvd.x as i32, CTX_MVD_X);
    encode_mvd_comp(ae, mvd.y as i32, CTX_MVD_Y);
}

/// Section 8.3.4.18 Table 80, Section 8.3.3.2.16-17, Section 8.3.3.1:
/// Encode one component of IBC block vector difference (`mv_diff_{x,y}_abs_bv` + sign).
fn encode_bvd_comp(ae: &mut MaecEncoder, diff: i32, ctx_base: usize, y_zero_x: bool) {
    let abs_v = diff.unsigned_abs();
    let ctx0 = if y_zero_x { ctx_base + 7 } else { ctx_base };

    match abs_v {
        0 => {
            ae.encode_bin(0, ctx0);
        }
        1..=4 => {
            ae.encode_bin(1, ctx0);
            for b in 1..(abs_v as usize) {
                ae.encode_bin(1, ctx_base + b);
            }
            ae.encode_bin(0, ctx_base + (abs_v as usize));
        }
        5..=8 => {
            // Prefix "111110" (bins 0..=5 context-coded), then 2-bit FL bypass (bins 6..=7)
            ae.encode_bin(1, ctx0);
            for b in 1..=4usize {
                ae.encode_bin(1, ctx_base + b);
            }
            ae.encode_bin(0, ctx_base + 5);
            ae.encode_ep_bins(abs_v - 5, 2);
        }
        9..=16 => {
            // Prefix "1111110" (bins 0..=6 context-coded since bin5==1), then 3-bit FL bypass
            ae.encode_bin(1, ctx0);
            for b in 1..=5usize {
                ae.encode_bin(1, ctx_base + b);
            }
            ae.encode_bin(0, ctx_base + 6);
            ae.encode_ep_bins(abs_v - 9, 3);
        }
        _ => {
            // Prefix "1111111" (bins 0..=6 context-coded), bin7 parity bypass, then EG2 bypass
            ae.encode_bin(1, ctx0);
            for b in 1..=6usize {
                ae.encode_bin(1, ctx_base + b);
            }
            let rem = abs_v - 17;
            ae.encode_ep(rem & 1);
            encode_eg2_ep(ae, rem >> 1);
        }
    }

    if abs_v > 0 {
        ae.encode_ep(if diff < 0 { 1 } else { 0 });
    }
}

/// Encode IBC block vector difference `(bvd.x, bvd.y)` (Table 35, Sec 8.3.4.18, Sec 8.3.3.2.16-17).
pub fn cabac_encode_bvd(ae: &mut MaecEncoder, bvd: Mv) {
    encode_bvd_comp(ae, bvd.x as i32, CTX_BV_X, false);
    encode_bvd_comp(ae, bvd.y as i32, CTX_BV_Y, bvd.x == 0);
}

/// Section 8.3.4.24 (pp.193–194), Table 60 ctx `402..=404`, Section 8.3.3.1 (p.160):
/// Encode `isc_next_remaining_pixel_in_cu[i]` (`0 .. cur_rem_quarter`, with `cur_rem_quarter >= 2`).
fn encode_isc_next_remaining_pixel(
    ae: &mut MaecEncoder,
    cur_rem_quarter: usize,
    next_rem_quarter: usize,
) {
    debug_assert!(cur_rem_quarter >= 2 && next_rem_quarter < cur_rem_quarter);
    let max_val_prefix = if cur_rem_quarter <= 5 {
        1
    } else if cur_rem_quarter <= 21 {
        2
    } else {
        3
    };

    if next_rem_quarter == 0 {
        encode_tu(ae, 0, max_val_prefix, CTX_ISC_NEXT_REM, 2, 2);
        return;
    }

    let (a, d, max_val_infix) = if next_rem_quarter <= 4 {
        (1usize, 1usize, (cur_rem_quarter - 2).min(3))
    } else if next_rem_quarter <= 20 {
        (2usize, 5usize, (cur_rem_quarter - 6).min(15))
    } else {
        (3usize, 21usize, (cur_rem_quarter - 22).min(255))
    };
    debug_assert!(a <= max_val_prefix);

    // Part 1: context-coded TU (`CTX_ISC_NEXT_REM + binIndex`, binIndex in 0..=2)
    encode_tu(ae, a, max_val_prefix, CTX_ISC_NEXT_REM, 2, 2);

    // Parts 2 & 3: bypass truncated binary over `0..=max_val_infix`
    let rem = next_rem_quarter - d;
    debug_assert!(rem <= max_val_infix);
    if max_val_infix > 0 {
        let n = (usize::BITS - max_val_infix.leading_zeros()) as u32;
        let u = (1usize << n) - max_val_infix - 1;
        if rem < u {
            if n > 1 {
                ae.encode_ep_bins(rem as u32, n - 1);
            }
        } else {
            let t = rem + u;
            if n > 1 {
                ae.encode_ep_bins((t >> 1) as u32, n - 1);
            }
            ae.encode_ep((t & 1) as u32);
        }
    }
}

/// Encode `isc_ordinary_sp_coding_unit` (T/AI 109.2-2021 Table 40 pp.87–89, Table 60 ctx `400..=417`,
/// Table 62 p.179, Section 8.3.3.1 pp.159–160, Sections 8.3.4.18/23/24 pp.188–194).
pub fn cabac_encode_isc_os_cu(
    ae: &mut MaecEncoder,
    sqh: &Avs3Sqh,
    w: usize,
    h: usize,
    tree_comp: TreeComp,
    parts: &[IscPart],
) {
    let num_total_pixel = w * h;
    debug_assert!(
        (4..=32).contains(&w) && (4..=32).contains(&h) && (num_total_pixel & 3) == 0,
        "ISC OS CU dimensions must be in 4..=32 with area divisible by 4"
    );

    // Pass 1 (Table 40 pp.87–88): match types, lengths, pixel match flags, and string vectors
    let mut num_coded_pixel = 0usize;
    for part in parts {
        debug_assert!(num_coded_pixel < num_total_pixel);
        let match_type = part.match_type != 0;
        ae.encode_bin(u32::from(match_type), CTX_ISC_MATCH_TYPE);

        let (str_len, has_sv) = if match_type {
            let str_len = part.len as usize;
            debug_assert!(
                str_len >= 4
                    && (str_len & 3) == 0
                    && num_coded_pixel + str_len <= num_total_pixel,
                "ISC matched string length must be a positive multiple of 4 within CU"
            );
            let cur_rem_q = (num_total_pixel - num_coded_pixel) >> 2;
            if cur_rem_q > 1 {
                let next_rem_q = (num_total_pixel - num_coded_pixel - str_len) >> 2;
                encode_isc_next_remaining_pixel(ae, cur_rem_q, next_rem_q);
            }
            (str_len, true)
        } else {
            debug_assert_eq!(part.len, 4);
            let mut num_matched = 0usize;
            for j in 0..4 {
                let pm = part.pixel_match[j] != 0;
                ae.encode_bin(u32::from(pm), CTX_ISC_PIXEL_MATCH_TYPE);
                if pm {
                    num_matched += 1;
                }
            }
            (4, num_matched > 0)
        };

        if has_sv {
            ae.encode_bin(u32::from(part.sv_above), CTX_ISC_SV_ABOVE_FLAG);
            if !part.sv_above {
                ae.encode_bin(u32::from(part.sv_recent), CTX_ISC_SV_RECENT_FLAG);
                if part.sv_recent {
                    debug_assert!(part.sv_recent_idx <= 11);
                    // Table 62 TU maxVal=11, Table 60 ctx 407..=409 for binIndex < 3, bypass >= 3
                    encode_tu(ae, part.sv_recent_idx as usize, 11, CTX_ISC_SV_RECENT_IDX, 2, 2);
                } else {
                    let sv_x = part.sv.x as i32;
                    let sv_y = part.sv.y as i32;
                    // isc_sv_y_abs[i] (Sec 8.3.4.18 Table 80, Sec 8.3.3.2.16 ctx 410..=416)
                    // + isc_sv_y_sign[i] (bypass if sv_y != 0)
                    encode_bvd_comp(ae, sv_y, CTX_ISC_SV_Y_ABS, false);

                    if sv_y == 0 {
                        debug_assert!(sv_x != 0, "ISC SV cannot be (0, 0)");
                        ae.encode_ep(if sv_x < 0 { 1 } else { 0 });
                        encode_eg5_ep(ae, sv_x.unsigned_abs() - 1);
                    } else if sv_y > 0 {
                        // IscSvYSign == 0 -> IscSvXNonZeroFlag=1 & IscSvXSign=1 inferred (Table 40 p.88)
                        debug_assert!(sv_x < 0, "ISC SV with sv_y > 0 must have sv_x < 0");
                        encode_eg5_ep(ae, sv_x.unsigned_abs() - 1);
                    } else {
                        // IscSvYSign == 1 (sv_y < 0)
                        let x_nz = sv_x != 0;
                        ae.encode_bin(u32::from(x_nz), CTX_ISC_SV_X_NZ);
                        if x_nz {
                            ae.encode_ep(if sv_x < 0 { 1 } else { 0 });
                            encode_eg5_ep(ae, sv_x.unsigned_abs() - 1);
                        }
                    }
                }
            } else {
                debug_assert_eq!(part.sv, Mv::new(0, -1));
            }
        }

        num_coded_pixel += str_len;
    }
    debug_assert_eq!(
        num_coded_pixel, num_total_pixel,
        "ISC OS parts must cover entire CU"
    );

    // Pass 2 (Table 40 pp.88–89): unmatched pixel Y (+ Cb/Cr at even TravScan (x,y) when LumaChroma)
    let bit_depth = sqh.bit_depth as u32;
    let code_chroma = sqh.chroma_format != 0 && tree_comp == TreeComp::LumaChroma;
    let mut num_coded_pixel = 0usize;
    for part in parts {
        if part.match_type == 0 {
            for j in 0..4 {
                if part.pixel_match[j] == 0 {
                    let pos = num_coded_pixel + j;
                    let sy = pos / w;
                    let col = pos % w;
                    let sx = if (sy & 1) == 0 { col } else { w - 1 - col };

                    let y_val = part.unmatched_y[j] as u32;
                    debug_assert!(y_val < (1u32 << bit_depth));
                    ae.encode_ep_bins(y_val, bit_depth);

                    if code_chroma && (sx & 1) == 0 && (sy & 1) == 0 {
                        let cb_val = part.unmatched_cb[j] as u32;
                        let cr_val = part.unmatched_cr[j] as u32;
                        debug_assert!(cb_val < (1u32 << bit_depth) && cr_val < (1u32 << bit_depth));
                        ae.encode_ep_bins(cb_val, bit_depth);
                        ae.encode_ep_bins(cr_val, bit_depth);
                    }
                }
            }
            num_coded_pixel += 4;
        } else {
            num_coded_pixel += part.len as usize;
        }
    }
}

/* =========================================================================
 * ISC EVS/UBVS Submode Syntax (Tables 41 & 42 pp.89–101, Table 60 p.164, Table 62 p.179)
 * ========================================================================= */

#[inline]
fn ceil_log2_usize(x: usize) -> usize {
    if x <= 1 {
        0
    } else {
        (usize::BITS - (x - 1).leading_zeros()) as usize
    }
}

#[inline]
fn encode_isc_str_len_prefix_tu(ae: &mut MaecEncoder, val: usize, max_val: usize) {
    debug_assert!(val <= max_val);
    // Table 62: TU maxVal; Table 60: ctx 425..427 ((binIndex + 1) >> 1); Sec 8.3.3.1: bin >= 5 bypass
    for b in 0..val {
        if b < 5 {
            ae.encode_bin(0, CTX_ISC_STR_LEN_PREFIX + ((b + 1) >> 1));
        } else {
            ae.encode_ep(0);
        }
    }
    if val < max_val {
        let b = val;
        if b < 5 {
            ae.encode_bin(1, CTX_ISC_STR_LEN_PREFIX + ((b + 1) >> 1));
        } else {
            ae.encode_ep(1);
        }
    }
}

/// Encode `str_length_minus1_{prefix,infix,suffix}` for EVS / UPS strings (Table 42 pp.93–100).
fn encode_isc_evs_ups_str_len(ae: &mut MaecEncoder, len: usize, max_str_len: usize) {
    debug_assert!(len >= 1 && len <= max_str_len);
    let val = len - 1;
    let max_val_prefix = ceil_log2_usize(max_str_len);
    let prefix = if val == 0 { 0 } else { avs3_log2(val) + 1 };
    if max_str_len > 1 {
        encode_isc_str_len_prefix_tu(ae, prefix, max_val_prefix);
    }
    if prefix == 0 {
        return;
    }
    let base = 1usize << (prefix - 1);
    let max_val_infix = (max_str_len - 1 - base).min(base - 1);
    let n = ceil_log2_usize(max_val_infix + 1);
    let rem = val - base;
    if max_val_infix == 0 {
        return;
    }
    let thd = (1usize << n) - max_val_infix - 1;
    if rem < thd {
        if n > 1 {
            ae.encode_ep_bins(rem as u32, (n - 1) as u32);
        }
    } else {
        let t = rem + thd;
        if n > 1 {
            ae.encode_ep_bins((t >> 1) as u32, (n - 1) as u32);
        }
        ae.encode_ep((t & 1) as u32);
    }
}

/// Encode `str_length_minus1_{prefix,infix,suffix}` for UBVS strings (Table 41 pp.90–91).
/// Differs from Table 42 by merging `val = 0` and `val = 1` into `prefix = 0` with `suffix` bit.
fn encode_isc_ubvs_str_len(ae: &mut MaecEncoder, len: usize, max_str_len: usize) {
    debug_assert!(len >= 1 && len <= max_str_len);
    let val = len - 1;
    let max_val_prefix = ceil_log2_usize(max_str_len).saturating_sub(1);
    let (raw_prefix, max_val_infix, rem) = if val <= 1 {
        (0usize, if max_str_len == 1 { 0 } else { 1 }, val)
    } else {
        let p = avs3_log2(val) + 1;
        let base = 1usize << (p - 1);
        let mvi = (max_str_len - 1 - base).min(base - 1);
        (p - 1, mvi, val - base)
    };
    if max_str_len > 2 {
        encode_isc_str_len_prefix_tu(ae, raw_prefix, max_val_prefix);
    }
    let n = ceil_log2_usize(max_val_infix + 1);
    if max_val_infix == 0 {
        return;
    }
    let thd = (1usize << n) - max_val_infix - 1;
    if rem < thd {
        if n > 1 {
            ae.encode_ep_bins(rem as u32, (n - 1) as u32);
        }
    } else {
        let t = rem + thd;
        if n > 1 {
            ae.encode_ep_bins((t >> 1) as u32, (n - 1) as u32);
        }
        ae.encode_ep((t & 1) as u32);
    }
}

/// Encode `isc_evs_ubvs_coding_unit` (T/AI 109.2-2021 Tables 41–42 pp.89–101,
/// Table 60 ctx `419..=427`, Table 62 p.179, Section 8.3.3.1 pp.159–160).
pub fn cabac_encode_isc_evs_ubvs_cu(
    ae: &mut MaecEncoder,
    cu: &CuInfo,
    bit_depth: i32,
    evs: &IscEvsCu,
    prev_pv_buf_size: usize,
) {
    let w = cu.w;
    let h = cu.h;
    let num_total_pixel = w * h;
    let bd = bit_depth as u32;
    let luma_chroma = cu.tree_comp == TreeComp::LumaChroma;
    debug_assert!(
        (4..=32).contains(&w) && (4..=32).contains(&h),
        "ISC EVS/UBVS CU dimensions must be in 4..=32"
    );

    // 1. Header flags & PV table reuse signaling (Table 41 pp.89–90)
    ae.encode_bin(u32::from(evs.ups_present_flag), CTX_ISC_UPS_PRESENT);
    let num_new_pv = evs.num_new_pv as usize;
    encode_eg0_ep(ae, num_new_pv as u32);

    let num_reused_pv = if prev_pv_buf_size > 0 && num_new_pv < 15 {
        encode_eg0_ep(ae, evs.num_reused_pv as u32);
        evs.num_reused_pv as usize
    } else {
        debug_assert_eq!(evs.num_reused_pv, 0);
        0
    };
    debug_assert_eq!(evs.reused_pv_runs.len(), num_reused_pv);
    for &run in &evs.reused_pv_runs {
        encode_eg0_ep(ae, run as u32);
    }

    let ups_present = usize::from(evs.ups_present_flag);
    // Table 41 p.90: signed MaxValPvAddress may be -1 when reused == 0 && !ups_present.
    let mut max_val_pv_addr_s = (num_reused_pv + ups_present) as isize - 1;
    let max_val_pv_addr_upper_s = max_val_pv_addr_s + num_new_pv as isize;
    if evs.ups_present_flag {
        let m = evs.ups_max_length_minus1 as usize;
        debug_assert!(m <= num_total_pixel);
        // Table 62: maxVal = NumTotalPixel; Table 60: ctx 421..424 (min(binIndex, 3))
        encode_tu(ae, m, num_total_pixel, CTX_ISC_UPS_MAX_LEN, 3, num_total_pixel);
    }
    if num_new_pv > 0 {
        max_val_pv_addr_s += 1;
    }
    let mut max_val_pv_addr = max_val_pv_addr_s.max(0) as usize;
    let max_val_pv_addr_upper = max_val_pv_addr_upper_s.max(0) as usize;

    // Track pixel-level metadata for TravScan above-row lookup and Pass 2 trailing samples
    let mut pixel_type = vec![0u8; num_total_pixel]; // 0=UBVS, 1=EVS, 2=UPS
    let mut pv_addr_map = vec![0usize; num_total_pixel];
    let mut up_yonly_map = vec![1u8; num_total_pixel];

    let trav_xy = |pos: usize| -> (usize, usize) {
        let sy = pos / w;
        let col = pos % w;
        let sx = if (sy & 1) == 0 { col } else { w - 1 - col };
        (sx, sy)
    };
    let offset_above_at = |sx: usize, sy: usize| -> usize {
        if (sy & 1) == 0 {
            2 * sx + 1
        } else {
            2 * (w - sx) - 1
        }
    };

    let mut pv_num = num_reused_pv;
    let total_pvs = num_reused_pv + num_new_pv;
    let mut num_coded = 0usize;
    let mut str_idx = 0usize;
    let mut prev_str_type = 0u8;

    let encode_one_evs_ups = |ae: &mut MaecEncoder,
                              str_entry: &crate::types::IscEvsString,
                              num_coded: &mut usize,
                              pv_num: &mut usize,
                              max_val_pv_addr: &mut usize,
                              prev_str_type: &mut u8,
                              pixel_type: &mut [u8],
                              pv_addr_map: &mut [usize],
                              up_yonly_map: &mut [u8]| {
        let slen = str_entry.len as usize;
        debug_assert!(slen >= 1 && *num_coded + slen <= num_total_pixel);

        if total_pvs == 0 {
            debug_assert_eq!(str_entry.str_type, 2);
            let max_str_len = (evs.ups_max_length_minus1 as usize) + 1;
            encode_isc_evs_ups_str_len(ae, slen, max_str_len);
            for k in 0..slen {
                let pos = *num_coded + k;
                let (sx, sy) = trav_xy(pos);
                pixel_type[pos] = 2;
                pv_addr_map[pos] = 0;
                up_yonly_map[pos] = if luma_chroma && ((sx | sy) & 1) == 0 { 0 } else { 1 };
            }
            *prev_str_type = 2;
            *num_coded += slen;
            return;
        }

        // Table 42 pp.94–95: encode pv_address_{prefix,infix,suffix}
        let target_addr = if str_entry.str_type == 1 {
            if str_entry.is_new_pv {
                debug_assert!(*pv_num < total_pvs);
                *max_val_pv_addr - ups_present
            } else {
                debug_assert!((str_entry.pv_addr as usize) < *pv_num);
                str_entry.pv_addr as usize
            }
        } else {
            debug_assert_eq!(str_entry.str_type, 2);
            debug_assert!(evs.ups_present_flag);
            *max_val_pv_addr
        };

        let mv_addr = *max_val_pv_addr;
        let max_val = mv_addr.saturating_sub(1);
        let modulus = mv_addr + 1;
        let (sx0, sy0) = trav_xy(*num_coded);
        let off_above = offset_above_at(sx0, sy0);

        let pred_base = if *num_coded > 0 {
            if *prev_str_type != 0 {
                pv_addr_map[*num_coded - 1] + 1
            } else if pixel_type[*num_coded - off_above] != 2 {
                pv_addr_map[*num_coded - off_above] + 1
            } else {
                mv_addr + 1
            }
        } else {
            mv_addr + 1
        };
        let pred = pred_base % modulus;
        let delta = (target_addr + modulus - pred) % modulus;

        let special_cond = (*num_coded == 0
            || (*prev_str_type == 0 && pixel_type[*num_coded - off_above] == 2))
            && mv_addr != 0;

        debug_assert!(
            mv_addr == 0 || special_cond || delta < mv_addr,
            "Table 42 forbids delta == mv_addr when special_cond is false"
        );

        let (raw_code, suffix) = if special_cond && delta == mv_addr {
            (0usize, 1u32)
        } else {
            (delta, 0u32)
        };

        if mv_addr > 0 {
            let n = ceil_log2_usize(mv_addr + 1);
            if max_val == 0 {
                debug_assert_eq!(raw_code, 0);
            } else {
                let thd = (1usize << n) - max_val - 1;
                if raw_code < thd {
                    if n > 1 {
                        ae.encode_ep_bins(raw_code as u32, (n - 1) as u32);
                    }
                } else {
                    let t = raw_code + thd;
                    if n > 1 {
                        ae.encode_ep_bins((t >> 1) as u32, (n - 1) as u32);
                    }
                    ae.encode_ep((t & 1) as u32);
                }
            }

            if special_cond && raw_code == 0 {
                ae.encode_ep(suffix);
            }
        }

        if str_entry.str_type == 1 {
            let max_str_len = num_total_pixel - *num_coded;
            encode_isc_evs_ups_str_len(ae, slen, max_str_len);
            let actual_addr = if str_entry.is_new_pv {
                let a = *pv_num;
                *pv_num += 1;
                if *max_val_pv_addr < max_val_pv_addr_upper {
                    *max_val_pv_addr += 1;
                }
                a
            } else {
                str_entry.pv_addr as usize
            };
            for k in 0..slen {
                let pos = *num_coded + k;
                pixel_type[pos] = 1;
                pv_addr_map[pos] = actual_addr;
            }
            *prev_str_type = 1;
        } else {
            let max_str_len = (evs.ups_max_length_minus1 as usize) + 1;
            encode_isc_evs_ups_str_len(ae, slen, max_str_len);
            for k in 0..slen {
                let pos = *num_coded + k;
                let (sx, sy) = trav_xy(pos);
                pixel_type[pos] = 2;
                pv_addr_map[pos] = target_addr;
                up_yonly_map[pos] = if luma_chroma && ((sx | sy) & 1) == 0 { 0 } else { 1 };
            }
            *prev_str_type = 2;
        }
        *num_coded += slen;
    };

    // 2. First row: while (NumCodedPixel < width) isc_evs_ups_coding()
    while num_coded < w {
        let s = &evs.strings[str_idx];
        encode_one_evs_ups(
            ae,
            s,
            &mut num_coded,
            &mut pv_num,
            &mut max_val_pv_addr,
            &mut prev_str_type,
            &mut pixel_type,
            &mut pv_addr_map,
            &mut up_yonly_map,
        );
        str_idx += 1;
    }

    // 3. Remaining rows: alternating runs of EVS/UPS strings and UBVS strings (Table 41 pp.90–92)
    let mut first_string_num_flag = 1usize;
    let mut run_idx = 0usize;
    while num_coded < num_total_pixel {
        let num_val = evs.evs_ups_num_minus1[run_idx] as usize;
        run_idx += 1;
        let max_val = num_total_pixel - num_coded + first_string_num_flag - 1;
        debug_assert!(num_val <= max_val);
        // Table 62: TU maxVal; Table 60: ctx 420
        encode_tu(ae, num_val, max_val, CTX_ISC_EVS_UPS_NUM, 0, max_val);

        let string_num = if first_string_num_flag != 0 {
            first_string_num_flag = 0;
            num_val
        } else {
            num_val + 1
        };

        for _ in 0..string_num {
            let s = &evs.strings[str_idx];
            encode_one_evs_ups(
                ae,
                s,
                &mut num_coded,
                &mut pv_num,
                &mut max_val_pv_addr,
                &mut prev_str_type,
                &mut pixel_type,
                &mut pv_addr_map,
                &mut up_yonly_map,
            );
            str_idx += 1;
        }

        if num_coded < num_total_pixel {
            let s = &evs.strings[str_idx];
            debug_assert_eq!(s.str_type, 0);
            let slen = s.len as usize;
            let max_str_len = num_total_pixel - num_coded;
            encode_isc_ubvs_str_len(ae, slen, max_str_len);
            for k in 0..slen {
                let pos = num_coded + k;
                let (sx, sy) = trav_xy(pos);
                let off_above = offset_above_at(sx, sy);
                if pixel_type[pos - off_above] == 2 {
                    pixel_type[pos] = 2;
                } else {
                    pixel_type[pos] = 0;
                    pv_addr_map[pos] = pv_addr_map[pos - off_above];
                }
            }
            prev_str_type = 0;
            num_coded += slen;
            str_idx += 1;
        }
    }
    debug_assert_eq!(str_idx, evs.strings.len());
    debug_assert_eq!(run_idx, evs.evs_ups_num_minus1.len());

    // 4. Pass 2 (Table 41 pp.92–93): trailing bypass raw pixel values
    let mut pos = 0usize;
    for s in &evs.strings {
        let slen = s.len as usize;
        if s.str_type == 2 {
            debug_assert_eq!(s.nos_up_y.len(), slen);
            for k in 0..slen {
                let yv = s.nos_up_y[k] as u32;
                debug_assert!(yv < (1u32 << bd));
                ae.encode_ep_bins(yv, bd);
                if up_yonly_map[pos + k] == 0 {
                    let cbv = s.nos_up_cb[k] as u32;
                    let crv = s.nos_up_cr[k] as u32;
                    debug_assert!(cbv < (1u32 << bd) && crv < (1u32 << bd));
                    ae.encode_ep_bins(cbv, bd);
                    ae.encode_ep_bins(crv, bd);
                }
            }
        } else if s.str_type == 1 {
            if s.pv_type == 1 || s.pv_type == 3 {
                debug_assert!((s.fopixel_y as u32) < (1u32 << bd));
                ae.encode_ep_bins(s.fopixel_y as u32, bd);
            }
            if s.pv_type == 2 || s.pv_type == 3 {
                debug_assert!(
                    (s.fopixel_cb as u32) < (1u32 << bd) && (s.fopixel_cr as u32) < (1u32 << bd)
                );
                ae.encode_ep_bins(s.fopixel_cb as u32, bd);
                ae.encode_ep_bins(s.fopixel_cr as u32, bd);
            }
        }
        pos += slen;
    }
    debug_assert_eq!(pos, num_total_pixel);
}

/// Encode `amvr_index` (Table 62 TU `maxVal = 4`, Table 60 ctx `118..=121`).
pub fn cabac_encode_amvr_idx(ae: &mut MaecEncoder, amvr_idx: usize) {
    debug_assert!(amvr_idx <= 4);
    encode_tu(ae, amvr_idx, 4, CTX_AMVR_IDX, 3, 4);
}

/// Encode `affine_amvr_index` (Table 62 TU `maxVal = 2`, Table 60 ctx `116..=117`).
pub fn cabac_encode_affine_amvr_idx(ae: &mut MaecEncoder, affine_amvr_idx: usize) {
    debug_assert!(affine_amvr_idx <= 2);
    encode_tu(ae, affine_amvr_idx, 2, CTX_AFFINE_AMVR, 1, 2);
}

/// Encode `cu_affine_cand_index` (Table 62 TU `maxVal = 4`, Table 60 ctx `73..=76`).
pub fn cabac_encode_affine_cand_idx(ae: &mut MaecEncoder, cand_idx: usize) {
    debug_assert!(cand_idx <= 4);
    encode_tu(ae, cand_idx, 4, CTX_AFFINE_CAND, 3, 4);
}

/// Normative `maxValue` for `awp_index` (Section 8.3.4.15 Table 76: `56` for B, table lookup for P).
#[inline]
pub fn awp_index_max_val(pic_type: PicType, w: usize, h: usize) -> usize {
    if pic_type == PicType::B {
        56
    } else {
        debug_assert!((8..=64).contains(&w) && (8..=64).contains(&h));
        let wi = avs3_log2(w) - 3;
        let hi = avs3_log2(h) - 3;
        AVS3_AWP_MAX_VAL_P[wi][hi] as usize
    }
}

/// Encode `awp_index` using truncated binary bypass coding (Section 8.3.4.15 Tables 76–77, Sec 8.3.3.1).
pub fn cabac_encode_awp_index(
    ae: &mut MaecEncoder,
    pic_type: PicType,
    w: usize,
    h: usize,
    awp_idx: usize,
) {
    let max_val = awp_index_max_val(pic_type, w, h);
    debug_assert!(max_val >= 2 && awp_idx < max_val);
    let mut ceil_log2 = 0u32;
    while (1usize << ceil_log2) < max_val {
        ceil_log2 += 1;
    }
    let stage = ceil_log2 - 1;
    let num0 = 1usize << stage;
    let thd = (num0 << 1) - max_val;
    if awp_idx < thd {
        ae.encode_ep_bins(awp_idx as u32, stage);
    } else {
        ae.encode_ep_bins((awp_idx + thd) as u32, stage + 1);
    }
}

/// Encode AWP motion parameters (`awp_mvr_cand_flag0/1=0` on B-pics, `awp_index`,
/// `awp_cand_index0`, `awp_cand_index1`) per Table 35 pp.70–71, Table 60, Table 62, Sec 8.3.3.2.11.
///
/// - `awp_idx`: coded syntax index (`0..56` for B-pic; `0..AVS3_AWP_MAX_VAL_P[wi][hi]` for P-pic).
/// - `cand0`, `cand1`: distinct decoded candidate indices in `0..=4` (`cand0 != cand1`);
///   `cand1` is automatically mapped to `0..=3` (`if cand1 > cand0 { cand1 - 1 } else { cand1 }`).
pub fn cabac_encode_awp(
    ae: &mut MaecEncoder,
    pic_type: PicType,
    w: usize,
    h: usize,
    awp_idx: usize,
    cand0: usize,
    cand1: usize,
) {
    debug_assert!(cand0 <= 4 && cand1 <= 4 && cand0 != cand1);
    if pic_type == PicType::B {
        // Wave 3 keeps AwpMvrCandFlag0 = 0 and AwpMvrCandFlag1 = 0 (Table 35 p.70, ctx 83)
        ae.encode_bin(0, CTX_AWP_MVR_FLAG);
        ae.encode_bin(0, CTX_AWP_MVR_FLAG);
    }
    cabac_encode_awp_index(ae, pic_type, w, h, awp_idx);
    // awp_cand_index0: TU maxVal=4, bin0 ctx 87, bins >= 1 bypass (Sec 8.3.3.1)
    encode_tu(ae, cand0, 4, CTX_AWP_CAND0, 0, 0);
    // awp_cand_index1: both MVR flags == 0 -> maxVal=3, bin0 ctx CTX_AWP_CAND1 + 1 (89, Sec 8.3.3.2.11), bins >= 1 bypass
    let coded_cand1 = if cand1 > cand0 { cand1 - 1 } else { cand1 };
    encode_tu(ae, coded_cand1, 3, CTX_AWP_CAND1 + 1, 0, 0);
}

/// Encode UMVE parameters (`umve_mv_index`, `umve_step_index`, `umve_dir_index`)
/// per Table 35, Table 60, Table 62, Section 8.3.3.1, Table 72, and Table 75.
pub fn cabac_encode_umve(
    ae: &mut MaecEncoder,
    step_set: u8,
    mv_idx: usize,
    step_idx: usize,
    dir_idx: usize,
) {
    debug_assert!(mv_idx <= 1);
    debug_assert!(dir_idx <= 3);

    // umve_mv_index: Table 62 TU maxVal=1 (0 -> "1", 1 -> "0"), bin0 ctx 69
    encode_tu(ae, mv_idx, 1, CTX_UMVE_MV, 0, 0);

    // umve_step_index: bin0 ctx 70, bins >= 1 bypass (Sec 8.3.3.1)
    if step_set == 0 {
        debug_assert!(step_idx <= 4);
        encode_tu(ae, step_idx, 4, CTX_UMVE_STEP, 0, 0);
    } else {
        debug_assert!(step_idx <= 7);
        // Section 8.3.4.11 Table 72 (p.184):
        //   0: 0,0,0 | 1: 0,0,1 | 2: 0,1,1 | 3: 0,1,0
        //   4: 1,0   | 5: 1,1,0 | 6: 1,1,1,0 | 7: 1,1,1,1
        match step_idx {
            0 => {
                ae.encode_bin(0, CTX_UMVE_STEP);
                ae.encode_ep_bins(0b00, 2);
            }
            1 => {
                ae.encode_bin(0, CTX_UMVE_STEP);
                ae.encode_ep_bins(0b01, 2);
            }
            2 => {
                ae.encode_bin(0, CTX_UMVE_STEP);
                ae.encode_ep_bins(0b11, 2);
            }
            3 => {
                ae.encode_bin(0, CTX_UMVE_STEP);
                ae.encode_ep_bins(0b10, 2);
            }
            4 => {
                ae.encode_bin(1, CTX_UMVE_STEP);
                ae.encode_ep(0);
            }
            5 => {
                ae.encode_bin(1, CTX_UMVE_STEP);
                ae.encode_ep_bins(0b10, 2);
            }
            6 => {
                ae.encode_bin(1, CTX_UMVE_STEP);
                ae.encode_ep_bins(0b110, 3);
            }
            7 => {
                ae.encode_bin(1, CTX_UMVE_STEP);
                ae.encode_ep_bins(0b111, 3);
            }
            _ => unreachable!("umve_step_index out of range 0..=7"),
        }
    }

    // umve_dir_index: Section 8.3.4.14 Table 75, ctx 71..=72
    ae.encode_bin(((dir_idx >> 1) & 1) as u32, CTX_UMVE_DIR);
    ae.encode_bin((dir_idx & 1) as u32, CTX_UMVE_DIR + 1);
}

pub fn cabac_encode_ref_idx(ae: &mut MaecEncoder, ref_idx: usize, num_ref_active: usize) {
    if num_ref_active <= 1 {
        return;
    }
    // Table 62 & Sec 8.3.3.2.14: TU maxVal = num_ref_active - 1, ctxInc = Min(binIndex, 2)
    encode_tu(ae, ref_idx, num_ref_active - 1, CTX_REF_IDX, 2, num_ref_active);
}

/// Normative `SmvdApplyFlag` (T/AI 109.2-2021 Section 7.2.6 p.144):
/// `true` iff B-picture with active L0 & L1 lists where
/// `(DistanceIndex - DistanceIndexL0) == (DistanceIndexL1 - DistanceIndex)`.
///
/// Uses `Avs3PicHdr` (`ph.poi` and `ph.rpl[0/1].ref_poi[0]`), which is always populated
/// before patch encoding (unlike `Avs3Pic::ref_poi`, which is only filled in `dpb_insert_pic`).
#[inline]
pub fn smvd_apply_flag(ph: &Avs3PicHdr) -> bool {
    ph.pic_type == PicType::B
        && ph.num_ref_active[0] > 0
        && ph.num_ref_active[1] > 0
        && ph.rpl[0].num_ref_pic > 0
        && ph.rpl[1].num_ref_pic > 0
        && (ph.poi - ph.rpl[0].ref_poi[0]) == (ph.rpl[1].ref_poi[0] - ph.poi)
}

pub fn cabac_encode_cu_qp_delta(
    ae: &mut MaecEncoder,
    qp_delta: i32,
    cudqp: Option<&mut CudqpState>,
) {
    let abs_d = qp_delta.unsigned_abs() as usize;
    let num_dq = cudqp.as_deref().map_or(0, |c| c.num_delta_qp);
    let ctx0 = CTX_CU_QP_DELTA_ABS + (num_dq.clamp(0, 2) as usize);
    let ctxr = CTX_CU_QP_DELTA_ABS + 3;

    // Section 8.3.3.2.20 & Table 64 Unary
    encode_unary(ae, abs_d, ctx0, ctxr);
    if abs_d > 0 {
        ae.encode_ep(if qp_delta < 0 { 1 } else { 0 });
    }
    if let Some(c) = cudqp {
        c.num_delta_qp += 1;
    }
}

/* =========================================================================
 * Section 7.1.6 Table 35: Complete Coding Unit Encoder
 * ========================================================================= */

fn encode_inter_dir(ae: &mut MaecEncoder, dir: InterDir, w: usize, h: usize) {
    // Section 8.3.4.16 Table 78 & 8.3.3.2.13:
    //   0 (L0): 0 0, 1 (L1): 0 1, 2 (Bi): 1
    let ctx0 = if w * h < 64 { 2 } else { 0 };
    if dir == InterDir::Bi {
        debug_assert!(w * h >= 64);
        ae.encode_bin(1, CTX_INTER_DIR + ctx0);
    } else {
        ae.encode_bin(0, CTX_INTER_DIR + ctx0);
        ae.encode_bin(if dir == InterDir::L1 { 1 } else { 0 }, CTX_INTER_DIR + 1);
    }
}

fn encode_cu_subtype_index(
    ae: &mut MaecEncoder,
    sqh: &Avs3Sqh,
    pic_type: PicType,
    idx: usize,
) {
    let num_mvap = if sqh.etmvp_mvap_enable_flag != 0 { 5 } else { 0 };
    let num_hmvp = sqh.num_of_hmvp_cand as usize;
    let base_max = if pic_type == PicType::P { 1 } else { 3 };
    let max_val = base_max + num_mvap.max(num_hmvp);
    debug_assert!(idx <= max_val);
    encode_tu(ae, idx, max_val, CTX_CU_SUBTYPE, 10, max_val);
}

fn encode_sbt_flags(ae: &mut MaecEncoder, sqh: &Avs3Sqh, cu: &CuInfo) {
    let w = cu.w;
    let h = cu.h;
    let sbt_en = sbt_is_enabled(cu.sbt_info);

    let ctx_sbt = if w * h >= 256 { 0 } else { 1 };
    ae.encode_bin(if sbt_en { 1 } else { 0 }, CTX_SBT_CU + ctx_sbt);
    if !sbt_en {
        return;
    }

    let max_ratio = sqh.max_part_ratio as usize;
    let sbt_ver_half = w >= 8 && h * 2 <= w * max_ratio;
    let sbt_ver_quad = w >= 16 && h * 4 <= w * max_ratio;
    let sbt_hor_half = h >= 8 && w * 2 <= h * max_ratio;
    let sbt_hor_quad = h >= 16 && w * 4 <= h * max_ratio;

    let quad = sbt_quad(cu.sbt_info) != 0;
    let dir = sbt_dir(cu.sbt_info) != 0;

    if (sbt_ver_half || sbt_hor_half) && (sbt_ver_quad || sbt_hor_quad) {
        ae.encode_bin(if quad { 1 } else { 0 }, CTX_SBT_QUAD);
    }
    if (quad && sbt_ver_quad && sbt_hor_quad) || (!quad && sbt_ver_half && sbt_hor_half) {
        let ctx_dir = if w == h {
            0
        } else if w < h {
            1
        } else {
            2
        };
        ae.encode_bin(if dir { 1 } else { 0 }, CTX_SBT_DIR + ctx_dir);
    }
}

/// Encode Skip/Direct advanced-prediction & affine flags (Table 35 p.67).
#[allow(clippy::too_many_arguments)]
fn encode_skip_direct_mode_flags(
    ae: &mut MaecEncoder,
    sqh: &Avs3Sqh,
    umve_en: bool,
    allow_awp: bool,
    advanced_pred_flag: bool,
    awp_flag: bool,
    affine_allowed_sd: bool,
    affine_sd_flag: bool,
) {
    if umve_en || allow_awp {
        ae.encode_bin(u32::from(advanced_pred_flag), CTX_ADV_PRED);
    }
    if advanced_pred_flag && umve_en && allow_awp {
        ae.encode_bin(u32::from(awp_flag), CTX_AWP_FLAG);
    }
    if affine_allowed_sd {
        ae.encode_bin(u32::from(affine_sd_flag), CTX_AFFINE_FLAG);
        if sqh.affine_umve_enable_flag != 0 && affine_sd_flag {
            // Table 14 p.36: AffineUmveEnableFlag = 1 in High Profile when AffineEnableFlag == 1
            ae.encode_bin(0, CTX_AFFINE_UMVE);
        }
    }
}

/// Full Coding Unit syntax + SRCC residual encoding (Table 35 + Table 36).
///
/// Compatibility wrapper without ISC parts; delegates to [`cabac_encode_cu_with_isc`].
#[allow(clippy::too_many_arguments)]
pub fn cabac_encode_cu(
    ae: &mut MaecEncoder,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pht: Option<&Avs3PatchHdr>,
    pic: Option<&Avs3Pic>,
    patch_id: u16,
    cu: &CuInfo,
    coeff_y: Option<&[Coeff]>,
    coeff_u: Option<&[Coeff]>,
    coeff_v: Option<&[Coeff]>,
    cudqp: Option<&mut CudqpState>,
    hbvp_not_empty: bool,
) {
    cabac_encode_cu_with_isc(
        ae,
        sqh,
        ph,
        pht,
        pic,
        patch_id,
        cu,
        coeff_y,
        coeff_u,
        coeff_v,
        cudqp,
        hbvp_not_empty,
        None,
    );
}

/// Full Coding Unit syntax + SRCC residual / ISC OS encoding (Tables 35, 36, 40).
///
/// Compatibility wrapper without EVS/UBVS payload; delegates to [`cabac_encode_cu_with_isc_full`].
#[allow(clippy::too_many_arguments)]
pub fn cabac_encode_cu_with_isc(
    ae: &mut MaecEncoder,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pht: Option<&Avs3PatchHdr>,
    pic: Option<&Avs3Pic>,
    patch_id: u16,
    cu: &CuInfo,
    coeff_y: Option<&[Coeff]>,
    coeff_u: Option<&[Coeff]>,
    coeff_v: Option<&[Coeff]>,
    cudqp: Option<&mut CudqpState>,
    hbvp_not_empty: bool,
    isc_parts: Option<&[IscPart]>,
) {
    cabac_encode_cu_with_isc_full(
        ae,
        sqh,
        ph,
        pht,
        pic,
        patch_id,
        cu,
        coeff_y,
        coeff_u,
        coeff_v,
        cudqp,
        hbvp_not_empty,
        isc_parts,
        None,
        0,
    );
}

/// Full Coding Unit syntax + SRCC residual / ISC OS / ISC EVS+UBVS encoding (Tables 35, 36, 40–42).
///
/// Supports all `TreeComp` (`LumaChroma`, `Luma`, `Chroma`), all `PredMode`
/// (`Intra`, `Ibc`, `Isc`, `Skip`, `Direct`, `Inter`), AMVR, EMVR, Enhanced UMVE, SMVD, AWP,
/// Affine, BGC, ISC Ordinary String, ISC EVS/UBVS, and both I and P/B pictures.
#[allow(clippy::too_many_arguments)]
pub fn cabac_encode_cu_with_isc_full(
    ae: &mut MaecEncoder,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pht: Option<&Avs3PatchHdr>,
    pic: Option<&Avs3Pic>,
    patch_id: u16,
    cu: &CuInfo,
    coeff_y: Option<&[Coeff]>,
    coeff_u: Option<&[Coeff]>,
    coeff_v: Option<&[Coeff]>,
    cudqp: Option<&mut CudqpState>,
    hbvp_not_empty: bool,
    isc_parts: Option<&[IscPart]>,
    isc_evs: Option<&IscEvsCu>,
    evs_prev_pv_buf_size: usize,
) {
    let x0 = cu.x;
    let y0 = cu.y;
    let w = cu.w;
    let h = cu.h;
    let cw = w >> 1;
    let ch = h >> 1;

    /* =====================================================================
     * Branch A: COMPONENT_Chroma (Table 35 lines 609-728, Sec 7.2.6 p.144)
     * ===================================================================== */
    if cu.tree_comp == TreeComp::Chroma {
        let mut prior_cu_mode = if ph.pic_type == PicType::I { 1u8 } else { 0u8 };
        if let Some(p) = pic {
            if p.has_maps() {
                let br_sx = (x0 + w - 4) >> 2;
                let br_sy = (y0 + h - 4) >> 2;
                let pm = p.scu_hot[br_sy * p.scu_w + br_sx].pred_mode();
                prior_cu_mode = if pm == PredMode::Intra as u8 {
                    1
                } else if pm == PredMode::Ibc as u8 || pm == PredMode::Isc as u8 {
                    2
                } else {
                    0
                };
            }
        }

        if prior_cu_mode != 0 && sqh.chroma_format != 0 {
            let dm_luma = if prior_cu_mode == 2 {
                INTRA_DC
            } else {
                get_chroma_dm_luma_mode(pic, x0, y0, w, h, TreeComp::Chroma, cu.luma_mode)
            };
            cabac_encode_intra_chroma_mode(ae, sqh, cu.chroma_mode, dm_luma);
        }

        let ctp_u = cu.cbf[COMP_U] != 0;
        let ctp_v = cu.cbf[COMP_V] != 0;
        ae.encode_bin(if ctp_u { 1 } else { 0 }, CTX_CTP_U);
        ae.encode_bin(if ctp_v { 1 } else { 0 }, CTX_CTP_V);

        let is_intra = prior_cu_mode == 1;
        if ctp_u {
            let buf = coeff_u.expect("coeff_u required when cbf[U] != 0");
            srcc_encode_block(ae, buf, cw, ch, true, is_intra);
        }
        if ctp_v {
            let buf = coeff_v.expect("coeff_v required when cbf[V] != 0");
            srcc_encode_block(ae, buf, cw, ch, true, is_intra);
        }
        return;
    }

    /* =====================================================================
     * Branch B: COMPONENT_LUMACHROMA or COMPONENT_LUMA (Table 35 lines 730+)
     * ===================================================================== */
    let skip_flag = cu.pred_mode == PredMode::Skip;
    let direct_flag = cu.pred_mode == PredMode::Direct;
    let ibc_cu_flag = cu.pred_mode == PredMode::Ibc;
    let isc_cu_flag = cu.pred_mode == PredMode::Isc;
    let intra_cu_flag = matches!(cu.pred_mode, PredMode::Intra | PredMode::Ibc | PredMode::Isc);

    let pic_ibc_en = sqh.ibc_enable_flag != 0 && ph.picture_ibc_enable_flag != 0;
    let pic_isc_en = sqh.isc_enable_flag != 0
        && (ph.picture_isc_os_enable_flag != 0 || ph.picture_isc_evs_ubvs_enable_flag != 0);

    let umve_en = sqh.umve_enable_flag != 0;
    let allow_awp =
        sqh.awp_enable_flag != 0 && (8..=64).contains(&w) && (8..=64).contains(&h);
    let awp_flag = (skip_flag || direct_flag) && allow_awp && cu.awp_flag;
    let umve_flag = (skip_flag || direct_flag) && umve_en && cu.umve_flag != 0 && !awp_flag;
    let advanced_pred_flag = umve_flag || awp_flag;
    let affine_allowed_sd =
        sqh.affine_enable_flag != 0 && !advanced_pred_flag && w >= 16 && h >= 16;
    let affine_sd_flag = (skip_flag || direct_flag) && affine_allowed_sd && cu.affine_flag;
    let affine_allowed_inter = sqh.affine_enable_flag != 0
        && !skip_flag
        && !direct_flag
        && !intra_cu_flag
        && w >= 16
        && h >= 16;
    let affine_inter_flag = affine_allowed_inter && cu.affine_flag;

    debug_assert!(
        cu.umve_flag == 0
            || ((skip_flag || direct_flag) && umve_en && !cu.awp_flag && !cu.affine_flag),
        "umve_flag violates normative Skip/Direct/UMVE exclusivity"
    );
    debug_assert!(
        !cu.awp_flag
            || ((skip_flag || direct_flag) && allow_awp && cu.umve_flag == 0 && !cu.affine_flag),
        "awp_flag violates normative AWP eligibility or exclusivity"
    );
    debug_assert!(
        !cu.affine_flag
            || (!intra_cu_flag
                && sqh.affine_enable_flag != 0
                && w >= 16
                && h >= 16
                && !advanced_pred_flag),
        "affine_flag violates normative Affine eligibility or exclusivity"
    );
    debug_assert!(
        !ibc_cu_flag
            || (pic_ibc_en
                && matches!(cu.cons_pred, ConsPred::None | ConsPred::Intra)
                && w <= 64
                && h <= 64),
        "PredMode::Ibc violates normative IBC eligibility"
    );
    debug_assert!(
        !isc_cu_flag
            || (pic_isc_en
                && matches!(cu.cons_pred, ConsPred::None | ConsPred::Intra)
                && w <= 32
                && h <= 32
                && ((cu.isc_subtype_flag == 0 && ph.picture_isc_os_enable_flag != 0)
                    || (cu.isc_subtype_flag == 1 && ph.picture_isc_evs_ubvs_enable_flag != 0))),
        "PredMode::Isc violates normative ISC OS / EVS+UBVS eligibility"
    );

    let sx = (x0 >> 2) as isize;
    let sy = (y0 >> 2) as isize;

    if ph.pic_type != PicType::I {
        if cu.cons_pred != ConsPred::Intra {
            // skip_flag (Sec 8.3.3.2.8)
            let ctx_skip = if w * h < 64 {
                3
            } else {
                let a = usize::from(
                    get_nbr_pred_mode(pic, sx - 1, sy, patch_id) == Some(PredMode::Skip as u8),
                );
                let b = usize::from(
                    get_nbr_pred_mode(pic, sx, sy - 1, patch_id) == Some(PredMode::Skip as u8),
                );
                a + b
            };
            ae.encode_bin(if skip_flag { 1 } else { 0 }, CTX_SKIP_FLAG + ctx_skip);
        }

        if skip_flag {
            encode_skip_direct_mode_flags(
                ae,
                sqh,
                umve_en,
                allow_awp,
                advanced_pred_flag,
                awp_flag,
                affine_allowed_sd,
                affine_sd_flag,
            );
        } else {
            if cu.cons_pred != ConsPred::Intra {
                // direct_flag (Sec 8.3.3.2.9)
                let ctx_dir = if w * h < 64 || w > 64 || h > 64 { 1 } else { 0 };
                ae.encode_bin(if direct_flag { 1 } else { 0 }, CTX_DIRECT_FLAG + ctx_dir);
            }
            if direct_flag {
                encode_skip_direct_mode_flags(
                    ae,
                    sqh,
                    umve_en,
                    allow_awp,
                    advanced_pred_flag,
                    awp_flag,
                    affine_allowed_sd,
                    affine_sd_flag,
                );
            } else if cu.cons_pred == ConsPred::None {
                // intra_cu_flag (Sec 8.3.3.2.10: counts ordinary Intra neighbors only)
                let ctx_intra = if w > 64 || h > 64 {
                    5
                } else {
                    let a = usize::from(
                        get_nbr_pred_mode(pic, sx - 1, sy, patch_id) == Some(PredMode::Intra as u8),
                    );
                    let b = usize::from(
                        get_nbr_pred_mode(pic, sx, sy - 1, patch_id) == Some(PredMode::Intra as u8),
                    );
                    let c = a + b;
                    if c == 0 {
                        let area = w * h;
                        if area > 256 {
                            0
                        } else if area > 64 {
                            3
                        } else {
                            4
                        }
                    } else {
                        c
                    }
                };
                ae.encode_bin(
                    if intra_cu_flag { 1 } else { 0 },
                    CTX_INTRA_CU_FLAG + ctx_intra,
                );
            }
        }
    }

    // IBC / ISC flags & BV / Ordinary String coding (Table 35 pp.68–69)
    if !skip_flag && !direct_flag {
        let ibc_allowed = pic_ibc_en
            && matches!(cu.cons_pred, ConsPred::None | ConsPred::Intra)
            && intra_cu_flag
            && w <= 64
            && h <= 64;
        let isc_allowed = pic_isc_en
            && matches!(cu.cons_pred, ConsPred::None | ConsPred::Intra)
            && intra_cu_flag
            && w <= 32
            && h <= 32;

        if ibc_allowed && isc_allowed {
            let isc_ibc_flag = ibc_cu_flag || isc_cu_flag;
            ae.encode_bin(u32::from(isc_ibc_flag), CTX_ISC_IBC_FLAG);
            if isc_ibc_flag {
                // Sec 8.3.3.2.12: ibc_cu_flag ctxIndexInc = a + b (PredMode::Ibc neighbors only)
                let a = usize::from(
                    get_nbr_pred_mode(pic, sx - 1, sy, patch_id) == Some(PredMode::Ibc as u8),
                );
                let b = usize::from(
                    get_nbr_pred_mode(pic, sx, sy - 1, patch_id) == Some(PredMode::Ibc as u8),
                );
                ae.encode_bin(u32::from(ibc_cu_flag), CTX_IBC_FLAG + a + b);
            }
        } else if !ibc_allowed && isc_allowed {
            ae.encode_bin(u32::from(isc_cu_flag), CTX_ISC_IBC_FLAG);
        } else if ibc_allowed && !isc_allowed {
            // Sec 8.3.3.2.12: ibc_cu_flag ctxIndexInc = a + b (PredMode::Ibc neighbors only)
            let a = usize::from(
                get_nbr_pred_mode(pic, sx - 1, sy, patch_id) == Some(PredMode::Ibc as u8),
            );
            let b = usize::from(
                get_nbr_pred_mode(pic, sx, sy - 1, patch_id) == Some(PredMode::Ibc as u8),
            );
            ae.encode_bin(u32::from(ibc_cu_flag), CTX_IBC_FLAG + a + b);
        }

        if ibc_cu_flag {
            if hbvp_not_empty && sqh.num_of_intra_hmvp_cand > 0 {
                debug_assert!((cu.cbvp_idx as usize) <= 6);
                encode_tu(ae, cu.cbvp_idx as usize, 6, CTX_CBVP_IDX, 5, 6);
            }
            if ph.picture_ibc_enable_flag != 0 {
                debug_assert!((cu.abvr_idx as usize) <= 1);
                encode_tu(ae, cu.abvr_idx as usize, 1, CTX_ABVR_IDX, 0, 1);
            }
            cabac_encode_bvd(ae, cu.bvd);
        }
        if isc_cu_flag {
            if ph.picture_isc_evs_ubvs_enable_flag != 0 && ph.picture_isc_os_enable_flag != 0 {
                // Table 35 p.69, Table 60 ctx 418: 0 = OS, 1 = EVS/UBVS
                ae.encode_bin(u32::from(cu.isc_subtype_flag != 0), CTX_ISC_SUBTYPE_FLAG);
            }
            if cu.isc_subtype_flag == 0 {
                let parts = isc_parts.expect("isc_parts required for ISC OS");
                cabac_encode_isc_os_cu(ae, sqh, w, h, cu.tree_comp, parts);
            } else {
                let evs = isc_evs.expect("isc_evs required for ISC EVS/UBVS");
                cabac_encode_isc_evs_ubvs_cu(ae, cu, sqh.bit_depth, evs, evs_prev_pv_buf_size);
            }
        }
    }

    // Skip / Direct / UMVE / Affine / AWP / Inter / Intra mode coding (Table 35 pp.70-73)
    if umve_flag {
        cabac_encode_umve(
            ae,
            ph.picture_umve_step_set_index,
            cu.umve_mv_idx as usize,
            cu.umve_step_idx as usize,
            cu.umve_dir_idx as usize,
        );
    } else if (skip_flag || direct_flag) && affine_sd_flag {
        cabac_encode_affine_cand_idx(ae, cu.affine_cand_idx as usize);
    } else if (skip_flag || direct_flag) && awp_flag {
        cabac_encode_awp(
            ae,
            ph.pic_type,
            w,
            h,
            cu.awp_index as usize,
            cu.awp_cand_idx[0] as usize,
            cu.awp_cand_idx[1] as usize,
        );
    } else if skip_flag || direct_flag {
        encode_cu_subtype_index(ae, sqh, ph.pic_type, cu.skip_idx as usize);
    } else if !intra_cu_flag {
        // Normal Inter / Affine AMVP CU (P_2M_2N / B_2M_2N)
        if affine_allowed_inter {
            ae.encode_bin(u32::from(affine_inter_flag), CTX_AFFINE_FLAG);
        }
        let extend_mvr_allowed =
            sqh.amvr_enable_flag != 0 && sqh.emvr_enable_flag != 0 && !affine_inter_flag;
        let extend_mvr_flag = extend_mvr_allowed && cu.extend_mvr_flag != 0;
        debug_assert!(
            cu.extend_mvr_flag == 0 || extend_mvr_allowed,
            "CuInfo::extend_mvr_flag set when EMVR is not normatively allowed"
        );
        if sqh.amvr_enable_flag != 0 {
            if extend_mvr_allowed {
                // Table 35 p.71, Table 60 ctx 115, Table 62 1-bit FL
                ae.encode_bin(u32::from(extend_mvr_flag), CTX_EXTEND_MVR);
            }
            if affine_inter_flag {
                cabac_encode_affine_amvr_idx(ae, cu.affine_amvr_idx as usize);
            } else {
                cabac_encode_amvr_idx(ae, cu.amvr_idx as usize);
            }
        }
        let (mv_exist_l0, mv_exist_l1) = if ph.pic_type == PicType::B {
            encode_inter_dir(ae, cu.inter_dir, w, h);
            (
                matches!(cu.inter_dir, InterDir::L0 | InterDir::Bi),
                matches!(cu.inter_dir, InterDir::L1 | InterDir::Bi),
            )
        } else {
            (true, false)
        };

        // SMVD (Table 35 p.71-72, Sec 7.2.6 p.144/146, Table 60 ctx 125):
        // Gate: SmvdEnableFlag && SmvdApplyFlag && !AffineFlag && (InterPredRefMode == 2) && !ExtendMvrFlag
        let smvd_allowed = sqh.smvd_enable_flag != 0
            && smvd_apply_flag(ph)
            && !affine_inter_flag
            && cu.inter_dir == InterDir::Bi
            && !extend_mvr_flag;
        let smvd_flag = smvd_allowed && cu.smvd_flag;
        debug_assert!(
            !cu.smvd_flag || smvd_allowed,
            "CuInfo::smvd_flag set when SMVD is not normatively allowed"
        );
        if smvd_allowed {
            ae.encode_bin(u32::from(smvd_flag), CTX_SMVD_FLAG);
        }

        if mv_exist_l0 {
            if !smvd_flag {
                cabac_encode_ref_idx(ae, cu.ref_idx[0] as usize, ph.num_ref_active[0]);
            } else {
                debug_assert_eq!(cu.ref_idx[0], 0);
            }
            if affine_inter_flag {
                encode_mvd_comp(ae, cu.affine_mvd[0][0][0], CTX_MVD_X);
                encode_mvd_comp(ae, cu.affine_mvd[0][0][1], CTX_MVD_Y);
                encode_mvd_comp(ae, cu.affine_mvd[0][1][0], CTX_MVD_X);
                encode_mvd_comp(ae, cu.affine_mvd[0][1][1], CTX_MVD_Y);
            } else {
                cabac_encode_mvd(ae, cu.mvd[0]);
            }
        }
        if mv_exist_l1 && !smvd_flag {
            cabac_encode_ref_idx(ae, cu.ref_idx[1] as usize, ph.num_ref_active[1]);
            if affine_inter_flag {
                encode_mvd_comp(ae, cu.affine_mvd[1][0][0], CTX_MVD_X);
                encode_mvd_comp(ae, cu.affine_mvd[1][0][1], CTX_MVD_Y);
                encode_mvd_comp(ae, cu.affine_mvd[1][1][0], CTX_MVD_X);
                encode_mvd_comp(ae, cu.affine_mvd[1][1][1], CTX_MVD_Y);
            } else {
                cabac_encode_mvd(ae, cu.mvd[1]);
            }
        } else if smvd_flag {
            debug_assert_eq!(cu.ref_idx[1], 0);
        }

        // BGC (Table 35 p.72, Table 60 ctx 150 & 151, Table 62 1-bit flags):
        // Gate: BgcEnableFlag && MvExistL0 && MvExistL1 && (width * height >= 256)
        let bgc_allowed = sqh.bgc_enable_flag != 0 && mv_exist_l0 && mv_exist_l1 && w * h >= 256;
        let bgc_flag = bgc_allowed && cu.bgc_flag != 0;
        debug_assert!(
            cu.bgc_flag == 0 || bgc_allowed,
            "CuInfo::bgc_flag set when BGC is not normatively allowed"
        );
        if bgc_allowed {
            ae.encode_bin(u32::from(bgc_flag), CTX_BGC_FLAG);
            if bgc_flag {
                debug_assert!(cu.bgc_idx <= 1);
                ae.encode_bin(u32::from(cu.bgc_idx != 0), CTX_BGC_IDX);
            }
        }
    } else if !ibc_cu_flag && !isc_cu_flag {
        // Normal Intra CU (I_2M_2N)
        cabac_encode_intra_luma_mode(ae, sqh, cu.luma_mode, cu.mpm);
        if sqh.chroma_format != 0 && cu.tree_comp == TreeComp::LumaChroma {
            cabac_encode_intra_chroma_mode(ae, sqh, cu.chroma_mode, cu.luma_mode);
        }
    }

    /* =====================================================================
     * CBF / CTP Signaling (Table 35 pp.74-76)
     * ===================================================================== */
    let mut ctp_y = cu.cbf[COMP_Y] != 0;
    let mut ctp_u = cu.tree_comp == TreeComp::LumaChroma && cu.cbf[COMP_U] != 0;
    let mut ctp_v = cu.tree_comp == TreeComp::LumaChroma && cu.cbf[COMP_V] != 0;
    let cu_ctp: u8;
    let mut sbt_active = false;

    if (!intra_cu_flag && !skip_flag) || ibc_cu_flag {
        let mut ctp_zero = cu.ctp_zero_flag != 0 || (!ctp_y && !ctp_u && !ctp_v);
        if !direct_flag && cu.tree_comp == TreeComp::LumaChroma {
            let ctx_cz = if w > 64 || h > 64 { 1 } else { 0 };
            ae.encode_bin(if ctp_zero { 1 } else { 0 }, CTX_CTP_ZERO + ctx_cz);
        } else {
            if direct_flag {
                debug_assert!(ctp_y || ctp_u || ctp_v);
            }
            ctp_zero = false;
        }

        if !ctp_zero {
            if cu.tree_comp == TreeComp::LumaChroma {
                ae.encode_bin(if ctp_u { 1 } else { 0 }, CTX_CTP_U);
                ae.encode_bin(if ctp_v { 1 } else { 0 }, CTX_CTP_V);
            }
            if ctp_u || ctp_v || cu.tree_comp != TreeComp::LumaChroma {
                ae.encode_bin(if ctp_y { 1 } else { 0 }, CTX_CTP_Y);
            } else {
                // Section 7.2.6: ctp_y[0] inferred to 1 when !CtpZeroFlag && !ctp_u && !ctp_v
                debug_assert!(ctp_y);
            }
            cu_ctp = u8::from(ctp_y) | (u8::from(ctp_u) << 1) | (u8::from(ctp_v) << 2);

            if sqh.sbt_enable_flag != 0
                && w <= 64
                && h <= 64
                && (w > 4 || h > 4)
                && ctp_y
                && !ibc_cu_flag
            {
                encode_sbt_flags(ae, sqh, cu);
                sbt_active = sbt_is_enabled(cu.sbt_info);
            }
        } else {
            ctp_y = false;
            ctp_u = false;
            ctp_v = false;
            cu_ctp = 0;
        }
    } else if !skip_flag && !isc_cu_flag {
        // Ordinary Intra CU CBF
        ae.encode_bin(if ctp_y { 1 } else { 0 }, CTX_CTP_Y);
        if cu.tree_comp == TreeComp::LumaChroma {
            ae.encode_bin(if ctp_u { 1 } else { 0 }, CTX_CTP_U);
            ae.encode_bin(if ctp_v { 1 } else { 0 }, CTX_CTP_V);
        }
        cu_ctp = u8::from(ctp_y) | (u8::from(ctp_u) << 1) | (u8::from(ctp_v) << 2);
    } else {
        debug_assert!(!isc_cu_flag || (!ctp_y && !ctp_u && !ctp_v));
        ctp_y = false;
        ctp_u = false;
        ctp_v = false;
        cu_ctp = 0;
    }

    /* =====================================================================
     * CUDQP Signaling (Table 35 lines 1542-1552)
     * ===================================================================== */
    let fixed_qp = ph.fixed_picture_qp_flag != 0 || pht.is_some_and(|p| p.fixed_patch_qp_flag != 0);
    if !fixed_qp && ph.cu_delta_qp_flag != 0 && cu_ctp != 0 {
        cabac_encode_cu_qp_delta(ae, cu.qp_delta, cudqp);
    }

    /* =====================================================================
     * SRCC Transform Blocks (Table 35 p.77 & Sec 8.3.3.2.24-25)
     * Note: IBC uses non-ordinary-intra SRCC contexts (is_intra = false).
     * ===================================================================== */
    let srcc_is_intra = cu.pred_mode == PredMode::Intra;
    if ctp_y {
        let mut tb_w = w;
        let mut tb_h = h;
        if sbt_active {
            let quad = sbt_quad(cu.sbt_info) != 0;
            let dir = sbt_dir(cu.sbt_info) != 0;
            if !dir {
                tb_w = if quad { w >> 2 } else { w >> 1 };
            } else {
                tb_h = if quad { h >> 2 } else { h >> 1 };
            }
        }
        let buf = coeff_y.expect("coeff_y required when cbf[Y] != 0");
        srcc_encode_block(ae, buf, tb_w, tb_h, false, srcc_is_intra);
    }
    if ctp_u {
        let buf = coeff_u.expect("coeff_u required when cbf[U] != 0");
        srcc_encode_block(ae, buf, cw, ch, true, srcc_is_intra);
    }
    if ctp_v {
        let buf = coeff_v.expect("coeff_v required when cbf[V] != 0");
        srcc_encode_block(ae, buf, cw, ch, true, srcc_is_intra);
    }
}

/* =========================================================================
 * Unit Tests (Coding Tree, EIPM 65 Modes, Chroma+TSCPM, MVD, RefIdx)
 * ========================================================================= */

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::Bitstream;
    use crate::hls::{sqh_init, write_patch_end};
    use crate::maec::test_util::RefMaecDecoder;
    use crate::types::{Avs3Cfg, INTRA_PCM};

    fn dec_tu(
        dec: &mut RefMaecDecoder<'_>,
        max_val: usize,
        ctx_base: usize,
        max_inc: usize,
        last_ctx: usize,
    ) -> usize {
        let mut val = 0usize;
        while val < max_val {
            let bit = if val <= last_ctx {
                dec.decode_bin(ctx_base + val.min(max_inc))
            } else {
                dec.decode_ep()
            };
            if bit == 1 {
                break;
            }
            val += 1;
        }
        val
    }

    fn dec_mvd_comp(dec: &mut RefMaecDecoder<'_>, ctx_base: usize) -> i32 {
        let abs_v = if dec.decode_bin(ctx_base) == 0 {
            0
        } else if dec.decode_bin(ctx_base + 1) == 0 {
            1
        } else if dec.decode_bin(ctx_base + 2) == 0 {
            2
        } else {
            let par = dec.decode_ep() as i32;
            let q = dec.decode_eg0_ep() as i32;
            3 + q * 2 + par
        };
        if abs_v == 0 {
            return 0;
        }
        let sgn = dec.decode_ep();
        if sgn != 0 { -abs_v } else { abs_v }
    }

    #[test]
    fn test_coding_tree_boundary_and_syntax_roundtrip() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 136;
        cfg.height = 136;
        cfg.bit_depth = 8;
        cfg.sample_precision = 8;
        cfg.tscpm_enable = true;

        let sqh = sqh_init(&cfg).expect("sqh_init");

        // Verify Table 34 boundary split rules on 136x136
        let a0 = get_allowed_splits(&sqh, PicType::I, 0, 0, 128, 128, 0, true);
        assert!(a0.allow_qt && a0.allow_no_split && !a0.is_boundary);
        let a1 = get_allowed_splits(&sqh, PicType::I, 128, 0, 128, 128, 0, true);
        assert!(a1.allow_qt && a1.allow_no_split && a1.is_boundary);
        let a2 = get_allowed_splits(&sqh, PicType::I, 128, 0, 64, 64, 1, true);
        assert!(a2.allow_bt_ver && !a2.allow_no_split && !a2.allow_qt && !a2.allow_bt_hor);
        let a3 = get_allowed_splits(&sqh, PicType::I, 128, 128, 64, 64, 1, true);
        assert!(a3.allow_qt && !a3.allow_no_split && !a3.allow_bt_ver && !a3.allow_bt_hor);

        assert!(child_size_occur4(8, 8, SplitMode::Qt));
        assert!(child_size_occur4(16, 8, SplitMode::EqtVer));
        assert!(need_cons_pred_mode(
            PicType::P,
            ConsPred::None,
            8,
            8,
            SplitMode::Qt
        ));
        assert!(need_cons_pred_mode(
            PicType::B,
            ConsPred::None,
            16,
            8,
            SplitMode::EqtVer
        ));
        assert!(!need_cons_pred_mode(
            PicType::I,
            ConsPred::None,
            8,
            8,
            SplitMode::Qt
        ));

        // Round-trip all 65 valid EIPM luma modes, chroma + TSCPM, MVD, RefIdx
        let mut bs = Bitstream::with_capacity(4096);
        bs.set_emul_prevent(true);
        let mut ae = MaecEncoder::new(PicType::I, 4096);

        let mpm = [2u8, 24u8];
        for m in 0..NUM_INTRA_MODES {
            if m as u8 == INTRA_PCM {
                continue;
            }
            cabac_encode_intra_luma_mode(&mut ae, &sqh, m as u8, mpm);
        }

        let test_luma = [12u8, 15u8];
        for &lm in &test_luma {
            for cm in 0..=8u8 {
                if lm == 12 && cm == CHROMA_VER {
                    continue;
                }
                cabac_encode_intra_chroma_mode(&mut ae, &sqh, cm, lm);
            }
        }

        for d in (-200..=200i32).step_by(7) {
            cabac_encode_mvd(&mut ae, Mv::new(d as i16, (-d * 2 + 3) as i16));
        }

        for r in 0..4usize {
            cabac_encode_ref_idx(&mut ae, r, 4);
        }

        cabac_encode_lcu_end(&mut ae, true);
        ae.finish(&mut bs);
        write_patch_end(&mut bs);

        let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::I, 254);

        for m in 0..NUM_INTRA_MODES {
            if m as u8 == INTRA_PCM {
                continue;
            }
            let b0 = dec.decode_bin(CTX_INTRA_LUMA_MODE);
            let (mode_idx, eipm_idx) = if b0 == 1 {
                (dec.decode_bin(CTX_INTRA_LUMA_MODE + 6) as usize, 0u32)
            } else {
                let mut rem = 0usize;
                for i in 0..5 {
                    rem = (rem << 1) | (dec.decode_bin(CTX_INTRA_LUMA_MODE + 1 + i) as usize);
                }
                let ei = dec.decode_bin(CTX_LUMA_EIPM) as u32;
                (rem + 2, ei)
            };
            assert_eq!(syntax_to_luma_mode(mode_idx, eipm_idx, mpm), m as u8);
        }

        for &lm in &test_luma {
            for cm in 0..=8u8 {
                if lm == 12 && cm == CHROMA_VER {
                    continue;
                }
                let mut idx = 0usize;
                while idx < 5 {
                    let inc = if idx == 0 {
                        0
                    } else if idx == 1 {
                        2
                    } else {
                        1
                    };
                    if dec.decode_bin(CTX_INTRA_CHROMA_MODE + inc) == 1 {
                        break;
                    }
                    idx += 1;
                }
                let ceipm = if idx == 1 {
                    dec_tu(&mut dec, 3, CTX_CHROMA_EIPM, 0, 0)
                } else {
                    0
                };
                assert_eq!(syntax_to_chroma_mode(idx, ceipm, lm, true), cm);
            }
        }

        for d in (-200..=200i32).step_by(7) {
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), d);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), -d * 2 + 3);
        }

        for r in 0..4usize {
            assert_eq!(dec_tu(&mut dec, 3, CTX_REF_IDX, 2, 4), r);
        }

        assert_eq!(dec.decode_term(), 1);
        assert!(dec.reader.check_patch_end());
    }

    fn dec_eg2_ep(dec: &mut RefMaecDecoder<'_>) -> u32 {
        let mut m = 0u32;
        while dec.decode_ep() == 0 {
            m += 1;
        }
        let mut suf = 0u32;
        for _ in 0..(m + 2) {
            suf = (suf << 1) | (dec.decode_ep() as u32);
        }
        (((1u32 << m) - 1) << 2) + suf
    }

    fn dec_bvd_comp(dec: &mut RefMaecDecoder<'_>, ctx_base: usize, y_zero_x: bool) -> i32 {
        let ctx0 = if y_zero_x { ctx_base + 7 } else { ctx_base };
        let abs_v: i32 = if dec.decode_bin(ctx0) == 0 {
            0
        } else if dec.decode_bin(ctx_base + 1) == 0 {
            1
        } else if dec.decode_bin(ctx_base + 2) == 0 {
            2
        } else if dec.decode_bin(ctx_base + 3) == 0 {
            3
        } else if dec.decode_bin(ctx_base + 4) == 0 {
            4
        } else if dec.decode_bin(ctx_base + 5) == 0 {
            // bin 5 == 0 -> bins 6..7 bypass FL(2)
            let b6 = dec.decode_ep();
            let b7 = dec.decode_ep();
            (5 + ((b6 << 1) | b7)) as i32
        } else if dec.decode_bin(ctx_base + 6) == 0 {
            // bin 5 == 1, bin 6 == 0 (ctx+6) -> bins 7..9 bypass FL(3)
            let b7 = dec.decode_ep();
            let b8 = dec.decode_ep();
            let b9 = dec.decode_ep();
            (9 + ((b7 << 2) | (b8 << 1) | b9)) as i32
        } else {
            // bin 6 == 1 (ctx+6) -> bin 7 parity bypass + EG2 bypass
            let par = dec.decode_ep() as u32;
            let q = dec_eg2_ep(dec);
            (17 + (q << 1) + par) as i32
        };
        if abs_v == 0 {
            return 0;
        }
        let sgn = dec.decode_ep();
        if sgn != 0 { -abs_v } else { abs_v }
    }

    fn dec_umve(dec: &mut RefMaecDecoder<'_>, step_set: u8) -> (usize, usize, usize) {
        let mv_idx = dec_tu(dec, 1, CTX_UMVE_MV, 0, 0);
        let step_idx = if step_set == 0 {
            dec_tu(dec, 4, CTX_UMVE_STEP, 0, 0)
        } else {
            // Table 72: bin0 ctx 70, bins >= 1 bypass
            let b0 = dec.decode_bin(CTX_UMVE_STEP);
            if b0 == 0 {
                let b1 = dec.decode_ep();
                let b2 = dec.decode_ep();
                match (b1, b2) {
                    (0, 0) => 0,
                    (0, 1) => 1,
                    (1, 1) => 2,
                    (1, 0) => 3,
                    _ => unreachable!(),
                }
            } else if dec.decode_ep() == 0 {
                4
            } else if dec.decode_ep() == 0 {
                5
            } else if dec.decode_ep() == 0 {
                6
            } else {
                7
            }
        };
        let d0 = dec.decode_bin(CTX_UMVE_DIR) as usize;
        let d1 = dec.decode_bin(CTX_UMVE_DIR + 1) as usize;
        (mv_idx, step_idx, (d0 << 1) | d1)
    }

    #[test]
    fn test_m5_amvr_umve_bvd_roundtrip() {
        // 1. Verify Table 58 k=2 Exp-Golomb exact bit strings via raw bypass roundtrip
        let eg2_expected: &[(u32, &[u8])] = &[
            (0, &[1, 0, 0]),
            (1, &[1, 0, 1]),
            (2, &[1, 1, 0]),
            (3, &[1, 1, 1]),
            (4, &[0, 1, 0, 0, 0]),
            (11, &[0, 1, 1, 1, 1]),
            (12, &[0, 0, 1, 0, 0, 0, 0]),
            (27, &[0, 0, 1, 1, 1, 1, 1]),
            (28, &[0, 0, 0, 1, 0, 0, 0, 0, 0]),
        ];
        {
            let mut bs = Bitstream::with_capacity(512);
            bs.set_emul_prevent(true);
            let mut ae = MaecEncoder::new(PicType::I, 512);
            for &(v, _) in eg2_expected {
                encode_eg2_ep(&mut ae, v);
            }
            cabac_encode_lcu_end(&mut ae, true);
            ae.finish(&mut bs);
            write_patch_end(&mut bs);

            let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::I, 254);
            for &(v, bits) in eg2_expected {
                let mut got = Vec::with_capacity(bits.len());
                for _ in 0..bits.len() {
                    got.push(dec.decode_ep());
                }
                assert_eq!(got.as_slice(), bits, "EG2 bitstring mismatch for {v}");
            }
            assert_eq!(dec.decode_term(), 1);
            assert!(dec.reader.check_patch_end());
        }

        // 2. Round-trip AMVR (0..=4), UMVE (step_set=0 & 1), CBVP (0..=6), ABVR (0..=1), and BVD
        let mut bs = Bitstream::with_capacity(8192);
        bs.set_emul_prevent(true);
        let mut ae = MaecEncoder::new(PicType::B, 8192);

        for amvr in 0..=4usize {
            cabac_encode_amvr_idx(&mut ae, amvr);
        }
        for mv_idx in 0..=1usize {
            for step_idx in 0..=4usize {
                for dir_idx in 0..=3usize {
                    cabac_encode_umve(&mut ae, 0, mv_idx, step_idx, dir_idx);
                }
            }
        }
        for mv_idx in 0..=1usize {
            for step_idx in 0..=7usize {
                for dir_idx in 0..=3usize {
                    cabac_encode_umve(&mut ae, 1, mv_idx, step_idx, dir_idx);
                }
            }
        }
        for cbvp in 0..=6usize {
            encode_tu(&mut ae, cbvp, 6, CTX_CBVP_IDX, 5, 6);
        }
        for abvr in 0..=1usize {
            encode_tu(&mut ae, abvr, 1, CTX_ABVR_IDX, 0, 1);
        }

        let mut bvd_cases: Vec<Mv> = Vec::new();
        // Cover 0, 1..=4, 5..=8, 9..=16, 17..=300, +/- and bvd.x == 0 special context
        let vals: Vec<i32> = (0..=40)
            .chain((45..=300).step_by(17))
            .chain([511, 512, 1023, 1024])
            .collect();
        for &v in &vals {
            bvd_cases.push(Mv::new(0, v as i16));
            bvd_cases.push(Mv::new(0, -v as i16));
            bvd_cases.push(Mv::new(v as i16, 0));
            bvd_cases.push(Mv::new(-v as i16, 0));
            bvd_cases.push(Mv::new(v as i16, (-v - 3) as i16));
            bvd_cases.push(Mv::new((-v - 1) as i16, (v + 2) as i16));
        }
        for &bv in &bvd_cases {
            cabac_encode_bvd(&mut ae, bv);
        }

        cabac_encode_lcu_end(&mut ae, true);
        ae.finish(&mut bs);
        write_patch_end(&mut bs);

        let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::B, 254);

        for amvr in 0..=4usize {
            assert_eq!(dec_tu(&mut dec, 4, CTX_AMVR_IDX, 3, 4), amvr);
        }
        for mv_idx in 0..=1usize {
            for step_idx in 0..=4usize {
                for dir_idx in 0..=3usize {
                    assert_eq!(dec_umve(&mut dec, 0), (mv_idx, step_idx, dir_idx));
                }
            }
        }
        for mv_idx in 0..=1usize {
            for step_idx in 0..=7usize {
                for dir_idx in 0..=3usize {
                    assert_eq!(dec_umve(&mut dec, 1), (mv_idx, step_idx, dir_idx));
                }
            }
        }
        for cbvp in 0..=6usize {
            assert_eq!(dec_tu(&mut dec, 6, CTX_CBVP_IDX, 5, 6), cbvp);
        }
        for abvr in 0..=1usize {
            assert_eq!(dec_tu(&mut dec, 1, CTX_ABVR_IDX, 0, 1), abvr);
        }
        for &bv in &bvd_cases {
            let dx = dec_bvd_comp(&mut dec, CTX_BV_X, false);
            let dy = dec_bvd_comp(&mut dec, CTX_BV_Y, dx == 0);
            assert_eq!((dx, dy), (bv.x as i32, bv.y as i32));
        }

        assert_eq!(dec.decode_term(), 1);
        assert!(dec.reader.check_patch_end());
    }

    #[test]
    fn test_m5_cabac_encode_cu_ibc_amvr_umve_roundtrip() {
        use crate::hls::pic_hdr_init;

        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.amvr_enable = true;
        cfg.umve_enable = true;
        cfg.umve_step_set = 1;
        cfg.ibc_enable = true;
        cfg.num_intra_hmvp_cand = 12;
        cfg.sbt_enable = true;
        cfg.num_hmvp_cand = 8;
        let sqh = sqh_init(&cfg).expect("sqh_init");

        // --- I-picture IBC + TreeComp::Chroma PriorCuMode == 2 ---
        let mut ph_i = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 32);
        ph_i.fixed_picture_qp_flag = 1;
        let mut pic_i = Avs3Pic::new(128, 128, 128, 8, true);
        let mut bs_i = Bitstream::with_capacity(4096);
        bs_i.set_emul_prevent(true);
        let mut ae_i = MaecEncoder::new(PicType::I, 4096);

        // CU 1: IBC at (16,0) 16x16, hbvp_not_empty=false, ctp_zero=1
        let cu1 = CuInfo {
            x: 16,
            y: 0,
            w: 16,
            h: 16,
            tree_comp: TreeComp::LumaChroma,
            cons_pred: ConsPred::None,
            pred_mode: PredMode::Ibc,
            abvr_idx: 0,
            bvd: Mv::new(-4, 0),
            ctp_zero_flag: 1,
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae_i, &sqh, &ph_i, None, Some(&pic_i), 0, &cu1, None, None, None, None, false,
        );
        // Mark (16..32, 0..16) as coded IBC in pic_i
        for sy in 0..4 {
            for sx in 4..8 {
                let idx = sy * pic_i.scu_w + sx;
                pic_i.scu_hot[idx].set_coded(true);
                pic_i.scu_hot[idx].set_pred_mode(PredMode::Ibc as u8);
                pic_i.scu_hot[idx].intra_mode = INTRA_VER; // Should be ignored for PriorCuMode==2!
            }
        }

        // CU 2: IBC at (32,0) 8x8 next to left IBC neighbor, hbvp_not_empty=true, cbf_y=1 only
        // (ctp_y inferred=1, sbt MUST be skipped despite sbt_enable_flag==1, SRCC uses is_intra=false)
        let cu2 = CuInfo {
            x: 32,
            y: 0,
            w: 8,
            h: 8,
            tree_comp: TreeComp::LumaChroma,
            cons_pred: ConsPred::None,
            pred_mode: PredMode::Ibc,
            cbvp_idx: 5,
            abvr_idx: 1,
            bvd: Mv::new(0, -19),
            cbf: [1, 0, 0],
            sbt_info: sbt_info_pack(0, 0, 0), // MUST NOT be encoded for IBC!
            ..CuInfo::default()
        };
        let mut coeff_y = [0i16; 64];
        coeff_y[0] = 3;
        cabac_encode_cu(
            &mut ae_i,
            &sqh,
            &ph_i,
            None,
            Some(&pic_i),
            0,
            &cu2,
            Some(&coeff_y),
            None,
            None,
            None,
            true,
        );

        // CU 3: TreeComp::Chroma at (16,0) 8x8 over IBC bottom-right -> PriorCuMode == 2 -> dm_luma=INTRA_DC
        let cu3 = CuInfo {
            x: 16,
            y: 0,
            w: 8,
            h: 8,
            tree_comp: TreeComp::Chroma,
            chroma_mode: CHROMA_HOR, // valid when dm_luma == INTRA_DC (redundant is CHROMA_DC)
            cbf: [0, 0, 0],
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae_i, &sqh, &ph_i, None, Some(&pic_i), 0, &cu3, None, None, None, None, true,
        );

        cabac_encode_lcu_end(&mut ae_i, true);
        ae_i.finish(&mut bs_i);
        write_patch_end(&mut bs_i);

        let mut dec_i = RefMaecDecoder::new(bs_i.as_slice(), PicType::I, 254);
        // Decode CU 1: ibc_cu_flag (ctx 105+0) = 1, no cbvp_idx, abvr_idx=0, bvd=(-4,0), ctp_zero=1
        assert_eq!(dec_i.decode_bin(CTX_IBC_FLAG), 1);
        assert_eq!(dec_tu(&mut dec_i, 1, CTX_ABVR_IDX, 0, 1), 0);
        let dx1 = dec_bvd_comp(&mut dec_i, CTX_BV_X, false);
        let dy1 = dec_bvd_comp(&mut dec_i, CTX_BV_Y, dx1 == 0);
        assert_eq!((dx1, dy1), (-4, 0));
        assert_eq!(dec_i.decode_bin(CTX_CTP_ZERO), 1);

        // Decode CU 2: ibc_cu_flag (left IBC -> ctx 105+1) = 1, cbvp=5, abvr=1, bvd=(0,-19),
        // ctp_zero=0, ctp_u=0, ctp_v=0 (ctp_y inferred=1, NO sbt!), SRCC (0,0)=3
        assert_eq!(dec_i.decode_bin(CTX_IBC_FLAG + 1), 1);
        assert_eq!(dec_tu(&mut dec_i, 6, CTX_CBVP_IDX, 5, 6), 5);
        assert_eq!(dec_tu(&mut dec_i, 1, CTX_ABVR_IDX, 0, 1), 1);
        let dx2 = dec_bvd_comp(&mut dec_i, CTX_BV_X, false);
        let dy2 = dec_bvd_comp(&mut dec_i, CTX_BV_Y, dx2 == 0);
        assert_eq!((dx2, dy2), (0, -19));
        assert_eq!(dec_i.decode_bin(CTX_CTP_ZERO), 0);
        assert_eq!(dec_i.decode_bin(CTX_CTP_U), 0);
        assert_eq!(dec_i.decode_bin(CTX_CTP_V), 0);
        // SRCC block 8x8 with single DC coeff = 3: scan_region_x=0 (ctx 177+3), scan_region_y=0 (ctx 205+3)
        assert_eq!(dec_i.decode_bin(crate::maec::CTX_SCAN_REGION_X + 3), 0);
        assert_eq!(dec_i.decode_bin(crate::maec::CTX_SCAN_REGION_Y + 3), 0);
        // sig_flag skipped (PosX==0 && PosY==0), gt1=1 (ctx 293), gt2=1 (ctx 293), rem=0 -> eg0(0)="1", sign=0
        assert_eq!(dec_i.decode_bin(crate::maec::CTX_COEFF_GTX), 1);
        assert_eq!(dec_i.decode_bin(crate::maec::CTX_COEFF_GTX), 1);
        assert_eq!(dec_i.decode_eg0_ep(), 0);
        assert_eq!(dec_i.decode_ep(), 0);

        // Decode CU 3: TreeComp::Chroma with PriorCuMode==2 -> dm_luma=INTRA_DC, CHROMA_HOR -> idx 1 (TU maxVal=4)
        let mut cidx = 0usize;
        while cidx < 4 {
            let inc = if cidx == 0 { 0 } else { 1 };
            if dec_i.decode_bin(CTX_INTRA_CHROMA_MODE + inc) == 1 {
                break;
            }
            cidx += 1;
        }
        assert_eq!(syntax_to_chroma_mode(cidx, 0, INTRA_DC, false), CHROMA_HOR);
        assert_eq!(dec_i.decode_bin(CTX_CTP_U), 0);
        assert_eq!(dec_i.decode_bin(CTX_CTP_V), 0);

        assert_eq!(dec_i.decode_term(), 1);
        assert!(dec_i.reader.check_patch_end());

        // --- B-picture UMVE Skip, Non-UMVE Skip, AMVR Inter, and IBC (TreeComp::Luma) ---
        let mut ph_b = pic_hdr_init(&sqh, &cfg, PicType::B, 1, 1, 32);
        ph_b.fixed_picture_qp_flag = 1;
        ph_b.num_ref_active = [2, 2];
        let mut pic_b = Avs3Pic::new(128, 128, 128, 8, true);
        // Place coded IBC neighbor at (0..16, 0..16)
        for sy in 0..4 {
            for sx in 0..4 {
                let idx = sy * pic_b.scu_w + sx;
                pic_b.scu_hot[idx].set_coded(true);
                pic_b.scu_hot[idx].set_pred_mode(PredMode::Ibc as u8);
            }
        }
        let mut bs_b = Bitstream::with_capacity(4096);
        bs_b.set_emul_prevent(true);
        let mut ae_b = MaecEncoder::new(PicType::B, 4096);

        // B-CU 1: Skip + UMVE (step_set=1)
        let bcu1 = CuInfo {
            x: 16,
            y: 0,
            w: 16,
            h: 16,
            pred_mode: PredMode::Skip,
            umve_flag: 1,
            umve_mv_idx: 1,
            umve_step_idx: 2,
            umve_dir_idx: 3,
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae_b, &sqh, &ph_b, None, Some(&pic_b), 0, &bcu1, None, None, None, None, false,
        );

        // B-CU 2: Skip + non-UMVE
        let bcu2 = CuInfo {
            x: 32,
            y: 0,
            w: 16,
            h: 16,
            pred_mode: PredMode::Skip,
            umve_flag: 0,
            skip_idx: 5,
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae_b, &sqh, &ph_b, None, Some(&pic_b), 0, &bcu2, None, None, None, None, false,
        );

        // B-CU 3: Inter + AMVR=3 + Bi + MVD + ctp_zero=1
        let bcu3 = CuInfo {
            x: 48,
            y: 0,
            w: 16,
            h: 16,
            pred_mode: PredMode::Inter,
            amvr_idx: 3,
            inter_dir: InterDir::Bi,
            ref_idx: [1, 0],
            mvd: [Mv::new(2, -3), Mv::new(0, 5)],
            ctp_zero_flag: 1,
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae_b, &sqh, &ph_b, None, Some(&pic_b), 0, &bcu3, None, None, None, None, false,
        );

        // B-CU 4: IBC at (16, 0) TreeComp::Luma next to left IBC neighbor (tests ordinary-Intra-only intra_cu_flag ctx + ibc nbr + Luma CBF)
        let bcu4 = CuInfo {
            x: 16,
            y: 0,
            w: 8,
            h: 4,
            tree_comp: TreeComp::Luma,
            cons_pred: ConsPred::None,
            pred_mode: PredMode::Ibc,
            cbvp_idx: 2,
            abvr_idx: 0,
            bvd: Mv::new(-2, 1),
            cbf: [0, 0, 0],
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae_b, &sqh, &ph_b, None, Some(&pic_b), 0, &bcu4, None, None, None, None, true,
        );

        // B-CU 5: Direct + UMVE (step_set=1) with cbf_y=1 only (no ctp_zero_flag, ctp_y inferred=1)
        let bcu5 = CuInfo {
            x: 64,
            y: 0,
            w: 16,
            h: 16,
            pred_mode: PredMode::Direct,
            umve_flag: 1,
            umve_mv_idx: 0,
            umve_step_idx: 6,
            umve_dir_idx: 1,
            cbf: [1, 0, 0],
            ..CuInfo::default()
        };
        let mut coeff_y5 = [0i16; 256];
        coeff_y5[0] = -1;
        cabac_encode_cu(
            &mut ae_b,
            &sqh,
            &ph_b,
            None,
            Some(&pic_b),
            0,
            &bcu5,
            Some(&coeff_y5),
            None,
            None,
            None,
            true,
        );

        cabac_encode_lcu_end(&mut ae_b, true);
        ae_b.finish(&mut bs_b);
        write_patch_end(&mut bs_b);

        let mut dec_b = RefMaecDecoder::new(bs_b.as_slice(), PicType::B, 254);
        // B-CU 1: skip=1 (ctx 42+0), adv_pred=1 (ctx 46), umve(1,2,3)
        assert_eq!(dec_b.decode_bin(CTX_SKIP_FLAG), 1);
        assert_eq!(dec_b.decode_bin(CTX_ADV_PRED), 1);
        assert_eq!(dec_umve(&mut dec_b, 1), (1, 2, 3));

        // B-CU 2: skip=1 (ctx 42+0), adv_pred=0 (ctx 46), cu_subtype_index=5 (maxVal = 3+8=11)
        assert_eq!(dec_b.decode_bin(CTX_SKIP_FLAG), 1);
        assert_eq!(dec_b.decode_bin(CTX_ADV_PRED), 0);
        assert_eq!(dec_tu(&mut dec_b, 11, CTX_CU_SUBTYPE, 10, 11), 5);

        // B-CU 3: skip=0, direct=0, intra=0 (area=256 -> ctx 56+3), amvr=3, dir=Bi (1), ref0=1, mvd0, ref1=0, mvd1, ctp_zero=1
        assert_eq!(dec_b.decode_bin(CTX_SKIP_FLAG), 0);
        assert_eq!(dec_b.decode_bin(CTX_DIRECT_FLAG), 0);
        assert_eq!(dec_b.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
        assert_eq!(dec_tu(&mut dec_b, 4, CTX_AMVR_IDX, 3, 4), 3);
        assert_eq!(dec_b.decode_bin(CTX_INTER_DIR), 1);
        assert_eq!(dec_tu(&mut dec_b, 1, CTX_REF_IDX, 2, 2), 1);
        assert_eq!(dec_mvd_comp(&mut dec_b, CTX_MVD_X), 2);
        assert_eq!(dec_mvd_comp(&mut dec_b, CTX_MVD_Y), -3);
        assert_eq!(dec_tu(&mut dec_b, 1, CTX_REF_IDX, 2, 2), 0);
        assert_eq!(dec_mvd_comp(&mut dec_b, CTX_MVD_X), 0);
        assert_eq!(dec_mvd_comp(&mut dec_b, CTX_MVD_Y), 5);
        assert_eq!(dec_b.decode_bin(CTX_CTP_ZERO), 1);

        // B-CU 4: area=32<64 -> skip=0 (ctx 42+3), direct=0 (ctx 49+1),
        // intra=1 (left IBC does NOT increment intra_cu_flag ctx, area<=64 => ctx 56+4),
        // ibc=1 (left IBC => ctx 105+1),
        // cbvp=2, abvr=0, bvd=(-2,1), TreeComp::Luma -> NO ctp_zero, ctp_y=0
        assert_eq!(dec_b.decode_bin(CTX_SKIP_FLAG + 3), 0);
        assert_eq!(dec_b.decode_bin(CTX_DIRECT_FLAG + 1), 0);
        assert_eq!(dec_b.decode_bin(CTX_INTRA_CU_FLAG + 4), 1);
        assert_eq!(dec_b.decode_bin(CTX_IBC_FLAG + 1), 1);
        assert_eq!(dec_tu(&mut dec_b, 6, CTX_CBVP_IDX, 5, 6), 2);
        assert_eq!(dec_tu(&mut dec_b, 1, CTX_ABVR_IDX, 0, 1), 0);
        assert_eq!(dec_bvd_comp(&mut dec_b, CTX_BV_X, false), -2);
        assert_eq!(dec_bvd_comp(&mut dec_b, CTX_BV_Y, false), 1);
        assert_eq!(dec_b.decode_bin(CTX_CTP_Y), 0);

        // B-CU 5: skip=0, direct=1, adv_pred=1, umve(0,6,1), NO ctp_zero, ctp_u=0, ctp_v=0,
        // ctp_y inferred=1, sbt_cu_flag=0 (area=256 >= 256 -> ctx 171+0), SRCC 16x16 DC=-1
        assert_eq!(dec_b.decode_bin(CTX_SKIP_FLAG), 0);
        assert_eq!(dec_b.decode_bin(CTX_DIRECT_FLAG), 1);
        assert_eq!(dec_b.decode_bin(CTX_ADV_PRED), 1);
        assert_eq!(dec_umve(&mut dec_b, 1), (0, 6, 1));
        assert_eq!(dec_b.decode_bin(CTX_CTP_U), 0);
        assert_eq!(dec_b.decode_bin(CTX_CTP_V), 0);
        assert_eq!(dec_b.decode_bin(CTX_SBT_CU), 0);
        // 16x16 luma SRCC: log2(16)=4 -> PREFIX_CTX[4]=6; sr_x=0, sr_y=0, gt1=0, sign=1
        assert_eq!(dec_b.decode_bin(crate::maec::CTX_SCAN_REGION_X + 6), 0);
        assert_eq!(dec_b.decode_bin(crate::maec::CTX_SCAN_REGION_Y + 6), 0);
        assert_eq!(dec_b.decode_bin(crate::maec::CTX_COEFF_GTX), 0);
        assert_eq!(dec_b.decode_ep(), 1);

        assert_eq!(dec_b.decode_term(), 1);
        assert!(dec_b.reader.check_patch_end());
    }

    #[test]
    fn test_m7_smvd_apply_and_amvr_roundtrip() {
        use crate::hls::pic_hdr_init;

        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.amvr_enable = true;
        cfg.smvd_enable = true;
        cfg.num_hmvp_cand = 8;
        let sqh = sqh_init(&cfg).expect("sqh_init");
        assert_eq!(sqh.smvd_enable_flag, 1);

        // Symmetric B-frame: cur POI=2, L0[0]=0, L1[0]=4 -> (2-0) == (4-2) -> SmvdApplyFlag=1
        let mut ph_sym = pic_hdr_init(&sqh, &cfg, PicType::B, 2, 2, 28);
        ph_sym.fixed_picture_qp_flag = 1;
        ph_sym.num_ref_active = [2, 2];
        ph_sym.rpl[0].num_ref_pic = 2;
        ph_sym.rpl[0].ref_poi[0] = 0;
        ph_sym.rpl[0].ref_poi[1] = 4;
        ph_sym.rpl[1].num_ref_pic = 2;
        ph_sym.rpl[1].ref_poi[0] = 4;
        ph_sym.rpl[1].ref_poi[1] = 0;
        assert!(smvd_apply_flag(&ph_sym));

        // Asymmetric B-frame: cur POI=1, L0[0]=0, L1[0]=4 -> (1-0) != (4-1) -> SmvdApplyFlag=0
        let mut ph_asym = ph_sym.clone();
        ph_asym.poi = 1;
        assert!(!smvd_apply_flag(&ph_asym));

        // P-frame -> SmvdApplyFlag=0
        let mut ph_p = ph_sym.clone();
        ph_p.pic_type = PicType::P;
        assert!(!smvd_apply_flag(&ph_p));

        let mut bs = Bitstream::with_capacity(4096);
        bs.set_emul_prevent(true);
        let mut ae = MaecEncoder::new(PicType::B, 4096);

        // CU 1: Symmetric B-pic, Bi, smvd_flag = true + AMVR = 2 (omits ref_idx_l0 AND all of L1)
        let cu1 = CuInfo {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
            pred_mode: PredMode::Inter,
            amvr_idx: 2,
            inter_dir: InterDir::Bi,
            smvd_flag: true,
            ref_idx: [0, 0],
            mvd: [Mv::new(7, -11), Mv::new(-7, 11)],
            ctp_zero_flag: 1,
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae, &sqh, &ph_sym, None, None, 0, &cu1, None, None, None, None, false,
        );

        // CU 2: Symmetric B-pic, Bi, smvd_flag = false + AMVR = 4 (codes smvd_flag=0, ref0, mvd0, ref1, mvd1)
        let cu2 = CuInfo {
            x: 16,
            y: 0,
            w: 16,
            h: 16,
            pred_mode: PredMode::Inter,
            amvr_idx: 4,
            inter_dir: InterDir::Bi,
            smvd_flag: false,
            ref_idx: [1, 1],
            mvd: [Mv::new(-3, 4), Mv::new(5, -2)],
            ctp_zero_flag: 1,
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae, &sqh, &ph_sym, None, None, 0, &cu2, None, None, None, None, false,
        );

        // CU 3: Symmetric B-pic, L0-only (InterPredRefMode == 0 -> smvd_flag NOT coded!)
        let cu3 = CuInfo {
            x: 32,
            y: 0,
            w: 16,
            h: 16,
            pred_mode: PredMode::Inter,
            amvr_idx: 0,
            inter_dir: InterDir::L0,
            smvd_flag: false,
            ref_idx: [1, -1],
            mvd: [Mv::new(1, 2), Mv::ZERO],
            ctp_zero_flag: 1,
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae, &sqh, &ph_sym, None, None, 0, &cu3, None, None, None, None, false,
        );

        // CU 4: Asymmetric B-pic, Bi (SmvdApplyFlag == 0 -> smvd_flag NOT coded!)
        let cu4 = CuInfo {
            x: 48,
            y: 0,
            w: 16,
            h: 16,
            pred_mode: PredMode::Inter,
            amvr_idx: 1,
            inter_dir: InterDir::Bi,
            smvd_flag: false,
            ref_idx: [0, 1],
            mvd: [Mv::new(2, 0), Mv::new(-4, 3)],
            ctp_zero_flag: 1,
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae, &sqh, &ph_asym, None, None, 0, &cu4, None, None, None, None, false,
        );

        cabac_encode_lcu_end(&mut ae, true);
        ae.finish(&mut bs);
        write_patch_end(&mut bs);

        let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::B, 254);

        // Decode CU 1: skip=0, direct=0, intra=0 (area=256 -> ctx 56+3), amvr=2, dir=Bi(1),
        // smvd_flag=1 (ctx 125), NO ref_idx_l0, mvd0=(7,-11), NO L1, ctp_zero=1
        assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
        assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
        assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
        assert_eq!(dec_tu(&mut dec, 4, CTX_AMVR_IDX, 3, 4), 2);
        assert_eq!(dec.decode_bin(CTX_INTER_DIR), 1);
        assert_eq!(dec.decode_bin(CTX_SMVD_FLAG), 1);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 7);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), -11);
        assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

        // Decode CU 2: smvd_flag=0, ref0=1, mvd0=(-3,4), ref1=1, mvd1=(5,-2), ctp_zero=1
        assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
        assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
        assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
        assert_eq!(dec_tu(&mut dec, 4, CTX_AMVR_IDX, 3, 4), 4);
        assert_eq!(dec.decode_bin(CTX_INTER_DIR), 1);
        assert_eq!(dec.decode_bin(CTX_SMVD_FLAG), 0);
        assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 1);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), -3);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 4);
        assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 1);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 5);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), -2);
        assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

        // Decode CU 3: L0 (0,0), NO smvd_flag, ref0=1, mvd0=(1,2), ctp_zero=1
        assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
        assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
        assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
        assert_eq!(dec_tu(&mut dec, 4, CTX_AMVR_IDX, 3, 4), 0);
        assert_eq!(dec.decode_bin(CTX_INTER_DIR), 0);
        assert_eq!(dec.decode_bin(CTX_INTER_DIR + 1), 0);
        assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 1);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 1);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 2);
        assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

        // Decode CU 4: Bi(1), NO smvd_flag (SmvdApplyFlag==0), ref0=0, mvd0=(2,0), ref1=1, mvd1=(-4,3), ctp_zero=1
        assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
        assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
        assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
        assert_eq!(dec_tu(&mut dec, 4, CTX_AMVR_IDX, 3, 4), 1);
        assert_eq!(dec.decode_bin(CTX_INTER_DIR), 1);
        assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 0);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 2);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 0);
        assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 1);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), -4);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 3);
        assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

        assert_eq!(dec.decode_term(), 1);
        assert!(dec.reader.check_patch_end());
    }

    #[test]
    fn test_m7_wave2_lcu_loop_filter_flags_roundtrip() {
        use crate::hls::pic_hdr_init;

        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 256;
        cfg.esao_enable = true;
        cfg.alf_enable = true;
        cfg.ealf_enable = true;
        let sqh = sqh_init(&cfg).expect("sqh_init");
        assert_eq!(sqh.esao_enable_flag, 1);
        assert_eq!(sqh.alf_enable_flag, 1);
        assert_eq!(sqh.ealf_enable_flag, 1);

        let mut ph = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 1, 28);
        // 4 LCUs (2x2):
        // ESAO: Y enabled + lcu_ctrl + 2 sets; U enabled + no lcu_ctrl (0 bins); V enabled + lcu_ctrl + 1 set
        ph.esao.pic_enable = [true, true, true];
        ph.esao.lcu_ctrl = [true, false, true];
        ph.esao.set_num = [2, 1, 1];
        ph.esao.lcu_enable[0] = vec![0, 1, 1, 0];
        ph.esao.lcu_set_idx[0] = vec![0, 0, 1, 0];
        ph.esao.lcu_enable[2] = vec![1, 0, 1, 1];
        // ALF: Y & V enabled, U disabled
        ph.alf.pic_enable = [true, false, true];
        ph.alf.lcu_enable[0] = vec![1, 0, 1, 1];
        ph.alf.lcu_enable[2] = vec![0, 1, 0, 1];

        let mut bs = Bitstream::with_capacity(2048);
        bs.set_emul_prevent(true);
        let mut ae = MaecEncoder::new(PicType::P, 2048);

        for lcu_idx in 0..4 {
            cabac_encode_lcu_loop_filter_flags(&mut ae, &sqh, &ph, lcu_idx);
        }

        // Disabled SQH emits zero bins
        let mut sqh_off = sqh.clone();
        sqh_off.esao_enable_flag = 0;
        sqh_off.alf_enable_flag = 0;
        let bits_before = ae.bits_q8();
        cabac_encode_lcu_loop_filter_flags(&mut ae, &sqh_off, &ph, 0);
        assert_eq!(ae.bits_q8(), bits_before);

        cabac_encode_lcu_end(&mut ae, true);
        ae.finish(&mut bs);
        write_patch_end(&mut bs);

        let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::P, 254);
        for lcu_idx in 0..4 {
            // ESAO Y (lcu_ctrl=true, set_num=2)
            let ey = dec.decode_bin(CTX_ESAO_LCU_ENABLE);
            assert_eq!(ey, ph.esao.lcu_enable[0][lcu_idx]);
            if ey != 0 {
                // TU maxVal=1 bypass: "1" -> 0, "0" -> 1
                let set_idx = if dec.decode_ep() == 1 { 0u8 } else { 1u8 };
                assert_eq!(set_idx, ph.esao.lcu_set_idx[0][lcu_idx]);
            }
            // ESAO U: lcu_ctrl=false -> no bins
            // ESAO V (lcu_ctrl=true, set_num=1 -> no set_idx)
            let ev = dec.decode_bin(CTX_ESAO_LCU_ENABLE);
            assert_eq!(ev, ph.esao.lcu_enable[2][lcu_idx]);

            // ALF Y & V (U disabled)
            assert_eq!(dec.decode_bin(CTX_ALF_LCU_ENABLE), ph.alf.lcu_enable[0][lcu_idx]);
            assert_eq!(dec.decode_bin(CTX_ALF_LCU_ENABLE), ph.alf.lcu_enable[2][lcu_idx]);
        }

        assert_eq!(dec.decode_term(), 1);
        assert!(dec.reader.check_patch_end());
    }

    fn dec_awp_index(dec: &mut RefMaecDecoder<'_>, pic_type: PicType, w: usize, h: usize) -> usize {
        let max_val = awp_index_max_val(pic_type, w, h);
        let mut ceil_log2 = 0u32;
        while (1usize << ceil_log2) < max_val {
            ceil_log2 += 1;
        }
        let stage = ceil_log2 - 1;
        let num0 = 1usize << stage;
        let thd = (num0 << 1) - max_val;
        let mut v = 0usize;
        for _ in 0..stage {
            v = (v << 1) | (dec.decode_ep() as usize);
        }
        if v < thd {
            v
        } else {
            let b = dec.decode_ep() as usize;
            ((v << 1) | b) - thd
        }
    }

    fn dec_awp(
        dec: &mut RefMaecDecoder<'_>,
        pic_type: PicType,
        w: usize,
        h: usize,
    ) -> (usize, usize, usize) {
        if pic_type == PicType::B {
            assert_eq!(dec.decode_bin(CTX_AWP_MVR_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_AWP_MVR_FLAG), 0);
        }
        let awp_idx = dec_awp_index(dec, pic_type, w, h);
        let cand0 = dec_tu(dec, 4, CTX_AWP_CAND0, 0, 0);
        let raw_cand1 = dec_tu(dec, 3, CTX_AWP_CAND1 + 1, 0, 0);
        let cand1 = if raw_cand1 >= cand0 {
            raw_cand1 + 1
        } else {
            raw_cand1
        };
        (awp_idx, cand0, cand1)
    }

    #[test]
    fn test_m7_wave3_awp_and_affine_roundtrip() {
        use crate::hls::pic_hdr_init;

        // 1. Exhaustive round-trip of awp_index (all 16 P-pic shapes + all 56 B-pic indices),
        //    all 20 distinct (cand0, cand1) pairs, affine_amvr_index (0..=2), cu_affine_cand_index (0..=4)
        {
            let mut bs = Bitstream::with_capacity(8192);
            bs.set_emul_prevent(true);
            let mut ae = MaecEncoder::new(PicType::B, 8192);

            let sizes = [8usize, 16, 32, 64];
            for &w in &sizes {
                for &h in &sizes {
                    let mv = awp_index_max_val(PicType::P, w, h);
                    for idx in 0..mv {
                        cabac_encode_awp_index(&mut ae, PicType::P, w, h, idx);
                    }
                }
            }
            for idx in 0..56usize {
                cabac_encode_awp_index(&mut ae, PicType::B, 16, 16, idx);
            }
            for c0 in 0..=4usize {
                for c1 in 0..=4usize {
                    if c0 != c1 {
                        cabac_encode_awp(&mut ae, PicType::B, 16, 16, (c0 * 7 + c1) % 56, c0, c1);
                    }
                }
            }
            for amvr in 0..=2usize {
                cabac_encode_affine_amvr_idx(&mut ae, amvr);
            }
            for cand in 0..=4usize {
                cabac_encode_affine_cand_idx(&mut ae, cand);
            }

            cabac_encode_lcu_end(&mut ae, true);
            ae.finish(&mut bs);
            write_patch_end(&mut bs);

            let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::B, 254);
            for &w in &sizes {
                for &h in &sizes {
                    let mv = awp_index_max_val(PicType::P, w, h);
                    for idx in 0..mv {
                        assert_eq!(dec_awp_index(&mut dec, PicType::P, w, h), idx);
                    }
                }
            }
            for idx in 0..56usize {
                assert_eq!(dec_awp_index(&mut dec, PicType::B, 16, 16), idx);
            }
            for c0 in 0..=4usize {
                for c1 in 0..=4usize {
                    if c0 != c1 {
                        assert_eq!(
                            dec_awp(&mut dec, PicType::B, 16, 16),
                            ((c0 * 7 + c1) % 56, c0, c1)
                        );
                    }
                }
            }
            for amvr in 0..=2usize {
                assert_eq!(dec_tu(&mut dec, 2, CTX_AFFINE_AMVR, 1, 2), amvr);
            }
            for cand in 0..=4usize {
                assert_eq!(dec_tu(&mut dec, 4, CTX_AFFINE_CAND, 3, 4), cand);
            }
            assert_eq!(dec.decode_term(), 1);
            assert!(dec.reader.check_patch_end());
        }

        // 2. Full cabac_encode_cu round-trip on B-pic (UMVE + AWP + Affine + AMVR + SMVD all enabled)
        //    and P-pic (AWP enabled, UMVE disabled -> awp_flag omitted & inferred!)
        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.amvr_enable = true;
        cfg.umve_enable = true;
        cfg.smvd_enable = true;
        cfg.awp_enable = true;
        cfg.affine_enable = true;
        cfg.num_hmvp_cand = 8;
        let sqh_b = sqh_init(&cfg).expect("sqh_init B");
        assert_eq!(sqh_b.awp_enable_flag, 1);
        assert_eq!(sqh_b.affine_enable_flag, 1);
        assert_eq!(sqh_b.affine_umve_enable_flag, 1);

        let mut ph_b = pic_hdr_init(&sqh_b, &cfg, PicType::B, 2, 2, 28);
        ph_b.fixed_picture_qp_flag = 1;
        ph_b.num_ref_active = [2, 2];
        ph_b.rpl[0].num_ref_pic = 2;
        ph_b.rpl[0].ref_poi[0] = 0;
        ph_b.rpl[1].num_ref_pic = 2;
        ph_b.rpl[1].ref_poi[0] = 4;
        assert!(smvd_apply_flag(&ph_b));

        let mut bs = Bitstream::with_capacity(8192);
        bs.set_emul_prevent(true);
        let mut ae = MaecEncoder::new(PicType::B, 8192);

        // CU 1: B-Skip + AWP (umve_enable=1 -> codes advanced_pred_flag=1, awp_flag=1, MVR flags=0, awp_idx=37, cand=(3,1))
        let cu1 = CuInfo {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
            pred_mode: PredMode::Skip,
            awp_flag: true,
            awp_index: 37,
            awp_cand_idx: [3, 1],
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae, &sqh_b, &ph_b, None, None, 0, &cu1, None, None, None, None, false,
        );

        // CU 2: B-Skip + Affine (advanced_pred_flag=0, affine_flag=1, affine_umve_flag=0, cand=4)
        let cu2 = CuInfo {
            x: 16,
            y: 0,
            w: 32,
            h: 16,
            pred_mode: PredMode::Skip,
            affine_flag: true,
            affine_cand_idx: 4,
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae, &sqh_b, &ph_b, None, None, 0, &cu2, None, None, None, None, false,
        );

        // CU 3: B-Inter + Affine AMVP (Bi, affine_amvr=2, NO smvd_flag despite SmvdApplyFlag=1!, 2-CPMV L0 & L1)
        let cu3 = CuInfo {
            x: 48,
            y: 0,
            w: 16,
            h: 16,
            pred_mode: PredMode::Inter,
            affine_flag: true,
            affine_amvr_idx: 2,
            inter_dir: InterDir::Bi,
            ref_idx: [1, 0],
            affine_mvd: [[[3, -2], [-1, 5]], [[0, 4], [6, -7]]],
            ctp_zero_flag: 1,
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae, &sqh_b, &ph_b, None, None, 0, &cu3, None, None, None, None, false,
        );

        // CU 4: B-Inter non-Affine 16x16 with SMVD=true (affine_flag=0, amvr_idx=1, Bi, smvd_flag=1, NO ref0/L1)
        let cu4 = CuInfo {
            x: 64,
            y: 0,
            w: 16,
            h: 16,
            pred_mode: PredMode::Inter,
            affine_flag: false,
            amvr_idx: 1,
            inter_dir: InterDir::Bi,
            smvd_flag: true,
            ref_idx: [0, 0],
            mvd: [Mv::new(-4, 9), Mv::new(4, -9)],
            ctp_zero_flag: 1,
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae, &sqh_b, &ph_b, None, None, 0, &cu4, None, None, None, None, false,
        );

        // CU 5: P-Skip + AWP with UMVE DISABLED (advanced_pred_flag=1, NO awp_flag, NO MVR flags, P-pic 8x8 awp_idx=5)
        let mut cfg_p = cfg.clone();
        cfg_p.umve_enable = false;
        let sqh_p = sqh_init(&cfg_p).expect("sqh_init P");
        let mut ph_p = pic_hdr_init(&sqh_p, &cfg_p, PicType::P, 1, 1, 28);
        ph_p.fixed_picture_qp_flag = 1;
        let cu5 = CuInfo {
            x: 80,
            y: 0,
            w: 8,
            h: 8,
            pred_mode: PredMode::Skip,
            awp_flag: true,
            awp_index: 5,
            awp_cand_idx: [0, 4],
            ..CuInfo::default()
        };
        cabac_encode_cu(
            &mut ae, &sqh_p, &ph_p, None, None, 0, &cu5, None, None, None, None, false,
        );

        cabac_encode_lcu_end(&mut ae, true);
        ae.finish(&mut bs);
        write_patch_end(&mut bs);

        let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::B, 254);

        // Decode CU 1
        assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 1);
        assert_eq!(dec.decode_bin(CTX_ADV_PRED), 1);
        assert_eq!(dec.decode_bin(CTX_AWP_FLAG), 1);
        assert_eq!(dec_awp(&mut dec, PicType::B, 16, 16), (37, 3, 1));

        // Decode CU 2
        assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 1);
        assert_eq!(dec.decode_bin(CTX_ADV_PRED), 0);
        assert_eq!(dec.decode_bin(CTX_AFFINE_FLAG), 1);
        assert_eq!(dec.decode_bin(CTX_AFFINE_UMVE), 0);
        assert_eq!(dec_tu(&mut dec, 4, CTX_AFFINE_CAND, 3, 4), 4);

        // Decode CU 3
        assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
        assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
        assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
        assert_eq!(dec.decode_bin(CTX_AFFINE_FLAG), 1);
        assert_eq!(dec_tu(&mut dec, 2, CTX_AFFINE_AMVR, 1, 2), 2);
        assert_eq!(dec.decode_bin(CTX_INTER_DIR), 1);
        // NO smvd_flag because affine_flag == 1!
        assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 1);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 3);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), -2);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), -1);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 5);
        assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 0);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 0);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 4);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 6);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), -7);
        assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

        // Decode CU 4
        assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
        assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
        assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
        assert_eq!(dec.decode_bin(CTX_AFFINE_FLAG), 0);
        assert_eq!(dec_tu(&mut dec, 4, CTX_AMVR_IDX, 3, 4), 1);
        assert_eq!(dec.decode_bin(CTX_INTER_DIR), 1);
        assert_eq!(dec.decode_bin(CTX_SMVD_FLAG), 1);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), -4);
        assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 9);
        assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

        // Decode CU 5 (P-Skip + AWP without UMVE -> NO awp_flag, NO MVR flags)
        assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 1);
        assert_eq!(dec.decode_bin(CTX_ADV_PRED), 1);
        assert_eq!(dec_awp(&mut dec, PicType::P, 8, 8), (5, 0, 4));

        assert_eq!(dec.decode_term(), 1);
        assert!(dec.reader.check_patch_end());
    }

    fn dec_tu_ep(dec: &mut RefMaecDecoder<'_>, max_val: usize) -> usize {
        let mut val = 0usize;
        while val < max_val {
            if dec.decode_ep() == 1 {
                break;
            }
            val += 1;
        }
        val
    }

    #[test]
    fn test_m8_wave1_ccsao_and_bgc_roundtrip() {
        use crate::hls::pic_hdr_init;

        // 1. CCSAO LCU flags strictly between ESAO and ALF (Table 33 pp.59-60)
        {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 256;
            cfg.esao_enable = true;
            cfg.ccsao_enable = true;
            cfg.alf_enable = true;
            let sqh = sqh_init(&cfg).expect("sqh_init");
            assert_eq!(sqh.esao_enable_flag, 1);
            assert_eq!(sqh.ccsao_enable_flag, 1);
            assert_eq!(sqh.alf_enable_flag, 1);

            let mut ph = pic_hdr_init(&sqh, &cfg, PicType::B, 1, 1, 28);
            // ESAO Y only
            ph.esao.pic_enable = [true, false, false];
            ph.esao.lcu_ctrl = [true, false, false];
            ph.esao.set_num = [1, 1, 1];
            ph.esao.lcu_enable[0] = vec![1, 0, 1, 1];
            // CCSAO Cb (lcu_ctrl=true, set_num=4) and Cr (lcu_ctrl=true, set_num=1)
            ph.ccsao.pic_enable = [true, true];
            ph.ccsao.lcu_ctrl = [true, true];
            ph.ccsao.set_num = [4, 1];
            ph.ccsao.lcu_enable[0] = vec![0, 1, 1, 1];
            ph.ccsao.lcu_set_idx[0] = vec![0, 0, 2, 3];
            ph.ccsao.lcu_enable[1] = vec![1, 0, 1, 0];
            // ALF Y only
            ph.alf.pic_enable = [true, false, false];
            ph.alf.lcu_enable[0] = vec![0, 1, 1, 0];

            let mut bs = Bitstream::with_capacity(2048);
            bs.set_emul_prevent(true);
            let mut ae = MaecEncoder::new(PicType::B, 2048);
            for lcu_idx in 0..4 {
                cabac_encode_lcu_loop_filter_flags(&mut ae, &sqh, &ph, lcu_idx);
            }
            cabac_encode_lcu_end(&mut ae, true);
            ae.finish(&mut bs);
            write_patch_end(&mut bs);

            let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::B, 254);
            for lcu_idx in 0..4 {
                // 1) ESAO Y
                assert_eq!(dec.decode_bin(CTX_ESAO_LCU_ENABLE), ph.esao.lcu_enable[0][lcu_idx]);
                // 2) CCSAO Cb (set_num=4 -> bypass TU maxVal=3)
                let cb_en = dec.decode_bin(CTX_CCSAO_LCU_ENABLE);
                assert_eq!(cb_en, ph.ccsao.lcu_enable[0][lcu_idx]);
                if cb_en != 0 {
                    assert_eq!(dec_tu_ep(&mut dec, 3), ph.ccsao.lcu_set_idx[0][lcu_idx] as usize);
                }
                // 3) CCSAO Cr (set_num=1 -> no set_idx)
                assert_eq!(dec.decode_bin(CTX_CCSAO_LCU_ENABLE), ph.ccsao.lcu_enable[1][lcu_idx]);
                // 4) ALF Y
                assert_eq!(dec.decode_bin(CTX_ALF_LCU_ENABLE), ph.alf.lcu_enable[0][lcu_idx]);
            }
            assert_eq!(dec.decode_term(), 1);
            assert!(dec.reader.check_patch_end());
        }

        // 2. BGC CU syntax (Table 35 p.72): Bi >= 256 (normal, SMVD, Affine), Bi < 256, L0, Skip w/ inherited BGC
        {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 128;
            cfg.height = 128;
            cfg.bgc_enable = true;
            cfg.smvd_enable = true;
            cfg.affine_enable = true;
            cfg.num_hmvp_cand = 8;
            let sqh = sqh_init(&cfg).expect("sqh_init");
            assert_eq!(sqh.bgc_enable_flag, 1);

            let mut ph = pic_hdr_init(&sqh, &cfg, PicType::B, 2, 2, 28);
            ph.fixed_picture_qp_flag = 1;
            ph.num_ref_active = [2, 2];
            ph.rpl[0].num_ref_pic = 2;
            ph.rpl[0].ref_poi[0] = 0;
            ph.rpl[1].num_ref_pic = 2;
            ph.rpl[1].ref_poi[0] = 4;

            let mut bs = Bitstream::with_capacity(4096);
            bs.set_emul_prevent(true);
            let mut ae = MaecEncoder::new(PicType::B, 4096);

            // CU 1: Bi 16x16 (area=256), bgc_flag=1, bgc_idx=1
            let cu1 = CuInfo {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                pred_mode: PredMode::Inter,
                inter_dir: InterDir::Bi,
                ref_idx: [0, 1],
                mvd: [Mv::new(1, -2), Mv::new(-3, 4)],
                bgc_flag: 1,
                bgc_idx: 1,
                ctp_zero_flag: 1,
                ..CuInfo::default()
            };
            cabac_encode_cu(
                &mut ae, &sqh, &ph, None, None, 0, &cu1, None, None, None, None, false,
            );

            // CU 2: Bi 16x16 + SMVD=true, bgc_flag=1, bgc_idx=0 (BGC still coded with SMVD!)
            let cu2 = CuInfo {
                x: 16,
                y: 0,
                w: 16,
                h: 16,
                pred_mode: PredMode::Inter,
                inter_dir: InterDir::Bi,
                smvd_flag: true,
                ref_idx: [0, 0],
                mvd: [Mv::new(5, -1), Mv::new(-5, 1)],
                bgc_flag: 1,
                bgc_idx: 0,
                ctp_zero_flag: 1,
                ..CuInfo::default()
            };
            cabac_encode_cu(
                &mut ae, &sqh, &ph, None, None, 0, &cu2, None, None, None, None, false,
            );

            // CU 3: Bi 16x16 + Affine=true, bgc_flag=0 (codes bgc_flag=0, omits bgc_index)
            let cu3 = CuInfo {
                x: 32,
                y: 0,
                w: 16,
                h: 16,
                pred_mode: PredMode::Inter,
                affine_flag: true,
                inter_dir: InterDir::Bi,
                ref_idx: [0, 0],
                affine_mvd: [[[1, 0], [0, -1]], [[-1, 2], [2, 0]]],
                bgc_flag: 0,
                bgc_idx: 0,
                ctp_zero_flag: 1,
                ..CuInfo::default()
            };
            cabac_encode_cu(
                &mut ae, &sqh, &ph, None, None, 0, &cu3, None, None, None, None, false,
            );

            // CU 4: Bi 16x8 (area=128 < 256 -> NO bgc_flag coded!)
            let cu4 = CuInfo {
                x: 48,
                y: 0,
                w: 16,
                h: 8,
                pred_mode: PredMode::Inter,
                inter_dir: InterDir::Bi,
                ref_idx: [0, 0],
                mvd: [Mv::new(0, 1), Mv::new(1, 0)],
                ctp_zero_flag: 1,
                ..CuInfo::default()
            };
            cabac_encode_cu(
                &mut ae, &sqh, &ph, None, None, 0, &cu4, None, None, None, None, false,
            );

            // CU 5: L0-only 16x16 (MvExistL1 == 0 -> NO bgc_flag coded!)
            let cu5 = CuInfo {
                x: 64,
                y: 0,
                w: 16,
                h: 16,
                pred_mode: PredMode::Inter,
                inter_dir: InterDir::L0,
                ref_idx: [1, -1],
                mvd: [Mv::new(-2, 3), Mv::ZERO],
                ctp_zero_flag: 1,
                ..CuInfo::default()
            };
            cabac_encode_cu(
                &mut ae, &sqh, &ph, None, None, 0, &cu5, None, None, None, None, false,
            );

            // CU 6: Skip 16x16 carrying inherited bgc_flag=1 (MUST NOT emit bgc_flag or panic)
            let cu6 = CuInfo {
                x: 80,
                y: 0,
                w: 16,
                h: 16,
                pred_mode: PredMode::Skip,
                skip_idx: 2,
                bgc_flag: 1,
                bgc_idx: 1,
                ..CuInfo::default()
            };
            cabac_encode_cu(
                &mut ae, &sqh, &ph, None, None, 0, &cu6, None, None, None, None, false,
            );

            cabac_encode_lcu_end(&mut ae, true);
            ae.finish(&mut bs);
            write_patch_end(&mut bs);

            let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::B, 254);

            // Decode CU 1
            assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
            assert_eq!(dec.decode_bin(CTX_AFFINE_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTER_DIR), 1);
            assert_eq!(dec.decode_bin(CTX_SMVD_FLAG), 0);
            assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 0);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 1);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), -2);
            assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 1);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), -3);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 4);
            assert_eq!(dec.decode_bin(CTX_BGC_FLAG), 1);
            assert_eq!(dec.decode_bin(CTX_BGC_IDX), 1);
            assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

            // Decode CU 2 (SMVD + BGC)
            assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
            assert_eq!(dec.decode_bin(CTX_AFFINE_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTER_DIR), 1);
            assert_eq!(dec.decode_bin(CTX_SMVD_FLAG), 1);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 5);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), -1);
            assert_eq!(dec.decode_bin(CTX_BGC_FLAG), 1);
            assert_eq!(dec.decode_bin(CTX_BGC_IDX), 0);
            assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

            // Decode CU 3 (Affine + BGC=0)
            assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
            assert_eq!(dec.decode_bin(CTX_AFFINE_FLAG), 1);
            assert_eq!(dec.decode_bin(CTX_INTER_DIR), 1);
            assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 0);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 1);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 0);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 0);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), -1);
            assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 0);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), -1);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 2);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 2);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 0);
            assert_eq!(dec.decode_bin(CTX_BGC_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

            // Decode CU 4 (16x8, area=128 -> NO affine_flag, NO bgc_flag)
            assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
            assert_eq!(dec.decode_bin(CTX_INTER_DIR), 1);
            assert_eq!(dec.decode_bin(CTX_SMVD_FLAG), 0);
            assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 0);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 0);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 1);
            assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 0);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 1);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 0);
            assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

            // Decode CU 5 (L0-only -> NO smvd_flag, NO bgc_flag)
            assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
            assert_eq!(dec.decode_bin(CTX_AFFINE_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTER_DIR), 0);
            assert_eq!(dec.decode_bin(CTX_INTER_DIR + 1), 0);
            assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 1);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), -2);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 3);
            assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

            // Decode CU 6 (Skip w/ inherited BGC)
            assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 1);
            assert_eq!(dec.decode_bin(CTX_AFFINE_FLAG), 0);
            assert_eq!(dec_tu(&mut dec, 11, CTX_CU_SUBTYPE, 10, 11), 2);

            assert_eq!(dec.decode_term(), 1);
            assert!(dec.reader.check_patch_end());
        }
    }

    fn dec_fl_ep(dec: &mut RefMaecDecoder<'_>, len: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..len {
            v = (v << 1) | (dec.decode_ep() as u32);
        }
        v
    }

    fn dec_egk_ep(dec: &mut RefMaecDecoder<'_>, k: u32) -> u32 {
        let mut m = 0u32;
        while dec.decode_ep() == 0 {
            m += 1;
        }
        let suf = dec_fl_ep(dec, k + m);
        (((1u32 << m) - 1) << k) + suf
    }

    /// Literal normative decoder for Section 8.3.4.24 (pp.193–194).
    fn dec_isc_next_rem(dec: &mut RefMaecDecoder<'_>, cur_rem_q: usize) -> usize {
        let max_val_prefix = if cur_rem_q <= 5 {
            1
        } else if cur_rem_q <= 21 {
            2
        } else {
            3
        };
        let a = dec_tu(dec, max_val_prefix, CTX_ISC_NEXT_REM, 2, 2);
        if a == 0 {
            return 0;
        }
        let (d, max_val_infix) = if a == 1 {
            (1usize, (cur_rem_q - 2).min(3))
        } else if a == 2 {
            (5usize, (cur_rem_q - 6).min(15))
        } else {
            (21usize, (cur_rem_q - 22).min(255))
        };
        let n = if max_val_infix == 0 {
            0u32
        } else {
            usize::BITS - max_val_infix.leading_zeros()
        };
        let b = if n > 1 {
            dec_fl_ep(dec, n - 1) as usize
        } else {
            0usize
        };
        let u = (1usize << n) - max_val_infix - 1;
        let (k, c) = if b < u || max_val_infix == 0 {
            (0usize, 0usize)
        } else {
            (1usize, dec.decode_ep() as usize)
        };
        d + (b << k) + c - u * k
    }

    /// Literal normative decoder for Table 40 `isc_ordinary_sp_coding_unit` (pp.87–89).
    fn dec_isc_os_cu(
        dec: &mut RefMaecDecoder<'_>,
        bit_depth: u32,
        chroma_format: u8,
        w: usize,
        h: usize,
        tree_comp: TreeComp,
    ) -> Vec<IscPart> {
        let num_total = w * h;
        let mut parts = Vec::new();

        // Pass 1
        let mut coded = 0usize;
        while coded < num_total {
            let mut p = IscPart::default();
            p.match_type = dec.decode_bin(CTX_ISC_MATCH_TYPE);
            let mut num_matched = 0usize;
            if p.match_type == 1 {
                let cur_rem_q = (num_total - coded) >> 2;
                let str_len = if cur_rem_q == 1 {
                    num_total - coded
                } else {
                    let next_rem = dec_isc_next_rem(dec, cur_rem_q);
                    num_total - coded - (next_rem << 2)
                };
                p.len = str_len as u16;
            } else {
                p.len = 4;
                for j in 0..4 {
                    p.pixel_match[j] = dec.decode_bin(CTX_ISC_PIXEL_MATCH_TYPE);
                    if p.pixel_match[j] != 0 {
                        num_matched += 1;
                    }
                }
            }

            if p.match_type != 0 || num_matched > 0 {
                p.sv_above = dec.decode_bin(CTX_ISC_SV_ABOVE_FLAG) != 0;
                if p.sv_above {
                    p.sv = Mv::new(0, -1);
                } else {
                    p.sv_recent = dec.decode_bin(CTX_ISC_SV_RECENT_FLAG) != 0;
                    if p.sv_recent {
                        p.sv_recent_idx = dec_tu(dec, 11, CTX_ISC_SV_RECENT_IDX, 2, 2) as u8;
                    } else {
                        let sv_y = dec_bvd_comp(dec, CTX_ISC_SV_Y_ABS, false);
                        let sv_x = if sv_y == 0 {
                            let sx_sign = dec.decode_ep();
                            let sx_abs = (dec_egk_ep(dec, 5) + 1) as i32;
                            if sx_sign != 0 { -sx_abs } else { sx_abs }
                        } else if sv_y > 0 {
                            let sx_abs = (dec_egk_ep(dec, 5) + 1) as i32;
                            -sx_abs
                        } else {
                            let x_nz = dec.decode_bin(CTX_ISC_SV_X_NZ);
                            if x_nz != 0 {
                                let sx_sign = dec.decode_ep();
                                let sx_abs = (dec_egk_ep(dec, 5) + 1) as i32;
                                if sx_sign != 0 { -sx_abs } else { sx_abs }
                            } else {
                                0
                            }
                        };
                        p.sv = Mv::new(sv_x as i16, sv_y as i16);
                    }
                }
            }
            coded += p.len as usize;
            parts.push(p);
        }

        // Pass 2
        let code_chroma = chroma_format != 0 && tree_comp == TreeComp::LumaChroma;
        let mut coded = 0usize;
        for p in &mut parts {
            if p.match_type == 0 {
                for j in 0..4 {
                    if p.pixel_match[j] == 0 {
                        let pos = coded + j;
                        let sy = pos / w;
                        let col = pos % w;
                        let sx = if (sy & 1) == 0 { col } else { w - 1 - col };
                        p.unmatched_y[j] = dec_fl_ep(dec, bit_depth) as u16;
                        if code_chroma && (sx & 1) == 0 && (sy & 1) == 0 {
                            p.unmatched_cb[j] = dec_fl_ep(dec, bit_depth) as u16;
                            p.unmatched_cr[j] = dec_fl_ep(dec, bit_depth) as u16;
                        }
                    }
                }
            }
            coded += p.len as usize;
        }
        parts
    }

    #[test]
    fn test_m8_wave3_isc_os_roundtrip() {
        use crate::hls::pic_hdr_init;

        // 1. Exhaustive Section 8.3.4.24 round-trip over ALL (cur_rem_q in 2..=256, val in 0..cur_rem_q)
        {
            let mut bs = Bitstream::with_capacity(65536);
            bs.set_emul_prevent(true);
            let mut ae = MaecEncoder::new(PicType::I, 65536);
            for cur_rem_q in 2..=256 {
                for val in 0..cur_rem_q {
                    encode_isc_next_remaining_pixel(&mut ae, cur_rem_q, val);
                }
            }
            cabac_encode_lcu_end(&mut ae, true);
            ae.finish(&mut bs);
            write_patch_end(&mut bs);

            let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::I, 254);
            for cur_rem_q in 2..=256 {
                for val in 0..cur_rem_q {
                    assert_eq!(
                        dec_isc_next_rem(&mut dec, cur_rem_q),
                        val,
                        "Sec 8.3.4.24 mismatch at cur_rem_q={cur_rem_q}, val={val}"
                    );
                }
            }
            assert_eq!(dec.decode_term(), 1);
            assert!(dec.reader.check_patch_end());
        }

        // 2. Exhaustive Section 8.3.4.23 Table 84 (EG5) round-trip for 0..=512
        {
            let mut bs = Bitstream::with_capacity(8192);
            bs.set_emul_prevent(true);
            let mut ae = MaecEncoder::new(PicType::I, 8192);
            for v in 0..=512u32 {
                encode_eg5_ep(&mut ae, v);
            }
            cabac_encode_lcu_end(&mut ae, true);
            ae.finish(&mut bs);
            write_patch_end(&mut bs);

            let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::I, 254);
            for v in 0..=512u32 {
                assert_eq!(dec_egk_ep(&mut dec, 5), v, "EG5 mismatch at v={v}");
            }
            assert_eq!(dec.decode_term(), 1);
            assert!(dec.reader.check_patch_end());
        }

        // 3. ISC-only 10-bit I-picture: ordinary Intra + 8x8 ISC OS exercising ALL Table 40 SV & Pass 2 paths
        {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 128;
            cfg.height = 128;
            cfg.bit_depth = 10;
            cfg.isc_enable = true;
            cfg.ibc_enable = false;
            cfg.num_intra_hmvp_cand = 12;
            let sqh = sqh_init(&cfg).expect("sqh_init 10b isc");
            assert_eq!(sqh.isc_enable_flag, 1);
            assert_eq!(sqh.ibc_enable_flag, 0);
            let ph = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 28);
            assert_eq!(ph.picture_isc_os_enable_flag, 1);
            assert_eq!(ph.picture_isc_evs_ubvs_enable_flag, 0);

            // 8x8 = 64 pixels across 13 parts covering every SV & pixel_match branch:
            // pos 0..4   (y=0, x=0..3):  mixed part [1,0,1,0], sv_above=(0,-1) -> j=1 (x=1,y=0 odd), j=3 (x=3,y=0 odd) => Y only
            // pos 4..8   (y=0, x=4..7):  fully unmatched [0,0,0,0], NO SV -> j=0 (x=4,y=0 even!), j=2 (x=6,y=0 even!) => Y+Cb+Cr
            // pos 8..12  (y=1, x=7..4):  fully unmatched [0,0,0,0], NO SV -> y=1 odd => Y only for all 4
            // pos 12..16 (y=1, x=3..0):  matched len=4, sv_recent idx=0
            // pos 16..20 (y=2, x=0..3):  matched len=4, sv_recent idx=2
            // pos 20..24 (y=2, x=4..7):  matched len=4, sv_recent idx=3 (bypass bin3)
            // pos 24..28 (y=3, x=7..4):  matched len=4, sv_recent idx=11 (maxVal=11 truncation)
            // pos 28..32 (y=3, x=3..0):  matched len=4, explicit sv=(-1, 0) (sv_y==0, sv_x<0)
            // pos 32..36 (y=4, x=0..3):  matched len=4, explicit sv=(5, 0)  (sv_y==0, sv_x>0)
            // pos 36..44 (y=4..5):       matched len=8, explicit sv=(-40, 12) (sv_y>0, sv_x<0, EG5 >= 32)
            // pos 44..48 (y=5, x=3..0):  matched len=4, explicit sv=(0, -7) (sv_y<0, sv_x==0)
            // pos 48..60 (y=6..7):       matched len=12, explicit sv=(67, -23) (sv_y<0, sv_x>0, |sv_y|>=17)
            // pos 60..64 (y=7, x=3..0):  matched len=4, cur_rem_q==1 (next_rem omitted!), sv_above=(0,-1)
            let parts = vec![
                IscPart {
                    match_type: 0,
                    len: 4,
                    pixel_match: [1, 0, 1, 0],
                    sv_above: true,
                    sv: Mv::new(0, -1),
                    unmatched_y: [0, 512, 0, 1023],
                    ..IscPart::default()
                },
                IscPart {
                    match_type: 0,
                    len: 4,
                    pixel_match: [0, 0, 0, 0],
                    unmatched_y: [100, 200, 300, 400],
                    unmatched_cb: [611, 0, 722, 0],
                    unmatched_cr: [833, 0, 944, 0],
                    ..IscPart::default()
                },
                IscPart {
                    match_type: 0,
                    len: 4,
                    pixel_match: [0, 0, 0, 0],
                    unmatched_y: [11, 22, 33, 44],
                    ..IscPart::default()
                },
                IscPart {
                    match_type: 1,
                    len: 4,
                    sv_recent: true,
                    sv_recent_idx: 0,
                    ..IscPart::default()
                },
                IscPart {
                    match_type: 1,
                    len: 4,
                    sv_recent: true,
                    sv_recent_idx: 2,
                    ..IscPart::default()
                },
                IscPart {
                    match_type: 1,
                    len: 4,
                    sv_recent: true,
                    sv_recent_idx: 3,
                    ..IscPart::default()
                },
                IscPart {
                    match_type: 1,
                    len: 4,
                    sv_recent: true,
                    sv_recent_idx: 11,
                    ..IscPart::default()
                },
                IscPart {
                    match_type: 1,
                    len: 4,
                    sv: Mv::new(-1, 0),
                    ..IscPart::default()
                },
                IscPart {
                    match_type: 1,
                    len: 4,
                    sv: Mv::new(5, 0),
                    ..IscPart::default()
                },
                IscPart {
                    match_type: 1,
                    len: 8,
                    sv: Mv::new(-40, 12),
                    ..IscPart::default()
                },
                IscPart {
                    match_type: 1,
                    len: 4,
                    sv: Mv::new(0, -7),
                    ..IscPart::default()
                },
                IscPart {
                    match_type: 1,
                    len: 12,
                    sv: Mv::new(67, -23),
                    ..IscPart::default()
                },
                IscPart {
                    match_type: 1,
                    len: 4,
                    sv_above: true,
                    sv: Mv::new(0, -1),
                    ..IscPart::default()
                },
            ];

            let mut bs = Bitstream::with_capacity(8192);
            bs.set_emul_prevent(true);
            let mut ae = MaecEncoder::new(PicType::I, 8192);

            // CU 1: Ordinary Intra 8x8 -> isc_ibc_cu_flag=0 (NO ibc_cu_flag), luma=DC, chroma=DM, cbf=0
            let cu_intra = CuInfo {
                x: 0,
                y: 0,
                w: 8,
                h: 8,
                pred_mode: PredMode::Intra,
                luma_mode: INTRA_DC,
                mpm: [INTRA_DC, INTRA_BI],
                chroma_mode: CHROMA_DM,
                cbf: [0, 0, 0],
                ..CuInfo::default()
            };
            cabac_encode_cu_with_isc(
                &mut ae, &sqh, &ph, None, None, 0, &cu_intra, None, None, None, None, false, None,
            );

            // CU 2: ISC OS 8x8 -> isc_ibc_cu_flag=1 (NO ibc_cu_flag, NO isc_subtype_flag, NO CBF)
            let cu_isc = CuInfo {
                x: 8,
                y: 0,
                w: 8,
                h: 8,
                pred_mode: PredMode::Isc,
                ..CuInfo::default()
            };
            cabac_encode_cu_with_isc(
                &mut ae,
                &sqh,
                &ph,
                None,
                None,
                0,
                &cu_isc,
                None,
                None,
                None,
                None,
                false,
                Some(&parts),
            );

            cabac_encode_lcu_end(&mut ae, true);
            ae.finish(&mut bs);
            write_patch_end(&mut bs);

            let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::I, 254);
            // Decode CU 1 (Ordinary Intra)
            assert_eq!(dec.decode_bin(CTX_ISC_IBC_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_LUMA_MODE), 1);
            assert_eq!(dec.decode_bin(CTX_INTRA_LUMA_MODE + 6), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_CHROMA_MODE), 1);
            assert_eq!(dec.decode_bin(CTX_CTP_Y), 0);
            assert_eq!(dec.decode_bin(CTX_CTP_U), 0);
            assert_eq!(dec.decode_bin(CTX_CTP_V), 0);

            // Decode CU 2 (ISC OS 8x8)
            assert_eq!(dec.decode_bin(CTX_ISC_IBC_FLAG), 1);
            let dec_parts = dec_isc_os_cu(&mut dec, 10, sqh.chroma_format, 8, 8, TreeComp::LumaChroma);
            assert_eq!(dec_parts, parts);

            assert_eq!(dec.decode_term(), 1);
            assert!(dec.reader.check_patch_end());
        }

        // 4. IBC + ISC coexistence on 8-bit B-picture (with CUDQP, neighbor ctx checks, >32 IBC, dual-tree Luma+Chroma, subtype flag)
        {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 128;
            cfg.height = 128;
            cfg.ibc_enable = true;
            cfg.isc_enable = true;
            cfg.num_intra_hmvp_cand = 12;
            cfg.num_hmvp_cand = 8;
            let sqh = sqh_init(&cfg).expect("sqh_init ibc+isc");
            let mut ph = pic_hdr_init(&sqh, &cfg, PicType::B, 1, 1, 28);
            ph.fixed_picture_qp_flag = 0;
            ph.cu_delta_qp_flag = 1;
            ph.picture_ibc_enable_flag = 1;
            ph.picture_isc_os_enable_flag = 1;
            ph.picture_isc_evs_ubvs_enable_flag = 0;

            let mut pic = Avs3Pic::new(128, 128, 128, 128, true);
            // Mark (0..16, 0..16) as coded PredMode::Isc, and (16..32, 0..16) as coded PredMode::Ibc
            for sy in 0..4 {
                for sx in 0..4 {
                    let idx = sy * pic.scu_w + sx;
                    pic.scu_hot[idx].set_coded(true);
                    pic.scu_hot[idx].set_pred_mode(PredMode::Isc as u8);
                }
                for sx in 4..8 {
                    let idx = sy * pic.scu_w + sx;
                    pic.scu_hot[idx].set_coded(true);
                    pic.scu_hot[idx].set_pred_mode(PredMode::Ibc as u8);
                }
            }

            let isc_16x8 = vec![IscPart {
                match_type: 1,
                len: 128,
                sv_above: true,
                sv: Mv::new(0, -1),
                ..IscPart::default()
            }];
            let isc_8x8_luma = vec![
                IscPart {
                    match_type: 0,
                    len: 4,
                    pixel_match: [0, 0, 0, 0],
                    unmatched_y: [10, 20, 30, 40],
                    ..IscPart::default()
                },
                IscPart {
                    match_type: 1,
                    len: 60,
                    sv: Mv::new(-8, 0),
                    ..IscPart::default()
                },
            ];

            let mut bs = Bitstream::with_capacity(8192);
            bs.set_emul_prevent(true);
            let mut ae = MaecEncoder::new(PicType::B, 8192);
            let mut cudqp = CudqpState::default();

            // CU 1: 16x8 ISC at (0,0) with both IBC+ISC allowed -> isc_ibc=1, ibc=0, NO CBF, NO CUDQP!
            let cu1 = CuInfo {
                x: 0,
                y: 0,
                w: 16,
                h: 8,
                pred_mode: PredMode::Isc,
                qp_delta: 3, // must NOT be coded since ISC has CuCtp == 0
                ..CuInfo::default()
            };
            cabac_encode_cu_with_isc(
                &mut ae,
                &sqh,
                &ph,
                None,
                Some(&pic),
                0,
                &cu1,
                None,
                None,
                None,
                Some(&mut cudqp),
                false,
                Some(&isc_16x8),
            );
            assert_eq!(cudqp.num_delta_qp, 0);

            // CU 2: 16x16 IBC at (16,0) next to left ISC neighbor ->
            //   intra_cu_flag ctx = +3 (area=256, left ISC is NOT ordinary Intra!),
            //   isc_ibc_cu_flag = 1, ibc_cu_flag = 1 with ctx = +0 (left ISC is NOT IBC!).
            let cu2 = CuInfo {
                x: 16,
                y: 0,
                w: 16,
                h: 16,
                pred_mode: PredMode::Ibc,
                cbvp_idx: 1,
                abvr_idx: 0,
                bvd: Mv::new(-4, 0),
                ctp_zero_flag: 1,
                ..CuInfo::default()
            };
            cabac_encode_cu_with_isc(
                &mut ae, &sqh, &ph, None, Some(&pic), 0, &cu2, None, None, None, Some(&mut cudqp),
                true, None,
            );

            // CU 3: 64x32 IBC at (32,0) next to left IBC neighbor ->
            //   w=64 > 32 => ibc_allowed=true, isc_allowed=false => NO isc_ibc_cu_flag!
            //   ONLY ibc_cu_flag=1 with ctx = +1 (left IBC neighbor!).
            let cu3 = CuInfo {
                x: 32,
                y: 0,
                w: 64,
                h: 32,
                pred_mode: PredMode::Ibc,
                cbvp_idx: 0,
                abvr_idx: 1,
                bvd: Mv::new(-16, 0),
                ctp_zero_flag: 1,
                ..CuInfo::default()
            };
            cabac_encode_cu_with_isc(
                &mut ae, &sqh, &ph, None, Some(&pic), 0, &cu3, None, None, None, Some(&mut cudqp),
                false, None,
            );

            // CU 4: 8x8 TreeComp::Luma ISC CU with both OS & EVS flags enabled -> emits isc_subtype_flag=0 (ctx 418), NO Cb/Cr!
            let mut ph_both = ph.clone();
            ph_both.picture_isc_evs_ubvs_enable_flag = 1;
            let cu4 = CuInfo {
                x: 0,
                y: 16,
                w: 8,
                h: 8,
                tree_comp: TreeComp::Luma,
                cons_pred: ConsPred::Intra,
                pred_mode: PredMode::Isc,
                ..CuInfo::default()
            };
            cabac_encode_cu_with_isc(
                &mut ae,
                &sqh,
                &ph_both,
                None,
                Some(&pic),
                0,
                &cu4,
                None,
                None,
                None,
                Some(&mut cudqp),
                false,
                Some(&isc_8x8_luma),
            );

            // CU 5: 8x8 TreeComp::Chroma over (0,0) PredMode::Isc -> prior_cu_mode=2 (dm_luma=INTRA_DC, SRCC is_intra=false)
            let cu5 = CuInfo {
                x: 0,
                y: 0,
                w: 8,
                h: 8,
                tree_comp: TreeComp::Chroma,
                chroma_mode: CHROMA_DM,
                cbf: [0, 1, 0],
                ..CuInfo::default()
            };
            let mut coeff_u5 = [0i16; 16];
            coeff_u5[0] = 1;
            cabac_encode_cu_with_isc(
                &mut ae,
                &sqh,
                &ph,
                None,
                Some(&pic),
                0,
                &cu5,
                None,
                Some(&coeff_u5),
                None,
                None,
                false,
                None,
            );

            cabac_encode_lcu_end(&mut ae, true);
            ae.finish(&mut bs);
            write_patch_end(&mut bs);

            let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::B, 254);

            // Decode CU 1 (16x8 ISC, area=128 -> intra ctx +3)
            assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 1);
            assert_eq!(dec.decode_bin(CTX_ISC_IBC_FLAG), 1);
            assert_eq!(dec.decode_bin(CTX_IBC_FLAG), 0);
            assert_eq!(
                dec_isc_os_cu(&mut dec, 8, sqh.chroma_format, 16, 8, TreeComp::LumaChroma),
                isc_16x8
            );

            // Decode CU 2 (16x16 IBC next to left ISC -> intra ctx +3, ibc ctx +0)
            assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 1);
            assert_eq!(dec.decode_bin(CTX_ISC_IBC_FLAG), 1);
            assert_eq!(dec.decode_bin(CTX_IBC_FLAG), 1);
            assert_eq!(dec_tu(&mut dec, 6, CTX_CBVP_IDX, 5, 6), 1);
            assert_eq!(dec_tu(&mut dec, 1, CTX_ABVR_IDX, 0, 1), 0);
            assert_eq!(dec_bvd_comp(&mut dec, CTX_BV_X, false), -4);
            assert_eq!(dec_bvd_comp(&mut dec, CTX_BV_Y, false), 0);
            assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

            // Decode CU 3 (64x32 IBC next to left IBC -> area=2048 -> intra ctx +0, NO isc_ibc, ibc ctx +1)
            assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG), 1);
            assert_eq!(dec.decode_bin(CTX_IBC_FLAG + 1), 1);
            assert_eq!(dec_tu(&mut dec, 1, CTX_ABVR_IDX, 0, 1), 1);
            assert_eq!(dec_bvd_comp(&mut dec, CTX_BV_X, false), -16);
            assert_eq!(dec_bvd_comp(&mut dec, CTX_BV_Y, false), 0);
            assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

            // Decode CU 4 (8x8 TreeComp::Luma ISC + ConsPred::Intra + both flags -> isc_ibc=1, ibc=0, isc_subtype=0)
            assert_eq!(dec.decode_bin(CTX_ISC_IBC_FLAG), 1);
            assert_eq!(dec.decode_bin(CTX_IBC_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_ISC_SUBTYPE_FLAG), 0);
            assert_eq!(
                dec_isc_os_cu(&mut dec, 8, sqh.chroma_format, 8, 8, TreeComp::Luma),
                isc_8x8_luma
            );

            // Decode CU 5 (TreeComp::Chroma over ISC -> chroma DM = "1" on ctx 32, ctp_u=1, ctp_v=0, SRCC 4x4 chroma DC=1)
            assert_eq!(dec.decode_bin(CTX_INTRA_CHROMA_MODE), 1);
            assert_eq!(dec.decode_bin(CTX_CTP_U), 1);
            assert_eq!(dec.decode_bin(CTX_CTP_V), 0);
            assert_eq!(dec.decode_bin(crate::maec::CTX_SCAN_REGION_X + 25), 0);
            assert_eq!(dec.decode_bin(crate::maec::CTX_SCAN_REGION_Y + 25), 0);
            assert_eq!(dec.decode_bin(crate::maec::CTX_COEFF_GTX + 17), 0);
            assert_eq!(dec.decode_ep(), 0);

            assert_eq!(dec.decode_term(), 1);
            assert!(dec.reader.check_patch_end());
        }
    }

    #[test]
    fn test_m9_wave1_emvr_roundtrip() {
        use crate::hls::pic_hdr_init;

        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.amvr_enable = true;
        cfg.emvr_enable = true;
        cfg.smvd_enable = true;
        cfg.affine_enable = true;
        cfg.bgc_enable = true;
        cfg.num_hmvp_cand = 8;
        let sqh = sqh_init(&cfg).expect("sqh_init emvr");
        assert_eq!(sqh.amvr_enable_flag, 1);
        assert_eq!(sqh.emvr_enable_flag, 1);
        assert_eq!(sqh.smvd_enable_flag, 1);
        assert_eq!(sqh.affine_enable_flag, 1);
        assert_eq!(sqh.bgc_enable_flag, 1);

        // 1. Symmetric B-picture: EMVR=1 (amvr 0..=4, skips smvd_flag, coexists with BGC),
        //    EMVR=0 (amvr 0..=4, codes smvd_flag=0/1), Affine=1 (skips extend_mvr_flag & smvd_flag),
        //    and small 8x8 Inter (skips affine_flag, codes extend_mvr_flag=1 & amvr=4).
        {
            let mut ph_b = pic_hdr_init(&sqh, &cfg, PicType::B, 2, 2, 28);
            ph_b.fixed_picture_qp_flag = 1;
            ph_b.num_ref_active = [2, 2];
            ph_b.rpl[0].num_ref_pic = 2;
            ph_b.rpl[0].ref_poi[0] = 0;
            ph_b.rpl[0].ref_poi[1] = 4;
            ph_b.rpl[1].num_ref_pic = 2;
            ph_b.rpl[1].ref_poi[0] = 4;
            ph_b.rpl[1].ref_poi[1] = 0;
            assert!(smvd_apply_flag(&ph_b));

            let mut bs = Bitstream::with_capacity(8192);
            bs.set_emul_prevent(true);
            let mut ae = MaecEncoder::new(PicType::B, 8192);

            // Group A: Bi 16x16 with extend_mvr_flag=1 across amvr_idx 0..=4 (SMVD MUST be skipped!)
            for amvr in 0..=4u8 {
                let cu = CuInfo {
                    x: (amvr as usize) * 16,
                    y: 0,
                    w: 16,
                    h: 16,
                    pred_mode: PredMode::Inter,
                    extend_mvr_flag: 1,
                    amvr_idx: amvr,
                    inter_dir: InterDir::Bi,
                    smvd_flag: false,
                    ref_idx: [(amvr & 1) as i8, ((amvr + 1) & 1) as i8],
                    mvd: [
                        Mv::new((amvr as i16) - 2, (amvr as i16) * 3 - 5),
                        Mv::new(-(amvr as i16) + 1, (amvr as i16) + 2),
                    ],
                    bgc_flag: amvr & 1,
                    bgc_idx: (amvr >> 1) & 1,
                    ctp_zero_flag: 1,
                    ..CuInfo::default()
                };
                cabac_encode_cu(
                    &mut ae, &sqh, &ph_b, None, None, 0, &cu, None, None, None, None, false,
                );
            }

            // Group B: Bi 16x16 with extend_mvr_flag=0 across amvr_idx 0..=4 (SMVD coded: even=1, odd=0)
            for amvr in 0..=4u8 {
                let use_smvd = (amvr & 1) == 0;
                let cu = CuInfo {
                    x: (amvr as usize) * 16,
                    y: 16,
                    w: 16,
                    h: 16,
                    pred_mode: PredMode::Inter,
                    extend_mvr_flag: 0,
                    amvr_idx: amvr,
                    inter_dir: InterDir::Bi,
                    smvd_flag: use_smvd,
                    ref_idx: if use_smvd { [0, 0] } else { [1, 0] },
                    mvd: [
                        Mv::new((amvr as i16) + 3, -(amvr as i16) - 1),
                        Mv::new(-(amvr as i16) - 3, (amvr as i16) + 1),
                    ],
                    bgc_flag: 0,
                    ctp_zero_flag: 1,
                    ..CuInfo::default()
                };
                cabac_encode_cu(
                    &mut ae, &sqh, &ph_b, None, None, 0, &cu, None, None, None, None, false,
                );
            }

            // Group C: Affine Inter 16x16 Bi (extend_mvr_flag & smvd_flag MUST BOTH be skipped!)
            let cu_aff = CuInfo {
                x: 0,
                y: 32,
                w: 16,
                h: 16,
                pred_mode: PredMode::Inter,
                affine_flag: true,
                affine_amvr_idx: 2,
                inter_dir: InterDir::Bi,
                ref_idx: [1, 0],
                affine_mvd: [[[2, -3], [4, 0]], [[-1, 5], [0, -2]]],
                bgc_flag: 0,
                ctp_zero_flag: 1,
                ..CuInfo::default()
            };
            cabac_encode_cu(
                &mut ae, &sqh, &ph_b, None, None, 0, &cu_aff, None, None, None, None, false,
            );

            // Group D: Small 8x8 L0-only with extend_mvr_flag=1, amvr_idx=4 (no affine_flag, no smvd_flag, no bgc_flag)
            let cu_small = CuInfo {
                x: 16,
                y: 32,
                w: 8,
                h: 8,
                pred_mode: PredMode::Inter,
                extend_mvr_flag: 1,
                amvr_idx: 4,
                inter_dir: InterDir::L0,
                ref_idx: [1, -1],
                mvd: [Mv::new(-6, 7), Mv::ZERO],
                ctp_zero_flag: 1,
                ..CuInfo::default()
            };
            cabac_encode_cu(
                &mut ae, &sqh, &ph_b, None, None, 0, &cu_small, None, None, None, None, false,
            );

            cabac_encode_lcu_end(&mut ae, true);
            ae.finish(&mut bs);
            write_patch_end(&mut bs);

            let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::B, 254);

            // Verify Group A: extend_mvr_flag=1 skips smvd_flag despite SmvdApplyFlag=1 & Bi
            for amvr in 0..=4u8 {
                assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
                assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
                assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
                assert_eq!(dec.decode_bin(CTX_AFFINE_FLAG), 0);
                assert_eq!(dec.decode_bin(CTX_EXTEND_MVR), 1);
                assert_eq!(dec_tu(&mut dec, 4, CTX_AMVR_IDX, 3, 4), amvr as usize);
                assert_eq!(dec.decode_bin(CTX_INTER_DIR), 1);
                // NO smvd_flag decoded here!
                assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), (amvr & 1) as usize);
                assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), (amvr as i32) - 2);
                assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), (amvr as i32) * 3 - 5);
                assert_eq!(
                    dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2),
                    ((amvr + 1) & 1) as usize
                );
                assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), -(amvr as i32) + 1);
                assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), (amvr as i32) + 2);
                let bgc_en = dec.decode_bin(CTX_BGC_FLAG);
                assert_eq!(bgc_en, amvr & 1);
                if bgc_en != 0 {
                    assert_eq!(dec.decode_bin(CTX_BGC_IDX), (amvr >> 1) & 1);
                }
                assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);
            }

            // Verify Group B: extend_mvr_flag=0 codes smvd_flag normally
            for amvr in 0..=4u8 {
                let use_smvd = (amvr & 1) == 0;
                assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
                assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
                assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
                assert_eq!(dec.decode_bin(CTX_AFFINE_FLAG), 0);
                assert_eq!(dec.decode_bin(CTX_EXTEND_MVR), 0);
                assert_eq!(dec_tu(&mut dec, 4, CTX_AMVR_IDX, 3, 4), amvr as usize);
                assert_eq!(dec.decode_bin(CTX_INTER_DIR), 1);
                assert_eq!(dec.decode_bin(CTX_SMVD_FLAG), u8::from(use_smvd));
                if use_smvd {
                    assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), (amvr as i32) + 3);
                    assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), -(amvr as i32) - 1);
                } else {
                    assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 1);
                    assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), (amvr as i32) + 3);
                    assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), -(amvr as i32) - 1);
                    assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 0);
                    assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), -(amvr as i32) - 3);
                    assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), (amvr as i32) + 1);
                }
                assert_eq!(dec.decode_bin(CTX_BGC_FLAG), 0);
                assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);
            }

            // Verify Group C: affine_flag=1 skips extend_mvr_flag & smvd_flag
            assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
            assert_eq!(dec.decode_bin(CTX_AFFINE_FLAG), 1);
            // NO extend_mvr_flag decoded here!
            assert_eq!(dec_tu(&mut dec, 2, CTX_AFFINE_AMVR, 1, 2), 2);
            assert_eq!(dec.decode_bin(CTX_INTER_DIR), 1);
            // NO smvd_flag decoded here!
            assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 1);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 2);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), -3);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 4);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 0);
            assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 0);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), -1);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 5);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 0);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), -2);
            assert_eq!(dec.decode_bin(CTX_BGC_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

            // Verify Group D: 8x8 L0-only with extend_mvr_flag=1, amvr_idx=4
            assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 4), 0);
            assert_eq!(dec.decode_bin(CTX_EXTEND_MVR), 1);
            assert_eq!(dec_tu(&mut dec, 4, CTX_AMVR_IDX, 3, 4), 4);
            assert_eq!(dec.decode_bin(CTX_INTER_DIR), 0);
            assert_eq!(dec.decode_bin(CTX_INTER_DIR + 1), 0);
            assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 1);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), -6);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 7);
            assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

            assert_eq!(dec.decode_term(), 1);
            assert!(dec.reader.check_patch_end());
        }

        // 2. P-picture: extend_mvr_flag=1, extend_mvr_flag=0, and affine_flag=1 (skips extend_mvr_flag)
        {
            let mut ph_p = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 1, 28);
            ph_p.fixed_picture_qp_flag = 1;
            ph_p.num_ref_active = [2, 0];

            let mut bs = Bitstream::with_capacity(4096);
            bs.set_emul_prevent(true);
            let mut ae = MaecEncoder::new(PicType::P, 4096);

            let pcu1 = CuInfo {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                pred_mode: PredMode::Inter,
                extend_mvr_flag: 1,
                amvr_idx: 3,
                inter_dir: InterDir::L0,
                ref_idx: [1, -1],
                mvd: [Mv::new(5, -4), Mv::ZERO],
                ctp_zero_flag: 1,
                ..CuInfo::default()
            };
            cabac_encode_cu(
                &mut ae, &sqh, &ph_p, None, None, 0, &pcu1, None, None, None, None, false,
            );

            let pcu2 = CuInfo {
                x: 16,
                y: 0,
                w: 16,
                h: 16,
                pred_mode: PredMode::Inter,
                extend_mvr_flag: 0,
                amvr_idx: 1,
                inter_dir: InterDir::L0,
                ref_idx: [0, -1],
                mvd: [Mv::new(-2, 3), Mv::ZERO],
                ctp_zero_flag: 1,
                ..CuInfo::default()
            };
            cabac_encode_cu(
                &mut ae, &sqh, &ph_p, None, None, 0, &pcu2, None, None, None, None, false,
            );

            let pcu3 = CuInfo {
                x: 32,
                y: 0,
                w: 16,
                h: 16,
                pred_mode: PredMode::Inter,
                affine_flag: true,
                affine_amvr_idx: 1,
                inter_dir: InterDir::L0,
                ref_idx: [0, -1],
                affine_mvd: [[[1, -1], [2, 3]], [[0, 0], [0, 0]]],
                ctp_zero_flag: 1,
                ..CuInfo::default()
            };
            cabac_encode_cu(
                &mut ae, &sqh, &ph_p, None, None, 0, &pcu3, None, None, None, None, false,
            );

            cabac_encode_lcu_end(&mut ae, true);
            ae.finish(&mut bs);
            write_patch_end(&mut bs);

            let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::P, 254);

            // P-CU 1: extend_mvr_flag=1, amvr_idx=3
            assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
            assert_eq!(dec.decode_bin(CTX_AFFINE_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_EXTEND_MVR), 1);
            assert_eq!(dec_tu(&mut dec, 4, CTX_AMVR_IDX, 3, 4), 3);
            assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 1);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 5);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), -4);
            assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

            // P-CU 2: extend_mvr_flag=0, amvr_idx=1
            assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
            assert_eq!(dec.decode_bin(CTX_AFFINE_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_EXTEND_MVR), 0);
            assert_eq!(dec_tu(&mut dec, 4, CTX_AMVR_IDX, 3, 4), 1);
            assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 0);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), -2);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 3);
            assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

            // P-CU 3: affine_flag=1 -> NO extend_mvr_flag, affine_amvr_idx=1
            assert_eq!(dec.decode_bin(CTX_SKIP_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_DIRECT_FLAG), 0);
            assert_eq!(dec.decode_bin(CTX_INTRA_CU_FLAG + 3), 0);
            assert_eq!(dec.decode_bin(CTX_AFFINE_FLAG), 1);
            assert_eq!(dec_tu(&mut dec, 2, CTX_AFFINE_AMVR, 1, 2), 1);
            assert_eq!(dec_tu(&mut dec, 1, CTX_REF_IDX, 2, 2), 0);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 1);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), -1);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_X), 2);
            assert_eq!(dec_mvd_comp(&mut dec, CTX_MVD_Y), 3);
            assert_eq!(dec.decode_bin(CTX_CTP_ZERO), 1);

            assert_eq!(dec.decode_term(), 1);
            assert!(dec.reader.check_patch_end());
        }
    }

    fn dec_isc_str_len_prefix_tu(dec: &mut RefMaecDecoder<'_>, max_val: usize) -> usize {
        let mut val = 0usize;
        while val < max_val {
            let b = if val < 5 {
                dec.decode_bin(CTX_ISC_STR_LEN_PREFIX + ((val + 1) >> 1))
            } else {
                dec.decode_ep()
            };
            if b == 1 {
                break;
            }
            val += 1;
        }
        val
    }

    fn dec_isc_evs_ups_str_len(dec: &mut RefMaecDecoder<'_>, max_str_len: usize) -> usize {
        let max_val_prefix = ceil_log2_usize(max_str_len);
        let prefix = if max_str_len > 1 {
            dec_isc_str_len_prefix_tu(dec, max_val_prefix)
        } else {
            0
        };
        if prefix == 0 {
            return 1;
        }
        let base = 1usize << (prefix - 1);
        let max_val_infix = (max_str_len - 1 - base).min(base - 1);
        let n = ceil_log2_usize(max_val_infix + 1);
        let infix = if n > 1 {
            dec_fl_ep(dec, (n - 1) as u32) as usize
        } else {
            0
        };
        let thd = (1usize << n) - max_val_infix - 1;
        let (k, suf) = if infix < thd || max_val_infix == 0 {
            (0usize, 0usize)
        } else {
            (1usize, dec.decode_ep() as usize)
        };
        base + (infix << k) + suf - thd * k + 1
    }

    fn dec_isc_ubvs_str_len(dec: &mut RefMaecDecoder<'_>, max_str_len: usize) -> usize {
        let max_val_prefix = ceil_log2_usize(max_str_len).saturating_sub(1);
        let raw_prefix = if max_str_len > 2 {
            dec_isc_str_len_prefix_tu(dec, max_val_prefix)
        } else {
            0
        };
        let (prefix, max_val_infix) = if raw_prefix == 0 {
            (0usize, if max_str_len == 1 { 0 } else { 1 })
        } else {
            let p = raw_prefix + 1;
            let base = 1usize << (p - 1);
            (p, (max_str_len - 1 - base).min(base - 1))
        };
        let n = ceil_log2_usize(max_val_infix + 1);
        let infix = if n > 1 {
            dec_fl_ep(dec, (n - 1) as u32) as usize
        } else {
            0
        };
        let thd = (1usize << n) - max_val_infix - 1;
        let (k, suf) = if infix < thd || max_val_infix == 0 {
            (0usize, 0usize)
        } else {
            (1usize, dec.decode_ep() as usize)
        };
        if prefix == 0 {
            suf + 1
        } else {
            (1usize << (prefix - 1)) + (infix << k) + suf - thd * k + 1
        }
    }

    /// Literal Table 41 & Table 42 normative decoder for unit-test round-trip verification.
    fn dec_isc_evs_ubvs_cu(
        dec: &mut RefMaecDecoder<'_>,
        w: usize,
        h: usize,
        tree_comp: TreeComp,
        bit_depth: u32,
        prev_pv_buf_size: usize,
        expected_pv_types: &[u8],
    ) -> IscEvsCu {
        let num_total = w * h;
        let luma_chroma = tree_comp == TreeComp::LumaChroma;
        let trav_xy = |pos: usize| -> (usize, usize) {
            let sy = pos / w;
            let col = pos % w;
            (if (sy & 1) == 0 { col } else { w - 1 - col }, sy)
        };
        let off_above = |sx: usize, sy: usize| -> usize {
            if (sy & 1) == 0 { 2 * sx + 1 } else { 2 * (w - sx) - 1 }
        };

        let ups_present_flag = dec.decode_bin(CTX_ISC_UPS_PRESENT) != 0;
        let num_new_pv = dec_egk_ep(dec, 0) as usize;
        let num_reused_pv = if prev_pv_buf_size > 0 && num_new_pv < 15 {
            dec_egk_ep(dec, 0) as usize
        } else {
            0
        };
        let mut reused_pv_runs = Vec::with_capacity(num_reused_pv);
        for _ in 0..num_reused_pv {
            reused_pv_runs.push(dec_egk_ep(dec, 0) as u8);
        }
        let ups_present = usize::from(ups_present_flag);
        // Table 41 p.90: signed MaxValPvAddress may be -1 when reused == 0 && !ups_present.
        let mut max_val_pv_addr_s = (num_reused_pv + ups_present) as isize - 1;
        let max_val_pv_addr_upper_s = max_val_pv_addr_s + num_new_pv as isize;
        let ups_max_length_minus1 = if ups_present_flag {
            dec_tu(dec, num_total, CTX_ISC_UPS_MAX_LEN, 3, num_total) as u16
        } else {
            0
        };
        if num_new_pv > 0 {
            max_val_pv_addr_s += 1;
        }
        let mut max_val_pv_addr = max_val_pv_addr_s.max(0) as usize;
        let max_val_pv_addr_upper = max_val_pv_addr_upper_s.max(0) as usize;

        let mut pixel_type = vec![0u8; num_total];
        let mut pv_addr_map = vec![0usize; num_total];
        let mut up_yonly_map = vec![1u8; num_total];
        let mut pv_num = num_reused_pv;
        let total_pvs = num_reused_pv + num_new_pv;
        let mut num_coded = 0usize;
        let mut prev_str_type = 0u8;
        let mut strings = Vec::new();
        let mut evs_ups_num_minus1 = Vec::new();

        let dec_one = |dec: &mut RefMaecDecoder<'_>,
                       num_coded: &mut usize,
                       pv_num: &mut usize,
                       max_val_pv_addr: &mut usize,
                       prev_str_type: &mut u8,
                       pixel_type: &mut [u8],
                       pv_addr_map: &mut [usize],
                       up_yonly_map: &mut [u8],
                       strings: &mut Vec<crate::types::IscEvsString>| {
            if total_pvs == 0 {
                let slen = dec_isc_evs_ups_str_len(dec, (ups_max_length_minus1 as usize) + 1);
                for k in 0..slen {
                    let pos = *num_coded + k;
                    let (sx, sy) = trav_xy(pos);
                    pixel_type[pos] = 2;
                    up_yonly_map[pos] = if luma_chroma && ((sx | sy) & 1) == 0 { 0 } else { 1 };
                }
                strings.push(crate::types::IscEvsString {
                    str_type: 2,
                    len: slen as u16,
                    ..crate::types::IscEvsString::default()
                });
                *prev_str_type = 2;
                *num_coded += slen;
                return;
            }
            let mv_addr = *max_val_pv_addr;
            let max_val = mv_addr.saturating_sub(1);
            let n = ceil_log2_usize(mv_addr + 1);
            let prefix = if n > 1 {
                dec_fl_ep(dec, (n - 1) as u32) as usize
            } else {
                0
            };
            let thd = (1usize << n) - max_val - 1;
            let (k, infix) = if prefix < thd || max_val == 0 {
                (0usize, 0usize)
            } else {
                (1usize, dec.decode_ep() as usize)
            };
            let (sx0, sy0) = trav_xy(*num_coded);
            let oa = off_above(sx0, sy0);
            let special = (*num_coded == 0
                || (*prev_str_type == 0 && pixel_type[*num_coded - oa] == 2))
                && mv_addr != 0;
            let suffix = if special && prefix == 0 && infix == 0 {
                dec.decode_ep() as usize
            } else {
                0
            };
            let delta = ((prefix << k) + infix)
                .wrapping_sub(thd * k)
                .wrapping_sub(suffix);
            let modulus = mv_addr + 1;
            let pred_base = if *num_coded > 0 {
                if *prev_str_type != 0 {
                    pv_addr_map[*num_coded - 1] + 1
                } else if pixel_type[*num_coded - oa] != 2 {
                    pv_addr_map[*num_coded - oa] + 1
                } else {
                    mv_addr + 1
                }
            } else {
                mv_addr + 1
            };
            let pv_addr = (delta + (pred_base % modulus)) % modulus;

            if *pv_num < total_pvs && pv_addr == (mv_addr - ups_present) {
                let slen = dec_isc_evs_ups_str_len(dec, num_total - *num_coded);
                let actual = *pv_num;
                *pv_num += 1;
                if *max_val_pv_addr < max_val_pv_addr_upper {
                    *max_val_pv_addr += 1;
                }
                for j in 0..slen {
                    let pos = *num_coded + j;
                    pixel_type[pos] = 1;
                    pv_addr_map[pos] = actual;
                }
                let idx = strings.len();
                strings.push(crate::types::IscEvsString {
                    str_type: 1,
                    len: slen as u16,
                    pv_addr: actual as u8,
                    is_new_pv: true,
                    pv_type: expected_pv_types[idx],
                    ..crate::types::IscEvsString::default()
                });
                *prev_str_type = 1;
                *num_coded += slen;
            } else if pv_addr < *pv_num {
                let slen = dec_isc_evs_ups_str_len(dec, num_total - *num_coded);
                for j in 0..slen {
                    let pos = *num_coded + j;
                    pixel_type[pos] = 1;
                    pv_addr_map[pos] = pv_addr;
                }
                let idx = strings.len();
                strings.push(crate::types::IscEvsString {
                    str_type: 1,
                    len: slen as u16,
                    pv_addr: pv_addr as u8,
                    is_new_pv: false,
                    pv_type: expected_pv_types[idx],
                    ..crate::types::IscEvsString::default()
                });
                *prev_str_type = 1;
                *num_coded += slen;
            } else {
                let slen = dec_isc_evs_ups_str_len(dec, (ups_max_length_minus1 as usize) + 1);
                for j in 0..slen {
                    let pos = *num_coded + j;
                    let (sx, sy) = trav_xy(pos);
                    pixel_type[pos] = 2;
                    pv_addr_map[pos] = pv_addr;
                    up_yonly_map[pos] = if luma_chroma && ((sx | sy) & 1) == 0 { 0 } else { 1 };
                }
                strings.push(crate::types::IscEvsString {
                    str_type: 2,
                    len: slen as u16,
                    ..crate::types::IscEvsString::default()
                });
                *prev_str_type = 2;
                *num_coded += slen;
            }
        };

        while num_coded < w {
            dec_one(
                dec, &mut num_coded, &mut pv_num, &mut max_val_pv_addr, &mut prev_str_type,
                &mut pixel_type, &mut pv_addr_map, &mut up_yonly_map, &mut strings,
            );
        }
        let mut first_flag = 1usize;
        while num_coded < num_total {
            let max_val = num_total - num_coded + first_flag - 1;
            let nv = dec_tu(dec, max_val, CTX_ISC_EVS_UPS_NUM, 0, max_val);
            evs_ups_num_minus1.push(nv as u16);
            let snum = if first_flag != 0 {
                first_flag = 0;
                nv
            } else {
                nv + 1
            };
            for _ in 0..snum {
                dec_one(
                    dec, &mut num_coded, &mut pv_num, &mut max_val_pv_addr, &mut prev_str_type,
                    &mut pixel_type, &mut pv_addr_map, &mut up_yonly_map, &mut strings,
                );
            }
            if num_coded < num_total {
                let slen = dec_isc_ubvs_str_len(dec, num_total - num_coded);
                for j in 0..slen {
                    let pos = num_coded + j;
                    let (sx, sy) = trav_xy(pos);
                    let oa = off_above(sx, sy);
                    if pixel_type[pos - oa] == 2 {
                        pixel_type[pos] = 2;
                    } else {
                        pixel_type[pos] = 0;
                        pv_addr_map[pos] = pv_addr_map[pos - oa];
                    }
                }
                strings.push(crate::types::IscEvsString {
                    str_type: 0,
                    len: slen as u16,
                    ..crate::types::IscEvsString::default()
                });
                prev_str_type = 0;
                num_coded += slen;
            }
        }

        // Pass 2
        let mut pos = 0usize;
        for s in &mut strings {
            let slen = s.len as usize;
            if s.str_type == 2 {
                s.nos_up_y = Vec::with_capacity(slen);
                s.nos_up_cb = vec![0; slen];
                s.nos_up_cr = vec![0; slen];
                for j in 0..slen {
                    s.nos_up_y.push(dec_fl_ep(dec, bit_depth) as u16);
                    if up_yonly_map[pos + j] == 0 {
                        s.nos_up_cb[j] = dec_fl_ep(dec, bit_depth) as u16;
                        s.nos_up_cr[j] = dec_fl_ep(dec, bit_depth) as u16;
                    }
                }
            } else if s.str_type == 1 {
                if s.pv_type == 1 || s.pv_type == 3 {
                    s.fopixel_y = dec_fl_ep(dec, bit_depth) as u16;
                }
                if s.pv_type == 2 || s.pv_type == 3 {
                    s.fopixel_cb = dec_fl_ep(dec, bit_depth) as u16;
                    s.fopixel_cr = dec_fl_ep(dec, bit_depth) as u16;
                }
            }
            pos += slen;
        }
        IscEvsCu {
            ups_present_flag,
            num_new_pv: num_new_pv as u8,
            num_reused_pv: num_reused_pv as u8,
            reused_pv_runs,
            ups_max_length_minus1,
            evs_ups_num_minus1,
            strings,
        }
    }

    #[test]
    fn test_m9_wave2_isc_evs_ubvs_roundtrip() {
        use crate::hls::pic_hdr_init;
        use crate::types::IscEvsString;

        // 1. Exhaustive round-trip of str_length_minus1 (Table 41 UBVS & Table 42 EVS/UPS)
        {
            let mut bs = Bitstream::with_capacity(16384);
            bs.set_emul_prevent(true);
            let mut ae = MaecEncoder::new(PicType::I, 16384);
            for max_len in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 64] {
                for l in 1..=max_len {
                    encode_isc_evs_ups_str_len(&mut ae, l, max_len);
                    encode_isc_ubvs_str_len(&mut ae, l, max_len);
                }
            }
            cabac_encode_lcu_end(&mut ae, true);
            ae.finish(&mut bs);
            write_patch_end(&mut bs);

            let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::I, 254);
            for max_len in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 64] {
                for l in 1..=max_len {
                    assert_eq!(dec_isc_evs_ups_str_len(&mut dec, max_len), l);
                    assert_eq!(dec_isc_ubvs_str_len(&mut dec, max_len), l);
                }
            }
            assert_eq!(dec.decode_term(), 1);
            assert!(dec.reader.check_patch_end());
        }

        // 2. Full cabac_encode_cu_with_isc_full round-trip on 8-bit & 10-bit:
        //    - CU1 (8-bit LumaChroma 4x4): num_new_pv=2, num_reused_pv=1, UPS+EVS+UBVS, ups_present=1, pv_type=3/1/2/0
        //    - CU2 (8-bit LumaChroma 4x4): num_of_pv==0 (UPS-only + UBVS, ups_present=1)
        //    - CU3 (8-bit Luma 4x4): ups_present=0, num_new_pv=1, num_reused_pv=1, pv_type=1/0 (no chroma)
        //    - CU4 (8-bit LumaChroma 4x4): isc_subtype_flag=0 (OS) coexisting with evs_ubvs_enable=1
        //    - CU5 (10-bit LumaChroma 4x4): 10-bit raw bypass samples, num_new_pv=1, UPS+EVS+UBVS
        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.bit_depth = 8;
        cfg.isc_enable = true;
        cfg.isc_evs_enable = true;
        cfg.num_intra_hmvp_cand = 12;
        let sqh8 = sqh_init(&cfg).expect("sqh8");
        let ph8 = pic_hdr_init(&sqh8, &cfg, PicType::I, 0, 0, 28);
        assert_eq!(ph8.picture_isc_os_enable_flag, 1);
        assert_eq!(ph8.picture_isc_evs_ubvs_enable_flag, 1);

        let evs1 = IscEvsCu {
            ups_present_flag: true,
            num_new_pv: 2,
            num_reused_pv: 1,
            reused_pv_runs: vec![2],
            ups_max_length_minus1: 3,
            evs_ups_num_minus1: vec![1, 0, 0], // first=1 (1 EVS/UPS then UBVS), next=0+1 (1 UPS then UBVS), next=0+1 (EVS)
            strings: vec![
                // row 0 (pos 0..4): new pv 1 (len 2, pv_type=3 Y+Cb+Cr), reused pv 0 (len 2, pv_type=0)
                IscEvsString {
                    str_type: 1, len: 2, pv_addr: 1, is_new_pv: true, pv_type: 3,
                    fopixel_y: 120, fopixel_cb: 130, fopixel_cr: 140, ..IscEvsString::default()
                },
                IscEvsString {
                    str_type: 1, len: 2, pv_addr: 0, is_new_pv: false, pv_type: 0,
                    ..IscEvsString::default()
                },
                // evs_ups_num=1 (first): 1 new pv 2 (len 2, pv_type=1 Y-only) + UBVS (len 4)
                IscEvsString {
                    str_type: 1, len: 2, pv_addr: 2, is_new_pv: true, pv_type: 1,
                    fopixel_y: 77, ..IscEvsString::default()
                },
                IscEvsString { str_type: 0, len: 4, ..IscEvsString::default() },
                // evs_ups_num=0 (+1=1): UPS (len 2, pos 10=(2,2) even! -> cb/cr at j=0, pos 11=(3,2) odd x) + UBVS (len 2)
                // wait: pos 0..4 (row0: 2+2), pos 4..6 (row1: 2), pos 6..10 (UBVS len 4: 2 in row1 + 2 in row2=(0,2),(1,2)),
                //       pos 10..12 (UPS len 2: (2,2) even -> j=0, (3,2) odd -> j=1)!
                IscEvsString {
                    str_type: 2, len: 2,
                    nos_up_y: vec![11, 22], nos_up_cb: vec![155, 0], nos_up_cr: vec![166, 0],
                    ..IscEvsString::default()
                },
                IscEvsString { str_type: 0, len: 2, ..IscEvsString::default() },
                // evs_ups_num=0 (+1=1): reactivate pv 2 UV-only (len 2, pv_type=2 Cb+Cr) covering pos 14..16
                IscEvsString {
                    str_type: 1, len: 2, pv_addr: 2, is_new_pv: false, pv_type: 2,
                    fopixel_cb: 90, fopixel_cr: 95, ..IscEvsString::default()
                },
            ],
        };

        let evs2 = IscEvsCu {
            ups_present_flag: true,
            num_new_pv: 0,
            num_reused_pv: 0,
            reused_pv_runs: vec![],
            ups_max_length_minus1: 3,
            evs_ups_num_minus1: vec![0, 1], // first=0 (UBVS len 4), then 1+1=2 (UPS len 4 + UPS len 4)
            strings: vec![
                // row 0 (pos 0..4): (0,0) even, (1,0) odd, (2,0) even, (3,0) odd
                IscEvsString {
                    str_type: 2, len: 4,
                    nos_up_y: vec![10, 20, 30, 40],
                    nos_up_cb: vec![110, 0, 130, 0],
                    nos_up_cr: vec![210, 0, 230, 0],
                    ..IscEvsString::default()
                },
                // UBVS len 4 (pos 4..8)
                IscEvsString { str_type: 0, len: 4, ..IscEvsString::default() },
                // row 2 (pos 8..12): (0,2) even, (1,2) odd, (2,2) even, (3,2) odd
                IscEvsString {
                    str_type: 2, len: 4,
                    nos_up_y: vec![50, 60, 70, 80],
                    nos_up_cb: vec![140, 0, 160, 0],
                    nos_up_cr: vec![170, 0, 180, 0],
                    ..IscEvsString::default()
                },
                // row 3 (pos 12..16): y=3 odd -> Y-only
                IscEvsString {
                    str_type: 2, len: 4,
                    nos_up_y: vec![91, 92, 93, 94],
                    nos_up_cb: vec![0, 0, 0, 0],
                    nos_up_cr: vec![0, 0, 0, 0],
                    ..IscEvsString::default()
                },
            ],
        };

        let evs3 = IscEvsCu {
            ups_present_flag: false,
            num_new_pv: 1,
            num_reused_pv: 1,
            reused_pv_runs: vec![0],
            ups_max_length_minus1: 0,
            evs_ups_num_minus1: vec![0], // first=0 -> UBVS covers remaining 12 pixels
            strings: vec![
                IscEvsString {
                    str_type: 1, len: 2, pv_addr: 1, is_new_pv: true, pv_type: 1,
                    fopixel_y: 201, ..IscEvsString::default()
                },
                IscEvsString {
                    str_type: 1, len: 2, pv_addr: 0, is_new_pv: false, pv_type: 0,
                    ..IscEvsString::default()
                },
                IscEvsString { str_type: 0, len: 12, ..IscEvsString::default() },
            ],
        };

        let os4 = vec![IscPart {
            match_type: 1,
            len: 16,
            sv_above: true,
            sv: Mv::new(0, -1),
            ..IscPart::default()
        }];

        let mut bs = Bitstream::with_capacity(8192);
        bs.set_emul_prevent(true);
        let mut ae = MaecEncoder::new(PicType::I, 8192);

        let cu_evs_lc = CuInfo {
            x: 0, y: 0, w: 4, h: 4,
            tree_comp: TreeComp::LumaChroma, pred_mode: PredMode::Isc, isc_subtype_flag: 1,
            ..CuInfo::default()
        };
        let cu_evs_l = CuInfo {
            x: 8, y: 0, w: 4, h: 4,
            tree_comp: TreeComp::Luma, pred_mode: PredMode::Isc, isc_subtype_flag: 1,
            ..CuInfo::default()
        };
        let cu_os = CuInfo {
            x: 12, y: 0, w: 4, h: 4,
            tree_comp: TreeComp::LumaChroma, pred_mode: PredMode::Isc, isc_subtype_flag: 0,
            ..CuInfo::default()
        };
        cabac_encode_cu_with_isc_full(&mut ae, &sqh8, &ph8, None, None, 0, &cu_evs_lc, None, None, None, None, false, None, Some(&evs1), 5);
        cabac_encode_cu_with_isc_full(&mut ae, &sqh8, &ph8, None, None, 0, &cu_evs_lc, None, None, None, None, false, None, Some(&evs2), 0);
        cabac_encode_cu_with_isc_full(&mut ae, &sqh8, &ph8, None, None, 0, &cu_evs_l, None, None, None, None, false, None, Some(&evs3), 3);
        cabac_encode_cu_with_isc_full(&mut ae, &sqh8, &ph8, None, None, 0, &cu_os, None, None, None, None, false, Some(&os4), None, 0);
        cabac_encode_lcu_end(&mut ae, true);
        ae.finish(&mut bs);
        write_patch_end(&mut bs);

        let mut dec = RefMaecDecoder::new(bs.as_slice(), PicType::I, 254);
        assert_eq!(dec.decode_bin(CTX_ISC_IBC_FLAG), 1);
        assert_eq!(dec.decode_bin(CTX_ISC_SUBTYPE_FLAG), 1);
        assert_eq!(dec_isc_evs_ubvs_cu(&mut dec, 4, 4, TreeComp::LumaChroma, 8, 5, &[3, 0, 1, 0, 0, 0, 2]), evs1);
        assert_eq!(dec.decode_bin(CTX_ISC_IBC_FLAG), 1);
        assert_eq!(dec.decode_bin(CTX_ISC_SUBTYPE_FLAG), 1);
        assert_eq!(dec_isc_evs_ubvs_cu(&mut dec, 4, 4, TreeComp::LumaChroma, 8, 0, &[0, 0, 0, 0]), evs2);
        assert_eq!(dec.decode_bin(CTX_ISC_IBC_FLAG), 1);
        assert_eq!(dec.decode_bin(CTX_ISC_SUBTYPE_FLAG), 1);
        assert_eq!(dec_isc_evs_ubvs_cu(&mut dec, 4, 4, TreeComp::Luma, 8, 3, &[1, 0, 0]), evs3);
        assert_eq!(dec.decode_bin(CTX_ISC_IBC_FLAG), 1);
        assert_eq!(dec.decode_bin(CTX_ISC_SUBTYPE_FLAG), 0);
        assert_eq!(dec_isc_os_cu(&mut dec, 8, sqh8.chroma_format, 4, 4, TreeComp::LumaChroma), os4);
        assert_eq!(dec.decode_term(), 1);
        assert!(dec.reader.check_patch_end());

        // 10-bit EVS/UBVS check (sample values > 255)
        let mut cfg10 = cfg.clone();
        cfg10.bit_depth = 10;
        let sqh10 = sqh_init(&cfg10).expect("sqh10");
        let ph10 = pic_hdr_init(&sqh10, &cfg10, PicType::I, 0, 0, 28);
        let evs10 = IscEvsCu {
            ups_present_flag: true,
            num_new_pv: 1,
            num_reused_pv: 0,
            reused_pv_runs: vec![],
            ups_max_length_minus1: 1,
            evs_ups_num_minus1: vec![0],
            strings: vec![
                IscEvsString {
                    str_type: 1, len: 2, pv_addr: 0, is_new_pv: true, pv_type: 3,
                    fopixel_y: 900, fopixel_cb: 512, fopixel_cr: 1023, ..IscEvsString::default()
                },
                IscEvsString {
                    str_type: 2, len: 2,
                    nos_up_y: vec![777, 888], nos_up_cb: vec![666, 0], nos_up_cr: vec![999, 0],
                    ..IscEvsString::default()
                },
                IscEvsString { str_type: 0, len: 12, ..IscEvsString::default() },
            ],
        };
        let mut bs10 = Bitstream::with_capacity(4096);
        bs10.set_emul_prevent(true);
        let mut ae10 = MaecEncoder::new(PicType::I, 4096);
        cabac_encode_cu_with_isc_full(&mut ae10, &sqh10, &ph10, None, None, 0, &cu_evs_lc, None, None, None, None, false, None, Some(&evs10), 0);
        cabac_encode_lcu_end(&mut ae10, true);
        ae10.finish(&mut bs10);
        write_patch_end(&mut bs10);
        let mut dec10 = RefMaecDecoder::new(bs10.as_slice(), PicType::I, 254);
        assert_eq!(dec10.decode_bin(CTX_ISC_IBC_FLAG), 1);
        assert_eq!(dec10.decode_bin(CTX_ISC_SUBTYPE_FLAG), 1);
        assert_eq!(dec_isc_evs_ubvs_cu(&mut dec10, 4, 4, TreeComp::LumaChroma, 10, 0, &[3, 0, 0]), evs10);
        assert_eq!(dec10.decode_term(), 1);
        assert!(dec10.reader.check_patch_end());

        // Regression test for Table 41 signed MaxValPvAddress = -1 -> 0 / 1:
        // num_reused_pv == 0, ups_present_flag == false, num_new_pv == 1 (solid + UBVS) and num_new_pv == 2 (two-color no UPS).
        let evs_1pv = IscEvsCu {
            ups_present_flag: false,
            num_new_pv: 1,
            num_reused_pv: 0,
            reused_pv_runs: vec![],
            ups_max_length_minus1: 0,
            evs_ups_num_minus1: vec![0],
            strings: vec![
                IscEvsString {
                    str_type: 1, len: 4, pv_addr: 0, is_new_pv: true, pv_type: 3,
                    fopixel_y: 128, fopixel_cb: 128, fopixel_cr: 128, ..IscEvsString::default()
                },
                IscEvsString { str_type: 0, len: 12, ..IscEvsString::default() },
            ],
        };
        let evs_2pv = IscEvsCu {
            ups_present_flag: false,
            num_new_pv: 2,
            num_reused_pv: 0,
            reused_pv_runs: vec![],
            ups_max_length_minus1: 0,
            evs_ups_num_minus1: vec![0],
            strings: vec![
                IscEvsString {
                    str_type: 1, len: 2, pv_addr: 0, is_new_pv: true, pv_type: 3,
                    fopixel_y: 50, fopixel_cb: 100, fopixel_cr: 150, ..IscEvsString::default()
                },
                IscEvsString {
                    str_type: 1, len: 2, pv_addr: 1, is_new_pv: true, pv_type: 3,
                    fopixel_y: 200, fopixel_cb: 110, fopixel_cr: 160, ..IscEvsString::default()
                },
                IscEvsString { str_type: 0, len: 12, ..IscEvsString::default() },
            ],
        };
        let mut bs_np = Bitstream::with_capacity(4096);
        bs_np.set_emul_prevent(true);
        let mut ae_np = MaecEncoder::new(PicType::I, 4096);
        cabac_encode_cu_with_isc_full(&mut ae_np, &sqh8, &ph8, None, None, 0, &cu_evs_lc, None, None, None, None, false, None, Some(&evs_1pv), 0);
        cabac_encode_cu_with_isc_full(&mut ae_np, &sqh8, &ph8, None, None, 0, &cu_evs_lc, None, None, None, None, false, None, Some(&evs_2pv), 0);
        cabac_encode_lcu_end(&mut ae_np, true);
        ae_np.finish(&mut bs_np);
        write_patch_end(&mut bs_np);
        let mut dec_np = RefMaecDecoder::new(bs_np.as_slice(), PicType::I, 254);
        assert_eq!(dec_np.decode_bin(CTX_ISC_IBC_FLAG), 1);
        assert_eq!(dec_np.decode_bin(CTX_ISC_SUBTYPE_FLAG), 1);
        assert_eq!(dec_isc_evs_ubvs_cu(&mut dec_np, 4, 4, TreeComp::LumaChroma, 8, 0, &[3, 0]), evs_1pv);
        assert_eq!(dec_np.decode_bin(CTX_ISC_IBC_FLAG), 1);
        assert_eq!(dec_np.decode_bin(CTX_ISC_SUBTYPE_FLAG), 1);
        assert_eq!(dec_isc_evs_ubvs_cu(&mut dec_np, 4, 4, TreeComp::LumaChroma, 8, 0, &[3, 3, 0]), evs_2pv);
        assert_eq!(dec_np.decode_term(), 1);
        assert!(dec_np.reader.check_patch_end());
    }

    #[test]
    fn test_511_fast_egk_ep_and_tu_ep_bit_exact() {
        let ref_egk = |ae: &mut MaecEncoder, val: u32, k: u32| {
            let q = (val >> k) + 1;
            let mut m = 0u32;
            while (1u32 << (m + 1)) <= q {
                m += 1;
            }
            for _ in 0..m {
                ae.encode_ep(0);
            }
            ae.encode_ep(1);
            let rem = val - (((1u32 << m) - 1) << k);
            if k + m > 0 {
                ae.encode_ep_bins(rem, k + m);
            }
        };
        let ref_tu = |ae: &mut MaecEncoder, val: usize, max_val: usize| {
            for _ in 0..val {
                ae.encode_ep(0);
            }
            if val < max_val {
                ae.encode_ep(1);
            }
        };

        let mut ae_fast = MaecEncoder::new(PicType::B, 32768);
        let mut ae_ref = MaecEncoder::new(PicType::B, 32768);
        let mut rdo_fast = MaecEncoder::new_rdo(PicType::B);
        let mut rdo_ref = MaecEncoder::new_rdo(PicType::B);

        // Cover k = 0, 2, 5 across small, boundary (total_bits == 31, 32, 33), and large values
        let vals: [u32; 28] = [
            0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 255, 511, 1023, 4095, 16383,
            32767, 65534, 65535, 65536, 131071, 131072, 262143, 262144, 1_000_000,
        ];
        for &k in &[0u32, 2, 5] {
            for &v in &vals {
                encode_egk_ep(&mut ae_fast, v, k);
                ref_egk(&mut ae_ref, v, k);
                encode_egk_ep(&mut rdo_fast, v, k);
                ref_egk(&mut rdo_ref, v, k);
                assert_eq!(ae_fast.bits_q8(), ae_ref.bits_q8(), "egk k={k} v={v}");
                assert_eq!(rdo_fast.bits_q8(), rdo_ref.bits_q8(), "egk rdo k={k} v={v}");
            }
        }

        // Cover encode_tu_ep across small, nbits == 31, 32, 33, and >32 fallback
        for &max_val in &[0usize, 1, 3, 7, 15, 31, 32, 33, 40] {
            for val in 0..=max_val {
                encode_tu_ep(&mut ae_fast, val, max_val);
                ref_tu(&mut ae_ref, val, max_val);
                encode_tu_ep(&mut rdo_fast, val, max_val);
                ref_tu(&mut rdo_ref, val, max_val);
                assert_eq!(ae_fast.bits_q8(), ae_ref.bits_q8(), "tu {val}/{max_val}");
                assert_eq!(
                    rdo_fast.bits_q8(),
                    rdo_ref.bits_q8(),
                    "tu rdo {val}/{max_val}"
                );
            }
        }

        ae_fast.encode_terminate(1);
        ae_ref.encode_terminate(1);
        let mut bs_fast = Bitstream::with_capacity(32768);
        let mut bs_ref = Bitstream::with_capacity(32768);
        bs_fast.set_emul_prevent(true);
        bs_ref.set_emul_prevent(true);
        ae_fast.finish(&mut bs_fast);
        ae_ref.finish(&mut bs_ref);
        write_patch_end(&mut bs_fast);
        write_patch_end(&mut bs_ref);
        assert_eq!(bs_fast.as_slice(), bs_ref.as_slice());

        // Also round-trip decode every encoded value to confirm bitstream integrity
        let mut dec = RefMaecDecoder::new(bs_fast.as_slice(), PicType::B, 254);
        for &k in &[0u32, 2, 5] {
            for &v in &vals {
                assert_eq!(dec_egk_ep(&mut dec, k), v, "egk decode k={k} v={v}");
            }
        }
        for &max_val in &[0usize, 1, 3, 7, 15, 31, 32, 33, 40] {
            for val in 0..=max_val {
                assert_eq!(dec_tu_ep(&mut dec, max_val), val, "tu decode {val}/{max_val}");
            }
        }
        assert_eq!(dec.decode_term(), 1);
        assert!(dec.reader.check_patch_end());
    }

    #[test]
    fn test_513_intra_luma_mode_cost_cache_bit_exact() {
        let mut rng = 0x513C_A0CEu32;
        let next_rng = |s: &mut u32| -> u32 {
            let mut x = *s;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *s = x;
            x
        };

        let mpms: [[u8; 2]; 5] = [[0, 1], [0, 2], [2, 24], [12, 50], [64, 65]];

        for pic_type in [PicType::I, PicType::B] {
            let mut ae = MaecEncoder::new_rdo(pic_type);
            // Train all 8 intra luma mode contexts with varied non-uniform probabilities
            for _ in 0..240 {
                let off = (next_rng(&mut rng) as usize) % 8;
                let bit = u32::from((next_rng(&mut rng) % 5) < ((off as u32) % 4 + 1));
                ae.encode_bin(bit, CTX_INTRA_LUMA_MODE + off);
            }

            let ctx_before = ae.ctx;
            let bits_before = ae.bits_q8();

            for eipm_en in [0u8, 1u8] {
                let mut sqh = Avs3Sqh::default();
                sqh.eipm_enable_flag = eipm_en;

                for &mpm in &mpms {
                    let cache = IntraLumaModeCostCache::new(&ae, &sqh, mpm);
                    // Read-only guarantee: constructing & querying cache never mutates ae
                    assert_eq!(ae.ctx, ctx_before);
                    assert_eq!(ae.bits_q8(), bits_before);

                    let mark = ae.rdo_checkpoint();
                    for mode in 0..NUM_INTRA_MODES {
                        if mode as u8 == INTRA_PCM {
                            continue;
                        }
                        let cached = cache.bits_q8(mode as u8);
                        ae.rdo_restore(&mark);
                        let b0 = ae.bits_q8();
                        cabac_encode_intra_luma_mode(&mut ae, &sqh, mode as u8, mpm);
                        let exact = ae.bits_q8() - b0;
                        assert_eq!(
                            cached, exact,
                            "IntraLumaModeCostCache mismatch pic={pic_type:?} eipm={eipm_en} mpm={mpm:?} mode={mode}"
                        );
                    }
                    ae.rdo_rollback(mark);
                    assert_eq!(ae.ctx, ctx_before);
                    assert_eq!(ae.bits_q8(), bits_before);
                }
            }
        }
    }
}
