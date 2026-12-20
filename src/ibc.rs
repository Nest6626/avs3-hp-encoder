//! Intra Block Copy (IBC) per T/AI 109.2-2021 Sections 9.5.6.4, 9.5.6.7, and 9.7.2:
//! - Intra-HMVP FIFO table (`IntraHmvpTable`, up to 12 entries) with `HbvpEmptyFlag` tracking
//! - Normative 7-class CBVP derivation (`derive_cbvp_all`)
//! - Normative ABVR (1-pel / 4-pel) BV rounding & reconstruction (`ibc_encode_decode_bv`)
//! - Normative reference region & 128x128 VPDU virtual-buffer validity (`is_ibc_bv_valid`)
//! - Normative luma integer-pel & chroma 2-tap half-pel IBC prediction (`ibc_pred_luma`, `ibc_pred_chroma`)
//! - Fast deterministic IBC block vector search (`ibc_search_cu`).

use crate::simd::{sad_u16, sad_u8};
use crate::types::{
    clip3, rounding_shift, Avs3PatchHdr, Avs3Pic, Avs3Sqh, Mv, Pel, PicType, PredMode,
    AVS3_MAX_INTRA_HMVP_CAND,
};

/* =========================================================================
 * Section 9.5.6.7: Intra-HMVP Table (up to 12 entries, reset per LCU row)
 * ========================================================================= */

#[derive(Debug, Clone, Copy, Default)]
pub struct IntraHmvpEntry {
    pub bv: Mv,
    pub x: usize,
    pub y: usize,
    pub size: usize,
    pub cnt: u32,
}

#[derive(Debug, Clone)]
pub struct IntraHmvpTable {
    pub list: [IntraHmvpEntry; AVS3_MAX_INTRA_HMVP_CAND],
    pub cnt: usize,
    pub max_cand: usize,
    /// Spec `HbvpEmptyFlag` (Table 35 p.68 & Sec 9.4 Step 1 & Sec 9.5.6.4.1):
    /// Initialized to `false` (0) at the start of every LCU row in each patch;
    /// set to `true` (1) upon completing any IBC CU in the row.
    pub hbvp_not_empty: bool,
}

impl Default for IntraHmvpTable {
    fn default() -> Self {
        Self::new(0)
    }
}

impl IntraHmvpTable {
    pub fn new(max_cand: usize) -> Self {
        Self {
            list: [IntraHmvpEntry::default(); AVS3_MAX_INTRA_HMVP_CAND],
            cnt: 0,
            max_cand: max_cand.min(AVS3_MAX_INTRA_HMVP_CAND),
            hbvp_not_empty: false,
        }
    }

    /// Section 9.4 Step 1: Reset at the first LCU of every LCU row inside a patch.
    pub fn reset(&mut self, max_cand: usize) {
        self.list = [IntraHmvpEntry::default(); AVS3_MAX_INTRA_HMVP_CAND];
        self.cnt = 0;
        self.max_cand = max_cand.min(AVS3_MAX_INTRA_HMVP_CAND);
        self.hbvp_not_empty = false;
    }

    /// Section 9.5.6.4.1, 9.5.6.4.4, and 9.5.6.7: Update Intra-HMVP after an IBC CU.
    pub fn update(&mut self, bv: Mv, x: usize, y: usize, w: usize, h: usize) {
        self.update_with_size(bv, x, y, w * h);
    }

    /// Section 9.5.6.7: Update Intra-HMVP with explicit `size` (`w * h` for IBC, `StrLen` for ISC).
    pub fn update_with_size(&mut self, bv: Mv, x: usize, y: usize, size: usize) {
        self.hbvp_not_empty = true;
        if self.max_cand == 0 {
            return;
        }

        let mut cur = IntraHmvpEntry {
            bv,
            x,
            y,
            size,
            cnt: 0,
        };

        if self.cnt == 0 {
            self.list[0] = cur;
            self.cnt = 1;
            return;
        }

        let mut idx = 0usize;
        while idx < self.cnt {
            if self.list[idx].bv == cur.bv {
                break;
            }
            idx += 1;
        }

        if idx < self.cnt {
            /* Step d): duplicate BV found -> increment cnt, keep newer block's (x, y) and max size */
            cur.cnt = self.list[idx].cnt + 1;
            if cur.size < self.list[idx].size {
                cur.size = self.list[idx].size;
            }
            for i in idx..(self.cnt - 1) {
                self.list[i] = self.list[i + 1];
            }
            self.list[self.cnt - 1] = cur;
        } else if self.cnt == self.max_cand {
            for i in 0..(self.cnt - 1) {
                self.list[i] = self.list[i + 1];
            }
            self.list[self.cnt - 1] = cur;
        } else {
            self.list[self.cnt] = cur;
            self.cnt += 1;
        }
    }
}

/* =========================================================================
 * Section 9.5.6.4.2: Class-Based Block Vector Prediction (CBVP, 7 classes)
 * ========================================================================= */

/// Derive all 7 CBVP candidate predictors (`cbvp_idx = 0..=6`) and whether BV
/// prediction is active (`num_allowed >= 2` per Section 9.5.6.4.2.1 Step 1a).
#[allow(clippy::too_many_arguments)]
pub fn derive_cbvp_all(
    table: &IntraHmvpTable,
    pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    pic_type: PicType,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> ([Mv; 7], bool) {
    let num_allowed = table.cnt.min(table.max_cand);
    if num_allowed < 2 {
        return ([Mv::ZERO; 7], false);
    }

    /* Section 9.5.6.4.2.2: Classify IntraHmvpCandList from num_allowed-1 down to 0 */
    let mut cls = [Mv::ZERO; 7];
    let mut valid = [false; 7];
    for idx in (0..num_allowed).rev() {
        let e = table.list[idx];
        if e.size > 32 && !valid[0] {
            cls[0] = e.bv;
            valid[0] = true;
        } else if e.cnt >= 3 && !valid[1] {
            cls[1] = e.bv;
            valid[1] = true;
        } else if e.x < x && e.y < y && !valid[4] {
            cls[4] = e.bv;
            valid[4] = true;
        } else if e.x >= x + w && e.y < y && !valid[5] {
            cls[5] = e.bv;
            valid[5] = true;
        } else if e.y >= y + h && e.x < x && !valid[6] {
            cls[6] = e.bv;
            valid[6] = true;
        } else if e.y < y && e.x >= x && e.x < x + w && !valid[3] {
            cls[3] = e.bv;
            valid[3] = true;
        } else if e.x < x && e.y >= y && e.y < y + h && !valid[2] {
            cls[2] = e.bv;
            valid[2] = true;
        }
    }

    /* Section 9.5.6.4.2.1 Step 2b: Spatial IBC / ISC candidates A & B */
    let lcu = sqh.lcu_size;
    let mut cand_a: Option<Mv> = None;
    let mut cand_b: Option<Mv> = None;

    /* Step 2b(1): I-picture, (x-8, y+h/2) same LCU, IBC or ISC */
    if pic_type == PicType::I && x >= 8 {
        let ax = x - 8;
        let ay = y + (h >> 1);
        if ax / lcu == x / lcu && ay < pic.coded_h {
            let scu = (ay >> 2) * pic.scu_w + (ax >> 2);
            let pm = pic.pred_mode[scu];
            if pic.coded_flag[scu] != 0
                && pic.patch_id[scu] == patch_id
                && (pm == PredMode::Ibc as u8 || pm == PredMode::Isc as u8)
            {
                cand_a = Some(pic.bv[scu]);
            }
        }
    }
    /* Step 2b(2): fallback (x-4, y+h/2) reconstructed ISC with non-collinear/non-rect substring */
    if cand_a.is_none() && x >= 4 {
        let ax = x - 4;
        let ay = y + (h >> 1);
        if ay < pic.coded_h {
            let scu = (ay >> 2) * pic.scu_w + (ax >> 2);
            if pic.coded_flag[scu] != 0
                && pic.patch_id[scu] == patch_id
                && pic.pred_mode[scu] == PredMode::Isc as u8
                && !pic.isc_cbvp_ok.is_empty()
                && pic.isc_cbvp_ok[scu] != 0
            {
                cand_a = Some(pic.bv[scu]);
            }
        }
    }

    /* Step 2b(3): I-picture, (x+w/2, y-8) same LCU, IBC or ISC */
    if pic_type == PicType::I && y >= 8 {
        let bx = x + (w >> 1);
        let by = y - 8;
        if by / lcu == y / lcu && bx < pic.coded_w {
            let scu = (by >> 2) * pic.scu_w + (bx >> 2);
            let pm = pic.pred_mode[scu];
            if pic.coded_flag[scu] != 0
                && pic.patch_id[scu] == patch_id
                && (pm == PredMode::Ibc as u8 || pm == PredMode::Isc as u8)
            {
                cand_b = Some(pic.bv[scu]);
            }
        }
    }
    /* Step 2b(4): fallback (x+w/2, y-4) reconstructed ISC with non-collinear/non-rect substring */
    if cand_b.is_none() && y >= 4 {
        let bx = x + (w >> 1);
        let by = y - 4;
        if bx < pic.coded_w {
            let scu = (by >> 2) * pic.scu_w + (bx >> 2);
            if pic.coded_flag[scu] != 0
                && pic.patch_id[scu] == patch_id
                && pic.pred_mode[scu] == PredMode::Isc as u8
                && !pic.isc_cbvp_ok.is_empty()
                && pic.isc_cbvp_ok[scu] != 0
            {
                cand_b = Some(pic.bv[scu]);
            }
        }
    }

    /* Step 2a, 2c, 2d: Fill final CBVP predictor for each cbvp_idx in 0..7 */
    let mut out = [Mv::ZERO; 7];
    for cidx in 0..7 {
        if valid[cidx] {
            out[cidx] = cls[cidx];
        } else if (cidx & 1) == 0 && cand_a.is_some() {
            out[cidx] = cand_a.unwrap();
        } else if (cidx & 1) == 1 && cand_b.is_some() {
            out[cidx] = cand_b.unwrap();
        } else if cidx < num_allowed {
            out[cidx] = table.list[num_allowed % (cidx + 1)].bv;
        } else {
            out[cidx] = table.list[0].bv;
        }
    }

    (out, true)
}

/* =========================================================================
 * Section 9.5.6.4.3: Normative BV Encoding & Decoding with ABVR
 * ========================================================================= */

/// Encode a target integer-pel BV (in 1/4-pel units) using `raw_bvp`, `use_pred`,
/// and `abvr_idx` (`0` = 1-pel / shift 2, `1` = 4-pel / shift 4).
/// Returns `(reconstructed_bv, coded_bvd, rounded_bvp)`.
#[inline]
pub fn ibc_encode_decode_bv(
    target_bv: Mv,
    raw_bvp: Mv,
    use_pred: bool,
    abvr_idx: u8,
) -> (Mv, Mv, Mv) {
    /* Table 35 semantics p.143: abvr_index=0 -> AbvrIndex=0 (shift 2); abvr_index=1 -> AbvrIndex=2 (shift 4) */
    let shift: u8 = if abvr_idx != 0 { 4 } else { 2 };

    let bvp = if use_pred {
        Mv::new(
            (rounding_shift(raw_bvp.x as i32, shift) << shift) as i16,
            (rounding_shift(raw_bvp.y as i32, shift) << shift) as i16,
        )
    } else {
        Mv::ZERO
    };

    let diff_x = target_bv.x as i32 - bvp.x as i32;
    let diff_y = target_bv.y as i32 - bvp.y as i32;
    let bvd_x = clip3(-32768, 32767, rounding_shift(diff_x, shift));
    let bvd_y = clip3(-32768, 32767, rounding_shift(diff_y, shift));

    let rec_x = clip3(-32768, 32767, (bvd_x << shift) + bvp.x as i32);
    let rec_y = clip3(-32768, 32767, (bvd_y << shift) + bvp.y as i32);

    (
        Mv::new(rec_x as i16, rec_y as i16),
        Mv::new(bvd_x as i16, bvd_y as i16),
        bvp,
    )
}

/* =========================================================================
 * Section 9.5.6.4.5: Normative IBC Reference Area & Virtual Buffer Validity
 * ========================================================================= */

/// Check if `bv` (in 1/4-pel units) strictly satisfies all T/AI 109.2-2021
/// Section 9.5.6.4.5 IBC reference constraints for CU `(x, y, w, h)`.
#[allow(clippy::too_many_arguments)]
pub fn is_ibc_bv_valid(
    sqh: &Avs3Sqh,
    pic: &Avs3Pic,
    pht: &Avs3PatchHdr,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    bv: Mv,
    patch_id: u16,
) -> bool {
    /* Must be non-zero integer-pel BV */
    if (bv.x & 3) != 0 || (bv.y & 3) != 0 || (bv.x == 0 && bv.y == 0) {
        return false;
    }

    let bx = (bv.x >> 2) as i32;
    let by = (bv.y >> 2) as i32;
    let x_tl = x as i32 + bx;
    let y_tl = y as i32 + by;
    let x_br = x_tl + w as i32 - 1;
    let y_br = y_tl + h as i32 - 1;

    /* Must lie within coded picture & current patch bounds */
    let lcu = sqh.lcu_size as i32;
    let patch_x0 = (pht.lcu_x * sqh.lcu_size) as i32;
    let patch_y0 = (pht.lcu_y * sqh.lcu_size) as i32;
    let patch_x1 = ((pht.lcu_x + pht.lcu_w) * sqh.lcu_size).min(pic.coded_w) as i32;
    let patch_y1 = ((pht.lcu_y + pht.lcu_h) * sqh.lcu_size).min(pic.coded_h) as i32;

    if x_tl < patch_x0 || y_tl < patch_y0 || x_br >= patch_x1 || y_br >= patch_y1 {
        return false;
    }

    /* Same LCU row & within current LCU or left N LCUs */
    let cur_lcu_x = (x as i32) / lcu;
    let cur_lcu_y = (y as i32) / lcu;
    let ref_lcu_y_tl = y_tl / lcu;
    let ref_lcu_y_br = y_br / lcu;
    if ref_lcu_y_tl != cur_lcu_y || ref_lcu_y_br != cur_lcu_y {
        return false;
    }

    let lcu_log2 = sqh.lcu_size_log2;
    let n_left: i32 = (1i32 << ((7 - lcu_log2) << 1)) - if lcu_log2 < 7 { 1 } else { 0 };
    let min_lcu_x = cur_lcu_x - n_left;
    let ref_lcu_x_tl = x_tl / lcu;
    let ref_lcu_x_br = x_br / lcu;
    if ref_lcu_x_tl < min_lcu_x || ref_lcu_x_br > cur_lcu_x {
        return false;
    }

    /* Single VPDU constraint: vSize = min(LcuSize, 64) */
    let v_size = lcu.min(64);
    if (x_tl / v_size) != (x_br / v_size) || (y_tl / v_size) != (y_br / v_size) {
        return false;
    }

    /* LCU=128 left-LCU virtual buffer overwrite check (Sec 9.5.6.4.5 p.222) */
    if lcu == 128 && ref_lcu_x_tl < cur_lcu_x {
        let col_vx = (((x_tl + 128) / 64) * 64) as usize;
        let col_vy = ((y_tl / 64) * 64) as usize;
        let cur_vx = (x / 64) * 64;
        let cur_vy = (y / 64) * 64;
        /* Current CU cannot be inside the colocated 64x64 VPDU */
        if cur_vx == col_vx && cur_vy == col_vy {
            return false;
        }
        /* Top-left of colocated 64x64 VPDU in current LCU must not yet be reconstructed */
        if col_vx < pic.coded_w && col_vy < pic.coded_h {
            let col_scu = (col_vy >> 2) * pic.scu_w + (col_vx >> 2);
            if pic.coded_flag[col_scu] != 0 {
                return false;
            }
        }
    }

    /* Every 4x4 SCU overlapped by the reference block must be reconstructed & in same patch */
    let sx0 = (x_tl as usize) >> 2;
    let sy0 = (y_tl as usize) >> 2;
    let sx1 = (x_br as usize) >> 2;
    let sy1 = (y_br as usize) >> 2;
    for sy in sy0..=sy1 {
        let row = sy * pic.scu_w;
        for sx in sx0..=sx1 {
            let idx = row + sx;
            if pic.coded_flag[idx] == 0 || pic.patch_id[idx] != patch_id {
                return false;
            }
        }
    }

    true
}

/* =========================================================================
 * Section 9.7.2: Normative IBC Luma & Chroma Prediction (Table 109)
 * ========================================================================= */

#[allow(clippy::too_many_arguments)]
pub fn ibc_pred_luma(
    rec_pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    bv: Mv,
    dst: &mut [Pel],
    dst_stride: usize,
) {
    let rx = (x as i32 + (bv.x >> 2) as i32) as usize;
    let ry = (y as i32 + (bv.y >> 2) as i32) as usize;
    let src = &rec_pic.y_buf;
    let s_stride = rec_pic.stride_y;
    let s_orig = rec_pic.y_origin;

    for j in 0..h {
        let s0 = s_orig + (ry + j) * s_stride + rx;
        let d0 = j * dst_stride;
        dst[d0..d0 + w].copy_from_slice(&src[s0..s0 + w]);
    }
}

/// Normative IBC chroma 1/2-pel 2-tap interpolation per Section 9.7.2.2–9.7.2.3 & Table 109.
#[allow(clippy::too_many_arguments)]
pub fn ibc_pred_chroma(
    rec_pic: &Avs3Pic,
    comp: usize,
    x_luma: usize,
    y_luma: usize,
    w_luma: usize,
    h_luma: usize,
    bv: Mv,
    bit_depth: i32,
    dst: &mut [Pel],
    dst_stride: usize,
) {
    let cw = w_luma >> 1;
    let ch = h_luma >> 1;
    /* 1/2-pel chroma coordinates equal 1-pel luma coordinates */
    let x_pos0 = x_luma as i32 + (bv.x >> 2) as i32;
    let y_pos0 = y_luma as i32 + (bv.y >> 2) as i32;
    let cx0 = (x_pos0 >> 1) as usize;
    let cy0 = (y_pos0 >> 1) as usize;
    let dx = (x_pos0 & 1) as usize;
    let dy = (y_pos0 & 1) as usize;

    let (src, s_orig, s_stride) = rec_pic.plane_buf(comp);
    let max_pel = (1i32 << bit_depth) - 1;

    if dx == 0 && dy == 0 {
        for j in 0..ch {
            let s0 = s_orig + (cy0 + j) * s_stride + cx0;
            let d0 = j * dst_stride;
            dst[d0..d0 + cw].copy_from_slice(&src[s0..s0 + cw]);
        }
    } else if dy == 0 {
        /* dx == 1, dy == 0: (32*A[x,y] + 32*A[x+1,y] + 32) >> 6 */
        for j in 0..ch {
            let s0 = s_orig + (cy0 + j) * s_stride + cx0;
            let d0 = j * dst_stride;
            for i in 0..cw {
                let sum = 32 * (src[s0 + i] as i32) + 32 * (src[s0 + i + 1] as i32);
                dst[d0 + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
            }
        }
    } else if dx == 0 {
        /* dx == 0, dy == 1: (32*A[x,y] + 32*A[x,y+1] + 32) >> 6 */
        for j in 0..ch {
            let r0 = s_orig + (cy0 + j) * s_stride + cx0;
            let r1 = r0 + s_stride;
            let d0 = j * dst_stride;
            for i in 0..cw {
                let sum = 32 * (src[r0 + i] as i32) + 32 * (src[r1 + i] as i32);
                dst[d0 + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
            }
        }
    } else {
        /* dx == 1 && dy == 1 (p.318 exact 2-stage rounding for 8-bit & 10-bit) */
        let shift1 = bit_depth - 8;
        let off1 = (1i32 << shift1) >> 1;
        let shift2 = 20 - bit_depth;
        let off2 = 1i32 << (19 - bit_depth);
        for j in 0..ch {
            let r0 = s_orig + (cy0 + j) * s_stride + cx0;
            let r1 = r0 + s_stride;
            let d0 = j * dst_stride;
            for i in 0..cw {
                let a0 = (32 * (src[r0 + i] as i32) + 32 * (src[r0 + i + 1] as i32) + off1) >> shift1;
                let a1 = (32 * (src[r1 + i] as i32) + 32 * (src[r1 + i + 1] as i32) + off1) >> shift1;
                let out = (32 * a0 + 32 * a1 + off2) >> shift2;
                dst[d0 + i] = clip3(0, max_pel, out) as Pel;
            }
        }
    }
}

/* =========================================================================
 * Fast Deterministic IBC Block Vector Search
 * ========================================================================= */

#[derive(Debug, Clone, Copy, Default)]
pub struct IbcCand {
    pub bv: Mv,
    pub cbvp_idx: u8,
    pub abvr_idx: u8,
    pub cost: f64,
}

#[inline]
fn est_bvd_comp_bits(v: i32) -> f64 {
    let a = v.unsigned_abs();
    if a == 0 {
        1.0
    } else if a <= 4 {
        (a as f64) + 2.0
    } else if a <= 8 {
        9.0
    } else if a <= 16 {
        11.0
    } else {
        let q = ((a - 17) >> 1) >> 2;
        let m = 32 - (q + 1).leading_zeros() - 1;
        10.0 + (2 * m + 3) as f64
    }
}

#[inline]
fn pick_best_cbvp_abvr(
    target_bv: Mv,
    cbvps: &[Mv; 7],
    use_pred: bool,
    hbvp_not_empty: bool,
    num_intra_hmvp: u8,
    sqh: &Avs3Sqh,
    pic: &Avs3Pic,
    pht: &Avs3PatchHdr,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> Option<(Mv, u8, u8, f64)> {
    let code_cbvp = hbvp_not_empty && num_intra_hmvp > 0;
    let max_cidx = if code_cbvp && use_pred { 7usize } else { 1usize };

    let mut best_bits = 1e30_f64;
    let mut best_res: Option<(Mv, u8, u8, f64)> = None;

    for abvr in 0u8..2u8 {
        if abvr == 1 && (((target_bv.x & 15) != 0) || ((target_bv.y & 15) != 0)) {
            continue;
        }
        for cidx in 0..max_cidx {
            let (rec_bv, bvd, _) = ibc_encode_decode_bv(target_bv, cbvps[cidx], use_pred, abvr);
            if rec_bv != target_bv {
                /* Only keep exact match on valid BV (fast check); skip invalid snapped BV */
                if !is_ibc_bv_valid(sqh, pic, pht, x, y, w, h, rec_bv, patch_id) {
                    continue;
                }
            }
            let cbvp_bits = if code_cbvp { (cidx + 1).min(6) as f64 } else { 0.0 };
            let abvr_bits = 1.0;
            let bits = cbvp_bits
                + abvr_bits
                + est_bvd_comp_bits(bvd.x as i32)
                + est_bvd_comp_bits(bvd.y as i32);
            if bits < best_bits {
                best_bits = bits;
                best_res = Some((rec_bv, cidx as u8, abvr, bits));
            }
        }
    }
    best_res
}

/// Fast deterministic IBC block vector search returning up to `top_k` best candidates
/// (sorted ascending by `SAD + lambda_sad * est_bits`).
#[allow(clippy::too_many_arguments)]
pub fn ibc_search_cu(
    sqh: &Avs3Sqh,
    pht: &Avs3PatchHdr,
    orig_pic: &Avs3Pic,
    rec_pic: &Avs3Pic,
    table: &IntraHmvpTable,
    pic_type: PicType,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
    lambda_sad: f64,
    search_range: usize,
    top_k: usize,
) -> (usize, [IbcCand; 4]) {
    let mut best = [IbcCand::default(); 4];
    let mut best_cnt = 0usize;
    let k_cap = top_k.clamp(1, 4);

    let (cbvps, use_pred) = derive_cbvp_all(table, rec_pic, sqh, pic_type, x, y, w, h, patch_id);

    let o_base = orig_pic.y_origin + y * orig_pic.stride_y + x;
    let o_stride = orig_pic.stride_y;
    let r_orig = rec_pic.y_origin;
    let r_stride = rec_pic.stride_y;
    let use_u8 = orig_pic.has_y_u8() && rec_pic.has_y_u8();

    let push_cand = |bv: Mv, best: &mut [IbcCand; 4], best_cnt: &mut usize| {
        if !is_ibc_bv_valid(sqh, rec_pic, pht, x, y, w, h, bv, patch_id) {
            return;
        }
        /* Avoid duplicate BV in top-K */
        if best[..*best_cnt].iter().any(|c| c.bv == bv) {
            return;
        }
        let rx = (x as i32 + (bv.x >> 2) as i32) as usize;
        let ry = (y as i32 + (bv.y >> 2) as i32) as usize;
        let r_base = r_orig + ry * r_stride + rx;
        let dist = if use_u8 {
            sad_u8(
                &orig_pic.y_buf_u8[o_base..],
                o_stride,
                &rec_pic.y_buf_u8[r_base..],
                r_stride,
                w,
                h,
            ) as f64
        } else {
            sad_u16(
                &orig_pic.y_buf[o_base..],
                o_stride,
                &rec_pic.y_buf[r_base..],
                r_stride,
                w,
                h,
            ) as f64
        };
        let Some((rec_bv, cidx, abvr, bits)) = pick_best_cbvp_abvr(
            bv,
            &cbvps,
            use_pred,
            table.hbvp_not_empty,
            sqh.num_of_intra_hmvp_cand,
            sqh,
            rec_pic,
            pht,
            x,
            y,
            w,
            h,
            patch_id,
        ) else {
            return;
        };
        if rec_bv != bv && best[..*best_cnt].iter().any(|c| c.bv == rec_bv) {
            return;
        }
        let cost = dist + lambda_sad * bits;
        if *best_cnt < k_cap || cost < best[*best_cnt - 1].cost {
            let mut pos = if *best_cnt < k_cap {
                let p = *best_cnt;
                *best_cnt += 1;
                p
            } else {
                k_cap - 1
            };
            best[pos] = IbcCand {
                bv: rec_bv,
                cbvp_idx: cidx,
                abvr_idx: abvr,
                cost,
            };
            while pos > 0 && best[pos].cost < best[pos - 1].cost {
                best.swap(pos, pos - 1);
                pos -= 1;
            }
        }
    };

    /* 1. CBVP & Intra-HMVP predictors */
    if use_pred {
        for &bv in &cbvps {
            push_cand(bv, &mut best, &mut best_cnt);
        }
    }
    let n_hmvp = table.cnt.min(table.max_cand);
    for i in (0..n_hmvp).rev() {
        push_cand(table.list[i].bv, &mut best, &mut best_cnt);
    }

    /* 2. Immediate spatial IBC neighbors (left & top) */
    if x >= 4 {
        let scu = (y >> 2) * rec_pic.scu_w + ((x - 4) >> 2);
        if rec_pic.coded_flag[scu] != 0
            && rec_pic.patch_id[scu] == patch_id
            && rec_pic.pred_mode[scu] == PredMode::Ibc as u8
        {
            push_cand(rec_pic.bv[scu], &mut best, &mut best_cnt);
        }
    }
    if y >= 4 {
        let scu = ((y - 4) >> 2) * rec_pic.scu_w + (x >> 2);
        if rec_pic.coded_flag[scu] != 0
            && rec_pic.patch_id[scu] == patch_id
            && rec_pic.pred_mode[scu] == PredMode::Ibc as u8
        {
            push_cand(rec_pic.bv[scu], &mut best, &mut best_cnt);
        }
    }

    /* 3. Fast 1D horizontal & vertical scan (catches horizontal/vertical UI & text copies!) */
    let sr = search_range as i32;
    let lcu = sqh.lcu_size as i32;
    let cur_lcu_y0 = ((y as i32) / lcu) * lcu;
    let patch_x0 = (pht.lcu_x * sqh.lcu_size) as i32;
    let min_rx = (x as i32 - sr).max(patch_x0);

    /* Horizontal scan (by = 0, rx stepping left from x - w) */
    let mut rx = x as i32 - w as i32;
    let mut h_step = 1i32;
    while rx >= min_rx {
        let bv = Mv::new(((rx - x as i32) << 2) as i16, 0);
        push_cand(bv, &mut best, &mut best_cnt);
        if (x as i32 - w as i32 - rx) >= 16 {
            h_step = 2;
        }
        if (x as i32 - w as i32 - rx) >= 48 {
            h_step = 4;
        }
        rx -= h_step;
    }

    /* Vertical scan (bx = 0, ry stepping up from y - h within current LCU row) */
    let min_ry = (y as i32 - sr).max(cur_lcu_y0);
    let mut ry = y as i32 - h as i32;
    let mut v_step = 1i32;
    while ry >= min_ry {
        let bv = Mv::new(0, ((ry - y as i32) << 2) as i16);
        push_cand(bv, &mut best, &mut best_cnt);
        if (y as i32 - h as i32 - ry) >= 16 {
            v_step = 2;
        }
        if (y as i32 - h as i32 - ry) >= 48 {
            v_step = 4;
        }
        ry -= v_step;
    }

    /* 4. Coarse 4-pel 2D scan across valid VPDUs within search_range */
    let max_ry = (cur_lcu_y0 + lcu - h as i32).min(rec_pic.coded_h as i32 - h as i32);
    let max_rx = ((x as i32 / lcu + 1) * lcu - w as i32).min(rec_pic.coded_w as i32 - w as i32);
    let mut sy = cur_lcu_y0;
    while sy <= max_ry {
        let mut sx = min_rx & !3;
        if sx < min_rx {
            sx += 4;
        }
        while sx <= max_rx {
            if sx != x as i32 || sy != y as i32 {
                let bv = Mv::new(((sx - x as i32) << 2) as i16, ((sy - y as i32) << 2) as i16);
                push_cand(bv, &mut best, &mut best_cnt);
            }
            sx += 4;
        }
        sy += 4;
    }

    /* 5. +/-3 integer-pel local refinement around top-2 hits */
    let seeds_cnt = best_cnt.min(2);
    let seeds = [best[0].bv, best[1].bv];
    for s in 0..seeds_cnt {
        let sbv = seeds[s];
        for dy in -3i32..=3i32 {
            for dx in -3i32..=3i32 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let bv = Mv::new(
                    (sbv.x as i32 + (dx << 2)) as i16,
                    (sbv.y as i32 + (dy << 2)) as i16,
                );
                push_cand(bv, &mut best, &mut best_cnt);
            }
        }
    }

    (best_cnt, best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hls::{patch_hdr_init, pic_hdr_init, sqh_init};
    use crate::types::{Avs3Cfg, COMP_U};

    #[test]
    fn test_intra_hmvp_and_cbvp_classification() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 128;
        cfg.ibc_enable = true;
        cfg.num_intra_hmvp_cand = 12;
        let sqh = sqh_init(&cfg).unwrap();
        let pic = Avs3Pic::new(256, 128, 128, 8, true);

        let mut tab = IntraHmvpTable::new(12);
        assert!(!tab.hbvp_not_empty);
        let (c0, use0) = derive_cbvp_all(&tab, &pic, &sqh, PicType::I, 64, 32, 16, 16, 0);
        assert!(!use0);
        assert_eq!(c0[0], Mv::ZERO);

        /* First entry: hbvp_not_empty becomes true, yet num_allowed == 1 < 2 -> use_pred == false */
        let bv1 = Mv::new(-32, 0);
        tab.update(bv1, 32, 32, 8, 8); // size = 64 >= 32 -> class 0
        assert!(tab.hbvp_not_empty);
        let (_, use1) = derive_cbvp_all(&tab, &pic, &sqh, PicType::I, 64, 32, 16, 16, 0);
        assert!(!use1);

        /* Second entry: num_allowed == 2 -> CBVP active (8x4 size=32 does NOT enter class 0; only size > 32) */
        let bv2 = Mv::new(0, -16);
        tab.update(bv2, 64, 16, 8, 4); // size=32 (not >32), above (x>=64, x<80, y<32) -> class 3
        let (c2, use2) = derive_cbvp_all(&tab, &pic, &sqh, PicType::I, 64, 32, 16, 16, 0);
        assert!(use2);
        assert_eq!(c2[0], bv1);
        assert_eq!(c2[3], bv2);

        /* Duplicate update increments cnt and keeps larger size */
        for _ in 0..3 {
            tab.update(bv2, 68, 16, 4, 4);
        }
        assert_eq!(tab.list[tab.cnt - 1].cnt, 3);
        let (c3, _) = derive_cbvp_all(&tab, &pic, &sqh, PicType::I, 64, 32, 16, 16, 0);
        assert_eq!(c3[1], bv2); // cnt >= 3 -> class 1

        /* ABVR 1-pel & 4-pel roundtrip including negative rounding_shift */
        let (rec0, bvd0, bvp0) = ibc_encode_decode_bv(Mv::new(-28, -12), Mv::new(-12, -4), true, 0);
        assert_eq!(bvp0, Mv::new(-12, -4));
        assert_eq!(bvd0, Mv::new(-4, -2));
        assert_eq!(rec0, Mv::new(-28, -12));

        let (rec1, bvd1, bvp1) = ibc_encode_decode_bv(Mv::new(-32, -16), Mv::new(-24, -8), true, 1);
        /* rounding_shift(-24, 4) = -((24+8)>>4) = -2 -> -32; rounding_shift(-8, 4) = -1 -> -16 */
        assert_eq!(bvp1, Mv::new(-32, -16));
        assert_eq!(bvd1, Mv::ZERO);
        assert_eq!(rec1, Mv::new(-32, -16));
    }

    #[test]
    fn test_ibc_validity_lcu128_vpdu_and_chroma_filter() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 128;
        cfg.ibc_enable = true;
        cfg.num_intra_hmvp_cand = 12;
        let sqh = sqh_init(&cfg).unwrap();
        let ph = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 32);
        let pht = patch_hdr_init(&sqh, &ph, 0);
        let mut pic = Avs3Pic::new(256, 128, 128, 10, true);

        /* Mark entire left LCU (0..128, 0..128) reconstructed in patch 0 */
        for sy in 0..32 {
            for sx in 0..32 {
                let idx = sy * pic.scu_w + sx;
                pic.coded_flag[idx] = 1;
                pic.patch_id[idx] = 0;
            }
        }

        /* Current CU at (128, 0) in TL VPDU of LCU 1:
         * - Left LCU TL VPDU (0, 0) is INVALID (colocated 64x64 is (128, 0) == cur VPDU)
         * - Left LCU TR VPDU (64, 0) is VALID (colocated 64x64 is (192, 0), not yet coded!)
         * - Straddling VPDU boundary (56, 0) w=16 is INVALID (x_tl/64=0 != x_br/64=1) */
        assert!(!is_ibc_bv_valid(&sqh, &pic, &pht, 128, 0, 16, 16, Mv::new(-128 * 4, 0), 0));
        assert!(is_ibc_bv_valid(&sqh, &pic, &pht, 128, 0, 16, 16, Mv::new(-64 * 4, 0), 0));
        assert!(!is_ibc_bv_valid(&sqh, &pic, &pht, 128, 0, 16, 16, Mv::new(-72 * 4, 0), 0));

        /* Chroma 2-tap half-pel interpolation (dx=1, dy=1) on 8-bit and 10-bit */
        for bd in [8i32, 10i32] {
            let mut cpic = Avs3Pic::new(64, 64, 128, bd, false);
            let max_v = (1i32 << bd) - 1;
            let a00 = (100i32 << (bd - 8)).min(max_v) as Pel;
            let a10 = (140i32 << (bd - 8)).min(max_v) as Pel;
            let a01 = (120i32 << (bd - 8)).min(max_v) as Pel;
            let a11 = (160i32 << (bd - 8)).min(max_v) as Pel;
            for y in 0..32 {
                let row = cpic.u_row_mut(y as isize);
                for x in 0..32 {
                    row[x] = match (x & 1, y & 1) {
                        (0, 0) => a00,
                        (1, 0) => a10,
                        (0, 1) => a01,
                        _ => a11,
                    };
                }
            }
            let mut out = [0 as Pel; 4 * 4];
            /* x_luma=16, y_luma=16, bv=(-1*4, -1*4) -> x_pos0=15, y_pos0=15 -> dx=1, dy=1 */
            ibc_pred_chroma(&cpic, COMP_U, 16, 16, 8, 8, Mv::new(-4, -4), bd, &mut out, 4);
            let exp = (130i32 << (bd - 8)) as Pel;
            assert!(out.iter().all(|&p| p == exp), "bd={bd} out={out:?} exp={exp}");
        }
    }
}
