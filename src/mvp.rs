//! Motion Vector Prediction (Spatial MVP, TMVP, mandatory High Profile SbTMVP,
//! HMVP with UNIFIED_HMVP_2, and 4x4/16x16 motion storage) strictly following
//! T/AI 109.2-2021 Section 9.5.7.

use crate::tables::AVS3_AWP_IDX_P;
use crate::types::{
    clip3, clip3_i64, is_inter_mode, is_intra_like, rounding_shift, Avs3PatchHdr, Avs3Pic,
    Avs3PicHdr, Avs3Sqh, CuInfo, Dpb, HmvpEntry, InterDir, Mv, PicType, PredMode, ScuHot,
    AVS3_MAX_HMVP_CAND,
};

/* =========================================================================
 * HMVP FIFO & Skip/Direct Candidate Structures
 * ========================================================================= */

#[derive(Debug, Clone)]
pub struct HmvpTable {
    pub list: [HmvpEntry; AVS3_MAX_HMVP_CAND],
    pub bgc_flag: [u8; AVS3_MAX_HMVP_CAND],
    pub bgc_idx: [u8; AVS3_MAX_HMVP_CAND],
    pub cnt: usize,
    pub max_cand: usize,
}

impl Default for HmvpTable {
    fn default() -> Self {
        Self::new(0)
    }
}

impl HmvpTable {
    pub fn new(max_cand: usize) -> Self {
        Self {
            list: [HmvpEntry::default(); AVS3_MAX_HMVP_CAND],
            bgc_flag: [0; AVS3_MAX_HMVP_CAND],
            bgc_idx: [0; AVS3_MAX_HMVP_CAND],
            cnt: 0,
            max_cand: max_cand.min(AVS3_MAX_HMVP_CAND),
        }
    }

    pub fn reset(&mut self, max_cand: usize) {
        self.list = [HmvpEntry::default(); AVS3_MAX_HMVP_CAND];
        self.bgc_flag = [0; AVS3_MAX_HMVP_CAND];
        self.bgc_idx = [0; AVS3_MAX_HMVP_CAND];
        self.cnt = 0;
        self.max_cand = max_cand.min(AVS3_MAX_HMVP_CAND);
    }

    /// Section 9.5.7.9: Update HMVP FIFO with deduplication (without BGC).
    pub fn update(&mut self, dir: InterDir, mv: [Mv; 2], ref_idx: [i8; 2]) {
        self.update_with_bgc(dir, mv, ref_idx, 0, 0);
    }

    /// Section 9.5.7.9: Update HMVP FIFO with deduplication (Sec 9.5.7.2 ignores BGC
    /// for equality, and carries `(bgc_flag, bgc_idx)` for Bi-pred entries).
    pub fn update_with_bgc(
        &mut self,
        dir: InterDir,
        mv: [Mv; 2],
        ref_idx: [i8; 2],
        bgc_flag: u8,
        bgc_idx: u8,
    ) {
        if self.max_cand == 0 {
            return;
        }

        let cur = HmvpEntry {
            mv: [
                if dir == InterDir::L1 { Mv::ZERO } else { mv[0] },
                if dir == InterDir::L0 { Mv::ZERO } else { mv[1] },
            ],
            ref_idx: [
                if dir == InterDir::L1 { -1 } else { ref_idx[0] },
                if dir == InterDir::L0 { -1 } else { ref_idx[1] },
            ],
        };
        let (bf, bi) = if dir == InterDir::Bi && bgc_flag != 0 {
            (1u8, bgc_idx & 1)
        } else {
            (0u8, 0u8)
        };

        if self.cnt == 0 {
            self.list[0] = cur;
            self.bgc_flag[0] = bf;
            self.bgc_idx[0] = bi;
            self.cnt = 1;
            return;
        }

        let mut idx = 0usize;
        while idx < self.cnt {
            let e_dir = dir_from_refs(self.list[idx].ref_idx[0], self.list[idx].ref_idx[1]);
            if motion_info_equal(
                dir,
                cur.mv,
                cur.ref_idx,
                e_dir,
                self.list[idx].mv,
                self.list[idx].ref_idx,
            ) {
                break;
            }
            idx += 1;
        }

        if idx < self.cnt {
            for i in idx..(self.cnt - 1) {
                self.list[i] = self.list[i + 1];
                self.bgc_flag[i] = self.bgc_flag[i + 1];
                self.bgc_idx[i] = self.bgc_idx[i + 1];
            }
            self.list[self.cnt - 1] = cur;
            self.bgc_flag[self.cnt - 1] = bf;
            self.bgc_idx[self.cnt - 1] = bi;
        } else if self.cnt == self.max_cand {
            for i in 0..(self.cnt - 1) {
                self.list[i] = self.list[i + 1];
                self.bgc_flag[i] = self.bgc_flag[i + 1];
                self.bgc_idx[i] = self.bgc_idx[i + 1];
            }
            self.list[self.cnt - 1] = cur;
            self.bgc_flag[self.cnt - 1] = bf;
            self.bgc_idx[self.cnt - 1] = bi;
        } else {
            self.list[self.cnt] = cur;
            self.bgc_flag[self.cnt] = bf;
            self.bgc_idx[self.cnt] = bi;
            self.cnt += 1;
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MotionCand {
    pub is_sbtmvp: bool,
    pub subtype_idx: u8,
    pub inter_dir: InterDir,
    pub ref_idx: [i8; 2],
    pub mv: [Mv; 2],
    pub sub_dir: [InterDir; 4],
    pub sub_ref_idx: [[i8; 2]; 4],
    pub sub_mv: [[Mv; 2]; 4],
    pub bgc_flag: u8,
    pub bgc_idx: u8,
}

/* =========================================================================
 * Normative Math & Motion Helpers (Sections 5.7, 9.5.7.2, 9.5.7.5)
 * ========================================================================= */

#[inline]
fn scale_mv_comp(mv: i32, dist_dst: i32, dist_src: i32) -> i16 {
    if mv == 0 || dist_src == 0 {
        return 0;
    }
    let mult = (16384i64) / (dist_src as i64); // Truncation toward zero per Table 1
    let sign_prod = (mv as i64) * (dist_dst as i64) * (dist_src as i64);
    let s = if sign_prod >= 0 { 1i64 } else { -1i64 };
    let prod = (mv as i64) * (dist_dst as i64) * mult;
    let mag = prod.abs();
    let val = s * ((mag + 8192) >> 14);
    clip3_i64(-32768, 32767, val) as i16
}

#[inline]
fn scale_mv(mv: Mv, dist_dst: i32, dist_src: i32) -> Mv {
    Mv {
        x: scale_mv_comp(mv.x as i32, dist_dst, dist_src),
        y: scale_mv_comp(mv.y as i32, dist_dst, dist_src),
    }
}

#[inline]
fn dir_from_refs(r0: i8, r1: i8) -> InterDir {
    if r0 >= 0 && r1 >= 0 {
        InterDir::Bi
    } else if r1 >= 0 {
        InterDir::L1
    } else {
        InterDir::L0
    }
}

#[inline]
fn motion_info_equal(
    dir_a: InterDir,
    mv_a: [Mv; 2],
    ref_a: [i8; 2],
    dir_b: InterDir,
    mv_b: [Mv; 2],
    ref_b: [i8; 2],
) -> bool {
    if dir_a != dir_b {
        return false;
    }
    match dir_a {
        InterDir::L0 => ref_a[0] == ref_b[0] && mv_a[0] == mv_b[0],
        InterDir::L1 => ref_a[1] == ref_b[1] && mv_a[1] == mv_b[1],
        InterDir::Bi => {
            ref_a[0] == ref_b[0]
                && mv_a[0] == mv_b[0]
                && ref_a[1] == ref_b[1]
                && mv_a[1] == mv_b[1]
        }
    }
}

/// Check neighbor availability per Section 9.5.4 and return SCU index if available.
#[inline]
fn get_neighbor_scu(pic: &Avs3Pic, nx: isize, ny: isize, patch_id: u16) -> Option<usize> {
    if nx < 0 || ny < 0 || nx >= pic.coded_w as isize || ny >= pic.coded_h as isize {
        return None;
    }
    let idx = pic.scu_idx(nx as usize, ny as usize);
    if !pic.scu_hot[idx].is_avail(patch_id) {
        return None;
    }
    Some(idx)
}

#[inline]
fn block_distance_pic(cur_pic: &Avs3Pic, dpb: &Dpb, list: usize, ref_idx: i8) -> i32 {
    if ref_idx < 0 || (ref_idx as usize) >= dpb.num_ref_list[list] {
        return 1;
    }
    match dpb.ref_pic(list, ref_idx as usize) {
        Some(rp) => 2 * (cur_pic.poi - rp.poi),
        None => 1,
    }
}

#[inline]
fn block_distance_ph(ph: &Avs3PicHdr, dpb: &Dpb, list: usize, ref_idx: i8) -> i32 {
    if ref_idx < 0 || (ref_idx as usize) >= dpb.num_ref_list[list] {
        return 1;
    }
    match dpb.ref_pic(list, ref_idx as usize) {
        Some(rp) => 2 * (ph.poi - rp.poi),
        None => 1,
    }
}

/* =========================================================================
 * Normative Spatial MVP (Section 9.5.7.6.2)
 * ========================================================================= */

fn mvp_median_select(a: i32, b: i32, c: i32) -> i16 {
    if ((a < 0) && (b > 0) && (c > 0)) || ((a > 0) && (b < 0) && (c < 0)) {
        return ((b + c) / 2) as i16;
    }
    if ((b < 0) && (a > 0) && (c > 0)) || ((b > 0) && (a < 0) && (c < 0)) {
        return ((a + c) / 2) as i16;
    }
    if ((c < 0) && (a > 0) && (b > 0)) || ((c > 0) && (a < 0) && (b < 0)) {
        return ((a + b) / 2) as i16;
    }
    let dab = (a - b).abs();
    let dbc = (b - c).abs();
    let dca = (c - a).abs();
    if dab <= dbc && dab <= dca {
        ((a + b) / 2) as i16
    } else if dbc <= dab && dbc <= dca {
        ((b + c) / 2) as i16
    } else {
        ((a + c) / 2) as i16
    }
}

/// Normative Section 9.5.7.6.2: Derive spatial MVP for one reference list (0 or 1)
/// with AMVR resolution rounding (`amvr_idx` in `0..=4`, Step 3 p.235).
#[allow(clippy::too_many_arguments)]
pub fn derive_mvp_with_amvr(
    pic: &Avs3Pic,
    dpb: &Dpb,
    x: usize,
    y: usize,
    w: usize,
    _h: usize,
    list: usize,
    ref_idx: i8,
    patch_id: u16,
    amvr_idx: u8,
) -> Mv {
    let xi = x as isize;
    let yi = y as isize;
    let wi = w as isize;
    /* A=(x-1,y), B=(x,y-1), C=(x+w,y-1), D=(x-1,y-1) per Figure 19 & 9.5.7.5 */
    let npos = [(xi - 1, yi), (xi, yi - 1), (xi + wi, yi - 1), (xi - 1, yi - 1)];

    let mut mv_n = [Mv::ZERO; 4];
    let mut ref_n = [-1i8; 4];
    let mut dist_n = [1i32; 4];

    for k in 0..4 {
        if let Some(scu) = get_neighbor_scu(pic, npos[k].0, npos[k].1, patch_id) {
            let h = pic.scu_hot[scu];
            if is_inter_mode(h.pred_mode()) && h.ref_idx[list] >= 0 {
                mv_n[k] = h.mv[list];
                ref_n[k] = h.ref_idx[list];
                dist_n[k] = block_distance_pic(pic, dpb, list, ref_n[k]);
            }
        }
    }

    /* Step 1.b: If referenceIndexC == -1, substitute D for C */
    if ref_n[2] == -1 {
        mv_n[2] = mv_n[3];
        ref_n[2] = ref_n[3];
        dist_n[2] = dist_n[3];
    }

    /* Step 2.1: Scale A, B, C to current BlockDistanceE */
    let dist_e = block_distance_pic(pic, dpb, list, ref_idx);
    let mut scaled = [Mv::ZERO; 3];
    let mut valid_cnt = 0usize;
    let mut last_valid = 0usize;
    for k in 0..3 {
        if ref_n[k] != -1 {
            scaled[k] = scale_mv(mv_n[k], dist_e, dist_n[k]);
            valid_cnt += 1;
            last_valid = k;
        }
    }

    /* Step 2.2 / 2.3 */
    let pred = if valid_cnt == 1 {
        scaled[last_valid]
    } else {
        Mv {
            x: mvp_median_select(scaled[0].x as i32, scaled[1].x as i32, scaled[2].x as i32),
            y: mvp_median_select(scaled[0].y as i32, scaled[1].y as i32, scaled[2].y as i32),
        }
    };

    /* Step 3: Normative symmetric AMVR rounding (Section 9.5.7.6.2 p.235) */
    let rx = rounding_shift(pred.x as i32, amvr_idx) << amvr_idx;
    let ry = rounding_shift(pred.y as i32, amvr_idx) << amvr_idx;

    Mv {
        x: clip3(-32768, 32767, rx) as i16,
        y: clip3(-32768, 32767, ry) as i16,
    }
}

/// Normative Section 9.5.7.6.2: Derive spatial MVP for one reference list (0 or 1) at 1/4-pel.
#[allow(clippy::too_many_arguments)]
pub fn derive_mvp(
    pic: &Avs3Pic,
    dpb: &Dpb,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    list: usize,
    ref_idx: i8,
    patch_id: u16,
) -> Mv {
    derive_mvp_with_amvr(pic, dpb, x, y, w, h, list, ref_idx, patch_id, 0)
}

/* =========================================================================
 * Normative Extended MVR (EMVR) MVP (Section 9.5.7.6.4 & Table 94, pp.237-238)
 * ========================================================================= */

/// Normative Section 9.5.7.6.4 & Table 94 (pp.237-238):
/// Derive Extended MVR (EMVR) motion vector predictor(s) `[mvp_l0, mvp_l1]`
/// from the HMVP table, scaling across reference lists/distances and applying
/// symmetric AMVR rounding/shift by `amvr_idx` (`0..=4`).
/// Unused direction(s) return `Mv::ZERO`.
pub fn derive_emvr_mvp(
    ph: &Avs3PicHdr,
    dpb: &Dpb,
    hmvp: &HmvpTable,
    cur_dir: InterDir,
    cur_ref_idx: [i8; 2],
    amvr_idx: u8,
) -> [Mv; 2] {
    let shift = amvr_idx.min(4);
    let hmvp_index = shift as usize;

    /* Step 1a-e: Select motionInfo from HMVP (newest-first) or empty-table fallback */
    let info = if hmvp.cnt > hmvp_index {
        hmvp.list[hmvp.cnt - 1 - hmvp_index]
    } else if hmvp.cnt > 0 {
        hmvp.list[hmvp.cnt - 1]
    } else if ph.pic_type == PicType::P {
        HmvpEntry {
            mv: [Mv::ZERO; 2],
            ref_idx: [0, -1],
        }
    } else {
        HmvpEntry {
            mv: [Mv::ZERO; 2],
            ref_idx: [0, 0],
        }
    };

    /* Step 1f: Source HMVP mode and BlockDistances */
    let hmvp_dir = dir_from_refs(info.ref_idx[0], info.ref_idx[1]);
    let dist_l0 = if info.ref_idx[0] >= 0 {
        block_distance_ph(ph, dpb, 0, info.ref_idx[0])
    } else {
        1
    };
    let dist_l1 = if info.ref_idx[1] >= 0 {
        block_distance_ph(ph, dpb, 1, info.ref_idx[1])
    } else {
        1
    };

    let scale_and_round = |src_mv: Mv, dist_e: i32, dist_src: i32| -> Mv {
        let scaled = scale_mv(src_mv, dist_e, dist_src);
        let rx = rounding_shift(scaled.x as i32, shift) << shift;
        let ry = rounding_shift(scaled.y as i32, shift) << shift;
        Mv {
            x: clip3(-32768, 32767, rx) as i16,
            y: clip3(-32768, 32767, ry) as i16,
        }
    };

    /* Step 2a-b: Table 94 mapping + scale_mv + symmetric Rounding(..., amvr_idx) << amvr_idx */
    let mut out = [Mv::ZERO; 2];

    if cur_dir != InterDir::L1 {
        let dist_e0 = block_distance_ph(ph, dpb, 0, cur_ref_idx[0]);
        let (src_mv, src_dist) = match hmvp_dir {
            InterDir::L0 | InterDir::Bi => (info.mv[0], dist_l0),
            InterDir::L1 => (info.mv[1], dist_l1),
        };
        out[0] = scale_and_round(src_mv, dist_e0, src_dist);
    }

    if cur_dir != InterDir::L0 {
        let dist_e1 = block_distance_ph(ph, dpb, 1, cur_ref_idx[1]);
        let (src_mv, src_dist) = match hmvp_dir {
            InterDir::L0 => (info.mv[0], dist_l0),
            InterDir::L1 | InterDir::Bi => (info.mv[1], dist_l1),
        };
        out[1] = scale_and_round(src_mv, dist_e1, src_dist);
    }

    out
}

/* =========================================================================
 * Temporal Storage Lookup (Section 9.5.7.10.3 — 16x16 Center Sample)
 * ========================================================================= */

#[derive(Clone, Copy)]
struct ColMotion {
    is_intra: bool,
    dir: InterDir,
    mv: [Mv; 2],
    ref_idx: [i8; 2],
}

fn get_col_temporal_motion(
    col_pic: Option<&Avs3Pic>,
    x: usize,
    y: usize,
    sbtmvp_enable: bool,
) -> ColMotion {
    let mut out = ColMotion {
        is_intra: true,
        dir: InterDir::L0,
        mv: [Mv::ZERO; 2],
        ref_idx: [-1, -1],
    };

    let col = match col_pic {
        Some(p) if p.pic_type != PicType::I => p,
        _ => return out,
    };

    let cx = x.min(col.coded_w - 1);
    let cy = y.min(col.coded_h - 1);
    let bx0 = (cx >> 4) << 4;
    let by0 = (cy >> 4) << 4;
    let bw = if bx0 + 16 >= col.coded_w { col.coded_w - bx0 } else { 16 };
    let bh = if by0 + 16 >= col.coded_h { col.coded_h - by0 } else { 16 };

    let sx = ((bx0 + (bw >> 1)) >> 2).min(col.scu_w - 1);
    let sy = ((by0 + (bh >> 1)) >> 2).min(col.scu_h - 1);
    let scu = sy * col.scu_w + sx;
    let h = col.scu_hot[scu];

    if is_intra_like(h.pred_mode()) {
        return out;
    }

    let r0 = h.ref_idx[0];
    let r1 = h.ref_idx[1];
    if r0 < 0 && r1 < 0 {
        return out;
    }

    if !sbtmvp_enable {
        if r0 < 0 {
            return out;
        }
        out.is_intra = false;
        out.dir = InterDir::L0;
        out.mv[0] = h.mv[0];
        out.ref_idx[0] = r0;
        return out;
    }

    /* Section 9.5.7.10.3 b): High Profile keeps L0, L1, and BI */
    out.is_intra = false;
    out.dir = dir_from_refs(r0, r1);
    out.mv[0] = if r0 >= 0 { h.mv[0] } else { Mv::ZERO };
    out.mv[1] = if r1 >= 0 { h.mv[1] } else { Mv::ZERO };
    out.ref_idx = [r0, r1];
    out
}

/* =========================================================================
 * Spatial Skip/Direct Motion Derivation (Section 9.5.7.8.3)
 * ========================================================================= */

#[derive(Clone, Copy, Default)]
struct SimpleMotion {
    dir: InterDir,
    mv: [Mv; 2],
    ref_idx: [i8; 2],
    bgc_flag: u8,
    bgc_idx: u8,
}

fn get_spatial_neighbors_fgcabd(
    pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> [Option<usize>; 6] {
    let xi = x as isize;
    let yi = y as isize;
    let wi = w as isize;
    let hi = h as isize;
    /* Order: F, G, C, A, B, D per Section 9.5.7.8.3 & Figure 19 */
    let pos = [
        (xi - 1, yi + hi - 1), // F
        (xi + wi - 1, yi - 1), // G
        (xi + wi, yi - 1),     // C
        (xi - 1, yi),          // A
        (xi, yi - 1),          // B
        (xi - 1, yi - 1),      // D
    ];
    let mut scus = [None; 6];
    for k in 0..6 {
        if let Some(s) = get_neighbor_scu(pic, pos[k].0, pos[k].1, patch_id) {
            if is_inter_mode(pic.scu_hot[s].pred_mode()) {
                scus[k] = Some(s);
            }
        }
    }
    scus
}

fn derive_spatial_p_list0(
    pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> SimpleMotion {
    let scus = get_spatial_neighbors_fgcabd(pic, x, y, w, h, patch_id);
    let mut out = SimpleMotion {
        dir: InterDir::L0,
        mv: [Mv::ZERO; 2],
        ref_idx: [0, -1],
        bgc_flag: 0,
        bgc_idx: 0,
    };
    for &opt in &scus {
        if let Some(s) = opt {
            let h = pic.scu_hot[s];
            if dir_from_refs(h.ref_idx[0], h.ref_idx[1]) == InterDir::L0 {
                out.mv[0] = h.mv[0];
                out.ref_idx[0] = h.ref_idx[0];
                return out;
            }
        }
    }
    out
}

fn derive_spatial_b_list01(
    pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> SimpleMotion {
    let scus = get_spatial_neighbors_fgcabd(pic, x, y, w, h, patch_id);
    let mut out = SimpleMotion {
        dir: InterDir::Bi,
        mv: [Mv::ZERO; 2],
        ref_idx: [0, 0],
        bgc_flag: 0,
        bgc_idx: 0,
    };
    for &opt in &scus {
        if let Some(s) = opt {
            let h = pic.scu_hot[s];
            if dir_from_refs(h.ref_idx[0], h.ref_idx[1]) == InterDir::Bi {
                out.mv = h.mv;
                out.ref_idx = h.ref_idx;
                out.bgc_flag = h.bgc_flag();
                out.bgc_idx = h.bgc_idx();
                return out;
            }
        }
    }
    let mut h0: Option<ScuHot> = None;
    let mut h1: Option<ScuHot> = None;
    for &opt in &scus {
        if let Some(s) = opt {
            let h = pic.scu_hot[s];
            let d = dir_from_refs(h.ref_idx[0], h.ref_idx[1]);
            if h0.is_none() && d == InterDir::L0 {
                h0 = Some(h);
            }
            if h1.is_none() && d == InterDir::L1 {
                h1 = Some(h);
            }
        }
    }
    if let (Some(a), Some(b)) = (h0, h1) {
        out.mv[0] = a.mv[0];
        out.ref_idx[0] = a.ref_idx[0];
        out.mv[1] = b.mv[1];
        out.ref_idx[1] = b.ref_idx[1];
    }
    out
}

fn derive_spatial_b_list1(
    pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> SimpleMotion {
    let scus = get_spatial_neighbors_fgcabd(pic, x, y, w, h, patch_id);
    let mut out = SimpleMotion {
        dir: InterDir::L1,
        mv: [Mv::ZERO; 2],
        ref_idx: [-1, 0],
        bgc_flag: 0,
        bgc_idx: 0,
    };
    for &opt in &scus {
        if let Some(s) = opt {
            let h = pic.scu_hot[s];
            if dir_from_refs(h.ref_idx[0], h.ref_idx[1]) == InterDir::L1 {
                out.mv[1] = h.mv[1];
                out.ref_idx[1] = h.ref_idx[1];
                return out;
            }
        }
    }
    for &opt in scus.iter().rev() {
        if let Some(s) = opt {
            let h = pic.scu_hot[s];
            if dir_from_refs(h.ref_idx[0], h.ref_idx[1]) == InterDir::Bi {
                out.mv[1] = h.mv[1];
                out.ref_idx[1] = h.ref_idx[1];
                return out;
            }
        }
    }
    out
}

fn derive_spatial_b_list0(
    pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> SimpleMotion {
    let scus = get_spatial_neighbors_fgcabd(pic, x, y, w, h, patch_id);
    let mut out = SimpleMotion {
        dir: InterDir::L0,
        mv: [Mv::ZERO; 2],
        ref_idx: [0, -1],
        bgc_flag: 0,
        bgc_idx: 0,
    };
    for &opt in &scus {
        if let Some(s) = opt {
            let h = pic.scu_hot[s];
            if dir_from_refs(h.ref_idx[0], h.ref_idx[1]) == InterDir::L0 {
                out.mv[0] = h.mv[0];
                out.ref_idx[0] = h.ref_idx[0];
                return out;
            }
        }
    }
    for &opt in scus.iter().rev() {
        if let Some(s) = opt {
            let h = pic.scu_hot[s];
            if dir_from_refs(h.ref_idx[0], h.ref_idx[1]) == InterDir::Bi {
                out.mv[0] = h.mv[0];
                out.ref_idx[0] = h.ref_idx[0];
                return out;
            }
        }
    }
    out
}

/* =========================================================================
 * TMVP (9.5.7.8.4.2) & Mandatory High Profile SbTMVP (9.5.7.8.4.3)
 * ========================================================================= */

fn derive_tmvp_method1(
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pic: &Avs3Pic,
    dpb: &Dpb,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> SimpleMotion {
    let is_b = ph.pic_type == PicType::B;
    let col_pic = if is_b { dpb.ref_pic(1, 0) } else { dpb.ref_pic(0, 0) };
    let col = get_col_temporal_motion(
        col_pic,
        x,
        y,
        sqh.sbtmvp_enable_flag != 0 || sqh.awp_enable_flag != 0,
    );

    if !is_b {
        let mut out = SimpleMotion {
            dir: InterDir::L0,
            mv: [Mv::ZERO; 2],
            ref_idx: [0, -1],
            bgc_flag: 0,
            bgc_idx: 0,
        };
        if col.is_intra || col.dir == InterDir::L1 {
            return out;
        }
        let col_p = col_pic.unwrap();
        let dist_l0 = block_distance_pic(pic, dpb, 0, 0);
        let dist_ref = 2 * (col_p.poi - col_p.ref_poi[0][col.ref_idx[0] as usize]);
        out.mv[0] = scale_mv(col.mv[0], dist_l0, dist_ref);
        out
    } else {
        let mut out = SimpleMotion {
            dir: InterDir::Bi,
            mv: [Mv::ZERO; 2],
            ref_idx: [0, 0],
            bgc_flag: 0,
            bgc_idx: 0,
        };
        if col.is_intra || col.dir == InterDir::L1 {
            out.mv[0] = derive_mvp(pic, dpb, x, y, w, h, 0, 0, patch_id);
            out.mv[1] = derive_mvp(pic, dpb, x, y, w, h, 1, 0, patch_id);
            return out;
        }
        let col_p = col_pic.unwrap();
        let dist_l0 = block_distance_pic(pic, dpb, 0, 0);
        let dist_l1 = block_distance_pic(pic, dpb, 1, 0);
        let dist_ref = 2 * (col_p.poi - col_p.ref_poi[0][col.ref_idx[0] as usize]);
        out.mv[0] = scale_mv(col.mv[0], dist_l0, dist_ref);
        out.mv[1] = scale_mv(col.mv[0], dist_l1, dist_ref);
        out
    }
}

fn derive_sbtmvp_method2(
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pic: &Avs3Pic,
    dpb: &Dpb,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> MotionCand {
    let is_b = ph.pic_type == PicType::B;
    let col_pic = if is_b { dpb.ref_pic(1, 0) } else { dpb.ref_pic(0, 0) };
    let fb = derive_tmvp_method1(sqh, ph, pic, dpb, x, y, w, h, patch_id);

    let mut cand = MotionCand {
        is_sbtmvp: true,
        subtype_idx: 0,
        inter_dir: if is_b { InterDir::Bi } else { InterDir::L0 },
        ref_idx: fb.ref_idx,
        mv: fb.mv,
        sub_dir: [if is_b { InterDir::Bi } else { InterDir::L0 }; 4],
        sub_ref_idx: [[-1, -1]; 4],
        sub_mv: [[Mv::ZERO; 2]; 4],
        bgc_flag: 0,
        bgc_idx: 0,
    };

    let col_pos = [
        (x, y),
        (x + w - 1, y),
        (x, y + h - 1),
        (x + w - 1, y + h - 1),
    ];

    let dist_l0 = block_distance_pic(pic, dpb, 0, 0);
    let dist_l1 = if is_b { block_distance_pic(pic, dpb, 1, 0) } else { 1 };

    for i in 0..4 {
        let col = get_col_temporal_motion(
            col_pic,
            col_pos[i].0,
            col_pos[i].1,
            sqh.sbtmvp_enable_flag != 0 || sqh.awp_enable_flag != 0,
        );
        if col.is_intra {
            cand.sub_ref_idx[i] = fb.ref_idx;
            cand.sub_mv[i] = fb.mv;
        } else {
            let col_p = col_pic.unwrap();
            let (mv_ref, dist_ref) = if col.dir == InterDir::L0 || col.dir == InterDir::Bi {
                (col.mv[0], 2 * (col_p.poi - col_p.ref_poi[0][col.ref_idx[0] as usize]))
            } else {
                (col.mv[1], 2 * (col_p.poi - col_p.ref_poi[1][col.ref_idx[1] as usize]))
            };
            cand.sub_ref_idx[i][0] = 0;
            cand.sub_mv[i][0] = scale_mv(mv_ref, dist_l0, dist_ref);
            if is_b {
                cand.sub_ref_idx[i][1] = 0;
                cand.sub_mv[i][1] = scale_mv(mv_ref, dist_l1, dist_ref);
            } else {
                cand.sub_ref_idx[i][1] = -1;
                cand.sub_mv[i][1] = Mv::ZERO;
            }
        }
    }
    cand
}

/* =========================================================================
 * HMVP Candidate Derivation (Section 9.5.7.8.6 — UNIFIED_HMVP_2 High Profile)
 * ========================================================================= */

fn derive_hmvp_cand(
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    hmvp: &HmvpTable,
    base_m: &[SimpleMotion; 4],
    subtype_idx: usize,
) -> SimpleMotion {
    let is_b = ph.pic_type == PicType::B;
    let mut cand_idx = if is_b { 3usize } else { 1usize };
    let num_allowed = hmvp.cnt.min(sqh.num_of_hmvp_cand as usize);

    if num_allowed == 0 {
        return if is_b { base_m[3] } else { base_m[1] };
    }

    /* High Profile UNIFIED_HMVP_2: when SbTmvpEnableFlag == 1, skip X=0 (temporal)! */
    let x_start = if sqh.sbtmvp_enable_flag != 0 { 1usize } else { 0usize };
    let x_end = if is_b { 3usize } else { 1usize };

    let mut hmvp_idx = 1usize;
    let mut chosen_pos = hmvp.cnt - 1;
    let mut tmp = hmvp.list[chosen_pos];
    while cand_idx < subtype_idx && hmvp_idx <= num_allowed {
        chosen_pos = hmvp.cnt - hmvp_idx;
        tmp = hmvp.list[chosen_pos];
        let tmp_dir = dir_from_refs(tmp.ref_idx[0], tmp.ref_idx[1]);
        let mut duplicate = false;
        for x in x_start..=x_end {
            if motion_info_equal(
                tmp_dir,
                tmp.mv,
                tmp.ref_idx,
                base_m[x].dir,
                base_m[x].mv,
                base_m[x].ref_idx,
            ) {
                duplicate = true;
                break;
            }
        }
        if !duplicate {
            cand_idx += 1;
        }
        hmvp_idx += 1;
    }

    if cand_idx < subtype_idx {
        chosen_pos = hmvp.cnt - 1;
        tmp = hmvp.list[chosen_pos];
    }

    let dir = dir_from_refs(tmp.ref_idx[0], tmp.ref_idx[1]);
    let (bgc_flag, bgc_idx) = if dir == InterDir::Bi {
        (hmvp.bgc_flag[chosen_pos], hmvp.bgc_idx[chosen_pos])
    } else {
        (0, 0)
    };
    SimpleMotion {
        dir,
        mv: tmp.mv,
        ref_idx: tmp.ref_idx,
        bgc_flag,
        bgc_idx,
    }
}

fn simple_to_cand(sm: SimpleMotion, subtype_idx: usize) -> MotionCand {
    MotionCand {
        is_sbtmvp: false,
        subtype_idx: subtype_idx as u8,
        inter_dir: sm.dir,
        ref_idx: sm.ref_idx,
        mv: sm.mv,
        sub_dir: [InterDir::L0; 4],
        sub_ref_idx: [[-1, -1]; 4],
        sub_mv: [[Mv::ZERO; 2]; 4],
        bgc_flag: sm.bgc_flag,
        bgc_idx: sm.bgc_idx,
    }
}

/* =========================================================================
 * Public Skip/Direct Candidate Derivation & Motion Storage
 * ========================================================================= */

#[allow(clippy::too_many_arguments)]
pub fn derive_skip_direct_cand_at(
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pic: &Avs3Pic,
    dpb: &Dpb,
    hmvp: &HmvpTable,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
    subtype_idx: usize,
) -> MotionCand {
    let is_b = ph.pic_type == PicType::B;
    let use_sbtmvp = sqh.sbtmvp_enable_flag != 0 && w >= 16 && h >= 16;

    if subtype_idx == 0 {
        return if use_sbtmvp {
            derive_sbtmvp_method2(sqh, ph, pic, dpb, x, y, w, h, patch_id)
        } else {
            let m0 = derive_tmvp_method1(sqh, ph, pic, dpb, x, y, w, h, patch_id);
            simple_to_cand(m0, 0)
        };
    }

    let mut base = [SimpleMotion::default(); 4];
    if !is_b {
        if subtype_idx == 1 {
            return simple_to_cand(derive_spatial_p_list0(pic, x, y, w, h, patch_id), 1);
        }
        if sqh.sbtmvp_enable_flag == 0 {
            base[0] = derive_tmvp_method1(sqh, ph, pic, dpb, x, y, w, h, patch_id);
        }
        base[1] = derive_spatial_p_list0(pic, x, y, w, h, patch_id);
        simple_to_cand(derive_hmvp_cand(sqh, ph, hmvp, &base, subtype_idx), subtype_idx)
    } else {
        match subtype_idx {
            1 => simple_to_cand(derive_spatial_b_list01(pic, x, y, w, h, patch_id), 1),
            2 => simple_to_cand(derive_spatial_b_list1(pic, x, y, w, h, patch_id), 2),
            3 => simple_to_cand(derive_spatial_b_list0(pic, x, y, w, h, patch_id), 3),
            _ => {
                if sqh.sbtmvp_enable_flag == 0 {
                    base[0] = derive_tmvp_method1(sqh, ph, pic, dpb, x, y, w, h, patch_id);
                }
                base[1] = derive_spatial_b_list01(pic, x, y, w, h, patch_id);
                base[2] = derive_spatial_b_list1(pic, x, y, w, h, patch_id);
                base[3] = derive_spatial_b_list0(pic, x, y, w, h, patch_id);
                simple_to_cand(derive_hmvp_cand(sqh, ph, hmvp, &base, subtype_idx), subtype_idx)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn derive_skip_direct_cands(
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pic: &Avs3Pic,
    dpb: &Dpb,
    hmvp: &HmvpTable,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
    cands: &mut [MotionCand],
) -> usize {
    let is_b = ph.pic_type == PicType::B;
    let total = ((if is_b { 4 } else { 2 }) + sqh.num_of_hmvp_cand as usize).min(cands.len());
    let use_sbtmvp = sqh.sbtmvp_enable_flag != 0 && w >= 16 && h >= 16;

    let mut base = [SimpleMotion::default(); 4];
    if total > 0 {
        if use_sbtmvp {
            cands[0] = derive_sbtmvp_method2(sqh, ph, pic, dpb, x, y, w, h, patch_id);
        } else {
            base[0] = derive_tmvp_method1(sqh, ph, pic, dpb, x, y, w, h, patch_id);
            cands[0] = simple_to_cand(base[0], 0);
        }
    }

    if !is_b {
        if total > 1 {
            base[1] = derive_spatial_p_list0(pic, x, y, w, h, patch_id);
            cands[1] = simple_to_cand(base[1], 1);
        }
        for (idx, slot) in cands.iter_mut().enumerate().take(total).skip(2) {
            *slot = simple_to_cand(derive_hmvp_cand(sqh, ph, hmvp, &base, idx), idx);
        }
    } else {
        if total > 1 {
            base[1] = derive_spatial_b_list01(pic, x, y, w, h, patch_id);
            cands[1] = simple_to_cand(base[1], 1);
        }
        if total > 2 {
            base[2] = derive_spatial_b_list1(pic, x, y, w, h, patch_id);
            cands[2] = simple_to_cand(base[2], 2);
        }
        if total > 3 {
            base[3] = derive_spatial_b_list0(pic, x, y, w, h, patch_id);
            cands[3] = simple_to_cand(base[3], 3);
        }
        for (idx, slot) in cands.iter_mut().enumerate().take(total).skip(4) {
            *slot = simple_to_cand(derive_hmvp_cand(sqh, ph, hmvp, &base, idx), idx);
        }
    }

    total
}

/* =========================================================================
 * Enhanced UMVE Motion Derivation (Section 9.5.7.8.5 & Table 95, pp.247-250)
 * ========================================================================= */

/// Table 95: UMVE offset magnitudes in 1/4-pel units.
/// `step_set == 0` uses indices `0..5` (1/4..4 pel); `step_set == 1` uses `0..8` (1/4..32 pel).
pub const UMVE_OFFSETS: [i32; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

#[derive(Debug, Clone, Copy, Default)]
pub struct UmveBase {
    pub inter_dir: InterDir,
    pub ref_idx: [i8; 2],
    pub mv: [Mv; 2],
    pub bgc_flag: u8,
    pub bgc_idx: u8,
}

#[inline]
fn scu_motion_info_hot(h: ScuHot) -> UmveBase {
    let r0 = h.ref_idx[0];
    let r1 = h.ref_idx[1];
    let dir = dir_from_refs(r0, r1);
    UmveBase {
        inter_dir: dir,
        ref_idx: [
            if dir == InterDir::L1 { -1 } else { r0 },
            if dir == InterDir::L0 { -1 } else { r1 },
        ],
        mv: [
            if dir == InterDir::L1 { Mv::ZERO } else { h.mv[0] },
            if dir == InterDir::L0 { Mv::ZERO } else { h.mv[1] },
        ],
        bgc_flag: if dir == InterDir::Bi { h.bgc_flag() } else { 0 },
        bgc_idx: if dir == InterDir::Bi { h.bgc_idx() } else { 0 },
    }
}

#[inline]
fn scu_motion_info(pic: &Avs3Pic, scu: usize) -> UmveBase {
    scu_motion_info_hot(pic.scu_hot[scu])
}

#[inline]
fn umve_base_eq(a: &UmveBase, b: &UmveBase) -> bool {
    motion_info_equal(a.inter_dir, a.mv, a.ref_idx, b.inter_dir, b.mv, b.ref_idx)
}

/// Section 9.5.7.8.5 Step 1: Derive the 2 UMVE base motion candidates (`mv_idx = 0, 1`).
#[allow(clippy::too_many_arguments)]
pub fn derive_umve_bases(
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pic: &Avs3Pic,
    dpb: &Dpb,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> [UmveBase; 2] {
    let xi = x as isize;
    let yi = y as isize;
    let wi = w as isize;
    let hi = h as isize;

    /* F, G, C, A, D neighbor positions per Figure 19 & Section 9.5.7.8.5 Step 1 */
    let get_inter = |nx: isize, ny: isize| -> Option<UmveBase> {
        let scu = get_neighbor_scu(pic, nx, ny, patch_id)?;
        let h = pic.scu_hot[scu];
        if is_inter_mode(h.pred_mode()) {
            Some(scu_motion_info_hot(h))
        } else {
            None
        }
    };

    let m_f = get_inter(xi - 1, yi + hi - 1);
    let m_g = get_inter(xi + wi - 1, yi - 1);
    let m_c = get_inter(xi + wi, yi - 1);
    let m_a = get_inter(xi - 1, yi);
    let m_d = get_inter(xi - 1, yi - 1);

    let mut avail = [UmveBase::default(); 5];
    let mut n_avail = 0usize;

    /* a) F */
    if let Some(f) = m_f {
        avail[n_avail] = f;
        n_avail += 1;
    }
    /* b) G (different from F) */
    if let Some(g) = m_g {
        if m_f.is_none_or(|f| !umve_base_eq(&g, &f)) {
            avail[n_avail] = g;
            n_avail += 1;
        }
    }
    /* c) C (different from G) */
    if let Some(c) = m_c {
        if m_g.is_none_or(|g| !umve_base_eq(&c, &g)) {
            avail[n_avail] = c;
            n_avail += 1;
        }
    }
    /* d) A (different from F) */
    if let Some(a) = m_a {
        if m_f.is_none_or(|f| !umve_base_eq(&a, &f)) {
            avail[n_avail] = a;
            n_avail += 1;
        }
    }
    /* e) D (different from A and different from G) */
    if let Some(d) = m_d {
        if m_a.is_none_or(|a| !umve_base_eq(&d, &a)) && m_g.is_none_or(|g| !umve_base_eq(&d, &g)) {
            avail[n_avail] = d;
            n_avail += 1;
        }
    }

    let mut bases = [UmveBase::default(); 2];
    let mut tmvp_cached: Option<UmveBase> = None;
    let mut get_tmvp = || -> UmveBase {
        if let Some(t) = tmvp_cached {
            return t;
        }
        let sm = derive_tmvp_method1(sqh, ph, pic, dpb, x, y, w, h, patch_id);
        let b = UmveBase {
            inter_dir: sm.dir,
            ref_idx: sm.ref_idx,
            mv: sm.mv,
            bgc_flag: 0,
            bgc_idx: 0,
        };
        tmvp_cached = Some(b);
        b
    };

    for mv_idx in 0..2 {
        if n_avail == 0 && mv_idx == 1 {
            /* Step 1f): Zero L0 fallback */
            bases[mv_idx] = UmveBase {
                inter_dir: InterDir::L0,
                ref_idx: [0, -1],
                mv: [Mv::ZERO; 2],
                bgc_flag: 0,
                bgc_idx: 0,
            };
        } else if n_avail > mv_idx {
            /* Step 1g): (mv_idx + 1)-th available spatial candidate */
            bases[mv_idx] = avail[mv_idx];
        } else {
            /* Step 1h): TMVP method 1 fallback (Section 9.5.7.8.4.2) */
            bases[mv_idx] = get_tmvp();
        }
    }

    bases
}

/// Section 9.5.7.8.5 Steps 2-3: Apply UMVE `(step_idx, dir_idx)` onto a pre-derived `UmveBase`.
pub fn apply_umve_offset(
    base: &UmveBase,
    pic: &Avs3Pic,
    dpb: &Dpb,
    step_idx: usize,
    dir_idx: usize,
) -> MotionCand {
    let umve_offset = UMVE_OFFSETS[step_idx.min(7)];

    let (off0, off1) = match base.inter_dir {
        InterDir::L0 => (umve_offset, 0i32),
        InterDir::L1 => (0i32, umve_offset),
        InterDir::Bi => {
            let d0 = block_distance_pic(pic, dpb, 0, base.ref_idx[0]);
            let d1 = block_distance_pic(pic, dpb, 1, base.ref_idx[1]);
            let sign_prod = if (d0 as i64) * (d1 as i64) >= 0 { 1i64 } else { -1i64 };
            let off_unscaled = clip3(-32768, 32767, (16384 * umve_offset + 8192) >> 14);
            if d1.abs() >= d0.abs() {
                let mult = if d1 != 0 { 16384i64 / (d1 as i64) } else { 0 };
                let mag = ((mult * (d0 as i64)).abs() * (umve_offset as i64) + 8192) >> 14;
                let o0 = clip3_i64(-32768, 32767, sign_prod * mag) as i32;
                (o0, off_unscaled)
            } else {
                let mult = if d0 != 0 { 16384i64 / (d0 as i64) } else { 0 };
                let mag = ((mult * (d1 as i64)).abs() * (umve_offset as i64) + 8192) >> 14;
                let o1 = clip3_i64(-32768, 32767, sign_prod * mag) as i32;
                (off_unscaled, o1)
            }
        }
    };

    let sign_dir = if (dir_idx & 1) == 0 { 1i32 } else { -1i32 };
    let apply_mv = |m: Mv, off: i32| -> Mv {
        if dir_idx <= 1 {
            Mv::new(
                clip3(-32768, 32767, m.x as i32 + sign_dir * off) as i16,
                m.y,
            )
        } else {
            Mv::new(
                m.x,
                clip3(-32768, 32767, m.y as i32 + sign_dir * off) as i16,
            )
        }
    };

    let mv0 = if base.inter_dir == InterDir::L1 {
        Mv::ZERO
    } else {
        apply_mv(base.mv[0], off0)
    };
    let mv1 = if base.inter_dir == InterDir::L0 {
        Mv::ZERO
    } else {
        apply_mv(base.mv[1], off1)
    };

    MotionCand {
        is_sbtmvp: false,
        subtype_idx: 0,
        inter_dir: base.inter_dir,
        ref_idx: base.ref_idx,
        mv: [mv0, mv1],
        sub_dir: [InterDir::L0; 4],
        sub_ref_idx: [[-1, -1]; 4],
        sub_mv: [[Mv::ZERO; 2]; 4],
        bgc_flag: base.bgc_flag,
        bgc_idx: base.bgc_idx,
    }
}

/// Full Section 9.5.7.8.5 UMVE candidate derivation from `(mv_idx, step_idx, dir_idx)`.
#[allow(clippy::too_many_arguments)]
pub fn derive_umve_cand(
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pic: &Avs3Pic,
    dpb: &Dpb,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
    mv_idx: usize,
    step_idx: usize,
    dir_idx: usize,
) -> MotionCand {
    let bases = derive_umve_bases(sqh, ph, pic, dpb, x, y, w, h, patch_id);
    apply_umve_offset(&bases[mv_idx.min(1)], pic, dpb, step_idx, dir_idx)
}

/// Section 9.5.7.10.2 & 9.5.6.8.2: Store CU motion / IBC block vector across all 4x4 SCU cells.
pub fn store_cu_motion(pic: &mut Avs3Pic, cu: &CuInfo) {
    let sx0 = cu.x >> 2;
    let sy0 = cu.y >> 2;
    let sw = cu.w >> 2;
    let sh = cu.h >> 2;
    let scu_w = pic.scu_w;
    let pm = cu.pred_mode as u8;

    if is_intra_like(pm) {
        for dy in 0..sh {
            let row = (sy0 + dy) * scu_w + sx0;
            for h in &mut pic.scu_hot[row..row + sw] {
                h.mv = [Mv::ZERO; 2];
                h.ref_idx = [-1, -1];
                h.set_pred_mode(pm);
                h.set_bgc(0, 0);
                h.set_size_aff(cu.w, cu.h, 0);
            }
        }
        if cu.pred_mode == PredMode::Ibc {
            let bv_buf = pic.ensure_scu_bv();
            for dy in 0..sh {
                let row = (sy0 + dy) * scu_w + sx0;
                bv_buf[row..row + sw].fill(cu.bv);
            }
        } else if !pic.scu_bv.is_empty() {
            for dy in 0..sh {
                let row = (sy0 + dy) * scu_w + sx0;
                pic.scu_bv[row..row + sw].fill(Mv::ZERO);
            }
        }
        return;
    }

    if cu.sbtmvp_flag != 0 {
        let half_w = sw >> 1;
        let half_h = sh >> 1;
        for dy in 0..sh {
            let row = (sy0 + dy) * scu_w + sx0;
            let sb_y = usize::from(dy >= half_h);
            for dx in 0..sw {
                let sb_x = usize::from(dx >= half_w);
                let sb = (sb_y << 1) | sb_x;
                let r0 = cu.sub_ref_idx[sb][0];
                let r1 = cu.sub_ref_idx[sb][1];
                let h = &mut pic.scu_hot[row + dx];
                h.ref_idx = [r0, r1];
                h.mv = [
                    if r0 >= 0 { cu.sub_mv[sb][0] } else { Mv::ZERO },
                    if r1 >= 0 { cu.sub_mv[sb][1] } else { Mv::ZERO },
                ];
                h.set_pred_mode(pm);
                h.set_bgc(0, 0);
                h.set_size_aff(cu.w, cu.h, 0);
            }
        }
        if !pic.scu_bv.is_empty() {
            for dy in 0..sh {
                let row = (sy0 + dy) * scu_w + sx0;
                pic.scu_bv[row..row + sw].fill(Mv::ZERO);
            }
        }
        return;
    }

    let mv0 = if cu.inter_dir == InterDir::L1 { Mv::ZERO } else { cu.mv[0] };
    let mv1 = if cu.inter_dir == InterDir::L0 { Mv::ZERO } else { cu.mv[1] };
    let r0 = if cu.inter_dir == InterDir::L1 { -1 } else { cu.ref_idx[0] };
    let r1 = if cu.inter_dir == InterDir::L0 { -1 } else { cu.ref_idx[1] };
    let (bf, bi) = if cu.inter_dir == InterDir::Bi && cu.bgc_flag != 0 {
        (1u8, cu.bgc_idx & 1)
    } else {
        (0u8, 0u8)
    };

    for dy in 0..sh {
        let row = (sy0 + dy) * scu_w + sx0;
        for h in &mut pic.scu_hot[row..row + sw] {
            h.mv = [mv0, mv1];
            h.ref_idx = [r0, r1];
            h.set_pred_mode(pm);
            h.set_bgc(bf, bi);
            h.set_size_aff(cu.w, cu.h, 0);
        }
    }
    if !pic.scu_bv.is_empty() {
        for dy in 0..sh {
            let row = (sy0 + dy) * scu_w + sx0;
            pic.scu_bv[row..row + sw].fill(Mv::ZERO);
        }
    }
}

/* =========================================================================
 * Angular Weighted Prediction (AWP) Motion Derivation & Storage
 * (T/AI 109.2-2021 Sections 9.5.7.8.9, 9.5.7.10.1 Table 99, 9.5.7.10.2 c)
 * ========================================================================= */

/// Single uni-directional motion entry in `AwpCandArray[0..5]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AwpMotion {
    pub dir: InterDir, // Always L0 or L1
    pub ref_idx: [i8; 2],
    pub mv: [Mv; 2],
}

impl AwpMotion {
    #[inline]
    pub fn l0(ref0: i8, mv0: Mv) -> Self {
        Self {
            dir: InterDir::L0,
            ref_idx: [ref0, -1],
            mv: [mv0, Mv::ZERO],
        }
    }

    #[inline]
    pub fn l1(ref1: i8, mv1: Mv) -> Self {
        Self {
            dir: InterDir::L1,
            ref_idx: [-1, ref1],
            mv: [Mv::ZERO, mv1],
        }
    }
}

/// Convert coded syntax element `awp_index` to effective `AwpIndex` (0..56).
/// P-pictures map through `AVS3_AWP_IDX_P[log2(W)-3][log2(H)-3][idx] << 1`;
/// B-pictures use `coded_awp_index` directly.
#[inline]
pub fn awp_effective_index(pic_type: PicType, w: usize, h: usize, coded_awp_index: u8) -> u8 {
    if pic_type == PicType::B {
        coded_awp_index
    } else {
        let wi = (w.trailing_zeros() as usize).saturating_sub(3).min(3);
        let hi = (h.trailing_zeros() as usize).saturating_sub(3).min(3);
        let tbl = AVS3_AWP_IDX_P[wi][hi];
        let idx = (coded_awp_index as usize).min(tbl.len() - 1);
        (tbl[idx] as u8) << 1
    }
}

/// Section 9.5.7.10.1 Table 99: Determine per-4x4 AWP motion storage type (`0` = Awp0, `1` = Awp1).
#[inline]
pub fn awp_mv_type(awp_index_eff: u8, w: usize, h: usize, lx: usize, ly: usize) -> u8 {
    let pos_x = (((lx >> 2) << 2) + 2) as i32;
    let pos_y = (((ly >> 2) << 2) + 2) as i32;
    let step_index = (i32::from(awp_index_eff) >> 3) - 3;
    let mod_ang = i32::from(awp_index_eff) % 8;
    let angle_index = if mod_ang == 2 {
        7
    } else if mod_ang == 6 {
        8
    } else {
        mod_ang % 2
    };
    let angle_area = mod_ang >> 1;
    let wi = w as i32;
    let hi = h as i32;

    let (fp, tp) = match angle_area {
        0 => {
            let f = hi + (wi >> angle_index) - 2
                + step_index * (((hi + (wi >> angle_index)) >> 2) - 1);
            let t = (pos_y << 1) + ((pos_x << 1) >> angle_index);
            (f, t)
        }
        1 => {
            let f = hi + (wi >> angle_index)
                + step_index * (((hi + (wi >> angle_index)) >> 2) - 1)
                - ((wi << 1) >> angle_index);
            let t = (pos_y << 1) - ((pos_x << 1) >> angle_index);
            (f, t)
        }
        2 => {
            let f = wi + (hi >> angle_index)
                + step_index * (((wi + (hi >> angle_index)) >> 2) - 1)
                - ((hi << 1) >> angle_index);
            let t = (pos_x << 1) - ((pos_y << 1) >> angle_index);
            (f, t)
        }
        _ => {
            let f = wi + (hi >> angle_index) - 2
                + step_index * (((wi + (hi >> angle_index)) >> 2) - 1);
            let t = (pos_x << 1) + ((pos_y << 1) >> angle_index);
            (f, t)
        }
    };
    if tp >= fp {
        0
    } else {
        1
    }
}

/// Section 9.5.7.8.9.2 + 9.5.7.3: Compare two uni-pred AWP motions by reference picture DOI and MV.
fn awp_motion_equal(a: &AwpMotion, b: &AwpMotion, dpb: &Dpb) -> bool {
    let (la, ra, mva) = if a.dir == InterDir::L1 {
        (1usize, a.ref_idx[1], a.mv[1])
    } else {
        (0usize, a.ref_idx[0], a.mv[0])
    };
    let (lb, rb, mvb) = if b.dir == InterDir::L1 {
        (1usize, b.ref_idx[1], b.mv[1])
    } else {
        (0usize, b.ref_idx[0], b.mv[0])
    };
    if mva != mvb {
        return false;
    }
    if ra < 0 || rb < 0 {
        return la == lb && ra == rb;
    }
    let doi_a = dpb.ref_pic(la, ra as usize).map(|p| p.doi);
    let doi_b = dpb.ref_pic(lb, rb as usize).map(|p| p.doi);
    doi_a.is_some() && doi_a == doi_b
}

/// Section 9.5.7.8.9.3: Derive AWP temporal motion candidate `T`.
#[allow(clippy::too_many_arguments)]
fn derive_awp_temporal_t(
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pht: &Avs3PatchHdr,
    pic: &Avs3Pic,
    dpb: &Dpb,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> SimpleMotion {
    let log2_lcu = sqh.lcu_size_log2 as usize;
    let lcu_size = 1usize << log2_lcu;
    let lcu_x1 = ((x >> log2_lcu) + 1) * lcu_size;
    let lcu_y1 = ((y >> log2_lcu) + 1) * lcu_size;
    let patch_x1 = (pht.lcu_x + pht.lcu_w) * lcu_size;
    let patch_y1 = (pht.lcu_y + pht.lcu_h) * lcu_size;

    let mut tx = x + w;
    if tx >= lcu_x1 || tx >= patch_x1 || tx >= pic.coded_w {
        tx = x + w - 1;
    }
    let mut ty = y + h;
    if ty >= lcu_y1 || ty >= patch_y1 || ty >= pic.coded_h {
        ty = y + h - 1;
    }

    let is_b = ph.pic_type == PicType::B;
    let col_pic = if is_b {
        dpb.ref_pic(1, 0)
    } else {
        dpb.ref_pic(0, 0)
    };
    let col = get_col_temporal_motion(
        col_pic,
        tx,
        ty,
        sqh.sbtmvp_enable_flag != 0 || sqh.awp_enable_flag != 0,
    );

    if !is_b {
        let mut out = SimpleMotion {
            dir: InterDir::L0,
            mv: [Mv::ZERO; 2],
            ref_idx: [0, -1],
            bgc_flag: 0,
            bgc_idx: 0,
        };
        if col.is_intra || col.dir == InterDir::L1 {
            return out;
        }
        let col_p = col_pic.unwrap();
        let dist_l0 = block_distance_pic(pic, dpb, 0, 0);
        let dist_ref = 2 * (col_p.poi - col_p.ref_poi[0][col.ref_idx[0] as usize]);
        out.mv[0] = scale_mv(col.mv[0], dist_l0, dist_ref);
        out
    } else {
        let mut out = SimpleMotion {
            dir: InterDir::Bi,
            mv: [Mv::ZERO; 2],
            ref_idx: [0, 0],
            bgc_flag: 0,
            bgc_idx: 0,
        };
        if col.is_intra {
            out.mv[0] = derive_mvp(pic, dpb, x, y, w, h, 0, 0, patch_id);
            out.mv[1] = derive_mvp(pic, dpb, x, y, w, h, 1, 0, patch_id);
            return out;
        }
        let col_p = col_pic.unwrap();
        let (mv_ref, dist_ref) = if col.dir == InterDir::L0 || col.dir == InterDir::Bi {
            (
                col.mv[0],
                2 * (col_p.poi - col_p.ref_poi[0][col.ref_idx[0] as usize]),
            )
        } else {
            (
                col.mv[1],
                2 * (col_p.poi - col_p.ref_poi[1][col.ref_idx[1] as usize]),
            )
        };
        let dist_l0 = block_distance_pic(pic, dpb, 0, 0);
        let dist_l1 = block_distance_pic(pic, dpb, 1, 0);
        out.mv[0] = scale_mv(mv_ref, dist_l0, dist_ref);
        out.mv[1] = scale_mv(mv_ref, dist_l1, dist_ref);
        out
    }
}

/// Section 9.5.7.8.9.4 Steps 1-3: Derive the 5-entry uni-pred `AwpCandArray`.
#[allow(clippy::too_many_arguments)]
pub fn derive_awp_cand_list(
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pht: &Avs3PatchHdr,
    pic: &Avs3Pic,
    dpb: &Dpb,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> [AwpMotion; 5] {
    let mut cands = [AwpMotion::default(); 5];
    let mut count = 0usize;

    let mut try_push = |sm: SimpleMotion, order: usize| -> bool {
        if count >= 5 {
            return true;
        }
        let m = match sm.dir {
            InterDir::L0 => AwpMotion::l0(sm.ref_idx[0], sm.mv[0]),
            InterDir::L1 => AwpMotion::l1(sm.ref_idx[1], sm.mv[1]),
            InterDir::Bi => {
                if (order & 1) == 0 {
                    AwpMotion::l0(sm.ref_idx[0], sm.mv[0])
                } else {
                    AwpMotion::l1(sm.ref_idx[1], sm.mv[1])
                }
            }
        };
        for existing in &cands[..count] {
            if awp_motion_equal(&m, existing, dpb) {
                return false;
            }
        }
        cands[count] = m;
        count += 1;
        count >= 5
    };

    /* T is always available (fixed traversal index 0 -> even -> L0) */
    let t_motion = derive_awp_temporal_t(sqh, ph, pht, pic, dpb, x, y, w, h, patch_id);
    let mut full = try_push(t_motion, 0);

    /* Spatial inter neighbors in F, G, C, A, B, D order (fixed traversal indices 1..=6) */
    let scus = get_spatial_neighbors_fgcabd(pic, x, y, w, h, patch_id);
    for (ni, &opt) in scus.iter().enumerate() {
        if full {
            break;
        }
        if let Some(s) = opt {
            let ub = scu_motion_info(pic, s);
            let sm = SimpleMotion {
                dir: ub.inter_dir,
                mv: ub.mv,
                ref_idx: ub.ref_idx,
                bgc_flag: 0,
                bgc_idx: 0,
            };
            full = try_push(sm, ni + 1);
        }
    }

    /* Step 3: Perturbation fill from AwpCandArray[0] when count < 5 */
    if count < 5 {
        let base = cands[0];
        let base_mv = if base.dir == InterDir::L1 {
            base.mv[1]
        } else {
            base.mv[0]
        };
        for i in 0..4 {
            if count >= 5 {
                break;
            }
            let mut amv = [base_mv.x as i32, base_mv.y as i32];
            let axis = i % 2;
            let sf: i32 = if i > 1 { -1 } else { 1 };
            let tmp = amv[axis].abs();
            let neg = amv[axis] < 0;
            let mut v = if tmp < 8 {
                8
            } else if tmp <= 64 {
                (tmp * (4 + sf) + 2) >> 2
            } else if tmp <= 128 {
                (tmp * (8 + sf) + 4) >> 3
            } else {
                (tmp * (32 + sf) + 16) >> 5
            };
            if neg {
                v = -v;
            }
            if i > 1 && tmp < 8 {
                v = -v;
            }
            amv[axis] = clip3(-32768, 32767, v);
            let mv_i = Mv::new(amv[0] as i16, amv[1] as i16);
            let mut m = base;
            if base.dir == InterDir::L1 {
                m.mv[1] = mv_i;
            } else {
                m.mv[0] = mv_i;
            }
            cands[count] = m;
            count += 1;
        }
    }

    cands
}

/// Section 9.5.7.8.9.4 Steps 4-5: Map decoded `[cand0, cand1]` (`0..=4`, `cand0 != cand1`)
/// to `(motionInfoAwp0, motionInfoAwp1) = (AwpCandArray[cand1], AwpCandArray[cand0])`.
#[inline]
pub fn resolve_awp_pair(cands: &[AwpMotion; 5], cand_idx: [u8; 2]) -> (AwpMotion, AwpMotion) {
    (cands[cand_idx[1] as usize], cands[cand_idx[0] as usize])
}

/// Section 9.5.7.10.2 c): Store per-4x4 AWP motion info using Table 99 (`awp_mv_type`).
pub fn store_cu_motion_awp(
    pic: &mut Avs3Pic,
    cu: &CuInfo,
    awp_index_eff: u8,
    m0: AwpMotion,
    m1: AwpMotion,
) {
    let sx0 = cu.x >> 2;
    let sy0 = cu.y >> 2;
    let sw = cu.w >> 2;
    let sh = cu.h >> 2;
    let scu_w = pic.scu_w;
    let pm = cu.pred_mode as u8;

    for dy in 0..sh {
        let row = (sy0 + dy) * scu_w + sx0;
        let ly = dy << 2;
        for dx in 0..sw {
            let lx = dx << 2;
            let m = if awp_mv_type(awp_index_eff, cu.w, cu.h, lx, ly) == 0 {
                m0
            } else {
                m1
            };
            let h = &mut pic.scu_hot[row + dx];
            h.mv = m.mv;
            h.ref_idx = m.ref_idx;
            h.set_pred_mode(pm);
            h.set_bgc(0, 0);
            h.set_size_aff(cu.w, cu.h, 0);
        }
    }
    if !pic.scu_bv.is_empty() {
        for dy in 0..sh {
            let row = (sy0 + dy) * scu_w + sx0;
            pic.scu_bv[row..row + sw].fill(Mv::ZERO);
        }
    }
}

/* =========================================================================
 * Affine Motion Prediction, Subblock MVs, Merge & Storage
 * (T/AI 109.2-2021 Sections 9.5.7.4.2, 9.5.7.6.3, 9.5.7.7.3, 9.5.7.8.7, 9.5.7.10.2 d)
 * ========================================================================= */

/// Affine candidate (4-parameter `num_cp = 2` or 6-parameter `num_cp = 3`),
/// with control-point MVs in 1/16-pel units clipped to `[-131072, 131071]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AffineCand {
    pub num_cp: u8,
    pub inter_dir: InterDir,
    pub ref_idx: [i8; 2],
    pub cpmv: [[[i32; 2]; 3]; 2], // [list][cp0/cp1/cp2][x/y]
    pub bgc_flag: u8,
    pub bgc_idx: u8,
}

/// Section 9.5.7.6.3 / 9.5.7.7.3: Map `AffineAmvrIndex` (`0..=2`) to shift `mvrIndex`.
/// `0 -> 2` (1/4-pel), `1 -> 4` (1-pel), `2 -> 0` (1/16-pel).
#[inline]
pub const fn affine_amvr_shift(affine_amvr_idx: u8) -> u8 {
    match affine_amvr_idx {
        0 => 2,
        1 => 4,
        _ => 0,
    }
}

#[inline]
const fn rounding_shift_i64(x: i64, s: u8) -> i64 {
    if s == 0 {
        x
    } else {
        let sign = if x >= 0 { 1i64 } else { -1i64 };
        let abs_x = x.unsigned_abs();
        let rounded = ((abs_x + (1u64 << (s - 1))) >> s) as i64;
        sign * rounded
    }
}

/// Section 9.5.7.4.2 p.231: Mandatory `MemoryAccess` bitstream conformance guard
/// for one reference list's CPMVs.
pub fn check_affine_memory_access(w: usize, h: usize, num_cp: u8, cpmv: &[[i32; 2]; 3]) -> bool {
    let log2_w = w.trailing_zeros();
    let log2_h = h.trailing_zeros();
    let mv0 = cpmv[0];
    let mv1 = cpmv[1];

    let d_hor_x = ((mv1[0] - mv0[0]) as i64) << (7 - log2_w);
    let d_hor_y = ((mv1[1] - mv0[1]) as i64) << (7 - log2_w);
    let (d_ver_x, d_ver_y, mv2) = if num_cp == 3 {
        (
            ((cpmv[2][0] - mv0[0]) as i64) << (7 - log2_h),
            ((cpmv[2][1] - mv0[1]) as i64) << (7 - log2_h),
            cpmv[2],
        )
    } else {
        let dvx = -d_hor_y;
        let dvy = d_hor_x;
        let m2x = clip3_i64(
            -131072,
            131071,
            rounding_shift_i64(((mv0[0] as i64) << 7) + dvx * (h as i64), 7),
        ) as i32;
        let m2y = clip3_i64(
            -131072,
            131071,
            rounding_shift_i64(((mv0[1] as i64) << 7) + dvy * (h as i64), 7),
        ) as i32;
        (dvx, dvy, [m2x, m2y])
    };

    let mv3_x = clip3_i64(
        -131072,
        131071,
        rounding_shift_i64(
            ((mv0[0] as i64) << 7) + d_hor_x * (w as i64) + d_ver_x * (h as i64),
            7,
        ),
    ) as i32;
    let mv3_y = clip3_i64(
        -131072,
        131071,
        rounding_shift_i64(
            ((mv0[1] as i64) << 7) + d_hor_y * (w as i64) + d_ver_y * (h as i64),
            7,
        ),
    ) as i32;

    let wi = w as i64;
    let hi = h as i64;
    let x0 = (mv0[0] >> 4) as i64;
    let x1 = (mv1[0] >> 4) as i64 + wi;
    let x2 = (mv2[0] >> 4) as i64;
    let x3 = (mv3_x >> 4) as i64 + wi;

    let y0 = (mv0[1] >> 4) as i64;
    let y1 = (mv1[1] >> 4) as i64;
    let y2 = (mv2[1] >> 4) as i64 + hi;
    let y3 = (mv3_y >> 4) as i64 + hi;

    let max_x = x0.max(x1).max(x2).max(x3);
    let min_x = x0.min(x1).min(x2).min(x3);
    let max_y = y0.max(y1).max(y2).max(y3);
    let min_y = y0.min(y1).min(y2).min(y3);

    let access = (max_x - min_x + 7) * (max_y - min_y + 7);
    let limit = (wi + 7 + (wi >> 2)) * (hi + 7 + (hi >> 2));
    access <= limit
}

/// Check `MemoryAccess` across all active reference lists of an `AffineCand`.
pub fn check_affine_cand_memory_access(w: usize, h: usize, cand: &AffineCand) -> bool {
    if cand.inter_dir != InterDir::L1
        && !check_affine_memory_access(w, h, cand.num_cp, &cand.cpmv[0])
    {
        return false;
    }
    if cand.inter_dir != InterDir::L0
        && !check_affine_memory_access(w, h, cand.num_cp, &cand.cpmv[1])
    {
        return false;
    }
    true
}

/// Section 9.5.7.4.2: Derive row-major affine subblock MVs (1/16-pel) into `out`.
/// Returns number of subblocks written (`(w / sub_size) * (h / sub_size)`).
pub fn derive_affine_subblock_mvs(
    w: usize,
    h: usize,
    sub_size: usize,
    num_cp: u8,
    cpmv: &[[i32; 2]; 3],
    out: &mut [[i32; 2]],
) -> usize {
    let log2_w = w.trailing_zeros();
    let log2_h = h.trailing_zeros();
    let mv0 = cpmv[0];
    let mv1 = cpmv[1];

    let d_hor_x = ((mv1[0] - mv0[0]) as i64) << (7 - log2_w);
    let d_hor_y = ((mv1[1] - mv0[1]) as i64) << (7 - log2_w);
    let (d_ver_x, d_ver_y) = if num_cp == 3 {
        (
            ((cpmv[2][0] - mv0[0]) as i64) << (7 - log2_h),
            ((cpmv[2][1] - mv0[1]) as i64) << (7 - log2_h),
        )
    } else {
        (-d_hor_y, d_hor_x)
    };

    let sb_cols = w / sub_size;
    let sb_rows = h / sub_size;
    let half_sub = (sub_size >> 1) as i64;
    let base_x = (mv0[0] as i64) << 7;
    let base_y = (mv0[1] as i64) << 7;

    for sy in 0..sb_rows {
        for sx in 0..sb_cols {
            let (x_pos, y_pos) = if sx == 0 && sy == 0 {
                (0i64, 0i64)
            } else if sx == sb_cols - 1 && sy == 0 {
                (w as i64, 0i64)
            } else if sx == 0 && sy == sb_rows - 1 && num_cp == 3 {
                (0i64, h as i64)
            } else {
                ((sx * sub_size) as i64 + half_sub, (sy * sub_size) as i64 + half_sub)
            };

            let mx = clip3_i64(
                -131072,
                131071,
                rounding_shift_i64(base_x + d_hor_x * x_pos + d_ver_x * y_pos, 7),
            ) as i32;
            let my = clip3_i64(
                -131072,
                131071,
                rounding_shift_i64(base_y + d_hor_y * x_pos + d_ver_y * y_pos, 7),
            ) as i32;
            out[sy * sb_cols + sx] = [mx, my];
        }
    }
    sb_cols * sb_rows
}

/// Section 9.5.7.6.3: Derive 4-parameter Inter AMVP Affine MVP `[cp0, cp1]` in 1/16-pel units
/// rounded to `AffineAmvrIndex`.
#[allow(clippy::too_many_arguments)]
pub fn derive_affine_mvp(
    pic: &Avs3Pic,
    dpb: &Dpb,
    x: usize,
    y: usize,
    w: usize,
    _h: usize,
    list: usize,
    ref_idx: i8,
    patch_id: u16,
    affine_amvr_idx: u8,
) -> [[i32; 2]; 2] {
    let xi = x as isize;
    let yi = y as isize;
    let wi = w as isize;
    let dist_e = block_distance_pic(pic, dpb, list, ref_idx);

    let first_scaled = |positions: &[(isize, isize)]| -> Mv {
        for &(nx, ny) in positions {
            if let Some(scu) = get_neighbor_scu(pic, nx, ny, patch_id) {
                let h = pic.scu_hot[scu];
                if is_inter_mode(h.pred_mode()) && h.ref_idx[list] >= 0 {
                    let dist_n = block_distance_pic(pic, dpb, list, h.ref_idx[list]);
                    return scale_mv(h.mv[list], dist_e, dist_n);
                }
            }
        }
        Mv::ZERO
    };

    /* Step 2: CP0 from [A, B, D] */
    let cp0_q = first_scaled(&[(xi - 1, yi), (xi, yi - 1), (xi - 1, yi - 1)]);
    /* Step 3: CP1 from [G, C] */
    let cp1_q = first_scaled(&[(xi + wi - 1, yi - 1), (xi + wi, yi - 1)]);

    /* Step 4: Shift << 2 to 1/16-pel, round by mvrIndex, clip [-131072, 131071] */
    let mvr = affine_amvr_shift(affine_amvr_idx);
    let round_cp = |m: Mv| -> [i32; 2] {
        let rx = rounding_shift((m.x as i32) << 2, mvr) << mvr;
        let ry = rounding_shift((m.y as i32) << 2, mvr) << mvr;
        [clip3(-131072, 131071, rx), clip3(-131072, 131071, ry)]
    };

    [round_cp(cp0_q), round_cp(cp1_q)]
}

/// Section 9.5.7.8.7.2: Inherit affine CPMVs for one reference list from neighbor CU at `(xn, yn, wn, hn)`.
#[allow(clippy::too_many_arguments)]
fn inherit_affine_list(
    pic: &Avs3Pic,
    list: usize,
    xn: usize,
    yn: usize,
    wn: usize,
    hn: usize,
    nb_is_6param: bool,
    is_boundy: bool,
    xc: usize,
    yc: usize,
    wc: usize,
    hc: usize,
) -> (u8, [[i32; 2]; 3]) {
    let (mv_n0, mv_n1, mv_n2, w_off, h_off) = if is_boundy {
        let s0 = pic.scu_idx(xn, yn + hn - 4);
        let s1 = pic.scu_idx(xn + wn - 4, yn + hn - 4);
        (
            pic.scu_hot[s0].mv[list],
            pic.scu_hot[s1].mv[list],
            Mv::ZERO,
            xc as i64 - xn as i64,
            0i64,
        )
    } else {
        let s0 = pic.scu_idx(xn, yn);
        let s1 = pic.scu_idx(xn + wn - 4, yn);
        let s2 = pic.scu_idx(xn, yn + hn - 4);
        (
            pic.scu_hot[s0].mv[list],
            pic.scu_hot[s1].mv[list],
            pic.scu_hot[s2].mv[list],
            xc as i64 - xn as i64,
            yc as i64 - yn as i64,
        )
    };

    let log2_wn = wn.trailing_zeros();
    let log2_hn = hn.trailing_zeros();
    let mv_scale_hor = (mv_n0.x as i64) << 7;
    let mv_scale_ver = (mv_n0.y as i64) << 7;
    let d_hor_x = ((mv_n1.x as i64) - (mv_n0.x as i64)) << (7 - log2_wn);
    let d_hor_y = ((mv_n1.y as i64) - (mv_n0.y as i64)) << (7 - log2_wn);

    let use_6param = nb_is_6param && !is_boundy;
    let (d_ver_x, d_ver_y) = if use_6param {
        (
            ((mv_n2.x as i64) - (mv_n0.x as i64)) << (7 - log2_hn),
            ((mv_n2.y as i64) - (mv_n0.y as i64)) << (7 - log2_hn),
        )
    } else {
        (-d_hor_y, d_hor_x)
    };

    let eval = |ox: i64, oy: i64| -> [i32; 2] {
        let vx = rounding_shift_i64(mv_scale_hor + d_hor_x * ox + d_ver_x * oy, 7) << 2;
        let vy = rounding_shift_i64(mv_scale_ver + d_hor_y * ox + d_ver_y * oy, 7) << 2;
        [
            clip3_i64(-131072, 131071, vx) as i32,
            clip3_i64(-131072, 131071, vy) as i32,
        ]
    };

    let cp0 = eval(w_off, h_off);
    let cp1 = eval(w_off + wc as i64, h_off);
    if use_6param {
        let cp2 = eval(w_off, h_off + hc as i64);
        (3, [cp0, cp1, cp2])
    } else {
        (2, [cp0, cp1, [0, 0]])
    }
}

/// Section 9.5.7.8.7: Derive all 5 Affine Skip/Direct merge candidates (`cu_affine_cand_index = 0..5`).
#[allow(clippy::too_many_arguments)]
pub fn derive_affine_merge_cands(
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pic: &Avs3Pic,
    dpb: &Dpb,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    patch_id: u16,
) -> [AffineCand; 5] {
    let mut cands = [AffineCand::default(); 5];
    let mut count = 0usize;

    let xi = x as isize;
    let yi = y as isize;
    let wi = w as isize;
    let hi = h as isize;
    let lcu_size = 1usize << sqh.lcu_size_log2;

    /* Step 2: Inherited affine candidates from [F, G, C, A, D] (up to 2 distinct affine CUs) */
    let inh_pos = [
        (xi - 1, yi + hi - 1), // F
        (xi + wi - 1, yi - 1), // G
        (xi + wi, yi - 1),     // C
        (xi - 1, yi),          // A
        (xi - 1, yi - 1),      // D
    ];
    let mut first_nb_pos: Option<(u16, u16, u8, u8)> = None;

    for &(nx, ny) in &inh_pos {
        if count >= 2 {
            break;
        }
        if let Some(scu) = get_neighbor_scu(pic, nx, ny, patch_id) {
            let hh = pic.scu_hot[scu];
            if is_inter_mode(hh.pred_mode()) && hh.affine_flag() != 0 {
                let ps = pic.scu_affine_pos_size(scu);
                if ps.2 == 0 || ps.3 == 0 {
                    continue;
                }
                if first_nb_pos == Some(ps) {
                    continue;
                }
                if first_nb_pos.is_none() {
                    first_nb_pos = Some(ps);
                }

                let xn = ps.0 as usize;
                let yn = ps.1 as usize;
                let wn = ps.2 as usize;
                let hn = ps.3 as usize;
                let is_boundy = (y % lcu_size == 0) && (yn + hn == y);
                let nb_is_6param = hh.affine_flag() == 2;

                let r0 = hh.ref_idx[0];
                let r1 = hh.ref_idx[1];
                let dir = dir_from_refs(r0, r1);
                let mut cand = AffineCand {
                    num_cp: 2,
                    inter_dir: dir,
                    ref_idx: [
                        if dir == InterDir::L1 { -1 } else { r0 },
                        if dir == InterDir::L0 { -1 } else { r1 },
                    ],
                    cpmv: [[[0; 2]; 3]; 2],
                    bgc_flag: if dir == InterDir::Bi { hh.bgc_flag() } else { 0 },
                    bgc_idx: if dir == InterDir::Bi { hh.bgc_idx() } else { 0 },
                };
                if dir != InterDir::L1 {
                    let (ncp, cp) = inherit_affine_list(
                        pic, 0, xn, yn, wn, hn, nb_is_6param, is_boundy, x, y, w, h,
                    );
                    cand.num_cp = ncp;
                    cand.cpmv[0] = cp;
                }
                if dir != InterDir::L0 {
                    let (ncp, cp) = inherit_affine_list(
                        pic, 1, xn, yn, wn, hn, nb_is_6param, is_boundy, x, y, w, h,
                    );
                    cand.num_cp = ncp;
                    cand.cpmv[1] = cp;
                }
                cands[count] = cand;
                count += 1;
            }
        }
    }

    /* Step 1 & 4-5: Constructed candidates from X0 ([A,B,D]), X1 ([G,C]), X2 (F), X3 (H) */
    let first_inter = |positions: &[(isize, isize)]| -> Option<usize> {
        for &(nx, ny) in positions {
            if let Some(scu) = get_neighbor_scu(pic, nx, ny, patch_id) {
                if is_inter_mode(pic.scu_hot[scu].pred_mode()) {
                    return Some(scu);
                }
            }
        }
        None
    };

    let x0_scu = first_inter(&[(xi - 1, yi), (xi, yi - 1), (xi - 1, yi - 1)]);
    let x1_scu = first_inter(&[(xi + wi - 1, yi - 1), (xi + wi, yi - 1)]);
    let x2_scu = first_inter(&[(xi - 1, yi + hi - 1)]);

    /* Extract per-list (ref_idx, mv) for X0, X1, X2, X3 */
    let mut mv_x = [[[0i32; 2]; 4]; 2]; // [list][X0..X3][x/y] in 1/4-pel
    let mut ref_x = [[-1i8; 4]; 2]; // [list][X0..X3]

    let fill_spatial = |slot: usize, opt_scu: Option<usize>, mv_x: &mut [[[i32; 2]; 4]; 2], ref_x: &mut [[i8; 4]; 2]| {
        if let Some(s) = opt_scu {
            let hh = pic.scu_hot[s];
            for list in 0..2 {
                if hh.ref_idx[list] >= 0 {
                    ref_x[list][slot] = hh.ref_idx[list];
                    mv_x[list][slot] = [hh.mv[list].x as i32, hh.mv[list].y as i32];
                }
            }
        }
    };
    fill_spatial(0, x0_scu, &mut mv_x, &mut ref_x);
    fill_spatial(1, x1_scu, &mut mv_x, &mut ref_x);
    fill_spatial(2, x2_scu, &mut mv_x, &mut ref_x);

    /* X3 = H at bottom-right luma sample (x + w - 1, y + h - 1) in colPic (Sec 9.5.7.8.7.3 Step 1 & 5a) */
    let is_b = ph.pic_type == PicType::B;
    let col_pic = if is_b {
        dpb.ref_pic(1, 0)
    } else {
        dpb.ref_pic(0, 0)
    };
    let col_h = get_col_temporal_motion(
        col_pic,
        x + w - 1,
        y + h - 1,
        sqh.sbtmvp_enable_flag != 0 || sqh.awp_enable_flag != 0,
    );
    if !col_h.is_intra && col_h.dir != InterDir::L1 {
        let col_p = col_pic.unwrap();
        let dist_ref = 2 * (col_p.poi - col_p.ref_poi[0][col_h.ref_idx[0] as usize]);
        let dist_l0 = block_distance_pic(pic, dpb, 0, 0);
        let m0 = scale_mv(col_h.mv[0], dist_l0, dist_ref);
        ref_x[0][3] = 0;
        mv_x[0][3] = [m0.x as i32, m0.y as i32];
        if is_b {
            let dist_l1 = block_distance_pic(pic, dpb, 1, 0);
            let m1 = scale_mv(col_h.mv[0], dist_l1, dist_ref);
            ref_x[1][3] = 0;
            mv_x[1][3] = [m1.x as i32, m1.y as i32];
        }
    }

    /* Step 5d: MVX2_1_X for each list */
    let mut mv_x2_1 = [[0i32; 2]; 2];
    let mut has_x2_1 = [false; 2];
    for list in 0..2 {
        if ref_x[list][0] >= 0 && ref_x[list][2] >= 0 && ref_x[list][0] == ref_x[list][2] {
            let mv0 = mv_x[list][0];
            let mv2 = mv_x[list][2];
            let rx = rounding_shift_i64(
                (((mv2[1] - mv0[1]) as i64) << 7) * (w as i64) / (h as i64) + ((mv0[0] as i64) << 7),
                7,
            ) as i32;
            let ry = rounding_shift_i64(
                (-((mv2[0] - mv0[0]) as i64) << 7) * (w as i64) / (h as i64) + ((mv0[1] as i64) << 7),
                7,
            ) as i32;
            mv_x2_1[list] = [rx, ry];
            has_x2_1[list] = true;
        }
    }

    /* Step 6: Evaluate mvs1..mvs6 in normative order */
    let build_list_mvs = |k: usize, list: usize| -> Option<(u8, i8, [[i32; 2]; 3])> {
        let r = ref_x[list];
        let m = mv_x[list];
        let shift_clip = |v: [i32; 2]| -> [i32; 2] {
            [
                clip3_i64(-131072, 131071, (v[0] as i64) << 2) as i32,
                clip3_i64(-131072, 131071, (v[1] as i64) << 2) as i32,
            ]
        };
        match k {
            0 => {
                // mvs1: {X0, X1, X2}
                if r[0] >= 0 && r[0] == r[1] && r[0] == r[2] {
                    Some((3, r[0], [shift_clip(m[0]), shift_clip(m[1]), shift_clip(m[2])]))
                } else {
                    None
                }
            }
            1 => {
                // mvs2: {X0, X1, X0 + X3 - X1}
                if r[0] >= 0 && r[0] == r[1] && r[0] == r[3] {
                    let c2 = [m[0][0] + m[3][0] - m[1][0], m[0][1] + m[3][1] - m[1][1]];
                    Some((3, r[0], [shift_clip(m[0]), shift_clip(m[1]), shift_clip(c2)]))
                } else {
                    None
                }
            }
            2 => {
                // mvs3: {X0, X0 + X3 - X2, X2}
                if r[0] >= 0 && r[0] == r[2] && r[0] == r[3] {
                    let c1 = [m[0][0] + m[3][0] - m[2][0], m[0][1] + m[3][1] - m[2][1]];
                    Some((3, r[0], [shift_clip(m[0]), shift_clip(c1), shift_clip(m[2])]))
                } else {
                    None
                }
            }
            3 => {
                // mvs4: {X1 + X2 - X3, X1, X2}
                if r[1] >= 0 && r[1] == r[2] && r[1] == r[3] {
                    let c0 = [m[1][0] + m[2][0] - m[3][0], m[1][1] + m[2][1] - m[3][1]];
                    Some((3, r[1], [shift_clip(c0), shift_clip(m[1]), shift_clip(m[2])]))
                } else {
                    None
                }
            }
            4 => {
                // mvs5: {X0, X1}
                if r[0] >= 0 && r[0] == r[1] {
                    Some((2, r[0], [shift_clip(m[0]), shift_clip(m[1]), [0, 0]]))
                } else {
                    None
                }
            }
            _ => {
                // mvs6: {X0, MVX2_1}
                if has_x2_1[list] {
                    Some((2, r[0], [shift_clip(m[0]), shift_clip(mv_x2_1[list]), [0, 0]]))
                } else {
                    None
                }
            }
        }
    };

    for k in 0..6 {
        if count >= 5 {
            break;
        }
        let l0 = build_list_mvs(k, 0);
        let l1 = if is_b { build_list_mvs(k, 1) } else { None };
        let cand = match (l0, l1) {
            (Some((ncp, r0, cp0)), None) => AffineCand {
                num_cp: ncp,
                inter_dir: InterDir::L0,
                ref_idx: [r0, -1],
                cpmv: [cp0, [[0; 2]; 3]],
                bgc_flag: 0,
                bgc_idx: 0,
            },
            (None, Some((ncp, r1, cp1))) => AffineCand {
                num_cp: ncp,
                inter_dir: InterDir::L1,
                ref_idx: [-1, r1],
                cpmv: [[[0; 2]; 3], cp1],
                bgc_flag: 0,
                bgc_idx: 0,
            },
            (Some((ncp, r0, cp0)), Some((_, r1, cp1))) => {
                /* Sec 9.5.7.8.7.3 Step 6f: mvs4 inherits BGC from X1; mvs1..3,5..6 from X0 */
                let src_scu = if k == 3 { x1_scu } else { x0_scu };
                let (bf, bi) = match src_scu {
                    Some(s) => {
                        let hh = pic.scu_hot[s];
                        (hh.bgc_flag(), hh.bgc_idx())
                    }
                    None => (0, 0),
                };
                AffineCand {
                    num_cp: ncp,
                    inter_dir: InterDir::Bi,
                    ref_idx: [r0, r1],
                    cpmv: [cp0, cp1],
                    bgc_flag: bf,
                    bgc_idx: bi,
                }
            }
            (None, None) => continue,
        };
        cands[count] = cand;
        count += 1;
    }

    /* Step 6g: Zero 4-parameter L0 ref 0 fallback for any remaining slots */
    while count < 5 {
        cands[count] = AffineCand {
            num_cp: 2,
            inter_dir: InterDir::L0,
            ref_idx: [0, -1],
            cpmv: [[[0; 2]; 3]; 2],
            bgc_flag: 0,
            bgc_idx: 0,
        };
        count += 1;
    }

    cands
}

/// Section 9.5.7.10.2 d): Store per-4x4 Affine motion (`Rounding(mvE, 2)`), `affine_flag`
/// (`1` = 4-param, `2` = 6-param), and lazy cold `scu_affine_pos`.
pub fn store_cu_motion_affine(
    pic: &mut Avs3Pic,
    cu: &CuInfo,
    num_cp: u8,
    sub_size: usize,
    mv_l0: &[[i32; 2]],
    mv_l1: &[[i32; 2]],
) {
    let sx0 = cu.x >> 2;
    let sy0 = cu.y >> 2;
    let sw = cu.w >> 2;
    let sh = cu.h >> 2;
    let scu_w = pic.scu_w;
    let pos_xy = (cu.x as u16, cu.y as u16);
    let aff_flag = if num_cp == 3 { 2u8 } else { 1u8 };
    let sb = if cu.inter_dir == InterDir::Bi { 8 } else { sub_size };
    let sb_shift = if sb == 8 { 1usize } else { 0usize };
    let sb_cols = cu.w / sb;
    let pm = cu.pred_mode as u8;

    let r0 = if cu.inter_dir == InterDir::L1 { -1 } else { cu.ref_idx[0] };
    let r1 = if cu.inter_dir == InterDir::L0 { -1 } else { cu.ref_idx[1] };
    let (bf, bi) = if cu.inter_dir == InterDir::Bi && cu.bgc_flag != 0 {
        (1u8, cu.bgc_idx & 1)
    } else {
        (0u8, 0u8)
    };

    for dy in 0..sh {
        let row = (sy0 + dy) * scu_w + sx0;
        let sby = dy >> sb_shift;
        for dx in 0..sw {
            let sbx = dx >> sb_shift;
            let sb_idx = sby * sb_cols + sbx;

            let m0 = if r0 >= 0 {
                let m = mv_l0[sb_idx];
                Mv::new(
                    clip3(-32768, 32767, rounding_shift(m[0], 2)) as i16,
                    clip3(-32768, 32767, rounding_shift(m[1], 2)) as i16,
                )
            } else {
                Mv::ZERO
            };
            let m1 = if r1 >= 0 {
                let m = mv_l1[sb_idx];
                Mv::new(
                    clip3(-32768, 32767, rounding_shift(m[0], 2)) as i16,
                    clip3(-32768, 32767, rounding_shift(m[1], 2)) as i16,
                )
            } else {
                Mv::ZERO
            };

            let h = &mut pic.scu_hot[row + dx];
            h.mv = [m0, m1];
            h.ref_idx = [r0, r1];
            h.set_pred_mode(pm);
            h.set_bgc(bf, bi);
            h.set_size_aff(cu.w, cu.h, aff_flag);
        }
    }
    let aff_pos = pic.ensure_scu_affine_pos();
    for dy in 0..sh {
        let row = (sy0 + dy) * scu_w + sx0;
        aff_pos[row..row + sw].fill(pos_xy);
    }
    if !pic.scu_bv.is_empty() {
        for dy in 0..sh {
            let row = (sy0 + dy) * scu_w + sx0;
            pic.scu_bv[row..row + sw].fill(Mv::ZERO);
        }
    }
}

/* =========================================================================
 * OBMC Neighbor Uni-Directional Motion Derivation (T/AI 109.2-2021 Sec 9.5.7.11)
 * ========================================================================= */

/// Single-direction neighbor motion derived per T/AI 109.2-2021 Section 9.5.7.11 for OBMC.
/// `valid == false` represents `'PRED_I'` (unavailable, intra, or IBC neighbor: no blending).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObmcUniMotion {
    pub valid: bool,
    pub dir: InterDir, // InterDir::L0 or InterDir::L1 when valid == true
    pub ref_idx: i8,   // >= 0 when valid == true, -1 otherwise
    pub mv: Mv,
}

impl Default for ObmcUniMotion {
    #[inline]
    fn default() -> Self {
        Self::INVALID
    }
}

impl ObmcUniMotion {
    pub const INVALID: Self = Self {
        valid: false,
        dir: InterDir::L0,
        ref_idx: -1,
        mv: Mv::ZERO,
    };

    #[inline]
    pub const fn l0(ref_idx: i8, mv: Mv) -> Self {
        Self {
            valid: true,
            dir: InterDir::L0,
            ref_idx,
            mv,
        }
    }

    #[inline]
    pub const fn l1(ref_idx: i8, mv: Mv) -> Self {
        Self {
            valid: true,
            dir: InterDir::L1,
            ref_idx,
            mv,
        }
    }
}

#[inline]
fn derive_obmc_single_neighbor(
    pic: &Avs3Pic,
    dpb: &Dpb,
    nx: isize,
    ny: isize,
    patch_id: u16,
) -> ObmcUniMotion {
    let Some(scu) = get_neighbor_scu(pic, nx, ny, patch_id) else {
        return ObmcUniMotion::INVALID;
    };
    let h = pic.scu_hot[scu];
    if !is_inter_mode(h.pred_mode()) {
        return ObmcUniMotion::INVALID;
    }
    let r0 = h.ref_idx[0];
    let r1 = h.ref_idx[1];
    if r0 >= 0 && r1 < 0 {
        return ObmcUniMotion::l0(r0, h.mv[0]);
    }
    if r0 < 0 && r1 >= 0 {
        return ObmcUniMotion::l1(r1, h.mv[1]);
    }
    if r0 < 0 || r1 < 0 {
        return ObmcUniMotion::INVALID;
    }

    /* Step 1c / 2c (pp.271-272): Neighbor is PRED_List01 -> collapse to uni-pred
     * by closer temporal distance, tie-breaking on picture QP when both refs have
     * CuDeltaQpFlag == 0 (else L0). */
    let rp0 = dpb.ref_pic(0, r0 as usize);
    let rp1 = dpb.ref_pic(1, r1 as usize);
    let dist0 = rp0.map_or(i32::MAX, |p| (pic.poi - p.poi).abs());
    let dist1 = rp1.map_or(i32::MAX, |p| (pic.poi - p.poi).abs());
    if dist0 < dist1 {
        ObmcUniMotion::l0(r0, h.mv[0])
    } else if dist1 < dist0 {
        ObmcUniMotion::l1(r1, h.mv[1])
    } else if let (Some(p0), Some(p1)) = (rp0, rp1) {
        if p0.cu_delta_qp_flag == 0 && p1.cu_delta_qp_flag == 0 && p1.qp < p0.qp {
            ObmcUniMotion::l1(r1, h.mv[1])
        } else {
            ObmcUniMotion::l0(r0, h.mv[0])
        }
    } else {
        ObmcUniMotion::l0(r0, h.mv[0])
    }
}

/// Section 9.5.7.11: Derive top (`0..w/4`) and left (`0..h/4`) 4x4 uni-directional
/// neighbor motion arrays (`MotionInfoTop`, `MotionInfoLeft`) for OBMC blending.
#[allow(clippy::too_many_arguments)]
pub fn derive_obmc_neighbor_motions(
    pic: &Avs3Pic,
    dpb: &Dpb,
    x_cb: usize,
    y_cb: usize,
    w: usize,
    h: usize,
    patch_id: u16,
    top_out: &mut [ObmcUniMotion],
    left_out: &mut [ObmcUniMotion],
) {
    let m = (w >> 2).min(top_out.len());
    let n = (h >> 2).min(left_out.len());
    let x0 = x_cb as isize;
    let y0 = y_cb as isize;

    for (xi, slot) in top_out.iter_mut().enumerate().take(m) {
        *slot = derive_obmc_single_neighbor(pic, dpb, x0 + ((xi << 2) as isize), y0 - 1, patch_id);
    }
    for (yi, slot) in left_out.iter_mut().enumerate().take(n) {
        *slot = derive_obmc_single_neighbor(pic, dpb, x0 - 1, y0 + ((yi << 2) as isize), patch_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dpb::{
        dpb_build_rpl_ldp, dpb_init, dpb_insert_pic, dpb_take_free_slot, dpb_update_before_pic,
    };
    use crate::hls::{pic_hdr_init, sqh_init};
    use crate::types::Avs3Cfg;

    #[test]
    fn test_hmvp_unified2_and_sbtmvp() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.num_hmvp_cand = 4;
        cfg.low_delay = true;
        let sqh = sqh_init(&cfg).unwrap();
        assert_eq!(sqh.sbtmvp_enable_flag, 1);

        let mut dpb = dpb_init(4);
        let ph0 = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 32);
        dpb_update_before_pic(&mut dpb, &ph0);
        let (s0, p0) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        dpb_insert_pic(&mut dpb, s0, p0, &ph0);

        let mut ph1 = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 1, 32);
        ph1.rpl[0] = dpb_build_rpl_ldp(&dpb, 1, 1, 1);
        ph1.num_ref_active[0] = 1;
        dpb_update_before_pic(&mut dpb, &ph1);
        let (_s1, mut cur) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        cur.poi = 1;

        let mut hmvp = HmvpTable::new(4);
        hmvp.update(InterDir::L0, [Mv::new(12, -8), Mv::ZERO], [0, -1]);
        hmvp.update(InterDir::L0, [Mv::ZERO, Mv::ZERO], [0, -1]);
        assert_eq!(hmvp.cnt, 2);

        let mut cands = [MotionCand::default(); 8];
        let n = derive_skip_direct_cands(&sqh, &ph1, &cur, &dpb, &hmvp, 0, 0, 16, 16, 0, &mut cands);
        assert_eq!(n, 6);
        assert!(cands[0].is_sbtmvp);
        assert_eq!(cands[1].mv[0], Mv::ZERO);
        assert_eq!(cands[2].mv[0], Mv::new(12, -8));
    }

    #[test]
    fn test_amvr_rounding_and_umve_derivation() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.low_delay = false;
        cfg.amvr_enable = true;
        cfg.umve_enable = true;
        let sqh = sqh_init(&cfg).unwrap();

        let mut dpb = dpb_init(6);
        /* Insert past POI=0 and future POI=4 so B-frame POI=1 has d0=+2, d1=-6 */
        let ph0 = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 32);
        dpb_update_before_pic(&mut dpb, &ph0);
        let (s0, p0) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        dpb_insert_pic(&mut dpb, s0, p0, &ph0);

        let mut ph4 = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 4, 32);
        ph4.rpl[0] = dpb_build_rpl_ldp(&dpb, 1, 4, 1);
        ph4.num_ref_active[0] = 1;
        dpb_update_before_pic(&mut dpb, &ph4);
        let (s4, p4) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        dpb_insert_pic(&mut dpb, s4, p4, &ph4);

        let mut ph1 = pic_hdr_init(&sqh, &cfg, PicType::B, 2, 1, 32);
        ph1.rpl[0].num_ref_pic = 1;
        ph1.rpl[0].delta_doi[0] = 2; // DOI 0 (POI 0)
        ph1.rpl[1].num_ref_pic = 1;
        ph1.rpl[1].delta_doi[0] = 1; // DOI 1 (POI 4)
        ph1.num_ref_active = [1, 1];
        dpb_update_before_pic(&mut dpb, &ph1);
        let (_s1, mut cur) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        cur.poi = 1;

        /* Test UMVE Step 1f (no spatial neighbors -> mv_idx=1 is Zero L0, NOT Bi!) */
        let bases_empty = derive_umve_bases(&sqh, &ph1, &cur, &dpb, 16, 16, 16, 16, 0);
        assert_eq!(bases_empty[1].inter_dir, InterDir::L0);
        assert_eq!(bases_empty[1].ref_idx, [0, -1]);
        assert_eq!(bases_empty[1].mv[0], Mv::ZERO);

        /* Mark left neighbor A=(15,16) as Inter L0 with mv=(-6, 10) and test AMVR negative rounding */
        let scu_a = cur.scu_idx(15, 16);
        cur.scu_hot[scu_a].set_coded(true);
        cur.scu_hot[scu_a].patch_id = 0;
        cur.scu_hot[scu_a].set_pred_mode(PredMode::Inter as u8);
        cur.scu_hot[scu_a].ref_idx = [0, -1];
        cur.scu_hot[scu_a].mv[0] = Mv::new(-6, 10);

        /* amvr_idx=2 (1-pel): rounding_shift(-6, 2)=-2 -> -8; rounding_shift(10, 2)=3 -> 12 */
        let mvp_a2 = derive_mvp_with_amvr(&cur, &dpb, 16, 16, 16, 16, 0, 0, 0, 2);
        assert_eq!(mvp_a2, Mv::new(-8, 12));
        /* amvr_idx=3 (2-pel): rounding_shift(-6, 3)=-1 -> -8; rounding_shift(10, 3)=1 -> 8 */
        let mvp_a3 = derive_mvp_with_amvr(&cur, &dpb, 16, 16, 16, 16, 0, 0, 0, 3);
        assert_eq!(mvp_a3, Mv::new(-8, 8));

        /* Mark F=(15,31) as IBC (must be IGNORED as non-inter) and G=(31,15) as Bi */
        let scu_f = cur.scu_idx(15, 31);
        cur.scu_hot[scu_f].set_coded(true);
        cur.scu_hot[scu_f].patch_id = 0;
        cur.scu_hot[scu_f].set_pred_mode(PredMode::Ibc as u8);
        cur.scu_hot[scu_f].ref_idx = [-1, -1];

        let scu_g = cur.scu_idx(31, 15);
        cur.scu_hot[scu_g].set_coded(true);
        cur.scu_hot[scu_g].patch_id = 0;
        cur.scu_hot[scu_g].set_pred_mode(PredMode::Inter as u8);
        cur.scu_hot[scu_g].ref_idx = [0, 0];
        cur.scu_hot[scu_g].mv = [Mv::new(4, 0), Mv::new(-12, 0)];

        /* UMVE bases: F ignored (IBC), G is avail[0] (Bi), A is avail[1] (L0, different from F=None) */
        let bases = derive_umve_bases(&sqh, &ph1, &cur, &dpb, 16, 16, 16, 16, 0);
        assert_eq!(bases[0].inter_dir, InterDir::Bi);
        assert_eq!(bases[1].inter_dir, InterDir::L0);
        assert_eq!(bases[1].mv[0], Mv::new(-6, 10));

        /* Bi-pred UMVE offset scaling: d0=+2, d1=-6 -> |d1|>=|d0|, off1 = +16 (step 4),
         * sign(d0*d1) = -1, |16384/(-6)*2| = 5460, (5460*16 + 8192) >> 14 = 5 -> off0 = -5 */
        let c_bi = apply_umve_offset(&bases[0], &cur, &dpb, 4, 0);
        assert_eq!(c_bi.mv[1], Mv::new(-12 + 16, 0));
        assert_eq!(c_bi.mv[0], Mv::new(4 - 5, 0));
        /* dir=1 (-x) flips both signs */
        let c_bi_neg = apply_umve_offset(&bases[0], &cur, &dpb, 4, 1);
        assert_eq!(c_bi_neg.mv[1], Mv::new(-12 - 16, 0));
        assert_eq!(c_bi_neg.mv[0], Mv::new(4 + 5, 0));
    }

    #[test]
    fn test_awp_cand_list_perturbation_and_table99() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.low_delay = false;
        cfg.awp_enable = true;
        let sqh = sqh_init(&cfg).unwrap();

        let mut dpb = dpb_init(6);
        let ph0 = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 32);
        dpb_update_before_pic(&mut dpb, &ph0);
        let (s0, p0) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        dpb_insert_pic(&mut dpb, s0, p0, &ph0);

        let mut ph4 = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 4, 32);
        ph4.rpl[0] = dpb_build_rpl_ldp(&dpb, 1, 4, 1);
        ph4.num_ref_active[0] = 1;
        dpb_update_before_pic(&mut dpb, &ph4);
        let (s4, p4) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        dpb_insert_pic(&mut dpb, s4, p4, &ph4);

        let mut ph1 = pic_hdr_init(&sqh, &cfg, PicType::B, 2, 1, 32);
        ph1.rpl[0].num_ref_pic = 1;
        ph1.rpl[0].delta_doi[0] = 2; // DOI 0 (POI 0)
        ph1.rpl[1].num_ref_pic = 1;
        ph1.rpl[1].delta_doi[0] = 1; // DOI 1 (POI 4)
        ph1.num_ref_active = [1, 1];
        dpb_update_before_pic(&mut dpb, &ph1);
        let (_s1, mut cur) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        cur.poi = 1;

        let pht = Avs3PatchHdr {
            patch_idx: 0,
            lcu_x: 0,
            lcu_y: 0,
            lcu_w: 1,
            lcu_h: 1,
            fixed_patch_qp_flag: 1,
            patch_qp: 32,
            patch_sao_enable_flag: [0; 3],
        };

        /* Empty spatial neighbors -> T is Bi(0,0) -> order 0 (even) -> L0(0,0); Step 3 fills +8x,+8y,-8x,-8y */
        let cands = derive_awp_cand_list(&sqh, &ph1, &pht, &cur, &dpb, 16, 16, 16, 16, 0);
        assert_eq!(cands[0], AwpMotion::l0(0, Mv::new(0, 0)));
        assert_eq!(cands[1], AwpMotion::l0(0, Mv::new(8, 0)));
        assert_eq!(cands[2], AwpMotion::l0(0, Mv::new(0, 8)));
        assert_eq!(cands[3], AwpMotion::l0(0, Mv::new(-8, 0)));
        assert_eq!(cands[4], AwpMotion::l0(0, Mv::new(0, -8)));

        /* Add Bi neighbor F -> order 1 (odd) -> becomes L1! */
        let scu_f = cur.scu_idx(15, 31);
        cur.scu_hot[scu_f].set_coded(true);
        cur.scu_hot[scu_f].patch_id = 0;
        cur.scu_hot[scu_f].set_pred_mode(PredMode::Inter as u8);
        cur.scu_hot[scu_f].ref_idx = [0, 0];
        cur.scu_hot[scu_f].mv = [Mv::new(20, -4), Mv::new(-16, 12)];

        let cands2 = derive_awp_cand_list(&sqh, &ph1, &pht, &cur, &dpb, 16, 16, 16, 16, 0);
        assert_eq!(cands2[0].dir, InterDir::L0);
        assert_eq!(cands2[1], AwpMotion::l1(0, Mv::new(-16, 12)));

        /* Add Bi neighbor B=(16,15) and A=(15,16) while G and C are absent:
         * A is at fixed index 4 (even -> L0) and B is at fixed index 5 (odd -> L1)! */
        let scu_a = cur.scu_idx(15, 16);
        cur.scu_hot[scu_a].set_coded(true);
        cur.scu_hot[scu_a].patch_id = 0;
        cur.scu_hot[scu_a].set_pred_mode(PredMode::Inter as u8);
        cur.scu_hot[scu_a].ref_idx = [0, 0];
        cur.scu_hot[scu_a].mv = [Mv::new(10, -6), Mv::new(-22, 8)];
        let scu_b = cur.scu_idx(16, 15);
        cur.scu_hot[scu_b].set_coded(true);
        cur.scu_hot[scu_b].patch_id = 0;
        cur.scu_hot[scu_b].set_pred_mode(PredMode::Inter as u8);
        cur.scu_hot[scu_b].ref_idx = [0, 0];
        cur.scu_hot[scu_b].mv = [Mv::new(30, 10), Mv::new(-40, 16)];
        let cands3 = derive_awp_cand_list(&sqh, &ph1, &pht, &cur, &dpb, 16, 16, 16, 16, 0);
        assert_eq!(cands3[2], AwpMotion::l0(0, Mv::new(10, -6)));
        assert_eq!(cands3[3], AwpMotion::l1(0, Mv::new(-40, 16)));

        /* resolve_awp_pair maps Awp0 = cands[cand1], Awp1 = cands[cand0] */
        let (m0, m1) = resolve_awp_pair(&cands2, [0, 1]);
        assert_eq!(m0, cands2[1]);
        assert_eq!(m1, cands2[0]);

        /* Verify P-pic effective index & Table 99 storage writes both halves */
        let eff_p = awp_effective_index(PicType::P, 16, 16, 0);
        assert_eq!(eff_p % 2, 0);
        let mut cu = CuInfo::default();
        cu.x = 16;
        cu.y = 16;
        cu.w = 16;
        cu.h = 16;
        cu.pred_mode = PredMode::Skip;
        cu.awp_flag = true;
        store_cu_motion_awp(&mut cur, &cu, 24, m0, m1);
        let mut cnt0 = 0usize;
        let mut cnt1 = 0usize;
        for dy in 0..4 {
            for dx in 0..4 {
                let s = cur.scu_idx(16 + dx * 4, 16 + dy * 4);
                assert_eq!(cur.scu_hot[s].affine_flag(), 0);
                if cur.scu_hot[s].ref_idx[1] >= 0 {
                    cnt0 += 1;
                } else {
                    cnt1 += 1;
                }
            }
        }
        assert!(cnt0 > 0 && cnt1 > 0, "AWP mode 24 must partition 16x16 into both regions");
    }

    #[test]
    fn test_affine_mvp_subblock_memaccess_and_merge() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 256;
        cfg.low_delay = true;
        cfg.affine_enable = true;
        let sqh = sqh_init(&cfg).unwrap();

        let mut dpb = dpb_init(4);
        let ph0 = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 32);
        dpb_update_before_pic(&mut dpb, &ph0);
        let (s0, p0) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        dpb_insert_pic(&mut dpb, s0, p0, &ph0);

        let mut ph1 = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 1, 32);
        ph1.rpl[0] = dpb_build_rpl_ldp(&dpb, 1, 1, 1);
        ph1.num_ref_active[0] = 1;
        dpb_update_before_pic(&mut dpb, &ph1);
        let (_s1, mut cur) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        cur.poi = 1;

        /* MemoryAccess: translation passes, huge zoom fails */
        assert!(check_affine_memory_access(32, 32, 2, &[[16, 16], [16, 16], [0, 0]]));
        assert!(check_affine_memory_access(32, 32, 2, &[[0, 0], [32, 0], [0, 0]]));
        assert!(!check_affine_memory_access(32, 32, 2, &[[0, 0], [2048, 0], [0, 0]]));

        /* 4-param & 6-param subblock MV derivation (corner overrides A, B, and C for 6-param) */
        let mut sb_mvs = [[0i32; 2]; 16];
        let n = derive_affine_subblock_mvs(16, 16, 4, 2, &[[16, 0], [32, 16], [0, 0]], &mut sb_mvs);
        assert_eq!(n, 16);
        assert_eq!(sb_mvs[0], [16, 0]);  // Corner A (0,0)
        assert_eq!(sb_mvs[3], [32, 16]); // Corner B (w,0)

        let mut sb6 = [[0i32; 2]; 16];
        derive_affine_subblock_mvs(16, 16, 4, 3, &[[16, 0], [32, 0], [16, 48]], &mut sb6);
        assert_eq!(sb6[0], [16, 0]);   // A
        assert_eq!(sb6[3], [32, 0]);   // B
        assert_eq!(sb6[12], [16, 48]); // C (6-param exact override!)

        /* Store a 6-param affine CU at (0, 112, 16, 16) right above LCU boundary y=128 */
        let mut nb_cu = CuInfo::default();
        nb_cu.x = 0;
        nb_cu.y = 112;
        nb_cu.w = 16;
        nb_cu.h = 16;
        nb_cu.pred_mode = PredMode::Inter;
        nb_cu.inter_dir = InterDir::L0;
        nb_cu.ref_idx = [0, -1];
        nb_cu.affine_flag = true;
        for dy in 0..4 {
            for dx in 0..4 {
                let s = cur.scu_idx(dx * 4, 112 + dy * 4);
                cur.scu_hot[s].set_coded(true);
                cur.scu_hot[s].patch_id = 0;
            }
        }
        store_cu_motion_affine(&mut cur, &nb_cu, 3, 4, &sb6, &[]);
        let s_nb = cur.scu_idx(0, 112);
        assert_eq!(cur.scu_hot[s_nb].affine_flag(), 2);
        assert_eq!(cur.scu_affine_pos_size(s_nb), (0, 112, 16, 16));
        assert_eq!(cur.scu_hot[s_nb].mv[0], Mv::new(4, 0));

        /* Inherit at (0, 128, 16, 16): y % 128 == 0 && yn + hn == 128 -> isBoundy=1 -> 4-param! */
        let merge_cands = derive_affine_merge_cands(&sqh, &ph1, &cur, &dpb, 0, 128, 16, 16, 0);
        assert_eq!(merge_cands[0].num_cp, 2, "LCU top-row boundary inheritance must downgrade 6-param to 4-param");
        assert_eq!(merge_cands[0].inter_dir, InterDir::L0);
        assert_eq!(merge_cands[0].ref_idx[0], 0);

        /* Inherit at (16, 112, 16, 16): same LCU row, left neighbor F/A is same 6-param CU -> inherited once as 6-param */
        let merge_same_lcu = derive_affine_merge_cands(&sqh, &ph1, &cur, &dpb, 16, 112, 16, 16, 0);
        assert_eq!(merge_same_lcu[0].num_cp, 3);
        assert_eq!(merge_same_lcu[1].num_cp, 2); // Constructed or fallback, NOT duplicate of same CU!

        /* Inter AMVP Affine MVP rounding for amvr_idx 0 (1/4), 1 (1-pel), 2 (1/16) */
        let mvp_0 = derive_affine_mvp(&cur, &dpb, 16, 112, 16, 16, 0, 0, 0, 0);
        let mvp_1 = derive_affine_mvp(&cur, &dpb, 16, 112, 16, 16, 0, 0, 0, 1);
        let mvp_2 = derive_affine_mvp(&cur, &dpb, 16, 112, 16, 16, 0, 0, 0, 2);
        // Neighbor A=(15,112) is corner B of nb_cu: mv=(32/4=8, 0) -> 1/16-pel = (32, 0)
        assert_eq!(mvp_0[0], [32, 0]);
        assert_eq!(mvp_1[0], [32, 0]);
        assert_eq!(mvp_2[0], [32, 0]);
    }

    #[test]
    fn test_m8_bgc_propagation_and_storage() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.low_delay = false;
        cfg.num_hmvp_cand = 4;
        cfg.umve_enable = true;
        cfg.affine_enable = true;
        cfg.bgc_enable = true;
        let sqh = sqh_init(&cfg).unwrap();

        let mut dpb = dpb_init(6);
        let ph0 = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 32);
        dpb_update_before_pic(&mut dpb, &ph0);
        let (s0, p0) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        dpb_insert_pic(&mut dpb, s0, p0, &ph0);

        let mut ph4 = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 4, 32);
        ph4.rpl[0] = dpb_build_rpl_ldp(&dpb, 1, 4, 1);
        ph4.num_ref_active[0] = 1;
        dpb_update_before_pic(&mut dpb, &ph4);
        let (s4, p4) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        dpb_insert_pic(&mut dpb, s4, p4, &ph4);

        let mut ph2 = pic_hdr_init(&sqh, &cfg, PicType::B, 2, 2, 32);
        ph2.rpl[0].num_ref_pic = 1;
        ph2.rpl[0].delta_doi[0] = 2; // DOI 0 (POI 0)
        ph2.rpl[1].num_ref_pic = 1;
        ph2.rpl[1].delta_doi[0] = 1; // DOI 1 (POI 4)
        ph2.num_ref_active = [1, 1];
        dpb_update_before_pic(&mut dpb, &ph2);
        let (_s2, mut cur) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        cur.poi = 2;

        /* 1. Store a Bi Inter CU at (0, 16, 16, 16) with bgc=(1, 1) */
        let mut bi_cu = CuInfo::default();
        bi_cu.x = 0;
        bi_cu.y = 16;
        bi_cu.w = 16;
        bi_cu.h = 16;
        bi_cu.pred_mode = PredMode::Inter;
        bi_cu.inter_dir = InterDir::Bi;
        bi_cu.ref_idx = [0, 0];
        bi_cu.mv = [Mv::new(8, -4), Mv::new(-8, 4)];
        bi_cu.bgc_flag = 1;
        bi_cu.bgc_idx = 1;
        for dy in 0..4 {
            for dx in 0..4 {
                let s = cur.scu_idx(dx * 4, 16 + dy * 4);
                cur.scu_hot[s].set_coded(true);
                cur.scu_hot[s].patch_id = 0;
            }
        }
        store_cu_motion(&mut cur, &bi_cu);
        assert_eq!(cur.scu_hot[cur.scu_idx(12, 16)].bgc_flag(), 1);
        assert_eq!(cur.scu_hot[cur.scu_idx(12, 16)].bgc_idx(), 1);

        /* 2. Spatial B_List01 & UMVE at (16, 16, 16, 16) inherit bgc=(1, 1) from left neighbor F=(15, 31) */
        let mut hmvp = HmvpTable::new(4);
        hmvp.update_with_bgc(InterDir::Bi, [Mv::new(16, 0), Mv::new(-16, 0)], [0, 0], 1, 0);
        // Same motion with updated BGC must dedup in-place (Sec 9.5.7.2/9) and carry newer BGC (1, 1)
        hmvp.update_with_bgc(InterDir::Bi, [Mv::new(16, 0), Mv::new(-16, 0)], [0, 0], 1, 1);
        assert_eq!(hmvp.cnt, 1);
        assert_eq!((hmvp.bgc_flag[0], hmvp.bgc_idx[0]), (1, 1));

        let mut cands = [MotionCand::default(); 8];
        let _ = derive_skip_direct_cands(&sqh, &ph2, &cur, &dpb, &hmvp, 16, 16, 16, 16, 0, &mut cands);
        assert_eq!((cands[0].bgc_flag, cands[0].bgc_idx), (0, 0)); // SbTMVP clears BGC
        assert_eq!((cands[1].bgc_flag, cands[1].bgc_idx), (1, 1)); // Spatial B_List01 inherits (1, 1)
        assert_eq!((cands[2].bgc_flag, cands[2].bgc_idx), (0, 0)); // Spatial L1 clears BGC
        assert_eq!((cands[3].bgc_flag, cands[3].bgc_idx), (0, 0)); // Spatial L0 clears BGC
        assert_eq!((cands[4].bgc_flag, cands[4].bgc_idx), (1, 1)); // HMVP inherits (1, 1)

        let umve_bases = derive_umve_bases(&sqh, &ph2, &cur, &dpb, 16, 16, 16, 16, 0);
        assert_eq!((umve_bases[0].bgc_flag, umve_bases[0].bgc_idx), (1, 1));
        assert_eq!((umve_bases[1].bgc_flag, umve_bases[1].bgc_idx), (0, 0)); // TMVP fallback clears BGC
        let umve_c = apply_umve_offset(&umve_bases[0], &cur, &dpb, 0, 0);
        assert_eq!((umve_c.bgc_flag, umve_c.bgc_idx), (1, 1));

        /* 3. Constructed Bi Affine merge mvs5 at (16, 16, 16, 16) inherits BGC from X0=A=(15, 16) */
        let scu_g = cur.scu_idx(31, 15);
        cur.scu_hot[scu_g].set_coded(true);
        cur.scu_hot[scu_g].patch_id = 0;
        cur.scu_hot[scu_g].set_pred_mode(PredMode::Inter as u8);
        cur.scu_hot[scu_g].ref_idx = [0, 0];
        cur.scu_hot[scu_g].mv = [Mv::new(12, -4), Mv::new(-12, 4)];
        cur.scu_hot[scu_g].set_bgc(0, 0);
        let aff_cands = derive_affine_merge_cands(&sqh, &ph2, &cur, &dpb, 16, 16, 16, 16, 0);
        assert_eq!(aff_cands[0].inter_dir, InterDir::Bi);
        assert_eq!((aff_cands[0].bgc_flag, aff_cands[0].bgc_idx), (1, 1));

        /* 4. Store an Inherited Bi Affine CU with bgc=(1, 0) and verify spatial inheritance */
        let mut aff_cu = CuInfo::default();
        aff_cu.x = 16;
        aff_cu.y = 0;
        aff_cu.w = 16;
        aff_cu.h = 16;
        aff_cu.pred_mode = PredMode::Inter;
        aff_cu.inter_dir = InterDir::Bi;
        aff_cu.ref_idx = [0, 0];
        aff_cu.affine_flag = true;
        aff_cu.bgc_flag = 1;
        aff_cu.bgc_idx = 0;
        for dy in 0..4 {
            for dx in 0..4 {
                let s = cur.scu_idx(16 + dx * 4, dy * 4);
                cur.scu_hot[s].set_coded(true);
                cur.scu_hot[s].patch_id = 0;
            }
        }
        let sb4 = [[16i32, 0]; 4];
        store_cu_motion_affine(&mut cur, &aff_cu, 2, 8, &sb4, &sb4);
        let h_aff = cur.scu_hot[cur.scu_idx(16, 0)];
        assert_eq!((h_aff.bgc_flag(), h_aff.bgc_idx()), (1, 0));
        let aff_inh = derive_affine_merge_cands(&sqh, &ph2, &cur, &dpb, 16, 16, 16, 16, 0);
        assert_eq!(aff_inh[0].inter_dir, InterDir::Bi);
        assert_eq!((aff_inh[0].bgc_flag, aff_inh[0].bgc_idx), (1, 0));
    }

    #[test]
    fn test_m8_wave2_obmc_neighbor_derivation() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.low_delay = false;
        cfg.obmc_enable = true;
        let sqh = sqh_init(&cfg).unwrap();

        let mut dpb = dpb_init(6);
        /* Ref POI=0 (QP=28, cudqp=0) */
        let ph0 = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 28);
        dpb_update_before_pic(&mut dpb, &ph0);
        let (s0, mut p0) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        p0.qp = 28;
        p0.cu_delta_qp_flag = 0;
        dpb_insert_pic(&mut dpb, s0, p0, &ph0);

        /* Ref POI=4 (QP=24 < 28, cudqp=0) */
        let mut ph4 = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 4, 24);
        ph4.rpl[0] = dpb_build_rpl_ldp(&dpb, 1, 4, 1);
        ph4.num_ref_active[0] = 1;
        dpb_update_before_pic(&mut dpb, &ph4);
        let (s4, mut p4) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        p4.qp = 24;
        p4.cu_delta_qp_flag = 0;
        dpb_insert_pic(&mut dpb, s4, p4, &ph4);

        /* Current B-pic at POI=2: equal dist to POI=0 (L0) and POI=4 (L1), QP1=24 < QP0=28 -> L1 wins tie! */
        let mut ph2 = pic_hdr_init(&sqh, &cfg, PicType::B, 2, 2, 30);
        ph2.rpl[0].num_ref_pic = 1;
        ph2.rpl[0].delta_doi[0] = 2; // DOI 0 (POI 0)
        ph2.rpl[1].num_ref_pic = 1;
        ph2.rpl[1].delta_doi[0] = 1; // DOI 1 (POI 4)
        ph2.num_ref_active = [1, 1];
        dpb_update_before_pic(&mut dpb, &ph2);
        let (_s2, mut cur) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
        cur.poi = 2;

        /* Top row at (16..32, 12): [0]=Intra, [1]=L0, [2]=L1, [3]=Bi(equal dist, QP1<QP0 -> L1!) */
        let s_t0 = cur.scu_idx(16, 12);
        cur.scu_hot[s_t0].set_coded(true);
        cur.scu_hot[s_t0].patch_id = 0;
        cur.scu_hot[s_t0].set_pred_mode(PredMode::Intra as u8);

        let s_t1 = cur.scu_idx(20, 12);
        cur.scu_hot[s_t1].set_coded(true);
        cur.scu_hot[s_t1].patch_id = 0;
        cur.scu_hot[s_t1].set_pred_mode(PredMode::Inter as u8);
        cur.scu_hot[s_t1].ref_idx = [0, -1];
        cur.scu_hot[s_t1].mv[0] = Mv::new(8, -4);

        let s_t2 = cur.scu_idx(24, 12);
        cur.scu_hot[s_t2].set_coded(true);
        cur.scu_hot[s_t2].patch_id = 0;
        cur.scu_hot[s_t2].set_pred_mode(PredMode::Skip as u8);
        cur.scu_hot[s_t2].ref_idx = [-1, 0];
        cur.scu_hot[s_t2].mv[1] = Mv::new(-6, 12);

        let s_t3 = cur.scu_idx(28, 12);
        cur.scu_hot[s_t3].set_coded(true);
        cur.scu_hot[s_t3].patch_id = 0;
        cur.scu_hot[s_t3].set_pred_mode(PredMode::Direct as u8);
        cur.scu_hot[s_t3].ref_idx = [0, 0];
        cur.scu_hot[s_t3].mv = [Mv::new(10, 2), Mv::new(-10, -2)];

        /* Left col at (12, 16..32): [0]=other patch (unavailable), [1]=Bi -> L1 tie-break */
        let s_l0 = cur.scu_idx(12, 16);
        cur.scu_hot[s_l0].set_coded(true);
        cur.scu_hot[s_l0].patch_id = 1; // different patch!
        cur.scu_hot[s_l0].set_pred_mode(PredMode::Inter as u8);
        cur.scu_hot[s_l0].ref_idx[0] = 0;

        let s_l1 = cur.scu_idx(12, 20);
        cur.scu_hot[s_l1].set_coded(true);
        cur.scu_hot[s_l1].patch_id = 0;
        cur.scu_hot[s_l1].set_pred_mode(PredMode::Inter as u8);
        cur.scu_hot[s_l1].ref_idx = [0, 0];
        cur.scu_hot[s_l1].mv = [Mv::new(4, 4), Mv::new(-4, -4)];

        let mut top = [ObmcUniMotion::INVALID; 4];
        let mut left = [ObmcUniMotion::INVALID; 4];
        derive_obmc_neighbor_motions(&cur, &dpb, 16, 16, 16, 16, 0, &mut top, &mut left);
        assert!(!top[0].valid);
        assert_eq!(top[1], ObmcUniMotion::l0(0, Mv::new(8, -4)));
        assert_eq!(top[2], ObmcUniMotion::l1(0, Mv::new(-6, 12)));
        assert_eq!(top[3], ObmcUniMotion::l1(0, Mv::new(-10, -2))); // equal dist + QP1 < QP0 -> L1!
        assert!(!left[0].valid); // cross-patch unavailable
        assert_eq!(left[1], ObmcUniMotion::l1(0, Mv::new(-4, -4)));
        assert!(!left[2].valid); // uncoded

        /* Shift cur.poi to 1 -> dist0=|1-0|=1 < dist1=|1-4|=3 -> Bi collapses to L0! */
        cur.poi = 1;
        derive_obmc_neighbor_motions(&cur, &dpb, 16, 16, 16, 16, 0, &mut top, &mut left);
        assert_eq!(top[3], ObmcUniMotion::l0(0, Mv::new(10, 2)));
        assert_eq!(left[1], ObmcUniMotion::l0(0, Mv::new(4, 4)));

        /* Equal distance (poi=2) with CuDeltaQpFlag=1 on ref0 -> QP tie-break disabled -> L0 wins! */
        cur.poi = 2;
        if let Some(p0_slot) = dpb
            .slots
            .iter_mut()
            .flatten()
            .find(|p| p.in_use && p.poi == 0)
        {
            p0_slot.cu_delta_qp_flag = 1;
        }
        derive_obmc_neighbor_motions(&cur, &dpb, 16, 16, 16, 16, 0, &mut top, &mut left);
        assert_eq!(top[3], ObmcUniMotion::l0(0, Mv::new(10, 2)));
    }

    #[test]
    fn test_m9_wave1_emvr_mvp_derivation() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.low_delay = false;
        cfg.num_hmvp_cand = 8;
        cfg.amvr_enable = true;
        cfg.emvr_enable = true;
        let sqh = sqh_init(&cfg).unwrap();
        assert_eq!(sqh.emvr_enable_flag, 1);

        /* Populate DPB with 4 reference pictures at POIs 0, 2, 6, 10 (DOIs 0, 1, 2, 3),
         * retaining all prior references in RPL0 so none are evicted. */
        let mut dpb = dpb_init(8);
        let ref_pois = [0i32, 2, 6, 10];
        for (doi, &poi) in ref_pois.iter().enumerate() {
            let ptype = if doi == 0 { PicType::I } else { PicType::P };
            let mut ph_r = pic_hdr_init(&sqh, &cfg, ptype, doi as i32, poi, 32);
            if doi > 0 {
                ph_r.rpl[0] = dpb_build_rpl_ldp(&dpb, doi as i32, poi, 4);
                ph_r.num_ref_active[0] = ph_r.rpl[0].num_ref_pic;
            }
            dpb_update_before_pic(&mut dpb, &ph_r);
            let (slot, pic_r) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
            dpb_insert_pic(&mut dpb, slot, pic_r, &ph_r);
        }

        /* B-picture at DOI=4, POI=3 (delta_doi is differential per Sec 7.2.2.3):
         * RPL0: ref0=DOI 1 (POI 2 -> dist +2), ref1=DOI 0 (POI 0 -> dist +6)
         * RPL1: ref0=DOI 2 (POI 6 -> dist -6), ref1=DOI 3 (POI 10 -> dist -14) */
        let mut ph_b = pic_hdr_init(&sqh, &cfg, PicType::B, 4, 3, 32);
        ph_b.rpl[0].num_ref_pic = 2;
        ph_b.rpl[0].delta_doi[0] = 3;  // 4 - 3 = DOI 1 (POI 2)
        ph_b.rpl[0].delta_doi[1] = 1;  // 1 - 1 = DOI 0 (POI 0)
        ph_b.rpl[1].num_ref_pic = 2;
        ph_b.rpl[1].delta_doi[0] = 2;  // 4 - 2 = DOI 2 (POI 6)
        ph_b.rpl[1].delta_doi[1] = -1; // 2 - (-1) = DOI 3 (POI 10)
        ph_b.num_ref_active = [2, 2];
        dpb_update_before_pic(&mut dpb, &ph_b);
        assert_eq!(dpb.ref_pic(0, 0).unwrap().poi, 2);
        assert_eq!(dpb.ref_pic(0, 1).unwrap().poi, 0);
        assert_eq!(dpb.ref_pic(1, 0).unwrap().poi, 6);
        assert_eq!(dpb.ref_pic(1, 1).unwrap().poi, 10);

        /* P-picture header for empty-HMVP P-frame check */
        let mut ph_p = pic_hdr_init(&sqh, &cfg, PicType::P, 4, 3, 32);
        ph_p.rpl[0] = ph_b.rpl[0];
        ph_p.num_ref_active = [2, 0];

        /* 1. Empty HMVP table (cnt == 0): P and B return zero MV for all amvr_idx 0..=4 */
        let empty = HmvpTable::new(8);
        for amvr in 0..=4u8 {
            assert_eq!(
                derive_emvr_mvp(&ph_p, &dpb, &empty, InterDir::L0, [0, -1], amvr),
                [Mv::ZERO, Mv::ZERO]
            );
            assert_eq!(
                derive_emvr_mvp(&ph_b, &dpb, &empty, InterDir::L0, [0, -1], amvr),
                [Mv::ZERO, Mv::ZERO]
            );
            assert_eq!(
                derive_emvr_mvp(&ph_b, &dpb, &empty, InterDir::L1, [-1, 0], amvr),
                [Mv::ZERO, Mv::ZERO]
            );
            assert_eq!(
                derive_emvr_mvp(&ph_b, &dpb, &empty, InterDir::Bi, [0, 0], amvr),
                [Mv::ZERO, Mv::ZERO]
            );
        }

        /* 2. Table 94 exhaustive 3x3 (hmvp_dir x cur_dir) with cross-sign distance scaling */
        // 2a. hmvp_dir = L0 (ref0 -> dist +2, mv0 = (12, -10))
        let mut h_l0 = HmvpTable::new(8);
        h_l0.update(InterDir::L0, [Mv::new(12, -10), Mv::ZERO], [0, -1]);
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_l0, InterDir::L0, [1, -1], 0),
            [Mv::new(36, -30), Mv::ZERO]
        );
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_l0, InterDir::L1, [-1, 0], 0),
            [Mv::ZERO, Mv::new(-36, 30)]
        );
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_l0, InterDir::Bi, [1, 1], 0),
            [Mv::new(36, -30), Mv::new(-84, 70)]
        );

        // 2b. hmvp_dir = L1 (ref0 -> dist -6, mv1 = (-18, 24))
        let mut h_l1 = HmvpTable::new(8);
        h_l1.update(InterDir::L1, [Mv::ZERO, Mv::new(-18, 24)], [-1, 0]);
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_l1, InterDir::L0, [0, -1], 0),
            [Mv::new(6, -8), Mv::ZERO]
        );
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_l1, InterDir::L1, [-1, 1], 0),
            [Mv::ZERO, Mv::new(-42, 56)]
        );
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_l1, InterDir::Bi, [0, 1], 0),
            [Mv::new(6, -8), Mv::new(-42, 56)]
        );

        // 2c. hmvp_dir = Bi (ref0/ref0 -> dist +2/-6, mv0=(12,-10), mv1=(-18,24))
        let mut h_bi = HmvpTable::new(8);
        h_bi.update(InterDir::Bi, [Mv::new(12, -10), Mv::new(-18, 24)], [0, 0]);
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_bi, InterDir::L0, [1, -1], 0),
            [Mv::new(36, -30), Mv::ZERO]
        );
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_bi, InterDir::L1, [-1, 1], 0),
            [Mv::ZERO, Mv::new(-42, 56)]
        );
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_bi, InterDir::Bi, [1, 1], 0),
            [Mv::new(36, -30), Mv::new(-42, 56)]
        );

        /* 3. Reverse indexing (cnt > hmvp_index) and newest-entry fallback (cnt <= hmvp_index) */
        let mut h_multi = HmvpTable::new(8);
        h_multi.update(InterDir::L0, [Mv::new(16, -16), Mv::ZERO], [0, -1]); // oldest [0]
        h_multi.update(InterDir::L0, [Mv::new(32, -32), Mv::ZERO], [0, -1]); // [1]
        h_multi.update(InterDir::L0, [Mv::new(48, -48), Mv::ZERO], [0, -1]); // newest [2]
        assert_eq!(h_multi.cnt, 3);
        // cnt=3 > 0,1,2 -> picks list[2], list[1], list[0]
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_multi, InterDir::L0, [0, -1], 0)[0],
            Mv::new(48, -48)
        );
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_multi, InterDir::L0, [0, -1], 1)[0],
            Mv::new(32, -32)
        );
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_multi, InterDir::L0, [0, -1], 2)[0],
            Mv::new(16, -16)
        );
        // cnt=3 <= 3,4 -> falls back to newest list[2] = (48, -48)
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_multi, InterDir::L0, [0, -1], 3)[0],
            Mv::new(48, -48)
        );
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_multi, InterDir::L0, [0, -1], 4)[0],
            Mv::new(48, -48)
        );

        // Push 2 more so cnt=5 -> amvr_idx=0..=4 traverses all 5 in reverse order
        h_multi.update(InterDir::L0, [Mv::new(64, -64), Mv::ZERO], [0, -1]); // [3]
        h_multi.update(InterDir::L0, [Mv::new(80, -80), Mv::ZERO], [0, -1]); // newest [4]
        assert_eq!(h_multi.cnt, 5);
        let expected_rev = [80i16, 64, 48, 32, 16];
        for (amvr, &v) in expected_rev.iter().enumerate() {
            assert_eq!(
                derive_emvr_mvp(&ph_b, &dpb, &h_multi, InterDir::L0, [0, -1], amvr as u8)[0],
                Mv::new(v, -v)
            );
        }

        /* 4. Symmetric Rounding(mvp, amvr_idx) << amvr_idx across amvr_idx = 0..=4 + clip3 */
        let mut h_round = HmvpTable::new(8);
        h_round.update(InterDir::L0, [Mv::new(-7, 9), Mv::ZERO], [0, -1]);
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_round, InterDir::L0, [0, -1], 0)[0],
            Mv::new(-7, 9)
        );
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_round, InterDir::L0, [0, -1], 1)[0],
            Mv::new(-8, 10)
        );
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_round, InterDir::L0, [0, -1], 2)[0],
            Mv::new(-8, 8)
        );
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_round, InterDir::L0, [0, -1], 3)[0],
            Mv::new(-8, 8)
        );
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_round, InterDir::L0, [0, -1], 4)[0],
            Mv::new(0, 16)
        );

        // Exact half-way tie rounds away from zero for negative & positive; clip3 bounds saturation
        let mut h_tie = HmvpTable::new(8);
        h_tie.update(InterDir::L0, [Mv::new(-6, 6), Mv::ZERO], [0, -1]);
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_tie, InterDir::L0, [0, -1], 2)[0],
            Mv::new(-8, 8)
        );
        let mut h_clip = HmvpTable::new(8);
        h_clip.update(InterDir::L0, [Mv::new(32767, -32768), Mv::ZERO], [0, -1]);
        assert_eq!(
            derive_emvr_mvp(&ph_b, &dpb, &h_clip, InterDir::L0, [0, -1], 4)[0],
            Mv::new(32767, -32768)
        );
    }
}
