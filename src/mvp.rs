//! Motion Vector Prediction (Spatial MVP, TMVP, mandatory High Profile SbTMVP,
//! HMVP with UNIFIED_HMVP_2, and 4x4/16x16 motion storage) strictly following
//! T/AI 109.2-2021 Section 9.5.7.

use crate::types::{
    clip3, clip3_i64, is_inter_mode, is_intra_like, rounding_shift, Avs3Pic, Avs3PicHdr, Avs3Sqh,
    CuInfo, Dpb, HmvpEntry, InterDir, Mv, PicType, PredMode, AVS3_MAX_HMVP_CAND,
};

/* =========================================================================
 * HMVP FIFO & Skip/Direct Candidate Structures
 * ========================================================================= */

#[derive(Debug, Clone)]
pub struct HmvpTable {
    pub list: [HmvpEntry; AVS3_MAX_HMVP_CAND],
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
            cnt: 0,
            max_cand: max_cand.min(AVS3_MAX_HMVP_CAND),
        }
    }

    pub fn reset(&mut self, max_cand: usize) {
        self.list = [HmvpEntry::default(); AVS3_MAX_HMVP_CAND];
        self.cnt = 0;
        self.max_cand = max_cand.min(AVS3_MAX_HMVP_CAND);
    }

    /// Section 9.5.7.9: Update HMVP FIFO with deduplication.
    pub fn update(&mut self, dir: InterDir, mv: [Mv; 2], ref_idx: [i8; 2]) {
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

        if self.cnt == 0 {
            self.list[0] = cur;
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
fn get_neighbor_scu(pic: &Avs3Pic, nx: isize, ny: isize, patch_id: u16) -> Option<usize> {
    if nx < 0 || ny < 0 || nx >= pic.coded_w as isize || ny >= pic.coded_h as isize {
        return None;
    }
    let idx = pic.scu_idx(nx as usize, ny as usize);
    if pic.coded_flag[idx] == 0 || pic.patch_id[idx] != patch_id {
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
            if is_inter_mode(pic.pred_mode[scu]) && pic.ref_idx[list][scu] >= 0 {
                mv_n[k] = pic.mv[list][scu];
                ref_n[k] = pic.ref_idx[list][scu];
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

    if is_intra_like(col.pred_mode[scu]) {
        return out;
    }

    let r0 = col.ref_idx[0][scu];
    let r1 = col.ref_idx[1][scu];
    if r0 < 0 && r1 < 0 {
        return out;
    }

    if !sbtmvp_enable {
        if r0 < 0 {
            return out;
        }
        out.is_intra = false;
        out.dir = InterDir::L0;
        out.mv[0] = col.mv[0][scu];
        out.ref_idx[0] = r0;
        return out;
    }

    /* Section 9.5.7.10.3 b): High Profile keeps L0, L1, and BI */
    out.is_intra = false;
    out.dir = dir_from_refs(r0, r1);
    out.mv[0] = if r0 >= 0 { col.mv[0][scu] } else { Mv::ZERO };
    out.mv[1] = if r1 >= 0 { col.mv[1][scu] } else { Mv::ZERO };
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
            if is_inter_mode(pic.pred_mode[s]) {
                scus[k] = Some(s);
            }
        }
    }
    scus
}

#[inline]
fn scu_inter_dir(pic: &Avs3Pic, scu: usize) -> InterDir {
    dir_from_refs(pic.ref_idx[0][scu], pic.ref_idx[1][scu])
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
    };
    for &opt in &scus {
        if let Some(s) = opt {
            if scu_inter_dir(pic, s) == InterDir::L0 {
                out.mv[0] = pic.mv[0][s];
                out.ref_idx[0] = pic.ref_idx[0][s];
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
    };
    for &opt in &scus {
        if let Some(s) = opt {
            if scu_inter_dir(pic, s) == InterDir::Bi {
                out.mv = [pic.mv[0][s], pic.mv[1][s]];
                out.ref_idx = [pic.ref_idx[0][s], pic.ref_idx[1][s]];
                return out;
            }
        }
    }
    let mut idx0: Option<usize> = None;
    let mut idx1: Option<usize> = None;
    for &opt in &scus {
        if let Some(s) = opt {
            let d = scu_inter_dir(pic, s);
            if idx0.is_none() && d == InterDir::L0 {
                idx0 = Some(s);
            }
            if idx1.is_none() && d == InterDir::L1 {
                idx1 = Some(s);
            }
        }
    }
    if let (Some(s0), Some(s1)) = (idx0, idx1) {
        out.mv[0] = pic.mv[0][s0];
        out.ref_idx[0] = pic.ref_idx[0][s0];
        out.mv[1] = pic.mv[1][s1];
        out.ref_idx[1] = pic.ref_idx[1][s1];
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
    };
    for &opt in &scus {
        if let Some(s) = opt {
            if scu_inter_dir(pic, s) == InterDir::L1 {
                out.mv[1] = pic.mv[1][s];
                out.ref_idx[1] = pic.ref_idx[1][s];
                return out;
            }
        }
    }
    for &opt in scus.iter().rev() {
        if let Some(s) = opt {
            if scu_inter_dir(pic, s) == InterDir::Bi {
                out.mv[1] = pic.mv[1][s];
                out.ref_idx[1] = pic.ref_idx[1][s];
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
    };
    for &opt in &scus {
        if let Some(s) = opt {
            if scu_inter_dir(pic, s) == InterDir::L0 {
                out.mv[0] = pic.mv[0][s];
                out.ref_idx[0] = pic.ref_idx[0][s];
                return out;
            }
        }
    }
    for &opt in scus.iter().rev() {
        if let Some(s) = opt {
            if scu_inter_dir(pic, s) == InterDir::Bi {
                out.mv[0] = pic.mv[0][s];
                out.ref_idx[0] = pic.ref_idx[0][s];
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
    let col = get_col_temporal_motion(col_pic, x, y, sqh.sbtmvp_enable_flag != 0);

    if !is_b {
        let mut out = SimpleMotion {
            dir: InterDir::L0,
            mv: [Mv::ZERO; 2],
            ref_idx: [0, -1],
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
            sqh.sbtmvp_enable_flag != 0,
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
    let mut tmp = hmvp.list[hmvp.cnt - 1];
    while cand_idx < subtype_idx && hmvp_idx <= num_allowed {
        tmp = hmvp.list[hmvp.cnt - hmvp_idx];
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
        tmp = hmvp.list[hmvp.cnt - 1];
    }

    SimpleMotion {
        dir: dir_from_refs(tmp.ref_idx[0], tmp.ref_idx[1]),
        mv: tmp.mv,
        ref_idx: tmp.ref_idx,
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
}

#[inline]
fn scu_motion_info(pic: &Avs3Pic, scu: usize) -> UmveBase {
    let r0 = pic.ref_idx[0][scu];
    let r1 = pic.ref_idx[1][scu];
    let dir = dir_from_refs(r0, r1);
    UmveBase {
        inter_dir: dir,
        ref_idx: [
            if dir == InterDir::L1 { -1 } else { r0 },
            if dir == InterDir::L0 { -1 } else { r1 },
        ],
        mv: [
            if dir == InterDir::L1 { Mv::ZERO } else { pic.mv[0][scu] },
            if dir == InterDir::L0 { Mv::ZERO } else { pic.mv[1][scu] },
        ],
    }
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
        if is_inter_mode(pic.pred_mode[scu]) {
            Some(scu_motion_info(pic, scu))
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

    if is_intra_like(cu.pred_mode as u8) {
        let bv_val = if cu.pred_mode == PredMode::Ibc {
            cu.bv
        } else {
            Mv::ZERO
        };
        for dy in 0..sh {
            let row = (sy0 + dy) * pic.scu_w + sx0;
            for dx in 0..sw {
                let idx = row + dx;
                pic.pred_mode[idx] = cu.pred_mode as u8;
                pic.mv[0][idx] = Mv::ZERO;
                pic.mv[1][idx] = Mv::ZERO;
                pic.ref_idx[0][idx] = -1;
                pic.ref_idx[1][idx] = -1;
                pic.bv[idx] = bv_val;
            }
        }
        return;
    }

    if cu.sbtmvp_flag != 0 {
        let half_w = sw >> 1;
        let half_h = sh >> 1;
        for dy in 0..sh {
            let row = (sy0 + dy) * pic.scu_w + sx0;
            let sb_y = usize::from(dy >= half_h);
            for dx in 0..sw {
                let sb_x = usize::from(dx >= half_w);
                let sb = (sb_y << 1) | sb_x;
                let idx = row + dx;
                pic.pred_mode[idx] = cu.pred_mode as u8;
                pic.ref_idx[0][idx] = cu.sub_ref_idx[sb][0];
                pic.ref_idx[1][idx] = cu.sub_ref_idx[sb][1];
                pic.mv[0][idx] = if cu.sub_ref_idx[sb][0] >= 0 {
                    cu.sub_mv[sb][0]
                } else {
                    Mv::ZERO
                };
                pic.mv[1][idx] = if cu.sub_ref_idx[sb][1] >= 0 {
                    cu.sub_mv[sb][1]
                } else {
                    Mv::ZERO
                };
                pic.bv[idx] = Mv::ZERO;
            }
        }
        return;
    }

    let mv0 = if cu.inter_dir == InterDir::L1 { Mv::ZERO } else { cu.mv[0] };
    let mv1 = if cu.inter_dir == InterDir::L0 { Mv::ZERO } else { cu.mv[1] };
    let r0 = if cu.inter_dir == InterDir::L1 { -1 } else { cu.ref_idx[0] };
    let r1 = if cu.inter_dir == InterDir::L0 { -1 } else { cu.ref_idx[1] };

    for dy in 0..sh {
        let row = (sy0 + dy) * pic.scu_w + sx0;
        for dx in 0..sw {
            let idx = row + dx;
            pic.pred_mode[idx] = cu.pred_mode as u8;
            pic.mv[0][idx] = mv0;
            pic.mv[1][idx] = mv1;
            pic.ref_idx[0][idx] = r0;
            pic.ref_idx[1][idx] = r1;
            pic.bv[idx] = Mv::ZERO;
        }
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
        cur.coded_flag[scu_a] = 1;
        cur.patch_id[scu_a] = 0;
        cur.pred_mode[scu_a] = PredMode::Inter as u8;
        cur.ref_idx[0][scu_a] = 0;
        cur.ref_idx[1][scu_a] = -1;
        cur.mv[0][scu_a] = Mv::new(-6, 10);

        /* amvr_idx=2 (1-pel): rounding_shift(-6, 2)=-2 -> -8; rounding_shift(10, 2)=3 -> 12 */
        let mvp_a2 = derive_mvp_with_amvr(&cur, &dpb, 16, 16, 16, 16, 0, 0, 0, 2);
        assert_eq!(mvp_a2, Mv::new(-8, 12));
        /* amvr_idx=3 (2-pel): rounding_shift(-6, 3)=-1 -> -8; rounding_shift(10, 3)=1 -> 8 */
        let mvp_a3 = derive_mvp_with_amvr(&cur, &dpb, 16, 16, 16, 16, 0, 0, 0, 3);
        assert_eq!(mvp_a3, Mv::new(-8, 8));

        /* Mark F=(15,31) as IBC (must be IGNORED as non-inter) and G=(31,15) as Bi */
        let scu_f = cur.scu_idx(15, 31);
        cur.coded_flag[scu_f] = 1;
        cur.patch_id[scu_f] = 0;
        cur.pred_mode[scu_f] = PredMode::Ibc as u8;
        cur.ref_idx[0][scu_f] = -1;
        cur.ref_idx[1][scu_f] = -1;

        let scu_g = cur.scu_idx(31, 15);
        cur.coded_flag[scu_g] = 1;
        cur.patch_id[scu_g] = 0;
        cur.pred_mode[scu_g] = PredMode::Inter as u8;
        cur.ref_idx[0][scu_g] = 0;
        cur.ref_idx[1][scu_g] = 0;
        cur.mv[0][scu_g] = Mv::new(4, 0);
        cur.mv[1][scu_g] = Mv::new(-12, 0);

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
}
