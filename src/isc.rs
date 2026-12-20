//! Intra String Copy (ISC / SP — Ordinary String Submode) per T/AI 109.2-2021:
//! - Appendix E (`TravScan` horizontal snake scan for `4..=32 x 4..=32`)
//! - Section 9.5.6.5 (`IscPart` SV decoding, `IntraHmvpTable` update, and legality limits)
//! - Section 9.5.6.8.2 e) (per-4x4 SCU bottom-left SV storage & Sec 9.5.6.4.2.1 Step 2b CBVP flag)
//! - Section 9.7.3.2 (normative Ordinary String prediction with `NoOverlapStrLen` self-copy)
//! - Deterministic hash-accelerated encoder string matcher (`isc_os_search_cu_into` / `isc_os_search_cu`).

use crate::ibc::IntraHmvpTable;
use crate::types::{
    Avs3PatchHdr, Avs3Pic, Avs3Sqh, IscPart, Mv, Pel, AVS3_MAX_INTRA_HMVP_CAND,
};

/// Maximum ISC CU width/height (Table 35: `width <= 32 && height <= 32`).
pub const ISC_MAX_CU_SIZE: usize = 32;
/// Maximum pixels in an ISC CU (`32 * 32 = 1024`).
pub const ISC_MAX_CU_PIXELS: usize = 1024;
/// Maximum parts in an ISC CU (every part covers at least 4 pixels -> at most 256 parts).
pub const ISC_MAX_PARTS: usize = 256;

const ISC_EXACT_HASH_BITS: usize = 11; // 2048 buckets
const ISC_EXACT_HASH_SIZE: usize = 1 << ISC_EXACT_HASH_BITS;
const ISC_COARSE_HASH_BITS: usize = 10; // 1024 buckets
const ISC_COARSE_HASH_SIZE: usize = 1 << ISC_COARSE_HASH_BITS;
const ISC_HASH_WAYS: usize = 4;

/* =========================================================================
 * Appendix E (p.417): Normative TravScan (Horizontal Snake Scan)
 * ========================================================================= */

/// Map `TravScan` position `pos in 0..(w * h)` to local CU coordinates `(x, y)`
/// for any ISC CU width `w in {4, 8, 16, 32}` (T/AI 109.2-2021 Appendix E).
/// Even rows scan left-to-right (`0..w`); odd rows scan right-to-left (`w-1..=0`).
#[inline]
pub fn isc_trav_scan_xy(w: usize, pos: usize) -> (usize, usize) {
    let y = pos / w;
    let rem = pos - y * w;
    let x = if (y & 1) == 0 { rem } else { w - 1 - rem };
    (x, y)
}

/// Inverse of `isc_trav_scan_xy`: map local CU coordinates `(x, y)` to `TravScan` position.
#[inline]
pub fn isc_xy_to_trav_pos(w: usize, x: usize, y: usize) -> usize {
    y * w + if (y & 1) == 0 { x } else { w - 1 - x }
}

/// Populate `out[0..w*h]` with Appendix E `TravScan` `(x, y)` pairs for a `w x h` CU.
pub fn isc_build_trav_scan(w: usize, h: usize, out: &mut [(u8, u8)]) {
    debug_assert!(
        (4..=ISC_MAX_CU_SIZE).contains(&w)
            && (4..=ISC_MAX_CU_SIZE).contains(&h)
            && w.is_power_of_two()
            && h.is_power_of_two()
    );
    let total = w * h;
    debug_assert!(out.len() >= total);
    let mut s_pos = 0usize;
    let mut y = 0usize;
    while y < h {
        for x in 0..w {
            out[s_pos + x] = (x as u8, y as u8);
            out[s_pos + 2 * w - 1 - x] = (x as u8, (y + 1) as u8);
        }
        s_pos += 2 * w;
        y += 2;
    }
}

/* =========================================================================
 * Section 9.7.3.2 & Section 9.5.6.5.6: NoOverlapStrLen & Part-Count Budget
 * ========================================================================= */

/// Section 9.7.3.2 Step 2b (pp.318-319): Compute `NoOverlapStrNum - 1`
/// (the contribution to `IscPartNumSplit`) for a matched string (`match_type == 1`)
/// starting at `str_pos` with length `str_len` and integer-pel string vector `sv`.
#[inline]
pub fn isc_count_no_overlap_splits(w: usize, str_pos: usize, str_len: usize, sv: Mv) -> usize {
    if str_len == 0 {
        return 0;
    }
    let mut rem = str_len;
    let mut no_overlap_len = if sv.y < 0 && (sv.x.unsigned_abs() as usize) < w {
        let (x_start, y_start) = isc_trav_scan_xy(w, str_pos);
        let row_rem = if (y_start & 1) != 0 {
            x_start + 1
        } else {
            w - x_start
        };
        let abs_y = sv.y.unsigned_abs() as usize;
        ((abs_y - 1) * w + row_rem).min(rem)
    } else {
        rem
    };

    let mut splits = 0usize;
    let step = if sv.y < 0 {
        (sv.y.unsigned_abs() as usize) * w
    } else {
        rem
    };
    while rem > no_overlap_len {
        rem -= no_overlap_len;
        splits += 1;
        no_overlap_len = step.min(rem);
    }
    splits
}

/// Section 9.5.6.5.6 (p.225): Contribution of one `IscPart` at `str_pos` to the
/// normative CU part budget (`matched_strings + partial_with_match + unmatched_pixels + splits`).
#[inline]
pub fn isc_part_budget_cost(w: usize, str_pos: usize, part: &IscPart) -> usize {
    if part.match_type != 0 {
        1 + isc_count_no_overlap_splits(w, str_pos, part.len as usize, part.sv)
    } else {
        let num_matched = part.pixel_match.iter().filter(|&&m| m != 0).count();
        let num_unmatched = 4 - num_matched;
        usize::from(num_matched > 0) + num_unmatched
    }
}

/// Section 9.5.6.5.6 (p.225): Validate that `parts` exactly covers `w * h` pixels
/// (every part length is a positive multiple of 4) and the total budget count is
/// `<= (w * h) / 4`.
pub fn isc_validate_parts_budget(w: usize, h: usize, parts: &[IscPart]) -> bool {
    if !(4..=ISC_MAX_CU_SIZE).contains(&w)
        || !(4..=ISC_MAX_CU_SIZE).contains(&h)
        || !w.is_power_of_two()
        || !h.is_power_of_two()
    {
        return false;
    }
    let total_pixels = w * h;
    let max_budget = total_pixels >> 2;
    let mut str_pos = 0usize;
    let mut budget = 0usize;

    for part in parts {
        let len = if part.match_type != 0 {
            let l = part.len as usize;
            if l < 4 || (l & 3) != 0 || str_pos + l > total_pixels {
                return false;
            }
            l
        } else {
            if part.len != 4 || str_pos + 4 > total_pixels {
                return false;
            }
            4
        };
        budget += isc_part_budget_cost(w, str_pos, part);
        if budget > max_budget {
            return false;
        }
        str_pos += len;
    }

    str_pos == total_pixels
}

/* =========================================================================
 * Table 40 & Sections 8.3.4.18/23/24 / 9.5.6.5.2: SV Coding & Bit Estimation
 * ========================================================================= */

/// Check if integer-pel string vector `sv` is syntactically representable in Table 40:
/// - must be non-zero `(sv.x != 0 || sv.y != 0)`, and
/// - if `sv.y > 0`, `sv.x` must be `< 0` (since `isc_sv_x_sign` is omitted and inferred as 1).
#[inline]
pub fn is_isc_sv_encodable(sv: Mv) -> bool {
    (sv.x != 0 || sv.y != 0) && !(sv.y > 0 && sv.x >= 0)
}

#[inline]
fn egk_bins(v: u32, k: u32) -> usize {
    let m = v + (1u32 << k);
    let lead = (31 - m.leading_zeros()) - k;
    (2 * lead + 1 + k) as usize
}

/// Exact bin count of `isc_next_remaining_pixel_in_cu[i]` per Section 8.3.4.24 (pp.193-194).
#[inline]
pub fn isc_est_next_rem_bits(cur_rem_quarter: usize, next_rem_quarter: usize) -> f64 {
    if cur_rem_quarter <= 1 {
        return 0.0;
    }
    let max_val_prefix = if cur_rem_quarter <= 5 {
        1usize
    } else if cur_rem_quarter <= 21 {
        2usize
    } else {
        3usize
    };
    if next_rem_quarter == 0 {
        return 1.0;
    }
    let (a, d, max_val_infix) = if next_rem_quarter <= 4 {
        (1usize, 1usize, (cur_rem_quarter - 2).min(3))
    } else if next_rem_quarter <= 20 {
        (2usize, 5usize, (cur_rem_quarter - 6).min(15))
    } else {
        (3usize, 21usize, (cur_rem_quarter - 22).min(255))
    };
    let prefix_bins = if a == max_val_prefix { a } else { a + 1 };
    let infix_bins = if max_val_infix == 0 {
        0usize
    } else {
        let n = (usize::BITS - max_val_infix.leading_zeros()) as usize;
        let u = (1usize << n) - max_val_infix - 1;
        let rem = next_rem_quarter - d;
        if rem < u {
            n.saturating_sub(1)
        } else {
            n
        }
    };
    (prefix_bins + infix_bins) as f64
}

#[inline]
fn sv_y_abs_bins(abs_y: u32) -> usize {
    match abs_y {
        0..=4 => (abs_y + 1) as usize,
        5..=8 => 8,
        9..=16 => 10,
        _ => 8 + egk_bins((abs_y - 17) >> 1, 2),
    }
}

/// Exact bin-count estimate for coding an ISC SV under Table 40 + Sections 8.3.4.18 & 8.3.4.23.
#[inline]
pub fn isc_est_sv_bits(sv: Mv, sv_above: bool, sv_recent: bool, sv_recent_idx: u8) -> f64 {
    if sv_above {
        return 1.0;
    }
    if sv_recent {
        let idx = sv_recent_idx as usize;
        let tu_bins = if idx >= 11 { 11 } else { idx + 1 };
        return (2 + tu_bins) as f64;
    }
    let sv_x = sv.x as i32;
    let sv_y = sv.y as i32;
    let ay = sv_y.unsigned_abs();
    let ax = sv_x.unsigned_abs();
    let mut bins = 2usize; // !sv_above, !sv_recent
    bins += sv_y_abs_bins(ay);
    if ay > 0 {
        bins += 1; // isc_sv_y_sign
    }
    if sv_y == 0 {
        bins += 1 + egk_bins(ax.saturating_sub(1), 5);
    } else if sv_y > 0 {
        bins += egk_bins(ax.saturating_sub(1), 5);
    } else {
        bins += 1; // isc_sv_x_non_zero_flag
        if ax > 0 {
            bins += 1 + egk_bins(ax - 1, 5);
        }
    }
    bins as f64
}

/// Choose the lowest-cost normative Table 40 SV representation `(sv_above, sv_recent, sv_recent_idx)`
/// for integer-pel string vector `sv` given the pre-CU `IntraHmvpTable`.
/// Note: `IntraHmvpTable` stores FIFO oldest-at-`0`, newest-at-`cnt - 1`, whereas
/// `isc_sv_recent_index` indexes most-recent-first (`0` = `list[num_allowed - 1]`).
#[inline]
pub fn isc_encode_sv_flags(sv: Mv, table: &IntraHmvpTable) -> (bool, bool, u8) {
    if sv.x == 0 && sv.y == -1 {
        return (true, false, 0);
    }
    let num_allowed = table.cnt.min(table.max_cand).min(AVS3_MAX_INTRA_HMVP_CAND);
    let qpel = Mv::new(sv.x.saturating_mul(4), sv.y.saturating_mul(4));
    let raw_bits = isc_est_sv_bits(sv, false, false, 0);
    for idx in 0..num_allowed {
        if table.list[num_allowed - 1 - idx].bv == qpel {
            let rec_bits = isc_est_sv_bits(sv, false, true, idx as u8);
            if rec_bits <= raw_bits {
                return (false, true, idx as u8);
            }
            break;
        }
    }
    (false, false, 0)
}

/// Estimate total coded bits for a single `IscPart` at `str_pos` in a `w x h` CU.
pub fn isc_est_part_bits(
    w: usize,
    h: usize,
    str_pos: usize,
    part: &IscPart,
    has_chroma: bool,
    bit_depth: i32,
) -> f64 {
    let total = w * h;
    let mut bits = 1.0; // isc_match_type
    if part.match_type != 0 {
        let cur_rem_q = (total - str_pos) >> 2;
        if cur_rem_q > 1 {
            let next_rem_q = (total - str_pos - part.len as usize) >> 2;
            bits += isc_est_next_rem_bits(cur_rem_q, next_rem_q);
        }
        bits += isc_est_sv_bits(part.sv, part.sv_above, part.sv_recent, part.sv_recent_idx);
    } else {
        bits += 4.0; // 4 x isc_pixel_match_type
        let mut num_matched = 0usize;
        let bd = bit_depth as f64;
        for j in 0..4 {
            if part.pixel_match[j] != 0 {
                num_matched += 1;
            } else {
                bits += bd;
                if has_chroma {
                    let (xj, yj) = isc_trav_scan_xy(w, str_pos + j);
                    if (xj & 1) == 0 && (yj & 1) == 0 {
                        bits += 2.0 * bd;
                    }
                }
            }
        }
        if num_matched > 0 {
            bits += isc_est_sv_bits(part.sv, part.sv_above, part.sv_recent, part.sv_recent_idx);
        }
    }
    bits
}

/* =========================================================================
 * Section 9.5.6.5.6: Normative ISC Reference Region & Virtual-Buffer Guards
 * ========================================================================= */

/// Precomputed per-CU normative bounds for fast O(1) ISC reference pixel validation
/// (Section 9.5.6.5.6, pp.225-226).
#[derive(Debug, Clone, Copy)]
pub struct IscCuBounds {
    pub x_cu: usize,
    pub y_cu: usize,
    pub w: usize,
    pub h: usize,
    pub lcu: i32,
    pub v_size: i32,
    pub cur_lcu_x: i32,
    pub cur_lcu_y: i32,
    pub min_lcu_x: i32,
    pub patch_x0: i32,
    pub patch_y0: i32,
    pub patch_x1: i32,
    pub patch_y1: i32,
    pub patch_id: u16,
    /// Precomputed legality for each of the 4 64x64 VPDUs `(qy*2 + qx)` in the left 128x128 LCU.
    pub left_128_vpdu_ok: [bool; 4],
}

impl IscCuBounds {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sqh: &Avs3Sqh,
        pic: &Avs3Pic,
        pht: &Avs3PatchHdr,
        x_cu: usize,
        y_cu: usize,
        w: usize,
        h: usize,
        patch_id: u16,
    ) -> Self {
        let lcu = sqh.lcu_size as i32;
        let v_size = lcu.min(64);
        let cur_lcu_x = (x_cu as i32) / lcu;
        let cur_lcu_y = (y_cu as i32) / lcu;
        let lcu_log2 = sqh.lcu_size_log2;
        let n_left: i32 = (1i32 << ((7 - lcu_log2) << 1)) - if lcu_log2 < 7 { 1 } else { 0 };
        let min_lcu_x = cur_lcu_x - n_left;

        let patch_x0 = (pht.lcu_x * sqh.lcu_size) as i32;
        let patch_y0 = (pht.lcu_y * sqh.lcu_size) as i32;
        let patch_x1 = ((pht.lcu_x + pht.lcu_w) * sqh.lcu_size).min(pic.coded_w) as i32;
        let patch_y1 = ((pht.lcu_y + pht.lcu_h) * sqh.lcu_size).min(pic.coded_h) as i32;

        let mut left_128_vpdu_ok = [true; 4];
        if lcu == 128 && cur_lcu_x > 0 {
            let cur_vx = (x_cu / 64) * 64;
            let cur_vy = (y_cu / 64) * 64;
            let base_x = (cur_lcu_x as usize) * 128;
            let base_y = (cur_lcu_y as usize) * 128;
            for qy in 0..2usize {
                for qx in 0..2usize {
                    let col_vx = base_x + qx * 64;
                    let col_vy = base_y + qy * 64;
                    let mut ok = !(cur_vx == col_vx && cur_vy == col_vy);
                    if ok && col_vx < pic.coded_w && col_vy < pic.coded_h {
                        let col_scu = (col_vy >> 2) * pic.scu_w + (col_vx >> 2);
                        if pic.coded_flag[col_scu] != 0 {
                            ok = false;
                        }
                    }
                    left_128_vpdu_ok[qy * 2 + qx] = ok;
                }
            }
        }

        Self {
            x_cu,
            y_cu,
            w,
            h,
            lcu,
            v_size,
            cur_lcu_x,
            cur_lcu_y,
            min_lcu_x,
            patch_x0,
            patch_y0,
            patch_x1,
            patch_y1,
            patch_id,
            left_128_vpdu_ok,
        }
    }

    /// Validate a single matched reference pixel `(x_cu + xj + sv.x, y_cu + yj + sv.y)`
    /// at `cur_pos` belonging to a part starting at `str_pos`. Updates/checks `cur_vpdu`
    /// to enforce the single-VPDU-per-string constraint (`Sec 9.5.6.5.6`, p.225).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn is_ref_pixel_valid(
        &self,
        pic: &Avs3Pic,
        str_pos: usize,
        cur_pos: usize,
        xj: usize,
        yj: usize,
        sv: Mv,
        cur_vpdu: &mut Option<(i32, i32)>,
    ) -> bool {
        let rx = self.x_cu as i32 + xj as i32 + sv.x as i32;
        let ry = self.y_cu as i32 + yj as i32 + sv.y as i32;

        if rx < self.patch_x0 || rx >= self.patch_x1 || ry < self.patch_y0 || ry >= self.patch_y1 {
            return false;
        }
        if ry / self.lcu != self.cur_lcu_y {
            return false;
        }
        let ref_lcu_x = rx / self.lcu;
        if ref_lcu_x < self.min_lcu_x || ref_lcu_x > self.cur_lcu_x {
            return false;
        }

        /* Single VPDU per string: vSize = min(LcuSize, 64) */
        let vp_x = rx / self.v_size;
        let vp_y = ry / self.v_size;
        if let Some((ex, ey)) = *cur_vpdu {
            if vp_x != ex || vp_y != ey {
                return false;
            }
        } else {
            /* LCU=128 left-LCU colocated 64x64 virtual-buffer guard (check once per VPDU) */
            if self.lcu == 128 && ref_lcu_x < self.cur_lcu_x {
                let qx = (vp_x & 1) as usize;
                let qy = (vp_y & 1) as usize;
                if !self.left_128_vpdu_ok[qy * 2 + qx] {
                    return false;
                }
            }
            *cur_vpdu = Some((vp_x, vp_y));
        }

        /* Must be already reconstructed (same patch if outside CU; earlier TravScan if inside CU) */
        let x0 = self.x_cu as i32;
        let y0 = self.y_cu as i32;
        if rx >= x0 && rx < x0 + self.w as i32 && ry >= y0 && ry < y0 + self.h as i32 {
            let ref_pos = isc_xy_to_trav_pos(self.w, (rx - x0) as usize, (ry - y0) as usize);
            if sv.y >= 0 {
                /* Sec 9.5.6.5.6: if sv.y >= 0, ref pixel must NOT lie inside current string */
                if ref_pos >= str_pos {
                    return false;
                }
            } else if ref_pos >= cur_pos {
                return false;
            }
        } else {
            let scu = ((ry as usize) >> 2) * pic.scu_w + ((rx as usize) >> 2);
            if pic.coded_flag[scu] == 0 || pic.patch_id[scu] != self.patch_id {
                return false;
            }
        }

        true
    }
}

/// Normative validator for a single `IscPart` at `str_pos` per Section 9.5.6.5.6 & Table 40.
#[allow(clippy::too_many_arguments)]
pub fn is_isc_part_valid(
    sqh: &Avs3Sqh,
    pic: &Avs3Pic,
    pht: &Avs3PatchHdr,
    x_cu: usize,
    y_cu: usize,
    w: usize,
    h: usize,
    patch_id: u16,
    str_pos: usize,
    part: &IscPart,
) -> bool {
    let bounds = IscCuBounds::new(sqh, pic, pht, x_cu, y_cu, w, h, patch_id);
    is_isc_part_valid_with_bounds(&bounds, pic, str_pos, part)
}

fn is_isc_part_valid_with_bounds(
    bounds: &IscCuBounds,
    pic: &Avs3Pic,
    str_pos: usize,
    part: &IscPart,
) -> bool {
    let total = bounds.w * bounds.h;
    let len = if part.match_type != 0 {
        let l = part.len as usize;
        if l < 4 || (l & 3) != 0 || str_pos + l > total {
            return false;
        }
        l
    } else {
        if part.len != 4 || str_pos + 4 > total {
            return false;
        }
        4
    };

    let has_match = part.match_type != 0 || part.pixel_match.iter().any(|&m| m != 0);
    if !has_match {
        return true;
    }

    if !is_isc_sv_encodable(part.sv) {
        return false;
    }
    if part.sv_above && part.sv != Mv::new(0, -1) {
        return false;
    }

    let mut cur_vpdu: Option<(i32, i32)> = None;
    for j in 0..len {
        if part.match_type != 0 || part.pixel_match[j] != 0 {
            let cur_pos = str_pos + j;
            let (xj, yj) = isc_trav_scan_xy(bounds.w, cur_pos);
            if !bounds.is_ref_pixel_valid(pic, str_pos, cur_pos, xj, yj, part.sv, &mut cur_vpdu) {
                return false;
            }
        }
    }
    true
}

/// Complete normative validator for an ISC OS CU (`parts`) against Table 40,
/// Section 9.5.6.5.2 (`IntraHmvpTable` recent SV lookup), and Section 9.5.6.5.6.
#[allow(clippy::too_many_arguments)]
pub fn is_isc_cu_valid(
    sqh: &Avs3Sqh,
    pic: &Avs3Pic,
    pht: &Avs3PatchHdr,
    table: &IntraHmvpTable,
    x_cu: usize,
    y_cu: usize,
    w: usize,
    h: usize,
    patch_id: u16,
    parts: &[IscPart],
) -> bool {
    if !isc_validate_parts_budget(w, h, parts) {
        return false;
    }
    let bounds = IscCuBounds::new(sqh, pic, pht, x_cu, y_cu, w, h, patch_id);
    let num_allowed = table.cnt.min(table.max_cand).min(AVS3_MAX_INTRA_HMVP_CAND);
    let mut str_pos = 0usize;

    for part in parts {
        if !is_isc_part_valid_with_bounds(&bounds, pic, str_pos, part) {
            return false;
        }
        let has_match = part.match_type != 0 || part.pixel_match.iter().any(|&m| m != 0);
        if has_match && !part.sv_above && part.sv_recent {
            let idx = part.sv_recent_idx as usize;
            if idx >= num_allowed {
                return false;
            }
            let entry = table.list[num_allowed - 1 - idx];
            let expected = Mv::new(entry.bv.x >> 2, entry.bv.y >> 2);
            if expected != part.sv {
                return false;
            }
        }
        str_pos += if part.match_type != 0 {
            part.len as usize
        } else {
            4
        };
    }

    str_pos == w * h
}

/* =========================================================================
 * Section 9.7.3.2 (pp.318-319): Normative ISC OS Prediction / Reconstruction
 * ========================================================================= */

/// Normative Ordinary String submode prediction per T/AI 109.2-2021 Section 9.7.3.2.
///
/// Reconstructs luma into `pred_y` (stride `stride_y`) and, when `pred_u`/`pred_v`
/// are `Some` (`TreeComp::LumaChroma`), reconstructs chroma at even `(xj, yj)` luma
/// coordinates using exact integer chroma coordinates `((xE + xj + sv.x) >> 1, (yE + yj + sv.y) >> 1)`
/// (handling intra-CU self-copy identically to in-place unfiltered picture reconstruction).
#[allow(clippy::too_many_arguments)]
pub fn isc_os_predict_cu(
    pic: &Avs3Pic,
    x_cu: usize,
    y_cu: usize,
    w: usize,
    h: usize,
    parts: &[IscPart],
    pred_y: &mut [Pel],
    stride_y: usize,
    mut pred_u: Option<(&mut [Pel], usize)>,
    mut pred_v: Option<(&mut [Pel], usize)>,
) {
    let x0 = x_cu as i32;
    let y0 = y_cu as i32;
    let x1 = x0 + w as i32;
    let y1 = y0 + h as i32;
    let mut str_pos = 0usize;

    for part in parts {
        let part_len = if part.match_type != 0 {
            part.len as usize
        } else {
            4
        };
        let sv_x = part.sv.x as i32;
        let sv_y = part.sv.y as i32;

        for j in 0..part_len {
            let (xj, yj) = isc_trav_scan_xy(w, str_pos);
            let is_matched = part.match_type != 0 || part.pixel_match[j] != 0;

            if is_matched {
                let rx = x0 + xj as i32 + sv_x;
                let ry = y0 + yj as i32 + sv_y;
                let in_cu = rx >= x0 && rx < x1 && ry >= y0 && ry < y1;

                let y_val = if in_cu {
                    pred_y[(ry - y0) as usize * stride_y + (rx - x0) as usize]
                } else {
                    pic.y_buf[pic.y_origin + (ry as usize) * pic.stride_y + (rx as usize)]
                };
                pred_y[yj * stride_y + xj] = y_val;

                if (xj & 1) == 0 && (yj & 1) == 0 {
                    let cx = xj >> 1;
                    let cy = yj >> 1;
                    if let Some((ref mut pu, su)) = pred_u {
                        let u_val = if in_cu {
                            pu[(((ry - y0) as usize) >> 1) * su + (((rx - x0) as usize) >> 1)]
                        } else {
                            pic.u_buf[pic.c_origin
                                + ((ry as usize) >> 1) * pic.stride_c
                                + ((rx as usize) >> 1)]
                        };
                        pu[cy * su + cx] = u_val;
                    }
                    if let Some((ref mut pv, sv)) = pred_v {
                        let v_val = if in_cu {
                            pv[(((ry - y0) as usize) >> 1) * sv + (((rx - x0) as usize) >> 1)]
                        } else {
                            pic.v_buf[pic.c_origin
                                + ((ry as usize) >> 1) * pic.stride_c
                                + ((rx as usize) >> 1)]
                        };
                        pv[cy * sv + cx] = v_val;
                    }
                }
            } else {
                pred_y[yj * stride_y + xj] = part.unmatched_y[j];
                if (xj & 1) == 0 && (yj & 1) == 0 {
                    let cx = xj >> 1;
                    let cy = yj >> 1;
                    if let Some((ref mut pu, su)) = pred_u {
                        pu[cy * su + cx] = part.unmatched_cb[j];
                    }
                    if let Some((ref mut pv, sv)) = pred_v {
                        pv[cy * sv + cx] = part.unmatched_cr[j];
                    }
                }
            }

            str_pos += 1;
        }
    }
}

/* =========================================================================
 * Section 9.5.6.5.3 & 9.5.6.8.2 e): IntraHmvpTable Update & SCU SV Storage
 * ========================================================================= */

/// Section 9.5.6.5.1 & 9.5.6.5.3 (pp.222-223): Update `IntraHmvpTable` AFTER an ISC OS CU
/// completes. Only `match_type == 1` parts with `sv != (0, -1)` update the table (storing
/// `sv << 2` in 1/4-pel units, first pixel `(x_cu + xi, y_cu + yi)`, and `size = StrLen[i]`).
pub fn isc_update_intra_hmvp(
    table: &mut IntraHmvpTable,
    x_cu: usize,
    y_cu: usize,
    w: usize,
    parts: &[IscPart],
) {
    if table.max_cand == 0 {
        return;
    }
    let mut str_pos = 0usize;
    for part in parts {
        if part.match_type != 0 {
            if part.sv.x != 0 || part.sv.y != -1 {
                let (xi, yi) = isc_trav_scan_xy(w, str_pos);
                let bv_qpel = Mv::new(part.sv.x.saturating_mul(4), part.sv.y.saturating_mul(4));
                table.update_with_size(bv_qpel, x_cu + xi, y_cu + yi, part.len as usize);
            }
            str_pos += part.len as usize;
        } else {
            str_pos += 4;
        }
    }
}

/// Section 9.5.6.8.2 e) (p.228) & Section 9.5.6.4.2.1 Step 2b(2)/(4) (pp.219-220):
/// Populate `pic.bv[scu]` (in 1/4-pel units; `Mv::ZERO` if unmatched) with the string vector
/// of each 4x4 SCU's bottom-left pixel `(x0, y0 + 3)`, and set `pic.isc_cbvp_ok[scu]` to `1`
/// iff the covering matched substring satisfies `!((y1 == y2) || (x1 == x2) || (StrLen == (y2 - y1 + 1) * w))`.
pub fn isc_fill_scu_sv_map(
    pic: &mut Avs3Pic,
    x_cu: usize,
    y_cu: usize,
    w: usize,
    h: usize,
    parts: &[IscPart],
) {
    /* Precompute per-part [start, end) and non-collinear/non-rect CBVP flag */
    let mut part_ranges = [(0u16, 0u16, 0u8); ISC_MAX_PARTS];
    let mut str_pos = 0usize;
    let n_parts = parts.len().min(ISC_MAX_PARTS);

    for (idx, part) in parts.iter().take(n_parts).enumerate() {
        let len = if part.match_type != 0 {
            part.len as usize
        } else {
            4
        };
        let cbvp_ok = if part.match_type != 0 {
            let (x1, y1) = isc_trav_scan_xy(w, str_pos);
            let (x2, y2) = isc_trav_scan_xy(w, str_pos + len - 1);
            let is_simple = (y1 == y2) || (x1 == x2) || (len == (y2 - y1 + 1) * w);
            u8::from(!is_simple)
        } else {
            /* 4-pixel partial part lies on a single row (y1 == y2) -> always simple */
            0
        };
        part_ranges[idx] = (str_pos as u16, (str_pos + len) as u16, cbvp_ok);
        str_pos += len;
    }

    let scu_x0 = x_cu >> 2;
    let scu_y0 = y_cu >> 2;
    let scu_cols = w >> 2;
    let scu_rows = h >> 2;

    for sy in 0..scu_rows {
        let ly = (sy << 2) + 3; // bottom-left pixel y in CU
        let row_off = (scu_y0 + sy) * pic.scu_w + scu_x0;
        for sx in 0..scu_cols {
            let lx = sx << 2; // bottom-left pixel x in CU
            let bl_pos = isc_xy_to_trav_pos(w, lx, ly) as u16;

            /* Binary search covering part in sorted part_ranges[0..n_parts] */
            let mut lo = 0usize;
            let mut hi = n_parts;
            while lo < hi {
                let mid = (lo + hi) >> 1;
                if part_ranges[mid].1 <= bl_pos {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }

            let (bv_qpel, cbvp_ok) = if lo < n_parts {
                let part = &parts[lo];
                let (p_start, _, ok) = part_ranges[lo];
                let j = (bl_pos - p_start) as usize;
                let matched = part.match_type != 0 || (j < 4 && part.pixel_match[j] != 0);
                if matched {
                    (
                        Mv::new(part.sv.x.saturating_mul(4), part.sv.y.saturating_mul(4)),
                        ok,
                    )
                } else {
                    (Mv::ZERO, 0)
                }
            } else {
                (Mv::ZERO, 0)
            };

            let scu = row_off + sx;
            pic.bv[scu] = bv_qpel;
            if !pic.isc_cbvp_ok.is_empty() {
                pic.isc_cbvp_ok[scu] = cbvp_ok;
            }
        }
    }
}

/* =========================================================================
 * Deterministic Hash-Accelerated Encoder ISC OS String Matcher
 * ========================================================================= */

#[derive(Debug, Clone, Copy, Default)]
struct HashSlot {
    x: u16,
    y: u16,
    gen: u32,
}

/// Reusable per-LCU-row deterministic scratch for `isc_os_search_cu_into`.
/// Reset at the start of every LCU row alongside `IntraHmvpTable::reset` (`O(1)` via generation tag).
#[derive(Debug, Clone)]
pub struct IscSearchScratch {
    exact_tbl: Vec<[HashSlot; ISC_HASH_WAYS]>,
    exact_wr: Vec<u8>,
    coarse_tbl: Vec<[HashSlot; ISC_HASH_WAYS]>,
    coarse_wr: Vec<u8>,
    gen: u32,
    has_entries: bool,
    tmp_y: [Pel; ISC_MAX_CU_PIXELS],
    tmp_u: [Pel; ISC_MAX_CU_PIXELS / 4],
    tmp_v: [Pel; ISC_MAX_CU_PIXELS / 4],
}

impl Default for IscSearchScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl IscSearchScratch {
    pub fn new() -> Self {
        Self {
            exact_tbl: vec![[HashSlot::default(); ISC_HASH_WAYS]; ISC_EXACT_HASH_SIZE],
            exact_wr: vec![0u8; ISC_EXACT_HASH_SIZE],
            coarse_tbl: vec![[HashSlot::default(); ISC_HASH_WAYS]; ISC_COARSE_HASH_SIZE],
            coarse_wr: vec![0u8; ISC_COARSE_HASH_SIZE],
            gen: 1,
            has_entries: false,
            tmp_y: [0; ISC_MAX_CU_PIXELS],
            tmp_u: [0; ISC_MAX_CU_PIXELS / 4],
            tmp_v: [0; ISC_MAX_CU_PIXELS / 4],
        }
    }

    /// O(1) reset at the start of each LCU row (100% deterministic for WPP / patch MT).
    pub fn reset_lcu_row(&mut self) {
        if self.gen == u32::MAX {
            for b in &mut self.exact_tbl {
                *b = [HashSlot::default(); ISC_HASH_WAYS];
            }
            for b in &mut self.coarse_tbl {
                *b = [HashSlot::default(); ISC_HASH_WAYS];
            }
            self.gen = 1;
        } else {
            self.gen += 1;
        }
        self.exact_wr.fill(0);
        self.coarse_wr.fill(0);
        self.has_entries = false;
    }

    #[inline]
    fn hash_exact(p0: Pel, p1: Pel, p2: Pel, p3: Pel) -> usize {
        let mut h = (p0 as u32)
            .wrapping_mul(0x9E37_79B1)
            ^ (p1 as u32).wrapping_mul(0x85EB_CA77)
            ^ (p2 as u32).wrapping_mul(0xC2B2_AE3D)
            ^ (p3 as u32).wrapping_mul(0x27D4_EB2F);
        h ^= h >> 15;
        (h as usize) & (ISC_EXACT_HASH_SIZE - 1)
    }

    #[inline]
    fn hash_coarse(p0: Pel, p1: Pel, p2: Pel, p3: Pel, shift: u32) -> usize {
        let k = ((p0 as u32 >> shift) & 0x3F)
            | (((p1 as u32 >> shift) & 0x3F) << 6)
            | (((p2 as u32 >> shift) & 0x3F) << 12)
            | (((p3 as u32 >> shift) & 0x3F) << 18);
        let h = k.wrapping_mul(0x9E37_79B1);
        ((h >> (32 - ISC_COARSE_HASH_BITS)) as usize) & (ISC_COARSE_HASH_SIZE - 1)
    }

    #[inline]
    fn insert_4pel(&mut self, px: usize, py: usize, p0: Pel, p1: Pel, p2: Pel, p3: Pel, shift: u32) {
        let is_flat = p0 == p1 && p1 == p2 && p2 == p3;
        if is_flat && (px & 3) != 0 {
            return;
        }
        let slot = HashSlot {
            x: px as u16,
            y: py as u16,
            gen: self.gen,
        };

        let he = Self::hash_exact(p0, p1, p2, p3);
        let we = (self.exact_wr[he] as usize) & (ISC_HASH_WAYS - 1);
        self.exact_tbl[he][we] = slot;
        self.exact_wr[he] = (we as u8).wrapping_add(1);

        let hc = Self::hash_coarse(p0, p1, p2, p3, shift);
        let wc = (self.coarse_wr[hc] as usize) & (ISC_HASH_WAYS - 1);
        self.coarse_tbl[hc][wc] = slot;
        self.coarse_wr[hc] = (wc as u8).wrapping_add(1);

        self.has_entries = true;
    }

    /// Incrementally index a newly reconstructed & committed CU `(x, y, w, h)` in the current LCU row.
    pub fn index_cu(&mut self, rec_pic: &Avs3Pic, x: usize, y: usize, w: usize, h: usize) {
        if w < 4 || h == 0 || x >= rec_pic.coded_w || y >= rec_pic.coded_h {
            return;
        }
        let shift = (rec_pic.bit_depth - 6).max(0) as u32;
        let x_end = (x + w).min(rec_pic.coded_w);
        let y_end = (y + h).min(rec_pic.coded_h);
        if x_end < 4 {
            return;
        }
        let max_px = x_end - 4;
        let cur_scu_x = x >> 2;
        for py in y..y_end {
            /* Also index up to 3 pixels left of CU boundary ONLY if already coded in SAME patch */
            let min_px = if x >= 3 {
                let sy = py >> 2;
                let cur_patch_id = rec_pic.patch_id[sy * rec_pic.scu_w + cur_scu_x];
                let scu_l = sy * rec_pic.scu_w + ((x - 3) >> 2);
                if rec_pic.coded_flag[scu_l] != 0 && rec_pic.patch_id[scu_l] == cur_patch_id {
                    x - 3
                } else {
                    x
                }
            } else {
                x
            };
            let row_off = rec_pic.y_origin + py * rec_pic.stride_y;
            let row = &rec_pic.y_buf[row_off..row_off + x_end];
            for px in min_px..=max_px {
                self.insert_4pel(px, py, row[px], row[px + 1], row[px + 2], row[px + 3], shift);
            }
        }
    }
}

/// Summary statistics returned by `isc_os_search_cu_into`.
#[derive(Debug, Clone, Copy, Default)]
pub struct IscSearchStats {
    pub parts_start: u32,
    pub parts_len: u16,
    pub sse_y: u64,
    pub sse_u: u64,
    pub sse_v: u64,
    pub est_bits: f64,
    pub rd_cost: f64,
}

/// Owned result returned by the convenience wrapper `isc_os_search_cu`.
#[derive(Debug, Clone)]
pub struct IscSearchResult {
    pub parts: Vec<IscPart>,
    pub pred_y: Vec<Pel>,
    pub pred_u: Vec<Pel>,
    pub pred_v: Vec<Pel>,
    pub sse_y: u64,
    pub sse_u: u64,
    pub sse_v: u64,
    pub est_bits: f64,
    pub rd_cost: f64,
}

#[inline]
fn sq_diff(a: Pel, b: Pel) -> u64 {
    let d = a as i64 - b as i64;
    (d * d) as u64
}

#[inline]
fn push_cand(cands: &mut [Mv; 48], n: &mut usize, sv: Mv) {
    if *n >= cands.len() || !is_isc_sv_encodable(sv) {
        return;
    }
    for existing in &cands[..*n] {
        if *existing == sv {
            return;
        }
    }
    cands[*n] = sv;
    *n += 1;
}

/// Zero-allocation deterministic encoder ISC OS string search writing winning `IscPart`s
/// into `out_parts` (appending at the end and returning `(parts_start, parts_len)`) and
/// writing exact normative reconstructed samples into `pred_y` (and `pred_u`/`pred_v` when
/// `has_chroma` is `true`).
///
/// Returns `None` if no valid ISC OS coding fits the normative budget or beats `max_rd_cost`.
#[allow(clippy::too_many_arguments)]
pub fn isc_os_search_cu_into(
    orig_pic: &Avs3Pic,
    rec_pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    pht: &Avs3PatchHdr,
    table: &IntraHmvpTable,
    scratch: &mut IscSearchScratch,
    x_cu: usize,
    y_cu: usize,
    w: usize,
    h: usize,
    has_chroma: bool,
    patch_id: u16,
    lambda_sse: f64,
    max_rd_cost: f64,
    out_parts: &mut Vec<IscPart>,
    pred_y: &mut [Pel],
    stride_y: usize,
    mut pred_u: Option<(&mut [Pel], usize)>,
    mut pred_v: Option<(&mut [Pel], usize)>,
) -> Option<IscSearchStats> {
    if !(4..=ISC_MAX_CU_SIZE).contains(&w)
        || !(4..=ISC_MAX_CU_SIZE).contains(&h)
        || !w.is_power_of_two()
        || !h.is_power_of_two()
    {
        return None;
    }

    let total_pixels = w * h;
    let max_budget = total_pixels >> 2;
    let cw = w >> 1;
    let ch = h >> 1;
    let bit_depth = rec_pic.bit_depth;
    let shift = (bit_depth - 6).max(0) as u32;
    let bounds = IscCuBounds::new(sqh, rec_pic, pht, x_cu, y_cu, w, h, patch_id);

    /* Load original CU samples into stack buffers for cache-hot access */
    let mut orig_y = [0 as Pel; ISC_MAX_CU_PIXELS];
    let mut orig_u = [0 as Pel; ISC_MAX_CU_PIXELS / 4];
    let mut orig_v = [0 as Pel; ISC_MAX_CU_PIXELS / 4];
    for y in 0..h {
        let s0 = orig_pic.y_origin + (y_cu + y) * orig_pic.stride_y + x_cu;
        orig_y[y * w..y * w + w].copy_from_slice(&orig_pic.y_buf[s0..s0 + w]);
    }
    if has_chroma {
        let cx0 = x_cu >> 1;
        let cy0 = y_cu >> 1;
        for y in 0..ch {
            let s0 = orig_pic.c_origin + (cy0 + y) * orig_pic.stride_c + cx0;
            orig_u[y * cw..y * cw + cw].copy_from_slice(&orig_pic.u_buf[s0..s0 + cw]);
            orig_v[y * cw..y * cw + cw].copy_from_slice(&orig_pic.v_buf[s0..s0 + cw]);
        }
    }

    let mut cur_rec_y = [0 as Pel; ISC_MAX_CU_PIXELS];
    let mut cur_rec_u = [0 as Pel; ISC_MAX_CU_PIXELS / 4];
    let mut cur_rec_v = [0 as Pel; ISC_MAX_CU_PIXELS / 4];
    let mut parts_buf = [IscPart::default(); ISC_MAX_PARTS];
    let mut num_parts = 0usize;
    let mut budget_used = 0usize;
    let mut str_pos = 0usize;
    let mut prev_sv = Mv::ZERO;
    let mut total_sse_y = 0u64;
    let mut total_sse_u = 0u64;
    let mut total_sse_v = 0u64;
    let mut total_bits = 2.0f64; // CU mode flag overhead (~isc_ibc_cu_flag + ibc_cu_flag)

    let x0_i = x_cu as i32;
    let y0_i = y_cu as i32;
    let x1_i = x0_i + w as i32;
    let y1_i = y0_i + h as i32;
    let num_hmvp = table.cnt.min(table.max_cand).min(AVS3_MAX_INTRA_HMVP_CAND);

    /* Per-4-pel early stopping thresholds scaled to lambda */
    let chunk_abort_first = (lambda_sse * 48.0).max(64.0) as u64;
    let chunk_abort_ext = (lambda_sse * 24.0).max(32.0) as u64;
    let unmatched_pel_y_cost = lambda_sse * (bit_depth as f64);
    let unmatched_pel_yuv_cost = lambda_sse * ((bit_depth * 3) as f64);

    while str_pos < total_pixels {
        /* Early RD abort against best competing mode */
        let running_rd =
            (total_sse_y + total_sse_u + total_sse_v) as f64 + lambda_sse * total_bits;
        if running_rd >= max_rd_cost {
            return None;
        }

        let (x_start, y_start) = isc_trav_scan_xy(w, str_pos);
        let x_left = if (y_start & 1) == 0 {
            x_start
        } else {
            x_start - 3
        };
        let gx_left = (x_cu + x_left) as i32;
        let gy_start = (y_cu + y_start) as i32;

        /* 1. Assemble deduplicated deterministic candidate SVs */
        let mut cands = [Mv::ZERO; 48];
        let mut num_cands = 0usize;

        // Priority 1: sv_above (0, -1) — 1 bit!
        push_cand(&mut cands, &mut num_cands, Mv::new(0, -1));
        // Priority 2: previous part's SV
        if prev_sv != Mv::ZERO {
            push_cand(&mut cands, &mut num_cands, prev_sv);
        }
        // Priority 3: IntraHmvpTable recent SVs (newest first for better hit priority)
        for idx in (0..num_hmvp).rev() {
            let bv = table.list[idx].bv;
            push_cand(&mut cands, &mut num_cands, Mv::new(bv.x >> 2, bv.y >> 2));
        }
        // Priority 4: 4-pel horizontal hash hits (exact + coarse) in current/left-N LCU row
        let row_o = y_start * w + x_left;
        let p0 = orig_y[row_o];
        let p1 = orig_y[row_o + 1];
        let p2 = orig_y[row_o + 2];
        let p3 = orig_y[row_o + 3];
        if scratch.has_entries {
            let he = IscSearchScratch::hash_exact(p0, p1, p2, p3);
            let we = (scratch.exact_wr[he] as usize) & (ISC_HASH_WAYS - 1);
            for k in 0..ISC_HASH_WAYS {
                let slot = scratch.exact_tbl[he][we.wrapping_sub(1 + k) & (ISC_HASH_WAYS - 1)];
                if slot.gen == scratch.gen {
                    let dx = slot.x as i32 - gx_left;
                    let dy = slot.y as i32 - gy_start;
                    push_cand(&mut cands, &mut num_cands, Mv::new(dx as i16, dy as i16));
                }
            }
            let hc = IscSearchScratch::hash_coarse(p0, p1, p2, p3, shift);
            let wc = (scratch.coarse_wr[hc] as usize) & (ISC_HASH_WAYS - 1);
            for k in 0..ISC_HASH_WAYS {
                let slot = scratch.coarse_tbl[hc][wc.wrapping_sub(1 + k) & (ISC_HASH_WAYS - 1)];
                if slot.gen == scratch.gen {
                    let dx = slot.x as i32 - gx_left;
                    let dy = slot.y as i32 - gy_start;
                    push_cand(&mut cands, &mut num_cands, Mv::new(dx as i16, dy as i16));
                }
            }
        }
        // Priority 5: Intra-CU vertical self-match rows above y_start
        for y_prev in (y_start.saturating_sub(8)..y_start).rev() {
            let dy = y_prev as i32 - y_start as i32;
            push_cand(&mut cands, &mut num_cands, Mv::new(0, dy as i16));
        }
        // Priority 6: Standard small local spatial SVs
        let local_svs: [(i16, i16); 12] = [
            (-4, 0),
            (-8, 0),
            (-16, 0),
            (-32, 0),
            (0, -2),
            (0, -4),
            (0, -8),
            (0, -16),
            (-(w as i16), 0),
            (0, -(h as i16)),
            (4, 0),
            (8, 0),
        ];
        for (dx, dy) in local_svs {
            push_cand(&mut cands, &mut num_cands, Mv::new(dx, dy));
        }
        // Priority 7: Local fallback scan when hash table has not been populated
        if !scratch.has_entries {
            for dx in [-12i16, -20, -24, -48, -64] {
                push_cand(&mut cands, &mut num_cands, Mv::new(dx, 0));
            }
            for dy in [-3i16, -6, -12, -24] {
                push_cand(&mut cands, &mut num_cands, Mv::new(0, dy));
            }
        }

        /* 2. Evaluate matched strings (match_type == 1) across all candidates */
        let mut best_part: Option<IscPart> = None;
        let mut best_cost_per_pel = f64::INFINITY;
        let mut best_part_sse = (0u64, 0u64, 0u64);
        let mut best_part_bits = 0.0f64;
        let mut best_part_budget = 0usize;

        /* Track top-4 candidates by initial 4-pel SSE for optional partial-match evaluation */
        let mut top_partial = [(Mv::ZERO, u64::MAX); 4];
        let mut num_partial_cands = 0usize;

        for &sv in &cands[..num_cands] {
            let (sv_above, sv_recent, sv_recent_idx) = isc_encode_sv_flags(sv, table);
            let sv_bits = isc_est_sv_bits(sv, sv_above, sv_recent, sv_recent_idx);
            let may_self_overlap = sv.y < 0 && (sv.x.unsigned_abs() as usize) < w;

            let mut cur_vpdu: Option<(i32, i32)> = None;
            let mut cum_sy = 0u64;
            let mut cum_su = 0u64;
            let mut cum_sv = 0u64;
            let mut len = 0usize;
            let mut bad_streak = 0u8;

            while str_pos + len < total_pixels {
                let mut chunk_sy = 0u64;
                let mut chunk_su = 0u64;
                let mut chunk_sv = 0u64;
                let mut chunk_valid = true;

                for k in 0..4usize {
                    let cur_pos = str_pos + len + k;
                    let (xj, yj) = isc_trav_scan_xy(w, cur_pos);
                    if !bounds.is_ref_pixel_valid(rec_pic, str_pos, cur_pos, xj, yj, sv, &mut cur_vpdu) {
                        chunk_valid = false;
                        break;
                    }

                    let rx = x0_i + xj as i32 + sv.x as i32;
                    let ry = y0_i + yj as i32 + sv.y as i32;
                    let in_cu = rx >= x0_i && rx < x1_i && ry >= y0_i && ry < y1_i;

                    let ref_y = if in_cu {
                        let lx = (rx - x0_i) as usize;
                        let ly = (ry - y0_i) as usize;
                        if may_self_overlap && isc_xy_to_trav_pos(w, lx, ly) >= str_pos {
                            scratch.tmp_y[ly * w + lx]
                        } else {
                            cur_rec_y[ly * w + lx]
                        }
                    } else {
                        rec_pic.y_buf[rec_pic.y_origin + (ry as usize) * rec_pic.stride_y + (rx as usize)]
                    };
                    if may_self_overlap {
                        scratch.tmp_y[yj * w + xj] = ref_y;
                    }
                    chunk_sy += sq_diff(orig_y[yj * w + xj], ref_y);

                    if has_chroma && (xj & 1) == 0 && (yj & 1) == 0 {
                        let cx = xj >> 1;
                        let cy = yj >> 1;
                        let (ref_u, ref_v) = if in_cu {
                            let lrx = (rx - x0_i) as usize;
                            let lry = (ry - y0_i) as usize;
                            let rcx = lrx >> 1;
                            let rcy = lry >> 1;
                            if may_self_overlap
                                && isc_xy_to_trav_pos(w, lrx & !1, lry & !1) >= str_pos
                            {
                                (scratch.tmp_u[rcy * cw + rcx], scratch.tmp_v[rcy * cw + rcx])
                            } else {
                                (cur_rec_u[rcy * cw + rcx], cur_rec_v[rcy * cw + rcx])
                            }
                        } else {
                            let rcx = (rx as usize) >> 1;
                            let rcy = (ry as usize) >> 1;
                            let off = rec_pic.c_origin + rcy * rec_pic.stride_c + rcx;
                            (rec_pic.u_buf[off], rec_pic.v_buf[off])
                        };
                        if may_self_overlap {
                            scratch.tmp_u[cy * cw + cx] = ref_u;
                            scratch.tmp_v[cy * cw + cx] = ref_v;
                        }
                        chunk_su += sq_diff(orig_u[cy * cw + cx], ref_u);
                        chunk_sv += sq_diff(orig_v[cy * cw + cx], ref_v);
                    }
                }

                if !chunk_valid {
                    break;
                }

                let chunk_sse = chunk_sy + chunk_su + chunk_sv;
                if len == 0 {
                    /* Record candidate for partial-match pass */
                    if num_partial_cands < 4 {
                        top_partial[num_partial_cands] = (sv, chunk_sse);
                        num_partial_cands += 1;
                    } else {
                        let mut worst_i = 0usize;
                        for idx in 1..4 {
                            if top_partial[idx].1 > top_partial[worst_i].1 {
                                worst_i = idx;
                            }
                        }
                        if chunk_sse < top_partial[worst_i].1 {
                            top_partial[worst_i] = (sv, chunk_sse);
                        }
                    }
                }

                len += 4;
                cum_sy += chunk_sy;
                cum_su += chunk_su;
                cum_sv += chunk_sv;

                /* Check normative budget including splits and >=1 remaining part */
                let splits = isc_count_no_overlap_splits(w, str_pos, len, sv);
                let rem_after = total_pixels - (str_pos + len);
                let part_budget = 1 + splits;
                let min_rem_budget = usize::from(rem_after > 0);
                if budget_used + part_budget + min_rem_budget > max_budget {
                    break;
                }

                let cur_rem_q = (total_pixels - str_pos) >> 2;
                let next_rem_q = rem_after >> 2;
                let p_bits = 1.0 + isc_est_next_rem_bits(cur_rem_q, next_rem_q) + sv_bits;
                let p_sse = cum_sy + cum_su + cum_sv;
                let cost_per_pel = (p_sse as f64 + lambda_sse * p_bits) / (len as f64);

                if cost_per_pel < best_cost_per_pel {
                    best_cost_per_pel = cost_per_pel;
                    best_part_sse = (cum_sy, cum_su, cum_sv);
                    best_part_bits = p_bits;
                    best_part_budget = part_budget;
                    best_part = Some(IscPart {
                        match_type: 1,
                        len: len as u16,
                        pixel_match: [1; 4],
                        sv_above,
                        sv_recent,
                        sv_recent_idx,
                        sv,
                        unmatched_y: [0; 4],
                        unmatched_cb: [0; 4],
                        unmatched_cr: [0; 4],
                    });
                }

                if len == 4 && chunk_sse > chunk_abort_first && best_part.is_some() {
                    break;
                }
                if len > 4 {
                    if chunk_sse > chunk_abort_ext {
                        bad_streak += 1;
                        if bad_streak >= 2 || chunk_sse > chunk_abort_first {
                            break;
                        }
                    } else {
                        bad_streak = 0;
                    }
                }
            }
        }

        /* 3. Evaluate 4-pixel partial/unmatched fallback (match_type == 0) */
        let rem_after_4 = total_pixels - (str_pos + 4);
        let min_rem_budget_4 = usize::from(rem_after_4 > 0);

        /* 3a. All-unmatched 4-pixel part (exact lossless pixels, budget = 4) */
        if budget_used + 4 + min_rem_budget_4 <= max_budget {
            let mut u_part = IscPart {
                match_type: 0,
                len: 4,
                pixel_match: [0; 4],
                sv_above: false,
                sv_recent: false,
                sv_recent_idx: 0,
                sv: Mv::ZERO,
                unmatched_y: [0; 4],
                unmatched_cb: [0; 4],
                unmatched_cr: [0; 4],
            };
            for j in 0..4usize {
                let (xj, yj) = isc_trav_scan_xy(w, str_pos + j);
                u_part.unmatched_y[j] = orig_y[yj * w + xj];
                if has_chroma && (xj & 1) == 0 && (yj & 1) == 0 {
                    let c_idx = (yj >> 1) * cw + (xj >> 1);
                    u_part.unmatched_cb[j] = orig_u[c_idx];
                    u_part.unmatched_cr[j] = orig_v[c_idx];
                }
            }
            let p_bits = isc_est_part_bits(w, h, str_pos, &u_part, has_chroma, bit_depth);
            let cost_per_pel = (lambda_sse * p_bits) / 4.0;
            if cost_per_pel < best_cost_per_pel {
                best_cost_per_pel = cost_per_pel;
                best_part_sse = (0, 0, 0);
                best_part_bits = p_bits;
                best_part_budget = 4;
                best_part = Some(u_part);
            }
        }

        /* 3b. Partial match (1..=3 matched + 3..=1 unmatched) using top candidate SVs */
        for &(sv, _) in &top_partial[..num_partial_cands] {
            let mut cur_vpdu: Option<(i32, i32)> = None;
            let mut pm = [0u8; 4];
            let mut u_y = [0 as Pel; 4];
            let mut u_cb = [0 as Pel; 4];
            let mut u_cr = [0 as Pel; 4];
            let mut sy = 0u64;
            let mut su = 0u64;
            let mut sv_e = 0u64;
            let mut num_matched = 0usize;

            for j in 0..4usize {
                let cur_pos = str_pos + j;
                let (xj, yj) = isc_trav_scan_xy(w, cur_pos);
                let even_c = has_chroma && (xj & 1) == 0 && (yj & 1) == 0;
                u_y[j] = orig_y[yj * w + xj];
                if even_c {
                    let c_idx = (yj >> 1) * cw + (xj >> 1);
                    u_cb[j] = orig_u[c_idx];
                    u_cr[j] = orig_v[c_idx];
                }

                let mut test_vpdu = cur_vpdu;
                if bounds.is_ref_pixel_valid(rec_pic, str_pos, cur_pos, xj, yj, sv, &mut test_vpdu) {
                    let rx = x0_i + xj as i32 + sv.x as i32;
                    let ry = y0_i + yj as i32 + sv.y as i32;
                    let in_cu = rx >= x0_i && rx < x1_i && ry >= y0_i && ry < y1_i;
                    let ref_y = if in_cu {
                        cur_rec_y[(ry - y0_i) as usize * w + (rx - x0_i) as usize]
                    } else {
                        rec_pic.y_buf[rec_pic.y_origin + (ry as usize) * rec_pic.stride_y + (rx as usize)]
                    };
                    let psy = sq_diff(orig_y[yj * w + xj], ref_y);
                    let (psu, psv) = if even_c {
                        let (ru, rv) = if in_cu {
                            let c_idx = (((ry - y0_i) as usize) >> 1) * cw + (((rx - x0_i) as usize) >> 1);
                            (cur_rec_u[c_idx], cur_rec_v[c_idx])
                        } else {
                            let off = rec_pic.c_origin
                                + ((ry as usize) >> 1) * rec_pic.stride_c
                                + ((rx as usize) >> 1);
                            (rec_pic.u_buf[off], rec_pic.v_buf[off])
                        };
                        let c_idx = (yj >> 1) * cw + (xj >> 1);
                        (sq_diff(orig_u[c_idx], ru), sq_diff(orig_v[c_idx], rv))
                    } else {
                        (0, 0)
                    };
                    let pel_thresh = if even_c {
                        unmatched_pel_yuv_cost
                    } else {
                        unmatched_pel_y_cost
                    };
                    if ((psy + psu + psv) as f64) < pel_thresh {
                        pm[j] = 1;
                        cur_vpdu = test_vpdu;
                        sy += psy;
                        su += psu;
                        sv_e += psv;
                        num_matched += 1;
                    }
                }
            }

            if (1..=3).contains(&num_matched) {
                let num_unmatched = 4 - num_matched;
                let part_budget = 1 + num_unmatched;
                if budget_used + part_budget + min_rem_budget_4 <= max_budget {
                    let (sv_above, sv_recent, sv_recent_idx) = isc_encode_sv_flags(sv, table);
                    let p_part = IscPart {
                        match_type: 0,
                        len: 4,
                        pixel_match: pm,
                        sv_above,
                        sv_recent,
                        sv_recent_idx,
                        sv,
                        unmatched_y: u_y,
                        unmatched_cb: u_cb,
                        unmatched_cr: u_cr,
                    };
                    let p_bits = isc_est_part_bits(w, h, str_pos, &p_part, has_chroma, bit_depth);
                    let cost_per_pel = ((sy + su + sv_e) as f64 + lambda_sse * p_bits) / 4.0;
                    if cost_per_pel < best_cost_per_pel {
                        best_cost_per_pel = cost_per_pel;
                        best_part_sse = (sy, su, sv_e);
                        best_part_bits = p_bits;
                        best_part_budget = part_budget;
                        best_part = Some(p_part);
                    }
                }
            }
        }

        /* 4. Commit winning part or abort if no legal part fits budget */
        let chosen = best_part?;
        parts_buf[num_parts] = chosen;
        num_parts += 1;
        budget_used += best_part_budget;
        total_sse_y += best_part_sse.0;
        total_sse_u += best_part_sse.1;
        total_sse_v += best_part_sse.2;
        total_bits += best_part_bits;

        let part_len = if chosen.match_type != 0 {
            prev_sv = chosen.sv;
            chosen.len as usize
        } else {
            if chosen.pixel_match.iter().any(|&m| m != 0) {
                prev_sv = chosen.sv;
            }
            4
        };

        /* Update local cur_rec_y/u/v in exact normative TravScan order */
        for j in 0..part_len {
            let (xj, yj) = isc_trav_scan_xy(w, str_pos + j);
            let is_matched = chosen.match_type != 0 || chosen.pixel_match[j] != 0;
            if is_matched {
                let rx = x0_i + xj as i32 + chosen.sv.x as i32;
                let ry = y0_i + yj as i32 + chosen.sv.y as i32;
                let in_cu = rx >= x0_i && rx < x1_i && ry >= y0_i && ry < y1_i;
                cur_rec_y[yj * w + xj] = if in_cu {
                    cur_rec_y[(ry - y0_i) as usize * w + (rx - x0_i) as usize]
                } else {
                    rec_pic.y_buf[rec_pic.y_origin + (ry as usize) * rec_pic.stride_y + (rx as usize)]
                };
                if has_chroma && (xj & 1) == 0 && (yj & 1) == 0 {
                    let c_dst = (yj >> 1) * cw + (xj >> 1);
                    if in_cu {
                        let c_src =
                            (((ry - y0_i) as usize) >> 1) * cw + (((rx - x0_i) as usize) >> 1);
                        cur_rec_u[c_dst] = cur_rec_u[c_src];
                        cur_rec_v[c_dst] = cur_rec_v[c_src];
                    } else {
                        let off = rec_pic.c_origin
                            + ((ry as usize) >> 1) * rec_pic.stride_c
                            + ((rx as usize) >> 1);
                        cur_rec_u[c_dst] = rec_pic.u_buf[off];
                        cur_rec_v[c_dst] = rec_pic.v_buf[off];
                    }
                }
            } else {
                cur_rec_y[yj * w + xj] = chosen.unmatched_y[j];
                if has_chroma && (xj & 1) == 0 && (yj & 1) == 0 {
                    let c_dst = (yj >> 1) * cw + (xj >> 1);
                    cur_rec_u[c_dst] = chosen.unmatched_cb[j];
                    cur_rec_v[c_dst] = chosen.unmatched_cr[j];
                }
            }
        }

        str_pos += part_len;
    }

    let final_rd = (total_sse_y + total_sse_u + total_sse_v) as f64 + lambda_sse * total_bits;
    if final_rd >= max_rd_cost {
        return None;
    }

    let slice = &parts_buf[..num_parts];
    debug_assert!(
        is_isc_cu_valid(sqh, rec_pic, pht, table, x_cu, y_cu, w, h, patch_id, slice),
        "isc_os_search_cu_into produced invalid ISC OS parts"
    );

    /* Copy reconstructed samples to caller prediction buffers */
    for y in 0..h {
        pred_y[y * stride_y..y * stride_y + w].copy_from_slice(&cur_rec_y[y * w..y * w + w]);
    }
    if has_chroma {
        if let Some((ref mut pu, su)) = pred_u {
            for y in 0..ch {
                pu[y * su..y * su + cw].copy_from_slice(&cur_rec_u[y * cw..y * cw + cw]);
            }
        }
        if let Some((ref mut pv, sv)) = pred_v {
            for y in 0..ch {
                pv[y * sv..y * sv + cw].copy_from_slice(&cur_rec_v[y * cw..y * cw + cw]);
            }
        }
    }

    let parts_start = out_parts.len() as u32;
    out_parts.extend_from_slice(slice);

    Some(IscSearchStats {
        parts_start,
        parts_len: num_parts as u16,
        sse_y: total_sse_y,
        sse_u: total_sse_u,
        sse_v: total_sse_v,
        est_bits: total_bits,
        rd_cost: final_rd,
    })
}

/// Convenience wrapper over `isc_os_search_cu_into` returning owned `Vec` buffers.
#[allow(clippy::too_many_arguments)]
pub fn isc_os_search_cu(
    orig_pic: &Avs3Pic,
    rec_pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    pht: &Avs3PatchHdr,
    table: &IntraHmvpTable,
    scratch: &mut IscSearchScratch,
    x_cu: usize,
    y_cu: usize,
    w: usize,
    h: usize,
    has_chroma: bool,
    patch_id: u16,
    lambda_sse: f64,
    max_rd_cost: f64,
) -> Option<IscSearchResult> {
    let mut parts = Vec::with_capacity(16);
    let mut pred_y = vec![0 as Pel; w * h];
    let (cw, ch) = (w >> 1, h >> 1);
    let mut pred_u = if has_chroma {
        vec![0 as Pel; cw * ch]
    } else {
        Vec::new()
    };
    let mut pred_v = if has_chroma {
        vec![0 as Pel; cw * ch]
    } else {
        Vec::new()
    };

    let stats = isc_os_search_cu_into(
        orig_pic,
        rec_pic,
        sqh,
        pht,
        table,
        scratch,
        x_cu,
        y_cu,
        w,
        h,
        has_chroma,
        patch_id,
        lambda_sse,
        max_rd_cost,
        &mut parts,
        &mut pred_y,
        w,
        if has_chroma {
            Some((&mut pred_u, cw))
        } else {
            None
        },
        if has_chroma {
            Some((&mut pred_v, cw))
        } else {
            None
        },
    )?;

    Some(IscSearchResult {
        parts,
        pred_y,
        pred_u,
        pred_v,
        sse_y: stats.sse_y,
        sse_u: stats.sse_u,
        sse_v: stats.sse_v,
        est_bits: stats.est_bits,
        rd_cost: stats.rd_cost,
    })
}

/* =========================================================================
 * Unit Tests
 * ========================================================================= */

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::Bitstream;
    use crate::cabac_syntax::cabac_encode_isc_os_cu;
    use crate::hls::{patch_hdr_init, pic_hdr_init, sqh_init};
    use crate::ibc::derive_cbvp_all;
    use crate::maec::MaecEncoder;
    use crate::types::{Avs3Cfg, PicType, PredMode, TreeComp};

    #[test]
    fn test_trav_scan_all_16_shapes() {
        let mut buf = [(0u8, 0u8); ISC_MAX_CU_PIXELS];
        for &w in &[4usize, 8, 16, 32] {
            for &h in &[4usize, 8, 16, 32] {
                let total = w * h;
                isc_build_trav_scan(w, h, &mut buf[..total]);
                let mut visited = vec![false; total];
                for pos in 0..total {
                    let (x, y) = isc_trav_scan_xy(w, pos);
                    assert_eq!((x as u8, y as u8), buf[pos], "shape {w}x{h} pos={pos}");
                    assert_eq!(isc_xy_to_trav_pos(w, x, y), pos);
                    assert!(x < w && y < h);
                    assert!(!visited[y * w + x], "duplicate ({x},{y}) in {w}x{h}");
                    visited[y * w + x] = true;
                }
                assert!(visited.into_iter().all(|v| v));

                /* Verify snake direction on row 0 (L->R) and row 1 (R->L) */
                assert_eq!(isc_trav_scan_xy(w, 0), (0, 0));
                assert_eq!(isc_trav_scan_xy(w, w - 1), (w - 1, 0));
                assert_eq!(isc_trav_scan_xy(w, w), (w - 1, 1));
                assert_eq!(isc_trav_scan_xy(w, 2 * w - 1), (0, 1));
            }
        }
    }

    #[test]
    fn test_no_overlap_splits_and_budget() {
        /* 8x8 CU, sv=(0,-1), full 64-pel string from pos=0 -> 8 rows = 7 splits -> budget 1+7=8 <= 16 */
        assert_eq!(isc_count_no_overlap_splits(8, 0, 64, Mv::new(0, -1)), 7);
        /* sv=(0,-2), 64-pel string from pos=0 -> 16-pel chunks = 4 chunks = 3 splits */
        assert_eq!(isc_count_no_overlap_splits(8, 0, 64, Mv::new(0, -2)), 3);
        /* sv=(-8,-1) (|sv.x| >= w) -> 0 splits */
        assert_eq!(isc_count_no_overlap_splits(8, 0, 64, Mv::new(-8, -1)), 0);
        /* Mid-row start on odd row y=1, x=3 (pos=12), len=8, sv=(0,-1): row_rem=4 -> 1 split */
        assert_eq!(isc_count_no_overlap_splits(8, 12, 8, Mv::new(0, -1)), 1);

        /* 4x4 CU budget is 16/4 = 4:
         * - 1 matched string len=16 with sv=(0,-1) -> 1 + 3 = 4 <= 4 (LEGAL)
         * - 1 all-unmatched part (cost 4) + 1 matched string len=12 (cost >=1) -> >=5 > 4 (ILLEGAL) */
        let legal_4x4 = [IscPart {
            match_type: 1,
            len: 16,
            pixel_match: [1; 4],
            sv_above: true,
            sv: Mv::new(0, -1),
            ..IscPart::default()
        }];
        assert!(isc_validate_parts_budget(4, 4, &legal_4x4));

        let illegal_4x4 = [
            IscPart {
                match_type: 0,
                len: 4,
                pixel_match: [0; 4],
                ..IscPart::default()
            },
            IscPart {
                match_type: 1,
                len: 12,
                pixel_match: [1; 4],
                sv: Mv::new(-4, 0),
                ..IscPart::default()
            },
        ];
        assert!(!isc_validate_parts_budget(4, 4, &illegal_4x4));
    }

    #[test]
    fn test_isc_legality_vpdu_lcu128_sign_and_self_overlap() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 128;
        cfg.lcu_size = 128;
        cfg.isc_enable = true;
        cfg.num_intra_hmvp_cand = 12;
        let sqh = sqh_init(&cfg).unwrap();
        let ph = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 27);
        let pht = patch_hdr_init(&sqh, &ph, 0);
        let mut pic = Avs3Pic::new(256, 128, 128, 8, true);

        /* Mark left LCU (0..128, 0..128) reconstructed in patch 0 */
        for sy in 0..32 {
            for sx in 0..32 {
                let idx = sy * pic.scu_w + sx;
                pic.coded_flag[idx] = 1;
                pic.patch_id[idx] = 0;
            }
        }

        /* Table 40 sign constraint: sv.y > 0 requires sv.x < 0 */
        assert!(!is_isc_sv_encodable(Mv::ZERO));
        assert!(!is_isc_sv_encodable(Mv::new(0, 1)));
        assert!(!is_isc_sv_encodable(Mv::new(4, 2)));
        assert!(is_isc_sv_encodable(Mv::new(-4, 2)));
        assert!(is_isc_sv_encodable(Mv::new(4, -1)));

        /* CU at (128, 0) size 16x8:
         * - ref in left LCU TL VPDU (0, 0) via sv=(-128, 0) -> ILLEGAL (colocated 64x64 == cur VPDU)
         * - ref in left LCU TR VPDU (64, 0) via sv=(-64, 0) -> LEGAL
         * - ref straddling VPDU boundary (60..76, 0) via sv=(-68, 0) -> ILLEGAL */
        let mk = |len: u16, sv: Mv| IscPart {
            match_type: 1,
            len,
            pixel_match: [1; 4],
            sv,
            ..IscPart::default()
        };
        assert!(!is_isc_part_valid(&sqh, &pic, &pht, 128, 0, 16, 8, 0, 0, &mk(16, Mv::new(-128, 0))));
        assert!(is_isc_part_valid(&sqh, &pic, &pht, 128, 0, 16, 8, 0, 0, &mk(16, Mv::new(-64, 0))));
        assert!(!is_isc_part_valid(&sqh, &pic, &pht, 128, 0, 16, 8, 0, 0, &mk(16, Mv::new(-68, 0))));

        /* sv.y >= 0 intra-CU self-overlap vs non-overlap at pos=4 (x=4, y=0) in 8x8 CU:
         * - sv=(-4, 0), len=4 -> refs (0..4, 0) all < str_pos=4 -> LEGAL
         * - sv=(-4, 0), len=8 -> covers pos 8..12 on row 1 (x=7..4, y=1) referencing (3..0, 1) uncoded -> ILLEGAL
         * - sv=(-2, 0), len=4 -> pos 6 (x=6,y=0) refs (4,0)=str_pos (inside current string!) -> ILLEGAL */
        assert!(is_isc_part_valid(&sqh, &pic, &pht, 128, 0, 8, 8, 0, 4, &mk(4, Mv::new(-4, 0))));
        assert!(!is_isc_part_valid(&sqh, &pic, &pht, 128, 0, 8, 8, 0, 4, &mk(4, Mv::new(-2, 0))));

        /* sv.y < 0 self-overlap at pos=8 (row 1) in 8x8 CU at (128, 0):
         * sv=(0, -1) len=16 reads row 0 (already coded) and row 1 (self-overlap) -> LEGAL! */
        let sv_above_part = IscPart {
            match_type: 1,
            len: 16,
            pixel_match: [1; 4],
            sv_above: true,
            sv: Mv::new(0, -1),
            ..IscPart::default()
        };
        assert!(is_isc_part_valid(&sqh, &pic, &pht, 128, 0, 8, 8, 0, 8, &sv_above_part));
    }

    #[test]
    fn test_isc_predict_self_copy_luma_chroma_8b_10b() {
        for &bd in &[8i32, 10i32] {
            let mut pic = Avs3Pic::new(64, 64, 128, bd, true);
            let scale = 1u16 << (bd - 8);
            /* Fill row y=7 above CU (16, 8) with distinct pattern */
            for x in 0..32usize {
                pic.y_row_mut(7)[x] = ((20 + x * 5) as Pel) * scale;
            }
            for cx in 0..16usize {
                pic.u_row_mut(3)[cx] = ((50 + cx * 4) as Pel) * scale;
                pic.v_row_mut(3)[cx] = ((180 - cx * 3) as Pel) * scale;
            }

            /* 8x4 CU at (16, 8):
             * Part 0: 4-pel partial [1, 0, 1, 1] at row 0 (16..20, 8), sv=(0,-1), j=1 unmatched
             * Part 1: matched len=28 with sv=(0,-1) covering rest of row 0 + rows 1, 2, 3 */
            let parts = [
                IscPart {
                    match_type: 0,
                    len: 4,
                    pixel_match: [1, 0, 1, 1],
                    sv_above: true,
                    sv: Mv::new(0, -1),
                    unmatched_y: [0, 211 * scale, 0, 0],
                    ..IscPart::default()
                },
                IscPart {
                    match_type: 1,
                    len: 28,
                    pixel_match: [1; 4],
                    sv_above: true,
                    sv: Mv::new(0, -1),
                    ..IscPart::default()
                },
            ];

            let mut py = [0 as Pel; 8 * 4];
            let mut pu = [0 as Pel; 4 * 2];
            let mut pv = [0 as Pel; 4 * 2];
            isc_os_predict_cu(
                &pic,
                16,
                8,
                8,
                4,
                &parts,
                &mut py,
                8,
                Some((&mut pu, 4)),
                Some((&mut pv, 4)),
            );

            /* Row 0 copies row y=7 except x=1 is unmatched 211*scale; rows 1..3 repeat row 0! */
            for y in 0..4usize {
                for x in 0..8usize {
                    let exp = if x == 1 {
                        211 * scale
                    } else {
                        ((20 + (16 + x) * 5) as Pel) * scale
                    };
                    assert_eq!(py[y * 8 + x], exp, "bd={bd} ({x},{y})");
                }
            }
            /* Chroma row 0 (y=0 -> ref y=7 -> cy=3) copies from pic; chroma row 1 (y=2 -> ref y=9 -> cy=0 in CU) repeats row 0! */
            for cy in 0..2usize {
                for cx in 0..4usize {
                    assert_eq!(pu[cy * 4 + cx], ((50 + (8 + cx) * 4) as Pel) * scale);
                    assert_eq!(pv[cy * 4 + cx], ((180 - (8 + cx) * 3) as Pel) * scale);
                }
            }
        }
    }

    #[test]
    fn test_isc_hmvp_update_and_ibc_cbvp_interop() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.lcu_size = 128;
        cfg.ibc_enable = true;
        cfg.isc_enable = true;
        cfg.num_intra_hmvp_cand = 12;
        let sqh = sqh_init(&cfg).unwrap();
        let mut pic = Avs3Pic::new(128, 128, 128, 8, true);

        let mut tab = IntraHmvpTable::new(12);
        /* 8x8 ISC CU at (0, 0):
         * - Part 0: match_type=0 (partial) -> MUST NOT update IntraHmvpTable
         * - Part 1: match_type=1, sv=(0,-1), len=4 -> MUST NOT update IntraHmvpTable
         * - Part 2: match_type=1, sv=(-4, 0), len=12 -> spans row 1 + row 2 -> non-rect! Updates table
         * - Part 3: match_type=1, sv=(-8, 0), len=44 -> updates table */
        let parts = [
            IscPart {
                match_type: 0,
                len: 4,
                pixel_match: [0; 4],
                ..IscPart::default()
            },
            IscPart {
                match_type: 1,
                len: 4,
                pixel_match: [1; 4],
                sv_above: true,
                sv: Mv::new(0, -1),
                ..IscPart::default()
            },
            IscPart {
                match_type: 1,
                len: 12,
                pixel_match: [1; 4],
                sv: Mv::new(-4, 0),
                ..IscPart::default()
            },
            IscPart {
                match_type: 1,
                len: 44,
                pixel_match: [1; 4],
                sv: Mv::new(-8, 0),
                ..IscPart::default()
            },
        ];

        isc_update_intra_hmvp(&mut tab, 0, 0, 8, &parts);
        assert!(tab.hbvp_not_empty);
        assert_eq!(tab.cnt, 2);
        assert_eq!(tab.list[0].bv, Mv::new(-16, 0));
        assert_eq!(tab.list[0].size, 12);
        assert_eq!(tab.list[1].bv, Mv::new(-32, 0));
        assert_eq!(tab.list[1].size, 44);

        /* Mark 8x8 ISC CU at (0, 0) coded and populate SCU SV / isc_cbvp_ok maps */
        for sy in 0..2 {
            for sx in 0..2 {
                let scu = sy * pic.scu_w + sx;
                pic.coded_flag[scu] = 1;
                pic.pred_mode[scu] = PredMode::Isc as u8;
                pic.patch_id[scu] = 0;
            }
        }
        isc_fill_scu_sv_map(&mut pic, 0, 0, 8, 8, &parts);
        /* SCU (0,0) bottom-left pixel is (0,3) -> pos=3*8+(8-1-0)=31 -> Part 3 (-8,0) -> (-32,0) in 1/4-pel */
        assert_eq!(pic.bv[0], Mv::new(-32, 0));
        assert_eq!(pic.isc_cbvp_ok[0], 1); // Part 3 starts mid-row (4,2) ends (0,7) -> non-rect!

        /* IBC CU at (8, 0) in P-picture checks Step 2b(2) at (x-4, y+h/2) = (4, 4) -> SCU (1,1) */
        let (cbvp_p, use_p) = derive_cbvp_all(&tab, &pic, &sqh, PicType::P, 8, 0, 8, 8, 0);
        assert!(use_p);
        /* Class 2 (left) filled by tab.list[0] or [1], Class 4 (top-left) not valid -> even idx 4 falls back to cand_a! */
        assert_eq!(cbvp_p[4], pic.bv[1 * pic.scu_w + 1]);

        /* IBC CU at (8, 0) in I-picture checks Step 2b(1) at (x-8, y+h/2) = (0, 4) -> SCU (0,1) */
        let (cbvp_i, use_i) = derive_cbvp_all(&tab, &pic, &sqh, PicType::I, 8, 0, 8, 8, 0);
        assert!(use_i);
        assert_eq!(cbvp_i[4], pic.bv[1 * pic.scu_w]);

        /* Verify newest-first ordering for isc_sv_recent_index (`0` = newest `list[cnt - 1]`) */
        assert_eq!(isc_encode_sv_flags(Mv::new(-8, 0), &tab), (false, true, 0));
        assert_eq!(isc_encode_sv_flags(Mv::new(-4, 0), &tab), (false, true, 1));
        assert_eq!(isc_encode_sv_flags(Mv::new(0, -1), &tab), (true, false, 0));
    }

    #[test]
    fn test_isc_search_cu_scc_roundtrip_8b_and_10b() {
        for &(bd, lcu_size) in &[(8i32, 128usize), (10i32, 64usize)] {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 128;
            cfg.height = 64;
            cfg.bit_depth = bd;
            cfg.sample_precision = bd;
            cfg.lcu_size = lcu_size;
            cfg.isc_enable = true;
            cfg.num_intra_hmvp_cand = 12;
            let sqh = sqh_init(&cfg).unwrap();
            let ph = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 27);
            let pht = patch_hdr_init(&sqh, &ph, 0);

            let mut orig = Avs3Pic::new(128, 64, lcu_size, bd, true);
            let mut rec = Avs3Pic::new(128, 64, lcu_size, bd, true);
            let scale = 1u16 << (bd - 8);

            /* Synthesize screen-content frame: repeated 16x16 UI tile + sharp text glyphs */
            for y in 0..64usize {
                for x in 0..128usize {
                    let tx = x % 16;
                    let ty = y % 16;
                    let yv = if tx == 0 || ty == 0 {
                        220 * scale
                    } else if (tx == 5 || tx == 10) && (3..=12).contains(&ty) {
                        24 * scale
                    } else if ty == 7 && (5..=10).contains(&tx) {
                        24 * scale
                    } else {
                        245 * scale
                    };
                    orig.y_row_mut(y as isize)[x] = yv;
                    rec.y_row_mut(y as isize)[x] = yv;
                }
            }
            for cy in 0..32usize {
                for cx in 0..64usize {
                    let tx = (cx * 2) % 16;
                    let uv = if tx < 8 { 110 * scale } else { 150 * scale };
                    let vv = if (cy % 8) < 4 { 120 * scale } else { 140 * scale };
                    orig.u_row_mut(cy as isize)[cx] = uv;
                    orig.v_row_mut(cy as isize)[cx] = vv;
                    rec.u_row_mut(cy as isize)[cx] = uv;
                    rec.v_row_mut(cy as isize)[cx] = vv;
                }
            }

            /* Mark left region (0..32, 0..32) already reconstructed and indexed */
            let mut scratch = IscSearchScratch::new();
            let mut tab = IntraHmvpTable::new(12);
            for sy in 0..8usize {
                for sx in 0..8usize {
                    let scu = sy * rec.scu_w + sx;
                    rec.coded_flag[scu] = 1;
                    rec.patch_id[scu] = 0;
                }
            }
            scratch.index_cu(&rec, 0, 0, 32, 32);

            /* Search 16x16 CU at (32, 0): identical to (16, 0) / (0, 0), should get 0 SSE! */
            let res = isc_os_search_cu(
                &orig,
                &rec,
                &sqh,
                &pht,
                &tab,
                &mut scratch,
                32,
                0,
                16,
                16,
                true,
                0,
                16.0,
                f64::INFINITY,
            )
            .expect("ISC search must find exact match on repeated SCC tile");

            assert!(is_isc_cu_valid(
                &sqh, &rec, &pht, &tab, 32, 0, 16, 16, 0, &res.parts
            ));
            assert_eq!(res.sse_y, 0, "bd={bd} expected 0 luma SSE on repeated SCC tile");
            assert_eq!(res.sse_u, 0, "bd={bd} expected 0 U SSE on repeated SCC tile");
            assert_eq!(res.sse_v, 0, "bd={bd} expected 0 V SSE on repeated SCC tile");

            /* Replay through normative decoder predictor and assert 0-LSB match */
            let mut dec_y = vec![0 as Pel; 16 * 16];
            let mut dec_u = vec![0 as Pel; 8 * 8];
            let mut dec_v = vec![0 as Pel; 8 * 8];
            isc_os_predict_cu(
                &rec,
                32,
                0,
                16,
                16,
                &res.parts,
                &mut dec_y,
                16,
                Some((&mut dec_u, 8)),
                Some((&mut dec_v, 8)),
            );
            assert_eq!(dec_y, res.pred_y);
            assert_eq!(dec_u, res.pred_u);
            assert_eq!(dec_v, res.pred_v);

            /* Verify CABAC encodes the generated parts without hitting any invariant assertion */
            let mut ae = MaecEncoder::new(PicType::I, 1024);
            cabac_encode_isc_os_cu(&mut ae, &sqh, 16, 16, TreeComp::LumaChroma, &res.parts);
            let mut bs = Bitstream::new();
            ae.finish(&mut bs);
            assert!(!bs.as_slice().is_empty());

            /* Commit CU, update IntraHmvpTable, and test a CU with unmatched pixels too */
            isc_update_intra_hmvp(&mut tab, 32, 0, 16, &res.parts);
            for sy in 0..4usize {
                for sx in 8..12usize {
                    let scu = sy * rec.scu_w + sx;
                    rec.coded_flag[scu] = 1;
                    rec.patch_id[scu] = 0;
                }
            }
            scratch.index_cu(&rec, 32, 0, 16, 16);

            /* Inject 2 unique outlier pixels at (48, 0) in orig to exercise partial/unmatched path */
            orig.y_row_mut(0)[49] = 133 * scale;
            orig.y_row_mut(2)[50] = 77 * scale;
            let res2 = isc_os_search_cu(
                &orig,
                &rec,
                &sqh,
                &pht,
                &tab,
                &mut scratch,
                48,
                0,
                16,
                16,
                true,
                0,
                1.0,
                f64::INFINITY,
            )
            .expect("ISC search must succeed with outlier pixels");
            assert!(is_isc_cu_valid(
                &sqh, &rec, &pht, &tab, 48, 0, 16, 16, 0, &res2.parts
            ));

            let mut dec_y2 = vec![0 as Pel; 16 * 16];
            let mut dec_u2 = vec![0 as Pel; 8 * 8];
            let mut dec_v2 = vec![0 as Pel; 8 * 8];
            isc_os_predict_cu(
                &rec,
                48,
                0,
                16,
                16,
                &res2.parts,
                &mut dec_y2,
                16,
                Some((&mut dec_u2, 8)),
                Some((&mut dec_v2, 8)),
            );
            assert_eq!(dec_y2, res2.pred_y);
            assert_eq!(dec_u2, res2.pred_u);
            assert_eq!(dec_v2, res2.pred_v);

            let mut ae2 = MaecEncoder::new(PicType::I, 1024);
            cabac_encode_isc_os_cu(&mut ae2, &sqh, 16, 16, TreeComp::LumaChroma, &res2.parts);
            let mut bs2 = Bitstream::new();
            ae2.finish(&mut bs2);
            assert!(!bs2.as_slice().is_empty());
        }
    }
}
