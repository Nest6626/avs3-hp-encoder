//! Intra String Copy (ISC / SP — Ordinary String Submode) per T/AI 109.2-2021:
//! - Appendix E (`TravScan` horizontal snake scan for `4..=32 x 4..=32`)
//! - Section 9.5.6.5 (`IscPart` SV decoding, `IntraHmvpTable` update, and legality limits)
//! - Section 9.5.6.8.2 e) (per-4x4 SCU bottom-left SV storage & Sec 9.5.6.4.2.1 Step 2b CBVP flag)
//! - Section 9.7.3.2 (normative Ordinary String prediction with `NoOverlapStrLen` self-copy)
//! - Deterministic hash-accelerated encoder string matcher (`isc_os_search_cu_into` / `isc_os_search_cu`).

use crate::ibc::IntraHmvpTable;
use crate::simd::{crc32c_4pel_u16, crc32c_u32};
use crate::types::{
    avs3_log2, Avs3PatchHdr, Avs3Pic, Avs3Sqh, CuInfo, IscEvsCu, IscEvsRowState, IscEvsString,
    IscPart, Mv, Pel, TreeComp, AVS3_MAX_INTRA_HMVP_CAND,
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
                        if pic.scu_hot[col_scu].is_coded() {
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
            if !pic.scu_hot[scu].is_avail(self.patch_id) {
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
/// Populate `pic.scu_bv[scu]` (in 1/4-pel units; `Mv::ZERO` if unmatched) with the string vector
/// of each 4x4 SCU's bottom-left pixel `(x0, y0 + 3)`, and set `pic.scu_hot[scu].set_isc_cbvp_ok` to `1`
/// iff the covering matched substring satisfies `!((y1 == y2) || (x1 == x2) || (StrLen == (y2 - y1 + 1) * w))`.
pub fn isc_fill_scu_sv_map(
    pic: &mut Avs3Pic,
    x_cu: usize,
    y_cu: usize,
    w: usize,
    h: usize,
    parts: &[IscPart],
) {
    if !pic.has_maps() {
        return;
    }
    pic.ensure_scu_bv();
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
            pic.scu_bv[scu] = bv_qpel;
            pic.scu_hot[scu].set_isc_cbvp_ok(cbvp_ok);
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
        (crc32c_4pel_u16(p0, p1, p2, p3) as usize) & (ISC_EXACT_HASH_SIZE - 1)
    }

    #[inline]
    fn hash_coarse(p0: Pel, p1: Pel, p2: Pel, p3: Pel, shift: u32) -> usize {
        let k = ((p0 as u32 >> shift) & 0x3F)
            | (((p1 as u32 >> shift) & 0x3F) << 6)
            | (((p2 as u32 >> shift) & 0x3F) << 12)
            | (((p3 as u32 >> shift) & 0x3F) << 18);
        (crc32c_u32(0, k) as usize) & (ISC_COARSE_HASH_SIZE - 1)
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
                let cur_patch_id = rec_pic.scu_hot[sy * rec_pic.scu_w + cur_scu_x].patch_id;
                let scu_l = sy * rec_pic.scu_w + ((x - 3) >> 2);
                if rec_pic.scu_hot[scu_l].is_avail(cur_patch_id) {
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
 * ISC EVS/UBVS Submode (Tables 41–42, Sec 9.5.6.5.3–6, Sec 9.7.3.3)
 * =========================================================================
 *
 * NOTE on coordinate convention:
 * `IscEvsRowState::prev_pp_info_list` stores **picture-absolute** `(x, y)`
 * coordinates (`[-1, -1]` sentinel). Because `LcuRx0` and `LcuRy0` are
 * multiples of `lcu_size >= 16` (always even and `vSize`-aligned), parity
 * `((x | y) & 1)` and `vSize`-region checks `(x >> log2_vsize)` are identical
 * to `(x - LcuRx0, y - LcuRy0)` while allowing `isc_evs_ubvs_predict_cu` to
 * index `pic` directly across rows and patches without extra origin arguments.
 */

/// Maximum total PVs (`num_new_pv + num_reused_pv`) allowed for a `w x h` CU (Sec 9.5.6.5.6).
#[inline]
pub fn isc_evs_max_pv(w: usize, h: usize) -> usize {
    let area = w * h;
    if area > 64 {
        15
    } else if area > 32 {
        10
    } else if area > 16 {
        5
    } else {
        2
    }
}

/// Number of left LCUs whose reconstructed pixels remain resident in `LcuRowBuf`.
#[inline]
fn isc_evs_n_left(lcu_size: usize) -> usize {
    let lcu_log2 = avs3_log2(lcu_size);
    (1usize << ((7 - lcu_log2) << 1)) - usize::from(lcu_log2 < 7)
}

/// Check LCU128 colocated 64x64 VPDU rule (Sec 9.5.6.5.4 / 9.5.6.5.6).
#[inline]
fn isc_evs_lcu128_vpdu_ok(px: usize, py: usize, cur_x: usize, cur_y: usize, lcu_size: usize) -> bool {
    if lcu_size != 128 {
        return true;
    }
    if px / 128 >= cur_x / 128 {
        return true;
    }
    let coloc_vx = ((px + 128) / 64) * 64;
    let coloc_vy = (py / 64) * 64;
    let cur_vx = (cur_x / 64) * 64;
    let cur_vy = (cur_y / 64) * 64;
    !(cur_vx == coloc_vx && cur_vy == coloc_vy)
}

/// Update `IscEvsRowState` at the start of an LCU (`lcu_x`, `lcu_y`, `patch_x0` in pixels).
/// - Resets row history when starting a new LCU row inside a patch (`lcu_x == patch_x0`).
/// - Otherwise migrates PVs leaving the `[cur_lcu - N, cur_lcu]` / LCU128 VPDU window into `evs_dpb`
///   per Section 9.5.6.5.4 (pp.223–224).
pub fn isc_evs_on_lcu_start(
    row_state: &mut IscEvsRowState,
    pic: &Avs3Pic,
    lcu_x: usize,
    lcu_y: usize,
    lcu_size: usize,
    patch_x0: usize,
) {
    if lcu_x == patch_x0 {
        row_state.reset();
        return;
    }

    let n_left = isc_evs_n_left(lcu_size);
    let cur_lcu_ix = lcu_x / lcu_size;
    let min_lcu_ix = cur_lcu_ix.saturating_sub(n_left).max(patch_x0 / lcu_size);
    let min_x = min_lcu_ix * lcu_size;
    let cur_lcu_iy = lcu_y / lcu_size;

    let mut tmp_dpb = [[0 as Pel; 28]; 3];
    let mut cnt = 0usize;
    let buf_sz = row_state.prev_pv_buf_size.min(28);

    for i in 0..buf_sz {
        let px = row_state.prev_pp_info_list[i][0];
        let py = row_state.prev_pp_info_list[i][1];
        if px < 0 || py < 0 {
            continue;
        }
        let ux = px as usize;
        let uy = py as usize;
        let in_window = uy / lcu_size == cur_lcu_iy
            && ux >= min_x
            && ux < lcu_x + lcu_size
            && isc_evs_lcu128_vpdu_ok(ux, uy, lcu_x, lcu_y, lcu_size);

        if in_window {
            row_state.prev_evs_dpb_index[i] = 28;
            row_state.prev_evs_dpb_reactivated_yonly[i] = 0;
        } else {
            let old_idx = row_state.prev_evs_dpb_index[i];
            if old_idx >= 0 && (old_idx as usize) < 28 {
                let oi = old_idx as usize;
                tmp_dpb[0][cnt] = row_state.evs_dpb[0][oi];
                if row_state.prev_fop_yonly[i] == 0 {
                    tmp_dpb[1][cnt] = row_state.evs_dpb[1][oi];
                    tmp_dpb[2][cnt] = row_state.evs_dpb[2][oi];
                }
            } else if ux < pic.coded_w && uy < pic.coded_h {
                tmp_dpb[0][cnt] = pic.y_buf[pic.y_origin + uy * pic.stride_y + ux];
                if row_state.prev_fop_yonly[i] == 0 {
                    tmp_dpb[1][cnt] =
                        pic.u_buf[pic.c_origin + (uy >> 1) * pic.stride_c + (ux >> 1)];
                    tmp_dpb[2][cnt] =
                        pic.v_buf[pic.c_origin + (uy >> 1) * pic.stride_c + (ux >> 1)];
                }
            }
            row_state.prev_evs_dpb_index[i] = cnt as i8;
            cnt += 1;
        }
    }

    row_state.evs_dpb = tmp_dpb;
}

/// Internal execution snapshot of one EVS/UBVS CU per Tables 41–42.
struct EvsCuExec {
    pp: [[i32; 2]; 15],
    fop_yonly: [u8; 15],
    evs_dpb_idx: [i8; 15],
    evs_react_yonly: [u8; 15],
    comp_luma_fop: [u8; 15],
    pv_val_y: [Pel; 15],
    pv_val_u: [Pel; 15],
    pv_val_v: [Pel; 15],
    pv_num: usize,
    pixel_type: [u8; ISC_MAX_CU_PIXELS],
    pixel_pv_addr: [u8; ISC_MAX_CU_PIXELS],
    pixel_ups_idx: [u16; ISC_MAX_CU_PIXELS],
    pv_flag: [bool; ISC_MAX_CU_PIXELS],
    ups_y: Vec<Pel>,
    ups_u: Vec<Pel>,
    ups_v: Vec<Pel>,
    ups_has_uv: Vec<bool>,
    prev_pp_after_reuse: [[i32; 2]; 28],
}

/// Execute Table 41 & Table 42 state transitions for one CU.
fn simulate_evs_cu(
    pic: &Avs3Pic,
    row_state: &IscEvsRowState,
    cu: &CuInfo,
    evs: &IscEvsCu,
    lcu_size: usize,
) -> Result<EvsCuExec, &'static str> {
    let w = cu.w;
    let h = cu.h;
    if !(4..=ISC_MAX_CU_SIZE).contains(&w)
        || !(4..=ISC_MAX_CU_SIZE).contains(&h)
        || !w.is_power_of_two()
        || !h.is_power_of_two()
    {
        return Err("EVS CU size must be power-of-two in 4..=32");
    }
    let total = w * h;
    let has_chroma = cu.tree_comp == TreeComp::LumaChroma;
    let v_size = lcu_size.min(64).max(4);
    let log2_v = avs3_log2(v_size);

    let mut ex = EvsCuExec {
        pp: [[-1; 2]; 15],
        fop_yonly: [0; 15],
        evs_dpb_idx: [28; 15],
        evs_react_yonly: [0; 15],
        comp_luma_fop: [0; 15],
        pv_val_y: [0; 15],
        pv_val_u: [0; 15],
        pv_val_v: [0; 15],
        pv_num: 0,
        pixel_type: [0; ISC_MAX_CU_PIXELS],
        pixel_pv_addr: [0; ISC_MAX_CU_PIXELS],
        pixel_ups_idx: [0; ISC_MAX_CU_PIXELS],
        pv_flag: [false; ISC_MAX_CU_PIXELS],
        ups_y: Vec::new(),
        ups_u: Vec::new(),
        ups_v: Vec::new(),
        ups_has_uv: Vec::new(),
        prev_pp_after_reuse: row_state.prev_pp_info_list,
    };

    /* Step 1: Load reused PVs from row_state (Table 41 p.89) */
    let num_new = evs.num_new_pv as usize;
    let num_reused = evs.num_reused_pv as usize;
    if num_new + num_reused > isc_evs_max_pv(w, h) {
        return Err("EVS numOfP exceeds normative limit");
    }
    if evs.reused_pv_runs.len() != num_reused {
        return Err("EVS reused_pv_runs length mismatch");
    }
    let prev_sz = row_state.prev_pv_buf_size.min(28);
    if num_reused > 0 && (prev_sz == 0 || num_new >= 15) {
        return Err("EVS reused PV forbidden when prev_pv_buf_size==0 or num_new>=15");
    }

    let mut k = 0usize;
    for &run in &evs.reused_pv_runs {
        k += run as usize;
        if k >= prev_sz || ex.pv_num >= 15 {
            return Err("EVS reused_pv_runs index out of bounds");
        }
        let px = ex.prev_pp_after_reuse[k][0];
        let py = ex.prev_pp_after_reuse[k][1];
        if px < 0 || py < 0 {
            return Err("EVS reused PV points to invalid sentinel");
        }
        let slot = ex.pv_num;
        ex.pp[slot] = [px, py];
        ex.fop_yonly[slot] = row_state.prev_fop_yonly[k];
        ex.evs_dpb_idx[slot] = row_state.prev_evs_dpb_index[k];
        ex.evs_react_yonly[slot] = row_state.prev_evs_dpb_reactivated_yonly[k];
        ex.comp_luma_fop[slot] = row_state.prev_comp_luma_freq_occur_pos[k];

        let di = ex.evs_dpb_idx[slot];
        if di >= 0 && (di as usize) < 28 {
            let d = di as usize;
            ex.pv_val_y[slot] = row_state.evs_dpb[0][d];
            if ex.fop_yonly[slot] == 0 {
                ex.pv_val_u[slot] = row_state.evs_dpb[1][d];
                ex.pv_val_v[slot] = row_state.evs_dpb[2][d];
            }
        } else {
            let ux = px as usize;
            let uy = py as usize;
            if ux < pic.coded_w && uy < pic.coded_h {
                ex.pv_val_y[slot] = pic.y_buf[pic.y_origin + uy * pic.stride_y + ux];
                if ex.fop_yonly[slot] == 0 {
                    ex.pv_val_u[slot] =
                        pic.u_buf[pic.c_origin + (uy >> 1) * pic.stride_c + (ux >> 1)];
                    ex.pv_val_v[slot] =
                        pic.v_buf[pic.c_origin + (uy >> 1) * pic.stride_c + (ux >> 1)];
                }
            }
        }

        ex.prev_pp_after_reuse[k] = [-1, -1];
        ex.pv_num += 1;
        k += 1;
    }

    /* Step 2: Walk strings along TravScan (Tables 41–42) */
    let mut pos = 0usize;
    let mut new_seen = 0usize;
    for s in &evs.strings {
        let len = s.len as usize;
        if len == 0 || pos + len > total {
            return Err("EVS string length out of bounds");
        }
        match s.str_type {
            0 => {
                /* UBVS: copy from pixel directly above */
                for _ in 0..len {
                    let (xj, yj) = isc_trav_scan_xy(w, pos);
                    if yj == 0 {
                        return Err("UBVS cannot appear on first row of CU");
                    }
                    let offset_above = if (yj & 1) == 0 {
                        2 * xj + 1
                    } else {
                        2 * (w - xj) - 1
                    };
                    if pos < offset_above {
                        return Err("UBVS offsetAbove out of bounds");
                    }
                    let src = pos - offset_above;
                    ex.pv_flag[pos] = false;
                    if ex.pixel_type[src] == 2 {
                        ex.pixel_type[pos] = 2;
                        ex.pixel_ups_idx[pos] = ex.pixel_ups_idx[src];
                    } else {
                        let addr = ex.pixel_pv_addr[src] as usize;
                        ex.pixel_type[pos] = 0;
                        ex.pixel_pv_addr[pos] = addr as u8;
                        if has_chroma && ((xj | yj) & 1) == 0 && ex.evs_react_yonly[addr] == 1 {
                            ex.pp[addr] = [(cu.x + xj) as i32, (cu.y + yj) as i32];
                            ex.evs_dpb_idx[addr] = 28;
                            ex.evs_react_yonly[addr] = 0;
                            ex.pv_flag[pos] = true;
                        }
                    }
                    pos += 1;
                }
            }
            1 => {
                /* EVS: equal-value string */
                let addr = if s.is_new_pv {
                    if ex.pv_num >= num_reused + num_new || ex.pv_num >= 15 {
                        return Err("EVS too many new PVs");
                    }
                    let a = ex.pv_num;
                    let (x0, y0) = isc_trav_scan_xy(w, pos);
                    ex.pp[a] = [(cu.x + x0) as i32, (cu.y + y0) as i32];
                    ex.fop_yonly[a] = u8::from(has_chroma);
                    ex.evs_dpb_idx[a] = 28;
                    ex.evs_react_yonly[a] = 0;
                    ex.comp_luma_fop[a] = u8::from(!has_chroma);
                    ex.pv_val_y[a] = s.fopixel_y;
                    for j in 0..len {
                        ex.pv_flag[pos + j] = false;
                    }
                    ex.pv_num += 1;
                    new_seen += 1;
                    a
                } else {
                    let a = s.pv_addr as usize;
                    if a >= ex.pv_num {
                        return Err("EVS pv_addr out of range");
                    }
                    a
                };

                /* Chroma reactivation & fopixel updates (Table 42 pp.97–99) */
                if has_chroma && ex.fop_yonly[addr] != 0 {
                    let pv_x = ex.pp[addr][0].max(0) as usize;
                    let pv_y = ex.pp[addr][1].max(0) as usize;
                    if (pv_x >> log2_v) != (cu.x >> log2_v) || (pv_y >> log2_v) != (cu.y >> log2_v)
                    {
                        let (x0, y0) = isc_trav_scan_xy(w, pos);
                        ex.pp[addr] = [(cu.x + x0) as i32, (cu.y + y0) as i32];
                        ex.evs_dpb_idx[addr] = 28;
                    }
                    for j in 0..len {
                        let (xj, yj) = isc_trav_scan_xy(w, pos + j);
                        if ((xj | yj) & 1) == 0 {
                            ex.pp[addr] = [(cu.x + xj) as i32, (cu.y + yj) as i32];
                            ex.pv_flag[pos + j] = true;
                            ex.fop_yonly[addr] = 0;
                            ex.pv_val_u[addr] = s.fopixel_cb;
                            ex.pv_val_v[addr] = s.fopixel_cr;
                            break;
                        }
                    }
                } else if has_chroma && addr < num_reused {
                    if ex.evs_dpb_idx[addr] < 28 {
                        let (x0, y0) = isc_trav_scan_xy(w, pos);
                        ex.pp[addr] = [(cu.x + x0) as i32, (cu.y + y0) as i32];
                        ex.evs_react_yonly[addr] = 1;
                    }
                    for j in 0..len {
                        let (xj, yj) = isc_trav_scan_xy(w, pos + j);
                        let pv_x = ex.pp[addr][0].max(0) as usize;
                        let pv_y = ex.pp[addr][1].max(0) as usize;
                        let diff_vpdu = (pv_x >> log2_v) != (cu.x >> log2_v)
                            || (pv_y >> log2_v) != (cu.y >> log2_v);
                        if ((xj | yj) & 1) == 0 && (diff_vpdu || ex.evs_dpb_idx[addr] < 28) {
                            ex.pp[addr] = [(cu.x + xj) as i32, (cu.y + yj) as i32];
                            ex.pv_flag[pos + j] = true;
                            ex.evs_dpb_idx[addr] = 28;
                            ex.evs_react_yonly[addr] = 0;
                            break;
                        }
                    }
                }

                for j in 0..len {
                    ex.pixel_type[pos + j] = 1;
                    ex.pixel_pv_addr[pos + j] = addr as u8;
                }
                pos += len;
            }
            2 => {
                /* UPS: unmatched pixel string */
                if !evs.ups_present_flag {
                    return Err("UPS string present when ups_present_flag==false");
                }
                if len > (evs.ups_max_length_minus1 as usize) + 1 {
                    return Err("UPS string length exceeds ups_max_length_minus1+1");
                }
                if s.nos_up_y.len() != len {
                    return Err("UPS nos_up_y length mismatch");
                }
                for j in 0..len {
                    let (xj, yj) = isc_trav_scan_xy(w, pos);
                    let u_idx = ex.ups_y.len();
                    let want_uv = has_chroma && ((xj | yj) & 1) == 0;
                    ex.pixel_type[pos] = 2;
                    ex.pixel_ups_idx[pos] = u_idx as u16;
                    ex.pv_flag[pos] = false;
                    ex.ups_y.push(s.nos_up_y[j]);
                    ex.ups_has_uv.push(want_uv);
                    if want_uv {
                        let cb = s.nos_up_cb.get(j).copied().unwrap_or(0);
                        let cr = s.nos_up_cr.get(j).copied().unwrap_or(0);
                        ex.ups_u.push(cb);
                        ex.ups_v.push(cr);
                    } else {
                        ex.ups_u.push(0);
                        ex.ups_v.push(0);
                    }
                    pos += 1;
                }
            }
            _ => return Err("Invalid EVS string str_type"),
        }
    }

    if pos != total {
        return Err("EVS strings do not cover exact CU pixel count");
    }
    if new_seen != num_new {
        return Err("EVS new PV string count does not match num_new_pv");
    }
    Ok(ex)
}

/// Validate an ISC EVS/UBVS CU against Section 9.5.6.5.6 & Table 41–42 constraints.
pub fn isc_evs_validate_cu(
    cu: &CuInfo,
    evs: &IscEvsCu,
    row_state: &IscEvsRowState,
    lcu_size: usize,
    patch_x0: usize,
    patch_y0: usize,
) -> Result<(), &'static str> {
    let w = cu.w;
    let h = cu.h;
    if !(4..=ISC_MAX_CU_SIZE).contains(&w)
        || !(4..=ISC_MAX_CU_SIZE).contains(&h)
        || !w.is_power_of_two()
        || !h.is_power_of_two()
    {
        return Err("EVS CU size must be power-of-two in 4..=32");
    }
    let total = w * h;
    let max_pv = isc_evs_max_pv(w, h);
    let num_new = evs.num_new_pv as usize;
    let num_reused = evs.num_reused_pv as usize;
    if num_new + num_reused > max_pv {
        return Err("EVS numOfP exceeds CU-size budget");
    }
    if evs.reused_pv_runs.len() != num_reused {
        return Err("EVS reused_pv_runs length mismatch");
    }
    let prev_sz = row_state.prev_pv_buf_size.min(28);
    if num_reused > 0 && (prev_sz == 0 || num_new >= 15) {
        return Err("EVS reused PV illegal for current row_state/num_new");
    }

    /* Validate reused PV bounds & LCU128 VPDU constraint */
    let n_left = isc_evs_n_left(lcu_size);
    let cur_lcu_ix = cu.x / lcu_size;
    let min_x = cur_lcu_ix.saturating_sub(n_left).max(patch_x0 / lcu_size) * lcu_size;
    let cur_lcu_iy = cu.y / lcu_size;
    let mut k = 0usize;
    let mut pv_num = 0usize;
    for &run in &evs.reused_pv_runs {
        k += run as usize;
        if k >= prev_sz {
            return Err("EVS reused PV index out of range");
        }
        let px = row_state.prev_pp_info_list[k][0];
        let py = row_state.prev_pp_info_list[k][1];
        if px < 0 || py < 0 {
            return Err("EVS reused PV invalid sentinel");
        }
        let ux = px as usize;
        let uy = py as usize;
        if row_state.prev_evs_dpb_index[k] == 28 {
            if ux < min_x || uy < patch_y0 || uy / lcu_size != cur_lcu_iy {
                return Err("EVS resident PV outside allowed patch/LCU window");
            }
            if !isc_evs_lcu128_vpdu_ok(ux, uy, cu.x, cu.y, lcu_size) {
                return Err("EVS resident PV violates LCU128 VPDU rule");
            }
        }
        pv_num += 1;
        k += 1;
    }

    /* Validate string coverage, UBVS row/split rules, evs_ups_num_minus1, Table 42 pv_address, and budget */
    let total_pvs = num_reused + num_new;
    let max_budget = total >> 2;
    let mut pos = 0usize;
    let mut budget = 0usize;
    let mut new_seen = 0usize;
    let mut group_idx = 0usize;
    let mut expected_in_group: Option<usize> = None;
    let mut in_row0 = true;

    /* Table 41 p.90 signed MaxValPvAddress tracking */
    let mut mv_addr: isize =
        (num_reused as isize) - 1 + isize::from(evs.ups_present_flag);
    let mv_addr_upper: isize = mv_addr + (num_new as isize);
    if num_new > 0 {
        mv_addr += 1;
    }
    let mut pixel_type = [0u8; ISC_MAX_CU_PIXELS];
    let mut pixel_pv_addr = [0u8; ISC_MAX_CU_PIXELS];
    let mut prev_str_type: Option<u8> = None;

    for s in &evs.strings {
        let len = s.len as usize;
        if len == 0 || pos + len > total {
            return Err("EVS string length out of bounds");
        }
        match s.str_type {
            0 => {
                if pos < w {
                    return Err("UBVS not allowed on row 0");
                }
                if in_row0 {
                    /* Table 41 p.90: group 0 is coded at pos == w even when StringNum == 0 */
                    let g0 = *evs
                        .evs_ups_num_minus1
                        .get(group_idx)
                        .ok_or("Missing initial evs_ups_num_minus1 entry")?
                        as usize;
                    if g0 != 0 {
                        return Err("Initial evs_ups_num_minus1 must be 0 before immediate UBVS");
                    }
                    group_idx += 1;
                    in_row0 = false;
                    expected_in_group = None;
                } else if let Some(rem_g) = expected_in_group {
                    if rem_g != 0 {
                        return Err("UBVS inside EVS/UPS group");
                    }
                    expected_in_group = None;
                } else {
                    return Err("Consecutive UBVS strings not allowed");
                }
                for j in 0..len {
                    let p = pos + j;
                    let (xj, yj) = isc_trav_scan_xy(w, p);
                    let offset_above = if (yj & 1) == 0 {
                        2 * xj + 1
                    } else {
                        2 * (w - xj) - 1
                    };
                    let src = p - offset_above;
                    if pixel_type[src] == 2 {
                        pixel_type[p] = 2;
                    } else {
                        pixel_type[p] = 0;
                        pixel_pv_addr[p] = pixel_pv_addr[src];
                    }
                }
                let splits = isc_count_no_overlap_splits(w, pos, len, Mv::new(0, -1));
                budget += 1 + splits;
                prev_str_type = Some(0);
            }
            1 | 2 => {
                if pos >= w {
                    in_row0 = false;
                    if expected_in_group.is_none() {
                        let g_val = *evs
                            .evs_ups_num_minus1
                            .get(group_idx)
                            .ok_or("Missing evs_ups_num_minus1 entry")?
                            as usize;
                        let cnt = if group_idx == 0 { g_val } else { g_val + 1 };
                        group_idx += 1;
                        expected_in_group = Some(cnt);
                    }
                    if let Some(ref mut rem_g) = expected_in_group {
                        if *rem_g == 0 {
                            return Err("More EVS/UPS strings than evs_ups_num_minus1 declares");
                        }
                        *rem_g -= 1;
                    }
                }

                /* Table 42 pp.94-95 differential pv_address encodability check */
                let ups_pv_addr = (mv_addr - isize::from(evs.ups_present_flag) + 1) as isize;
                let (target_addr, alloc_new) = if s.str_type == 1 {
                    if s.is_new_pv {
                        if pv_num >= total_pvs {
                            return Err("EVS new PV count exceeds num_new_pv");
                        }
                        let new_slot = mv_addr - isize::from(evs.ups_present_flag);
                        (new_slot, true)
                    } else {
                        if (s.pv_addr as usize) >= pv_num {
                            return Err("EVS pv_addr out of range");
                        }
                        (s.pv_addr as isize, false)
                    }
                } else {
                    if !evs.ups_present_flag {
                        return Err("UPS string present when ups_present_flag==false");
                    }
                    if len > (evs.ups_max_length_minus1 as usize) + 1 {
                        return Err("UPS string exceeds ups_max_length_minus1+1");
                    }
                    if s.nos_up_y.len() != len {
                        return Err("UPS nos_up_y length mismatch");
                    }
                    (ups_pv_addr, false)
                };

                if total_pvs > 0 && mv_addr >= 1 {
                    let (xj, yj) = isc_trav_scan_xy(w, pos);
                    let offset_above = if (yj & 1) == 0 {
                        2 * xj + 1
                    } else {
                        2 * (w - xj) - 1
                    };
                    let above_is_ups = pos >= offset_above && pixel_type[pos - offset_above] == 2;
                    let mod_base = mv_addr + 1;
                    let pred_addr = if pos > 0 {
                        if prev_str_type != Some(0) {
                            (pixel_pv_addr[pos - 1] as isize + 1) % mod_base
                        } else if !above_is_ups {
                            (pixel_pv_addr[pos - offset_above] as isize + 1) % mod_base
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    let special_cond = pos == 0 || (prev_str_type == Some(0) && above_is_ups);
                    let delta = (target_addr - pred_addr).rem_euclid(mod_base);
                    if !special_cond && delta == mv_addr {
                        return Err("Table 42 forbids delta == mv_addr");
                    }
                }

                if s.str_type == 1 {
                    let actual_addr = if alloc_new {
                        let a = pv_num as u8;
                        pv_num += 1;
                        new_seen += 1;
                        if mv_addr < mv_addr_upper {
                            mv_addr += 1;
                        }
                        a
                    } else {
                        s.pv_addr
                    };
                    for j in 0..len {
                        pixel_type[pos + j] = 1;
                        pixel_pv_addr[pos + j] = actual_addr;
                    }
                    budget += 1;
                    prev_str_type = Some(1);
                } else {
                    let ups_addr = mv_addr.max(0) as u8;
                    for j in 0..len {
                        pixel_type[pos + j] = 2;
                        pixel_pv_addr[pos + j] = ups_addr;
                    }
                    budget += len;
                    prev_str_type = Some(2);
                }
            }
            _ => return Err("Invalid EVS str_type"),
        }
        if budget > max_budget {
            return Err("EVS part/split budget exceeded");
        }
        pos += len;
    }

    if pos != total {
        return Err("EVS strings do not cover exact CU area");
    }
    if new_seen != num_new {
        return Err("EVS new_seen != num_new_pv");
    }
    if let Some(rem_g) = expected_in_group {
        if rem_g != 0 {
            return Err("evs_ups_num_minus1 declares more strings than present");
        }
    }
    if group_idx != evs.evs_ups_num_minus1.len() {
        return Err("evs_ups_num_minus1 length mismatch");
    }
    Ok(())
}

/// Update `IscEvsRowState` after coding/decoding an EVS/UBVS CU per Section 9.5.6.5.5 (pp.224–225).
pub fn isc_evs_update_row_state(
    row_state: &mut IscEvsRowState,
    pic: &Avs3Pic,
    cu: &CuInfo,
    evs: &IscEvsCu,
    lcu_size: usize,
) {
    if (evs.num_new_pv as usize + evs.num_reused_pv as usize) == 0 {
        return;
    }
    let Ok(ex) = simulate_evs_cu(pic, row_state, cu, evs, lcu_size) else {
        return;
    };

    let mut tmp_pp = [[-1i32; 2]; 28];
    let mut tmp_fop = [0u8; 28];
    let mut tmp_dpb_idx = [28i8; 28];
    let mut tmp_react = [0u8; 28];
    let mut tmp_comp = [0u8; 28];
    let mut tmp_cnt = 0usize;

    let prev_sz = row_state.prev_pv_buf_size.min(28);
    for k in 0..prev_sz {
        if ex.prev_pp_after_reuse[k][0] != -1 && ex.prev_pp_after_reuse[k][1] != -1 {
            tmp_pp[tmp_cnt] = ex.prev_pp_after_reuse[k];
            tmp_fop[tmp_cnt] = row_state.prev_fop_yonly[k];
            tmp_dpb_idx[tmp_cnt] = row_state.prev_evs_dpb_index[k];
            tmp_react[tmp_cnt] = row_state.prev_evs_dpb_reactivated_yonly[k];
            tmp_comp[tmp_cnt] = row_state.prev_comp_luma_freq_occur_pos[k];
            tmp_cnt += 1;
        }
    }

    let pv_num = ex.pv_num;
    let new_sz = (pv_num + tmp_cnt).min(28);
    for k in 0..new_sz {
        if k < pv_num {
            row_state.prev_pp_info_list[k] = ex.pp[k];
            row_state.prev_fop_yonly[k] = ex.fop_yonly[k];
            row_state.prev_evs_dpb_index[k] = ex.evs_dpb_idx[k];
            row_state.prev_evs_dpb_reactivated_yonly[k] = ex.evs_react_yonly[k];
            row_state.prev_comp_luma_freq_occur_pos[k] = ex.comp_luma_fop[k];
        } else {
            let s = k - pv_num;
            row_state.prev_pp_info_list[k] = tmp_pp[s];
            row_state.prev_fop_yonly[k] = tmp_fop[s];
            row_state.prev_evs_dpb_index[k] = tmp_dpb_idx[s];
            row_state.prev_evs_dpb_reactivated_yonly[k] = tmp_react[s];
            row_state.prev_comp_luma_freq_occur_pos[k] = tmp_comp[s];
        }
    }
    for k in new_sz..28 {
        row_state.prev_pp_info_list[k] = [-1, -1];
        row_state.prev_fop_yonly[k] = 0;
        row_state.prev_evs_dpb_index[k] = 28;
        row_state.prev_evs_dpb_reactivated_yonly[k] = 0;
        row_state.prev_comp_luma_freq_occur_pos[k] = 0;
    }
    row_state.prev_pv_buf_size = new_sz;
}

/// Normative ISC EVS/UBVS prediction / reconstruction per Section 9.7.3.3 (pp.320–322).
/// Writes luma into `out_y` (`w * h`, stride `w`) and, when `cu.tree_comp == TreeComp::LumaChroma`
/// and `out_u`/`out_v` are non-empty, writes chroma into `out_u`/`out_v` (`(w/2)*(h/2)`, stride `w/2`).
pub fn isc_evs_ubvs_predict_cu(
    pic: &Avs3Pic,
    row_state: &IscEvsRowState,
    cu: &CuInfo,
    evs: &IscEvsCu,
    out_y: &mut [Pel],
    out_u: &mut [Pel],
    out_v: &mut [Pel],
) {
    let w = cu.w;
    let h = cu.h;
    let total = w * h;
    let has_chroma = cu.tree_comp == TreeComp::LumaChroma && !out_u.is_empty() && !out_v.is_empty();
    let lcu_size = 64usize; // vSize = min(lcu_size, 64) == 64 for both LCU64 & LCU128
    let Ok(ex) = simulate_evs_cu(pic, row_state, cu, evs, lcu_size) else {
        return;
    };

    /* Pass 1: Luma along TravScan */
    for pos in 0..total {
        let (xj, yj) = isc_trav_scan_xy(w, pos);
        let y_val = match ex.pixel_type[pos] {
            1 => ex.pv_val_y[ex.pixel_pv_addr[pos] as usize],
            0 => out_y[(yj - 1) * w + xj],
            _ => ex.ups_y[ex.pixel_ups_idx[pos] as usize],
        };
        out_y[yj * w + xj] = y_val;
    }

    /* Pass 2: Chroma at even (xj, yj) positions per Sec 9.7.3.3 pp.321–322 */
    if has_chroma {
        let cw = w >> 1;
        for pos in 0..total {
            let (xj, yj) = isc_trav_scan_xy(w, pos);
            if (xj & 1) != 0 || (yj & 1) != 0 {
                continue;
            }
            let offset_above = 2 * (w - xj) - 1;
            let nbrs = [pos, pos + 1, pos + offset_above, pos + offset_above - 1];
            let mut sum_u = 0u32;
            let mut sum_v = 0u32;
            let mut uv_cnt = 0u32;
            let mut c00_u = 0 as Pel;
            let mut c00_v = 0 as Pel;

            for (ni, &np) in nbrs.iter().enumerate() {
                if ex.pixel_type[np] != 2 {
                    let addr = ex.pixel_pv_addr[np] as usize;
                    let valid =
                        ((ex.pp[addr][0] | ex.pp[addr][1]) & 1) == 0 && ex.fop_yonly[addr] == 0;
                    if valid {
                        let cu_v = ex.pv_val_u[addr];
                        let cv_v = ex.pv_val_v[addr];
                        if ni == 0 {
                            c00_u = cu_v;
                            c00_v = cv_v;
                        }
                        sum_u += cu_v as u32;
                        sum_v += cv_v as u32;
                        uv_cnt += 1;
                    }
                } else {
                    let ui = ex.pixel_ups_idx[np] as usize;
                    if ex.ups_has_uv[ui] {
                        let cu_v = ex.ups_u[ui];
                        let cv_v = ex.ups_v[ui];
                        if ni == 0 {
                            c00_u = cu_v;
                            c00_v = cv_v;
                        }
                        sum_u += cu_v as u32;
                        sum_v += cv_v as u32;
                        uv_cnt += 1;
                    }
                }
            }

            let dst = (yj >> 1) * cw + (xj >> 1);
            if ex.pixel_type[pos] != 2 && ex.pv_flag[pos] {
                out_u[dst] = c00_u;
                out_v[dst] = c00_v;
            } else {
                let div = uv_cnt.max(1);
                let rnd = uv_cnt >> 1;
                out_u[dst] = ((sum_u + rnd) / div) as Pel;
                out_v[dst] = ((sum_v + rnd) / div) as Pel;
            }
        }
    }
}

/// Fast, deterministic, zero-`unsafe` ISC EVS/UBVS encoder search for one CU.
/// Returns `Some(evs)` only when the resulting payload passes `isc_evs_validate_cu`.
#[allow(clippy::too_many_arguments)]
pub fn isc_evs_ubvs_search_cu(
    orig_pic: &Avs3Pic,
    rec_pic: &Avs3Pic,
    row_state: &IscEvsRowState,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    tree_comp: TreeComp,
    _bit_depth: i32,
    lcu_size: usize,
    patch_x0: usize,
    patch_y0: usize,
) -> Option<IscEvsCu> {
    if !(4..=ISC_MAX_CU_SIZE).contains(&w)
        || !(4..=ISC_MAX_CU_SIZE).contains(&h)
        || !w.is_power_of_two()
        || !h.is_power_of_two()
    {
        return None;
    }
    let total = w * h;
    let max_pv = isc_evs_max_pv(w, h);
    let has_chroma = tree_comp == TreeComp::LumaChroma;

    /* Extract orig samples in TravScan order */
    let mut orig_y = [0 as Pel; ISC_MAX_CU_PIXELS];
    let mut orig_u = [0 as Pel; ISC_MAX_CU_PIXELS];
    let mut orig_v = [0 as Pel; ISC_MAX_CU_PIXELS];
    for pos in 0..total {
        let (xj, yj) = isc_trav_scan_xy(w, pos);
        orig_y[pos] = orig_pic.y_buf[orig_pic.y_origin + (y + yj) * orig_pic.stride_y + (x + xj)];
        if has_chroma && ((xj | yj) & 1) == 0 {
            orig_u[pos] = orig_pic.u_buf
                [orig_pic.c_origin + ((y + yj) >> 1) * orig_pic.stride_c + ((x + xj) >> 1)];
            orig_v[pos] = orig_pic.v_buf
                [orig_pic.c_origin + ((y + yj) >> 1) * orig_pic.stride_c + ((x + xj) >> 1)];
        }
    }

    /* Step 1: Score legal reused PVs from row_state */
    let n_left = isc_evs_n_left(lcu_size);
    let cur_lcu_ix = x / lcu_size;
    let min_x = cur_lcu_ix.saturating_sub(n_left).max(patch_x0 / lcu_size) * lcu_size;
    let cur_lcu_iy = y / lcu_size;
    let prev_sz = row_state.prev_pv_buf_size.min(28);

    let mut reused_cands: Vec<(usize, usize, Pel)> = Vec::new(); // (freq, k, y_val)
    for k in 0..prev_sz {
        let px = row_state.prev_pp_info_list[k][0];
        let py = row_state.prev_pp_info_list[k][1];
        if px < 0 || py < 0 {
            continue;
        }
        let ux = px as usize;
        let uy = py as usize;
        let di = row_state.prev_evs_dpb_index[k];
        if di == 28 {
            if ux < min_x || uy < patch_y0 || uy / lcu_size != cur_lcu_iy {
                continue;
            }
            if !isc_evs_lcu128_vpdu_ok(ux, uy, x, y, lcu_size) {
                continue;
            }
        }
        let y_val = if di >= 0 && (di as usize) < 28 {
            row_state.evs_dpb[0][di as usize]
        } else if ux < rec_pic.coded_w && uy < rec_pic.coded_h {
            rec_pic.y_buf[rec_pic.y_origin + uy * rec_pic.stride_y + ux]
        } else {
            continue;
        };
        let freq = orig_y[..total].iter().filter(|&&v| v == y_val).count();
        if freq >= 2 {
            reused_cands.push((freq, k, y_val));
        }
    }
    reused_cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut picked_reused: Vec<(usize, Pel)> = Vec::new();
    for (_, k, yv) in reused_cands {
        if picked_reused.len() >= max_pv {
            break;
        }
        if picked_reused.iter().any(|&(_, ey)| ey == yv) {
            continue;
        }
        picked_reused.push((k, yv));
    }
    picked_reused.sort_by_key(|&(k, _)| k);

    /* Step 2: Deterministic frequency histogram for new PVs */
    let mut hist: Vec<(Pel, usize, usize)> = Vec::new(); // (y_val, freq, first_pos)
    for pos in 0..total {
        let v = orig_y[pos];
        if picked_reused.iter().any(|&(_, ry)| ry == v) {
            continue;
        }
        if let Some(entry) = hist.iter_mut().find(|e| e.0 == v) {
            entry.1 += 1;
        } else {
            hist.push((v, 1, pos));
        }
    }
    hist.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

    let max_new = max_pv.saturating_sub(picked_reused.len()).min(14);
    let mut picked_new: Vec<Pel> = Vec::new();
    for (v, freq, _) in hist {
        if picked_new.len() >= max_new || freq < 2 {
            break;
        }
        picked_new.push(v);
    }

    let pv_lookup = |val: Pel| -> Option<(bool, usize)> {
        if let Some(idx) = picked_reused.iter().position(|&(_, ry)| ry == val) {
            return Some((false, idx));
        }
        if let Some(idx) = picked_new.iter().position(|&ny| ny == val) {
            return Some((true, idx));
        }
        None
    };

    /* Step 3: Greedy partition along TravScan */
    #[derive(Clone)]
    struct RawSeg {
        str_type: u8,
        start: usize,
        len: usize,
        is_reused: bool,
        cand_idx: usize,
    }
    let mut raw: Vec<RawSeg> = Vec::new();
    let mut pos = 0usize;
    let mut prev_was_ubvs = false;

    while pos < total {
        if pos >= w && !prev_was_ubvs {
            let mut ulen = 0usize;
            while pos + ulen < total {
                let p = pos + ulen;
                let (xj, yj) = isc_trav_scan_xy(w, p);
                let offset_above = if (yj & 1) == 0 {
                    2 * xj + 1
                } else {
                    2 * (w - xj) - 1
                };
                if orig_y[p] == orig_y[p - offset_above] {
                    ulen += 1;
                } else {
                    break;
                }
            }
            if ulen >= 1 {
                raw.push(RawSeg {
                    str_type: 0,
                    start: pos,
                    len: ulen,
                    is_reused: false,
                    cand_idx: 0,
                });
                pos += ulen;
                prev_was_ubvs = true;
                continue;
            }
        }

        prev_was_ubvs = false;

        if let Some((is_new, cidx)) = pv_lookup(orig_y[pos]) {
            let target_y = orig_y[pos];
            let mut elen = 1usize;
            while pos + elen < total && orig_y[pos + elen] == target_y {
                /* Break at row 1 start ONLY if pos==w actually launches UBVS (matches row 0 end) */
                if pos < w && pos + elen == w && orig_y[w] == orig_y[w - 1] {
                    break;
                }
                elen += 1;
            }
            raw.push(RawSeg {
                str_type: 1,
                start: pos,
                len: elen,
                is_reused: !is_new,
                cand_idx: cidx,
            });
            pos += elen;
            continue;
        }

        let mut slen = 1usize;
        while pos + slen < total {
            let p = pos + slen;
            if pv_lookup(orig_y[p]).is_some() {
                break;
            }
            if p >= w {
                let (xj, yj) = isc_trav_scan_xy(w, p);
                let offset_above = if (yj & 1) == 0 {
                    2 * xj + 1
                } else {
                    2 * (w - xj) - 1
                };
                if orig_y[p] == orig_y[p - offset_above] {
                    break;
                }
            }
            slen += 1;
        }
        raw.push(RawSeg {
            str_type: 2,
            start: pos,
            len: slen,
            is_reused: false,
            cand_idx: 0,
        });
        pos += slen;
    }

    /* Compact reused PVs to those actually used */
    let mut used_reused: Vec<usize> = Vec::new();
    for seg in &raw {
        if seg.str_type == 1 && seg.is_reused && !used_reused.contains(&seg.cand_idx) {
            used_reused.push(seg.cand_idx);
        }
    }
    used_reused.sort_unstable();

    let mut reused_pv_runs: Vec<u8> = Vec::with_capacity(used_reused.len());
    let mut prev_k = 0usize;
    for &ri in &used_reused {
        let k = picked_reused[ri].0;
        reused_pv_runs.push((k - prev_k) as u8);
        prev_k = k + 1;
    }
    let num_reused_pv = reused_pv_runs.len() as u8;

    let mut new_map: Vec<Option<u8>> = vec![None; picked_new.len()];
    let mut next_new_addr = num_reused_pv;
    let mut ups_present = false;
    let mut ups_max_len = 0u16;
    let mut strings: Vec<IscEvsString> = Vec::with_capacity(raw.len());
    let mut evs_ups_num_minus1: Vec<u16> = Vec::new();
    let mut first_group = true;
    let mut cur_group_cnt = 0u16;
    let mut seen_row0_end = false;

    for seg in &raw {
        if seg.start >= w && !seen_row0_end {
            seen_row0_end = true;
        }
        match seg.str_type {
            0 => {
                if seen_row0_end {
                    let g = if first_group {
                        first_group = false;
                        cur_group_cnt
                    } else {
                        cur_group_cnt.saturating_sub(1)
                    };
                    evs_ups_num_minus1.push(g);
                    cur_group_cnt = 0;
                }
                strings.push(IscEvsString {
                    str_type: 0,
                    len: seg.len as u16,
                    pv_addr: 0,
                    is_new_pv: false,
                    pv_type: 0,
                    fopixel_y: 0,
                    fopixel_cb: 0,
                    fopixel_cr: 0,
                    nos_up_y: Vec::new(),
                    nos_up_cb: Vec::new(),
                    nos_up_cr: Vec::new(),
                });
            }
            1 => {
                if seen_row0_end {
                    cur_group_cnt += 1;
                }
                let (is_new, addr, fop_y) = if seg.is_reused {
                    let pos_r = used_reused.iter().position(|&ri| ri == seg.cand_idx)?;
                    (false, pos_r as u8, 0)
                } else if let Some(a) = new_map[seg.cand_idx] {
                    (false, a, 0)
                } else {
                    let a = next_new_addr;
                    next_new_addr += 1;
                    new_map[seg.cand_idx] = Some(a);
                    (true, a, picked_new[seg.cand_idx])
                };
                strings.push(IscEvsString {
                    str_type: 1,
                    len: seg.len as u16,
                    pv_addr: addr,
                    is_new_pv: is_new,
                    pv_type: u8::from(is_new),
                    fopixel_y: fop_y,
                    fopixel_cb: 0,
                    fopixel_cr: 0,
                    nos_up_y: Vec::new(),
                    nos_up_cb: Vec::new(),
                    nos_up_cr: Vec::new(),
                });
            }
            2 => {
                if seen_row0_end {
                    cur_group_cnt += 1;
                }
                ups_present = true;
                ups_max_len = ups_max_len.max(seg.len as u16);
                let mut ny = Vec::with_capacity(seg.len);
                let mut ncb = Vec::new();
                let mut ncr = Vec::new();
                if has_chroma {
                    ncb.reserve(seg.len);
                    ncr.reserve(seg.len);
                }
                for j in 0..seg.len {
                    let p = seg.start + j;
                    ny.push(orig_y[p]);
                    if has_chroma {
                        ncb.push(orig_u[p]);
                        ncr.push(orig_v[p]);
                    }
                }
                strings.push(IscEvsString {
                    str_type: 2,
                    len: seg.len as u16,
                    pv_addr: 0,
                    is_new_pv: false,
                    pv_type: 0,
                    fopixel_y: 0,
                    fopixel_cb: 0,
                    fopixel_cr: 0,
                    nos_up_y: ny,
                    nos_up_cb: ncb,
                    nos_up_cr: ncr,
                });
            }
            _ => return None,
        }
    }

    if seen_row0_end && cur_group_cnt > 0 {
        let g = if first_group {
            cur_group_cnt
        } else {
            cur_group_cnt - 1
        };
        evs_ups_num_minus1.push(g);
    }

    let num_new_pv = next_new_addr - num_reused_pv;
    if num_reused_pv > 0 && num_new_pv >= 15 {
        return None;
    }

    /* Step 4: Fill exact chroma fopixel_cb/cr & pv_type (2/3) */
    if has_chroma {
        let mut fop_yonly = [0u8; 15];
        for (slot, &ri) in used_reused.iter().enumerate() {
            let k = picked_reused[ri].0;
            fop_yonly[slot] = row_state.prev_fop_yonly[k];
        }
        let mut p_cur = 0usize;
        let mut pv_cnt = num_reused_pv as usize;
        for s in &mut strings {
            let len = s.len as usize;
            if s.str_type == 1 {
                let addr = if s.is_new_pv {
                    let a = pv_cnt;
                    fop_yonly[a] = 1;
                    pv_cnt += 1;
                    a
                } else {
                    s.pv_addr as usize
                };
                if fop_yonly[addr] != 0 {
                    for j in 0..len {
                        let (xj, yj) = isc_trav_scan_xy(w, p_cur + j);
                        if ((xj | yj) & 1) == 0 {
                            s.fopixel_cb = orig_u[p_cur + j];
                            s.fopixel_cr = orig_v[p_cur + j];
                            s.pv_type = if s.pv_type == 1 { 3 } else { 2 };
                            fop_yonly[addr] = 0;
                            break;
                        }
                    }
                }
            }
            p_cur += len;
        }
    }

    let evs = IscEvsCu {
        ups_present_flag: ups_present,
        num_new_pv,
        num_reused_pv,
        reused_pv_runs,
        ups_max_length_minus1: ups_max_len.saturating_sub(1),
        evs_ups_num_minus1,
        strings,
    };

    let mut cu = CuInfo::default();
    cu.x = x;
    cu.y = y;
    cu.w = w;
    cu.h = h;
    cu.tree_comp = tree_comp;
    cu.isc_subtype_flag = 1;

    if isc_evs_validate_cu(&cu, &evs, row_state, lcu_size, patch_x0, patch_y0).is_ok() {
        Some(evs)
    } else {
        None
    }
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
                pic.scu_hot[idx].set_coded(true);
                pic.scu_hot[idx].patch_id = 0;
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
                pic.scu_hot[scu].set_coded(true);
                pic.scu_hot[scu].set_pred_mode(PredMode::Isc as u8);
                pic.scu_hot[scu].patch_id = 0;
            }
        }
        isc_fill_scu_sv_map(&mut pic, 0, 0, 8, 8, &parts);
        /* SCU (0,0) bottom-left pixel is (0,3) -> pos=3*8+(8-1-0)=31 -> Part 3 (-8,0) -> (-32,0) in 1/4-pel */
        assert_eq!(pic.scu_bv_at(0), Mv::new(-32, 0));
        assert_eq!(pic.scu_hot[0].isc_cbvp_ok(), 1); // Part 3 starts mid-row (4,2) ends (0,7) -> non-rect!

        /* IBC CU at (8, 0) in P-picture checks Step 2b(2) at (x-4, y+h/2) = (4, 4) -> SCU (1,1) */
        let (cbvp_p, use_p) = derive_cbvp_all(&tab, &pic, &sqh, PicType::P, 8, 0, 8, 8, 0);
        assert!(use_p);
        /* Class 2 (left) filled by tab.list[0] or [1], Class 4 (top-left) not valid -> even idx 4 falls back to cand_a! */
        assert_eq!(cbvp_p[4], pic.scu_bv_at(1 * pic.scu_w + 1));

        /* IBC CU at (8, 0) in I-picture checks Step 2b(1) at (x-8, y+h/2) = (0, 4) -> SCU (0,1) */
        let (cbvp_i, use_i) = derive_cbvp_all(&tab, &pic, &sqh, PicType::I, 8, 0, 8, 8, 0);
        assert!(use_i);
        assert_eq!(cbvp_i[4], pic.scu_bv_at(1 * pic.scu_w));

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
                    rec.scu_hot[scu].set_coded(true);
                    rec.scu_hot[scu].patch_id = 0;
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
                    rec.scu_hot[scu].set_coded(true);
                    rec.scu_hot[scu].patch_id = 0;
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

    #[test]
    fn test_m9_wave2_isc_evs_ubvs_all() {
        use crate::types::{CuInfo, IscEvsRowState, TreeComp};

        let make_pic = |w: usize, h: usize, bd: i32| -> Avs3Pic { Avs3Pic::new(w, h, 64, bd, true) };

        /* 1. Verify 4x4, 8x8, 16x16, 32x16 for Luma & LumaChroma, 8-bit & 10-bit */
        for &bd in &[8i32, 10i32] {
            let scale: Pel = if bd == 10 { 4 } else { 1 };
            let colors_y: [Pel; 4] = [20 * scale, 100 * scale, 180 * scale, 240 * scale];
            let colors_u: [Pel; 4] = [60 * scale, 110 * scale, 150 * scale, 200 * scale];
            let colors_v: [Pel; 4] = [190 * scale, 140 * scale, 90 * scale, 50 * scale];

            for &(w, h) in &[(4usize, 4usize), (8, 8), (16, 16), (32, 16)] {
                for &tree_comp in &[TreeComp::Luma, TreeComp::LumaChroma] {
                    let mut orig = make_pic(128, 64, bd);
                    let mut rec = make_pic(128, 64, bd);
                    for y in 0..h {
                        for x in 0..w {
                            let idx = if w == 4 && h == 4 {
                                /* 4x4 allows budget <= 4 -> use 2 horizontal stripes (cost = 4) */
                                usize::from(y >= 2)
                            } else {
                                (x * 4 / w).min(3)
                            };
                            orig.y_buf[orig.y_origin + y * orig.stride_y + x] = colors_y[idx];
                            if (x & 1) == 0 && (y & 1) == 0 {
                                orig.u_buf[orig.c_origin + (y >> 1) * orig.stride_c + (x >> 1)] =
                                    colors_u[idx];
                                orig.v_buf[orig.c_origin + (y >> 1) * orig.stride_c + (x >> 1)] =
                                    colors_v[idx];
                            }
                        }
                    }

                    let mut row_state = IscEvsRowState::default();
                    isc_evs_on_lcu_start(&mut row_state, &rec, 0, 0, 64, 0);

                    let evs = isc_evs_ubvs_search_cu(
                        &orig, &rec, &row_state, 0, 0, w, h, tree_comp, bd, 64, 0, 0,
                    )
                    .unwrap_or_else(|| {
                        panic!("EVS search failed for {w}x{h} bd={bd} {tree_comp:?}")
                    });

                    let mut cu = CuInfo::default();
                    cu.x = 0;
                    cu.y = 0;
                    cu.w = w;
                    cu.h = h;
                    cu.tree_comp = tree_comp;
                    cu.isc_subtype_flag = 1;

                    assert!(
                        isc_evs_validate_cu(&cu, &evs, &row_state, 64, 0, 0).is_ok(),
                        "validation failed for {w}x{h} bd={bd} {tree_comp:?}"
                    );

                    let mut out_y = vec![0 as Pel; w * h];
                    let cw = w >> 1;
                    let ch = h >> 1;
                    let mut out_u = vec![0 as Pel; cw * ch];
                    let mut out_v = vec![0 as Pel; cw * ch];
                    isc_evs_ubvs_predict_cu(
                        &rec, &row_state, &cu, &evs, &mut out_y, &mut out_u, &mut out_v,
                    );

                    for y in 0..h {
                        for x in 0..w {
                            assert_eq!(
                                out_y[y * w + x],
                                orig.y_buf[orig.y_origin + y * orig.stride_y + x],
                                "luma mismatch {w}x{h} bd={bd} {tree_comp:?} ({x},{y})"
                            );
                        }
                    }
                    if tree_comp == TreeComp::LumaChroma {
                        for y in 0..ch {
                            for x in 0..cw {
                                assert_eq!(
                                    out_u[y * cw + x],
                                    orig.u_buf[orig.c_origin + y * orig.stride_c + x],
                                    "chroma U mismatch {w}x{h} bd={bd} ({x},{y})"
                                );
                                assert_eq!(
                                    out_v[y * cw + x],
                                    orig.v_buf[orig.c_origin + y * orig.stride_c + x],
                                    "chroma V mismatch {w}x{h} bd={bd} ({x},{y})"
                                );
                            }
                        }
                    }

                    for y in 0..h {
                        for x in 0..w {
                            rec.y_buf[rec.y_origin + y * rec.stride_y + x] = out_y[y * w + x];
                        }
                    }
                    if tree_comp == TreeComp::LumaChroma {
                        for y in 0..ch {
                            for x in 0..cw {
                                rec.u_buf[rec.c_origin + y * rec.stride_c + x] = out_u[y * cw + x];
                                rec.v_buf[rec.c_origin + y * rec.stride_c + x] = out_v[y * cw + x];
                            }
                        }
                    }
                    isc_evs_update_row_state(&mut row_state, &rec, &cu, &evs, 64);
                    assert!(row_state.prev_pv_buf_size > 0);
                }
            }
        }

        /* 2. Cross-CU PV reuse & cross-LCU migration to EvsDpb (lcu_size = 128, N_left = 1) */
        {
            let mut orig = make_pic(512, 128, 8);
            let mut rec = make_pic(512, 128, 8);
            for y in 0..16 {
                for x in 0..16 {
                    let c = if x < 8 { 42 } else { 210 };
                    orig.y_buf[orig.y_origin + y * orig.stride_y + x] = c;
                    if (x & 1) == 0 && (y & 1) == 0 {
                        orig.u_buf[orig.c_origin + (y >> 1) * orig.stride_c + (x >> 1)] =
                            if x < 8 { 90 } else { 170 };
                        orig.v_buf[orig.c_origin + (y >> 1) * orig.stride_c + (x >> 1)] =
                            if x < 8 { 160 } else { 80 };
                    }
                }
            }
            let mut row_state = IscEvsRowState::default();
            isc_evs_on_lcu_start(&mut row_state, &rec, 0, 0, 128, 0);
            let evs0 = isc_evs_ubvs_search_cu(
                &orig, &rec, &row_state, 0, 0, 16, 16, TreeComp::LumaChroma, 8, 128, 0, 0,
            )
            .expect("LCU0 EVS search");
            let mut cu0 = CuInfo::default();
            cu0.x = 0;
            cu0.y = 0;
            cu0.w = 16;
            cu0.h = 16;
            cu0.tree_comp = TreeComp::LumaChroma;
            cu0.isc_subtype_flag = 1;
            let mut oy = vec![0 as Pel; 256];
            let mut ou = vec![0 as Pel; 64];
            let mut ov = vec![0 as Pel; 64];
            isc_evs_ubvs_predict_cu(&rec, &row_state, &cu0, &evs0, &mut oy, &mut ou, &mut ov);
            for y in 0..16 {
                for x in 0..16 {
                    rec.y_buf[rec.y_origin + y * rec.stride_y + x] = oy[y * 16 + x];
                }
            }
            for y in 0..8 {
                for x in 0..8 {
                    rec.u_buf[rec.c_origin + y * rec.stride_c + x] = ou[y * 8 + x];
                    rec.v_buf[rec.c_origin + y * rec.stride_c + x] = ov[y * 8 + x];
                }
            }
            isc_evs_update_row_state(&mut row_state, &rec, &cu0, &evs0, 128);
            assert!(row_state.prev_pv_buf_size >= 2);
            assert_eq!(row_state.prev_evs_dpb_index[0], 28);

            /* Advance to LCU 1 at (128, 0): PV at (0, 0) collides with colocated VPDU (128, 0) -> migrates to EvsDpb! */
            isc_evs_on_lcu_start(&mut row_state, &rec, 128, 0, 128, 0);
            assert!(
                (row_state.prev_evs_dpb_index[0] as usize) < 28,
                "expected colocated LCU0 (0,0) PV evicted to EvsDpb at LCU1 (128,0)"
            );

            /* Test reuse in LCU 1 from EvsDpb */
            for y in 0..16 {
                for x in 0..16 {
                    orig.y_buf[orig.y_origin + y * orig.stride_y + (128 + x)] =
                        if x < 8 { 42 } else { 210 };
                }
            }
            let evs1 = isc_evs_ubvs_search_cu(
                &orig, &rec, &row_state, 128, 0, 16, 16, TreeComp::LumaChroma, 8, 128, 0, 0,
            )
            .expect("LCU1 EVS reuse");
            assert!(evs1.num_reused_pv >= 1);
            assert_eq!(evs1.num_new_pv, 0);

            /* Advance to LCU 2 (x=256): LCU 0 PVs remain in EvsDpb (index < 28) */
            isc_evs_on_lcu_start(&mut row_state, &rec, 256, 0, 128, 0);
            assert!((row_state.prev_evs_dpb_index[0] as usize) < 28);
            let saved_y = row_state.evs_dpb[0][row_state.prev_evs_dpb_index[0] as usize];
            assert!(saved_y == 42 || saved_y == 210);

            let mut cu2 = cu0;
            cu2.x = 256;
            cu2.y = 0;
            let mut oy2 = vec![0 as Pel; 256];
            let mut ou2 = vec![0 as Pel; 64];
            let mut ov2 = vec![0 as Pel; 64];
            for y in 0..16 {
                for x in 0..16 {
                    orig.y_buf[orig.y_origin + y * orig.stride_y + (256 + x)] =
                        if x < 8 { 42 } else { 210 };
                    if (x & 1) == 0 && (y & 1) == 0 {
                        orig.u_buf[orig.c_origin + (y >> 1) * orig.stride_c + ((256 + x) >> 1)] =
                            if x < 8 { 90 } else { 170 };
                        orig.v_buf[orig.c_origin + (y >> 1) * orig.stride_c + ((256 + x) >> 1)] =
                            if x < 8 { 160 } else { 80 };
                    }
                }
            }
            let evs2 = isc_evs_ubvs_search_cu(
                &orig, &rec, &row_state, 256, 0, 16, 16, TreeComp::LumaChroma, 8, 128, 0, 0,
            )
            .expect("LCU2 EVS search from EvsDpb");
            assert!(evs2.num_reused_pv >= 1);
            assert!(isc_evs_validate_cu(&cu2, &evs2, &row_state, 128, 0, 0).is_ok());
            isc_evs_ubvs_predict_cu(&rec, &row_state, &cu2, &evs2, &mut oy2, &mut ou2, &mut ov2);
            for y in 0..16 {
                for x in 0..16 {
                    assert_eq!(oy2[y * 16 + x], if x < 8 { 42 } else { 210 });
                }
            }
            for y in 0..8 {
                for x in 0..8 {
                    assert_eq!(ou2[y * 8 + x], if x < 4 { 90 } else { 170 });
                    assert_eq!(ov2[y * 8 + x], if x < 4 { 160 } else { 80 });
                }
            }
        }

        /* 3. Budget & size limit rejections + patch row reset */
        {
            let row_state = IscEvsRowState::default();
            let mut cu = CuInfo::default();
            cu.w = 64;
            cu.h = 64;
            cu.isc_subtype_flag = 1;
            assert!(isc_evs_validate_cu(&cu, &IscEvsCu::default(), &row_state, 64, 0, 0).is_err());

            cu.w = 4;
            cu.h = 4;
            let bad_pv = IscEvsCu {
                ups_present_flag: false,
                num_new_pv: 3,
                num_reused_pv: 0,
                reused_pv_runs: vec![],
                ups_max_length_minus1: 0,
                evs_ups_num_minus1: vec![],
                strings: vec![
                    IscEvsString {
                        str_type: 1, len: 1, pv_addr: 0, is_new_pv: true, pv_type: 1,
                        fopixel_y: 10, fopixel_cb: 0, fopixel_cr: 0,
                        nos_up_y: vec![], nos_up_cb: vec![], nos_up_cr: vec![],
                    },
                    IscEvsString {
                        str_type: 1, len: 1, pv_addr: 1, is_new_pv: true, pv_type: 1,
                        fopixel_y: 20, fopixel_cb: 0, fopixel_cr: 0,
                        nos_up_y: vec![], nos_up_cb: vec![], nos_up_cr: vec![],
                    },
                    IscEvsString {
                        str_type: 1, len: 14, pv_addr: 2, is_new_pv: true, pv_type: 1,
                        fopixel_y: 30, fopixel_cb: 0, fopixel_cr: 0,
                        nos_up_y: vec![], nos_up_cb: vec![], nos_up_cr: vec![],
                    },
                ],
            };
            assert!(isc_evs_validate_cu(&cu, &bad_pv, &row_state, 64, 0, 0).is_err());

            let mut noise = make_pic(64, 64, 8);
            let rec = make_pic(64, 64, 8);
            for y in 0..8 {
                for x in 0..8 {
                    noise.y_buf[noise.y_origin + y * noise.stride_y + x] =
                        ((y * 31 + x * 7) % 256) as Pel;
                }
            }
            assert!(isc_evs_ubvs_search_cu(
                &noise, &rec, &row_state, 0, 0, 8, 8, TreeComp::Luma, 8, 64, 0, 0
            )
            .is_none());

            let mut rs = IscEvsRowState::default();
            rs.prev_pv_buf_size = 3;
            rs.prev_pp_info_list[0] = [10, 10];
            isc_evs_on_lcu_start(&mut rs, &rec, 128, 0, 64, 128);
            assert_eq!(rs.prev_pv_buf_size, 0);
            assert_eq!(rs.prev_pp_info_list[0], [-1, -1]);
        }

        /* 4. Table 42 delta == mv_addr validation + no-UPS 1-PV/2-PV + cross-w UPS */
        {
            let row_state = IscEvsRowState::default();
            let rec = make_pic(64, 64, 8);

            /* Two-color no-UPS 8x8 horizontal stripes (cross-w EVS & 2nd new PV) */
            let mut two = make_pic(64, 64, 8);
            for y in 0..8 {
                for x in 0..8 {
                    two.y_buf[two.y_origin + y * two.stride_y + x] = if y < 4 { 33 } else { 200 };
                }
            }
            let evs_two = isc_evs_ubvs_search_cu(
                &two, &rec, &row_state, 0, 0, 8, 8, TreeComp::Luma, 8, 64, 0, 0,
            )
            .expect("2-color no-UPS 8x8");
            assert!(!evs_two.ups_present_flag);
            assert_eq!(evs_two.num_new_pv, 2);

            /* Single-color no-UPS 8x8 */
            let mut one = make_pic(64, 64, 8);
            for y in 0..8 {
                for x in 0..8 {
                    one.y_buf[one.y_origin + y * one.stride_y + x] = 77;
                }
            }
            let evs_one = isc_evs_ubvs_search_cu(
                &one, &rec, &row_state, 0, 0, 8, 8, TreeComp::Luma, 8, 64, 0, 0,
            )
            .expect("1-color no-UPS 8x8");
            assert!(!evs_one.ups_present_flag);
            assert_eq!(evs_one.num_new_pv, 1);

            /* Cross-w UPS (row0 end & row1 start are distinct unmatched pixels) */
            let mut xw = make_pic(64, 64, 8);
            for y in 0..8 {
                for x in 0..8 {
                    xw.y_buf[xw.y_origin + y * xw.stride_y + x] = 50;
                }
            }
            /* TravScan pos 7 = (7,0), pos 8 = (7,1) */
            xw.y_buf[xw.y_origin + 0 * xw.stride_y + 7] = 11;
            xw.y_buf[xw.y_origin + 1 * xw.stride_y + 7] = 22;
            let evs_xw = isc_evs_ubvs_search_cu(
                &xw, &rec, &row_state, 0, 0, 8, 8, TreeComp::Luma, 8, 64, 0, 0,
            )
            .expect("cross-w UPS 8x8 must merge cleanly without adjacent UPS strings");
            assert!(evs_xw.ups_present_flag);
            for pair in evs_xw.strings.windows(2) {
                assert!(
                    !(pair[0].str_type == 2 && pair[1].str_type == 2),
                    "adjacent UPS strings violate Table 42"
                );
            }

            /* Explicit negative test: adjacent UPS strings with total_pvs > 0 must be rejected */
            let mut cu = CuInfo::default();
            cu.w = 8;
            cu.h = 8;
            cu.isc_subtype_flag = 1;
            let bad_adj_ups = IscEvsCu {
                ups_present_flag: true,
                num_new_pv: 1,
                num_reused_pv: 0,
                reused_pv_runs: vec![],
                ups_max_length_minus1: 1,
                evs_ups_num_minus1: vec![0],
                strings: vec![
                    IscEvsString {
                        str_type: 2, len: 1, pv_addr: 0, is_new_pv: false, pv_type: 0,
                        fopixel_y: 0, fopixel_cb: 0, fopixel_cr: 0,
                        nos_up_y: vec![11], nos_up_cb: vec![], nos_up_cr: vec![],
                    },
                    IscEvsString {
                        str_type: 2, len: 1, pv_addr: 0, is_new_pv: false, pv_type: 0,
                        fopixel_y: 0, fopixel_cb: 0, fopixel_cr: 0,
                        nos_up_y: vec![22], nos_up_cb: vec![], nos_up_cr: vec![],
                    },
                    IscEvsString {
                        str_type: 1, len: 6, pv_addr: 0, is_new_pv: true, pv_type: 1,
                        fopixel_y: 50, fopixel_cb: 0, fopixel_cr: 0,
                        nos_up_y: vec![], nos_up_cb: vec![], nos_up_cr: vec![],
                    },
                    IscEvsString {
                        str_type: 0, len: 56, pv_addr: 0, is_new_pv: false, pv_type: 0,
                        fopixel_y: 0, fopixel_cb: 0, fopixel_cr: 0,
                        nos_up_y: vec![], nos_up_cb: vec![], nos_up_cr: vec![],
                    },
                ],
            };
            assert!(
                isc_evs_validate_cu(&cu, &bad_adj_ups, &row_state, 64, 0, 0).is_err(),
                "adjacent UPS strings with total_pvs > 0 must be rejected"
            );
        }
    }
}
