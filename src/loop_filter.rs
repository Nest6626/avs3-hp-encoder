//! In-loop ESAO & ALF/EALF module (Milestone 7 Wave 2, owned by @intra-tq).
//!
//! Pure safe Rust (`#![deny(unsafe_code)]`) normative filters and RD-optimal
//! solvers strictly matching T/AI 109.2—2021 Sections 7.1.9, 7.2.8–7.2.9,
//! 9.11.2, and 9.12.1–9.12.5.

use crate::simd::{
    alf_collect_lcu_stats, alf_eval_lcu_sse, alf_filter_unit, ccsao_eval_lcu_sse,
    ccsao_filter_unit, esao_chroma_eval_lcu_sse, esao_chroma_filter_unit, esao_luma_eval_lcu_sse,
    esao_luma_filter_unit,
};
use crate::tables::{AVS3_ESAO_TABLE_UV, derive_chroma_qp};
use crate::types::{Avs3Pic, Avs3PicHdr, Avs3Sqh, Pel, PicType};

/* =========================================================================
 * Normative Tables (T/AI 109.2—2021)
 * ========================================================================= */

/// Section 9.12.4: regionTable[16] for ALF (`EalfEnableFlag == 0`).
const ALF_REGION_TABLE: [usize; 16] = [
    0, 1, 4, 5, 15, 2, 3, 6, 14, 11, 10, 7, 13, 12, 9, 8,
];

/// Section 9.12.4: regionTable[4][64] for EALF (`EalfEnableFlag == 1`).
const EALF_REGION_TABLE: [[usize; 64]; 4] = [
    [
        63, 60, 59, 58, 5, 4, 3, 0, 62, 61, 56, 57, 6, 7, 2, 1, 49, 50, 55, 54, 9, 8, 13, 14,
        48, 51, 52, 53, 10, 11, 12, 15, 47, 46, 33, 32, 31, 30, 17, 16, 44, 45, 34, 35, 28, 29, 18,
        19, 43, 40, 39, 36, 27, 24, 23, 20, 42, 41, 38, 37, 26, 25, 22, 21,
    ],
    [
        42, 43, 44, 47, 48, 49, 62, 63, 41, 40, 45, 46, 51, 50, 61, 60, 38, 39, 34, 33, 52, 55, 56,
        59, 37, 36, 35, 32, 53, 54, 57, 58, 26, 27, 28, 31, 10, 9, 6, 5, 25, 24, 29, 30, 11, 8, 7,
        4, 22, 23, 18, 17, 12, 13, 2, 3, 21, 20, 19, 16, 15, 14, 1, 0,
    ],
    [
        21, 22, 25, 26, 37, 38, 41, 42, 20, 23, 24, 27, 36, 39, 40, 43, 19, 18, 29, 28, 35, 34, 45,
        44, 16, 17, 30, 31, 32, 33, 46, 47, 15, 12, 11, 10, 53, 52, 51, 48, 14, 13, 8, 9, 54, 55,
        50, 49, 1, 2, 7, 6, 57, 56, 61, 62, 0, 3, 4, 5, 58, 59, 60, 63,
    ],
    [
        0, 1, 14, 15, 16, 19, 20, 21, 3, 2, 13, 12, 17, 18, 23, 22, 4, 7, 8, 11, 30, 29, 24, 25, 5,
        6, 9, 10, 31, 28, 27, 26, 58, 57, 54, 53, 32, 35, 36, 37, 59, 56, 55, 52, 33, 34, 39, 38,
        60, 61, 50, 51, 46, 45, 40, 41, 63, 62, 49, 48, 47, 44, 43, 42,
    ],
];

/* =========================================================================
 * Common Helpers (Plane Snapshots, Patch Geometry, Rate Estimation)
 * ========================================================================= */

#[inline]
fn ue_bits(v: u32) -> f64 {
    let n = v + 1;
    let ilog2 = 31 - n.leading_zeros();
    (2 * ilog2 + 1) as f64
}

#[inline]
fn se_bits(v: i32) -> f64 {
    let mapped = if v == 0 {
        0u32
    } else if v > 0 {
        (2 * v - 1) as u32
    } else {
        (-2 * v) as u32
    };
    ue_bits(mapped)
}

/// Snapshot active `[0..w) x [0..h)` region of a picture plane in row-major order.
fn snapshot_plane(buf: &[Pel], stride: usize, margin: usize, w: usize, h: usize) -> Vec<i32> {
    let mut out = vec![0i32; w * h];
    for y in 0..h {
        let src_off = (y + margin) * stride + margin;
        let dst_off = y * w;
        for x in 0..w {
            out[dst_off + x] = i32::from(buf[src_off + x]);
        }
    }
    out
}

/// Luma domain bounds `(x0, x1, y0, y1)` for the patch containing LCU `(lcu_col, lcu_row)`.
/// When `CplfEnableFlag == 1` or SCU maps are empty, returns full coded picture `(0, coded_w, 0, coded_h)`.
fn lcu_patch_bounds_luma(
    pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    lcu_col: usize,
    lcu_row: usize,
) -> (usize, usize, usize, usize) {
    let cplf = sqh.cross_patch_loop_filter_enable_flag != 0;
    if cplf || !pic.has_maps() || pic.scu_w == 0 || pic.scu_h == 0 {
        return (0, pic.coded_w, 0, pic.coded_h);
    }

    let lcu = sqh.lcu_size.max(32);
    let lx = lcu_col * lcu;
    let ly = lcu_row * lcu;
    let sx0 = lx >> 2;
    let sy0 = ly >> 2;
    if sx0 >= pic.scu_w || sy0 >= pic.scu_h {
        return (0, pic.coded_w, 0, pic.coded_h);
    }

    let pid = pic.scu_hot[sy0 * pic.scu_w + sx0].patch_id;
    let max_sx = (pic.coded_w >> 2).min(pic.scu_w);
    let max_sy = (pic.coded_h >> 2).min(pic.scu_h);

    let mut left = sx0;
    while left > 0 && pic.scu_hot[sy0 * pic.scu_w + (left - 1)].patch_id == pid {
        left -= 1;
    }
    let mut right = sx0 + 1;
    while right < max_sx && pic.scu_hot[sy0 * pic.scu_w + right].patch_id == pid {
        right += 1;
    }
    let mut top = sy0;
    while top > 0 && pic.scu_hot[(top - 1) * pic.scu_w + sx0].patch_id == pid {
        top -= 1;
    }
    let mut bottom = sy0 + 1;
    while bottom < max_sy && pic.scu_hot[bottom * pic.scu_w + sx0].patch_id == pid {
        bottom += 1;
    }

    (
        left << 2,
        (right << 2).min(pic.coded_w),
        top << 2,
        (bottom << 2).min(pic.coded_h),
    )
}

/// Section 9.11.2.2: Luma ESAO filtering unit E3 `(x0, x1, y0, y1)`.
/// Insets by 1 sample on edges coinciding with picture boundary (cplf=1) or patch boundary (cplf=0).
#[inline]
fn esao_luma_unit(
    pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    lcu_col: usize,
    lcu_row: usize,
) -> (usize, usize, usize, usize) {
    let lcu = sqh.lcu_size.max(32);
    let lx = lcu_col * lcu;
    let ly = lcu_row * lcu;
    let rx = (lx + lcu).min(pic.coded_w);
    let by = (ly + lcu).min(pic.coded_h);
    let (dom_x0, dom_x1, dom_y0, dom_y1) = lcu_patch_bounds_luma(pic, sqh, lcu_col, lcu_row);

    let x0 = if lx <= dom_x0 { lx + 1 } else { lx };
    let x1 = if rx >= dom_x1 { rx.saturating_sub(1) } else { rx };
    let y0 = if ly <= dom_y0 { ly + 1 } else { ly };
    let y1 = if by >= dom_y1 { by.saturating_sub(1) } else { by };
    (x0, x1, y0, y1)
}

/// Section 9.11.2.2: Chroma ESAO filtering unit `(cx0, cx1, cy0, cy1)` (no 1-sample inset).
#[inline]
fn esao_chroma_unit(
    pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    lcu_col: usize,
    lcu_row: usize,
) -> (usize, usize, usize, usize) {
    let lcu = sqh.lcu_size.max(32);
    let cx0 = (lcu_col * lcu) >> 1;
    let cy0 = (lcu_row * lcu) >> 1;
    let cx1 = ((lcu_col * lcu + lcu).min(pic.coded_w)) >> 1;
    let cy1 = ((lcu_row * lcu + lcu).min(pic.coded_h)) >> 1;
    (cx0, cx1, cy0, cy1)
}

/// Section 9.12.3: ALF/EALF filtering unit E2 and allowed domain bounds.
/// Returns `((u_x0, u_x1, u_y0, u_y1), (dom_x0, dom_x1, dom_y0, dom_y1))`.
#[inline]
fn alf_unit(
    pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    lcu_col: usize,
    lcu_row: usize,
    is_chroma: bool,
) -> ((usize, usize, usize, usize), (usize, usize, usize, usize)) {
    let lcu = sqh.lcu_size.max(32);
    let lx = lcu_col * lcu;
    let ly = lcu_row * lcu;
    let rx = (lx + lcu).min(pic.coded_w);
    let by = (ly + lcu).min(pic.coded_h);
    let cplf = sqh.cross_patch_loop_filter_enable_flag != 0;
    let dom_luma = lcu_patch_bounds_luma(pic, sqh, lcu_col, lcu_row);
    let is_top_boundary = ly == 0 || (!cplf && ly == dom_luma.2);

    if !is_chroma {
        let u_y1 = if by < pic.coded_h {
            by.saturating_sub(4)
        } else {
            by
        };
        let u_y0 = if is_top_boundary {
            ly
        } else {
            ly.saturating_sub(4)
        };
        ((lx, rx, u_y0, u_y1), dom_luma)
    } else {
        let cx0 = lx >> 1;
        let cx1 = rx >> 1;
        let cy_top = ly >> 1;
        let cy_bot = by >> 1;
        let u_y1 = if by < pic.coded_h {
            cy_bot.saturating_sub(4)
        } else {
            cy_bot
        };
        let u_y0 = if is_top_boundary {
            cy_top
        } else {
            cy_top.saturating_sub(4)
        };
        let dom_c = (
            dom_luma.0 >> 1,
            dom_luma.1 >> 1,
            dom_luma.2 >> 1,
            dom_luma.3 >> 1,
        );
        ((cx0, cx1, u_y0, u_y1), dom_c)
    }
}

/* =========================================================================
 * ESAO Normative Filtering (Section 9.11.2.3 & Table 124)
 * ========================================================================= */

#[inline]
fn esao_luma_class(
    snap: &[i32],
    w: usize,
    x: usize,
    y: usize,
    param: usize,
    luma_type: u8,
    bit_depth: i32,
) -> usize {
    let center = snap[y * w + x];
    let mut c1 = if luma_type == 0 { 8i32 } else { 0i32 };
    for dy in -1isize..=1 {
        let ny = (y as isize + dy) as usize;
        let row = ny * w;
        for dx in -1isize..=1 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = (x as isize + dx) as usize;
            let nbr = snap[row + nx];
            if luma_type == 0 {
                if center < nbr {
                    c1 += 1;
                } else if center > nbr {
                    c1 -= 1;
                }
            } else if center < nbr {
                c1 += 1;
            }
        }
    }
    let classes = if luma_type != 0 { 9usize } else { 17usize };
    let band = ((center as usize) * param) >> bit_depth;
    band * classes + (c1 as usize)
}

#[inline]
fn esao_luma_c1_pair(snap: &[i32], w: usize, x: usize, y: usize) -> (usize, usize) {
    let center = snap[y * w + x];
    let mut c1_t0 = 8i32;
    let mut c1_t1 = 0i32;
    for dy in -1isize..=1 {
        let ny = (y as isize + dy) as usize;
        let row = ny * w;
        for dx in -1isize..=1 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nbr = snap[row + (x as isize + dx) as usize];
            if center < nbr {
                c1_t0 += 1;
                c1_t1 += 1;
            } else if center > nbr {
                c1_t0 -= 1;
            }
        }
    }
    (c1_t0 as usize, c1_t1 as usize)
}

/// Apply normative ESAO filtering in-place to `rec` according to `sqh` and `ph`.
pub fn esao_filter_picture(rec: &mut Avs3Pic, sqh: &Avs3Sqh, ph: &Avs3PicHdr) {
    if !ph.esao.pic_enable[0] && !ph.esao.pic_enable[1] && !ph.esao.pic_enable[2] {
        return;
    }

    let bd = rec.bit_depth;
    let w_y = rec.coded_w;
    let h_y = rec.coded_h;
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);

    // Luma (comp = 0)
    if ph.esao.pic_enable[0] && w_y > 0 && h_y > 0 {
        let snap = snapshot_plane(&rec.y_buf, rec.stride_y, rec.margin_y, w_y, h_y);
        let lcu_ctrl = ph.esao.lcu_ctrl[0];
        let set_num = if lcu_ctrl {
            usize::from(ph.esao.set_num[0].clamp(1, 2))
        } else {
            1
        };

        for lr in 0..lcu_rows {
            for lc in 0..lcu_cols {
                let lcu_idx = lr * lcu_cols + lc;
                if lcu_ctrl && ph.esao.lcu_enable[0].get(lcu_idx).copied().unwrap_or(1) == 0 {
                    continue;
                }
                let set_idx = if lcu_ctrl && set_num > 1 {
                    (ph.esao.lcu_set_idx[0].get(lcu_idx).copied().unwrap_or(0) as usize)
                        .min(set_num - 1)
                } else {
                    0
                };

                let param = usize::from(ph.esao.luma_param_minus1[set_idx].min(15)) + 1;
                let luma_type = ph.esao.luma_type[set_idx] & 1;
                let coeffs = &ph.esao.coeff[0][set_idx];
                let (x0, x1, y0, y1) = esao_luma_unit(rec, sqh, lc, lr);
                if x0 >= x1 || y0 >= y1 {
                    continue;
                }

                esao_luma_filter_unit(
                    &snap,
                    &mut rec.y_buf,
                    rec.stride_y,
                    rec.margin_y,
                    w_y,
                    x0,
                    x1,
                    y0,
                    y1,
                    param,
                    luma_type,
                    coeffs,
                    bd,
                );
            }
        }
        rec.y_u8_valid = false;
    }

    // Chroma (comp = 1 -> Cb, comp = 2 -> Cr)
    let w_c = w_y >> 1;
    let h_c = h_y >> 1;
    if w_c > 0 && h_c > 0 {
        for comp in 1..=2 {
            if !ph.esao.pic_enable[comp] {
                continue;
            }
            let cidx = comp - 1;
            let lcu_ctrl = ph.esao.lcu_ctrl[comp];
            let set_num = if lcu_ctrl {
                usize::from(ph.esao.set_num[comp].clamp(1, 2))
            } else {
                1
            };

            let (buf_ref, stride_c, margin_c) = if comp == 1 {
                (&mut rec.u_buf, rec.stride_c, rec.margin_c)
            } else {
                (&mut rec.v_buf, rec.stride_c, rec.margin_c)
            };

            for lr in 0..lcu_rows {
                for lc in 0..lcu_cols {
                    let lcu_idx = lr * lcu_cols + lc;
                    if lcu_ctrl
                        && ph.esao.lcu_enable[comp].get(lcu_idx).copied().unwrap_or(1) == 0
                    {
                        continue;
                    }
                    let set_idx = if lcu_ctrl && set_num > 1 {
                        (ph.esao.lcu_set_idx[comp].get(lcu_idx).copied().unwrap_or(0) as usize)
                            .min(set_num - 1)
                    } else {
                        0
                    };

                    let param_idx = usize::from(ph.esao.chroma_param_idx[cidx][set_idx].min(95));
                    let tab_val = AVS3_ESAO_TABLE_UV[param_idx];
                    let band_mode = ph.esao.chroma_band_mode[cidx][set_idx];
                    let start_b = if band_mode {
                        usize::from(ph.esao.chroma_start_band[cidx][set_idx])
                    } else {
                        0
                    };
                    let band_n = if band_mode {
                        usize::from(ph.esao.chroma_band_num[cidx][set_idx])
                    } else {
                        tab_val
                    };
                    let coeffs = &ph.esao.coeff[comp][set_idx];

                    let cx0 = (lc * sqh.lcu_size.max(32)) >> 1;
                    let cy0 = (lr * sqh.lcu_size.max(32)) >> 1;
                    let cx1 = ((lc * sqh.lcu_size.max(32) + sqh.lcu_size.max(32)).min(w_y)) >> 1;
                    let cy1 = ((lr * sqh.lcu_size.max(32) + sqh.lcu_size.max(32)).min(h_y)) >> 1;
                    if cx0 >= cx1 || cy0 >= cy1 {
                        continue;
                    }

                    let mut eff_coeffs = [0i8; 272];
                    if band_mode {
                        let end_b = (start_b + band_n).min(tab_val.min(272));
                        if start_b < end_b {
                            eff_coeffs[start_b..end_b].copy_from_slice(&coeffs[start_b..end_b]);
                        }
                    } else {
                        eff_coeffs = *coeffs;
                    }
                    esao_chroma_filter_unit(
                        buf_ref,
                        stride_c,
                        margin_c,
                        cx0,
                        cx1,
                        cy0,
                        cy1,
                        tab_val,
                        &eff_coeffs,
                        bd,
                    );
                }
            }
        }
    }
}

/* =========================================================================
 * ESAO Encoder RD Solver
 * ========================================================================= */

#[inline]
fn solve_esao_offset(sum_err: i64, count: u32, lambda_sse: f64) -> (i8, f64) {
    if count == 0 || sum_err == 0 {
        return (0, 0.0);
    }
    let n = f64::from(count);
    let raw = (sum_err as f64 / n).round() as i32;
    let cand = raw.clamp(-15, 15);
    if cand == 0 {
        return (0, 0.0);
    }
    let mut best_off = 0i32;
    let mut best_cost = lambda_sse * se_bits(0);
    let lo = cand.min(0);
    let hi = cand.max(0);
    for o in lo..=hi {
        let d_delta = (n * f64::from(o * o)) - 2.0 * f64::from(o) * (sum_err as f64);
        let r_cost = lambda_sse * se_bits(o);
        let j = d_delta + r_cost;
        if j < best_cost {
            best_cost = j;
            best_off = o;
        }
    }
    (best_off as i8, best_cost)
}

#[allow(clippy::too_many_arguments)]
fn eval_esao_luma_lcu_sse(
    orig: &[i32],
    snap: &[i32],
    w_y: usize,
    vis_w: usize,
    vis_h: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    param: usize,
    luma_type: u8,
    coeffs: &[i8; 272],
    bit_depth: i32,
) -> (i64, i64) {
    let ex1 = x1.min(vis_w);
    let ey1 = y1.min(vis_h);
    if x0 >= ex1 || y0 >= ey1 {
        return (0, 0);
    }
    esao_luma_eval_lcu_sse(
        orig, snap, w_y, x0, ex1, y0, ey1, param, luma_type, coeffs, bit_depth,
    )
}

fn solve_esao_luma_set_from_lcus(
    orig: &[i32],
    snap: &[i32],
    w_y: usize,
    vis_w: usize,
    vis_h: usize,
    lcu_units: &[(usize, usize, usize, usize)],
    lcu_mask: &[bool],
    param: usize,
    luma_type: u8,
    bit_depth: i32,
    lambda_sse: f64,
) -> [i8; 272] {
    let classes = if luma_type != 0 { 9usize } else { 17usize };
    let num_coeff = classes * param;
    let mut sum_err = [0i64; 272];
    let mut cnt = [0u32; 272];

    for (idx, &(x0, x1, y0, y1)) in lcu_units.iter().enumerate() {
        if !lcu_mask[idx] {
            continue;
        }
        let ex1 = x1.min(vis_w);
        let ey1 = y1.min(vis_h);
        for y in y0..ey1 {
            let row = y * w_y;
            for x in x0..ex1 {
                let p = snap[row + x];
                let o = orig[row + x];
                let c = esao_luma_class(snap, w_y, x, y, param, luma_type, bit_depth);
                sum_err[c] += i64::from(o - p);
                cnt[c] += 1;
            }
        }
    }

    let mut coeffs = [0i8; 272];
    for c in 0..num_coeff {
        let (off, _) = solve_esao_offset(sum_err[c], cnt[c], lambda_sse);
        coeffs[c] = off;
    }
    coeffs
}

fn encode_esao_luma(
    orig_pic: &Avs3Pic,
    rec_pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    lambda_sse: f64,
) {
    let w_y = rec_pic.coded_w;
    let h_y = rec_pic.coded_h;
    let vis_w = orig_pic.width.min(w_y);
    let vis_h = orig_pic.height.min(h_y);
    let bd = rec_pic.bit_depth;
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);
    let num_lcus = lcu_cols * lcu_rows;

    ph.esao.pic_enable[0] = false;
    ph.esao.lcu_ctrl[0] = false;
    ph.esao.set_num[0] = 1;
    ph.esao.lcu_enable[0] = vec![0u8; num_lcus];
    ph.esao.lcu_set_idx[0] = vec![0u8; num_lcus];
    if w_y == 0 || h_y == 0 || vis_w == 0 || vis_h == 0 {
        return;
    }

    let snap = snapshot_plane(&rec_pic.y_buf, rec_pic.stride_y, rec_pic.margin_y, w_y, h_y);
    let orig = snapshot_plane(&orig_pic.y_buf, orig_pic.stride_y, orig_pic.margin_y, w_y, h_y);

    let levels = 1usize << bd;
    let mut sum0 = vec![0i64; levels * 17];
    let mut cnt0 = vec![0u32; levels * 17];
    let mut sum1 = vec![0i64; levels * 9];
    let mut cnt1 = vec![0u32; levels * 9];

    let mut lcu_units = Vec::with_capacity(num_lcus);
    let mut lcu_mean_err = vec![0.0f64; num_lcus];
    for lr in 0..lcu_rows {
        for lc in 0..lcu_cols {
            let (x0, x1, y0, y1) = esao_luma_unit(rec_pic, sqh, lc, lr);
            lcu_units.push((x0, x1, y0, y1));
            let ex1 = x1.min(vis_w);
            let ey1 = y1.min(vis_h);
            let mut lcu_err_acc = 0i64;
            let mut lcu_px = 0usize;
            for y in y0..ey1 {
                let row = y * w_y;
                for x in x0..ex1 {
                    let p = snap[row + x];
                    let err = i64::from(orig[row + x] - p);
                    let (c1_0, c1_1) = esao_luma_c1_pair(&snap, w_y, x, y);
                    let pu = p as usize;
                    let idx0 = pu * 17 + c1_0;
                    sum0[idx0] += err;
                    cnt0[idx0] += 1;
                    let idx1 = pu * 9 + c1_1;
                    sum1[idx1] += err;
                    cnt1[idx1] += 1;
                    lcu_err_acc += err;
                    lcu_px += 1;
                }
            }
            if lcu_px > 0 {
                lcu_mean_err[lr * lcu_cols + lc] = (lcu_err_acc as f64) / (lcu_px as f64);
            }
        }
    }

    // Evaluate all (luma_type in 0..=1, param in 1..=16) via exact (pel, c1) histogram folding
    let mut cands: Vec<(f64, u8, usize, [i8; 272])> = Vec::with_capacity(32);
    for luma_type in 0u8..=1 {
        let classes = if luma_type != 0 { 9usize } else { 17usize };
        for param in 1usize..=16 {
            let num_coeff = classes * param;
            let mut b_sum = [0i64; 272];
            let mut b_cnt = [0u32; 272];
            for p in 0..levels {
                let band = (p * param) >> bd;
                let base_dst = band * classes;
                let base_src = p * classes;
                if luma_type == 0 {
                    for c1 in 0..17 {
                        b_sum[base_dst + c1] += sum0[base_src + c1];
                        b_cnt[base_dst + c1] += cnt0[base_src + c1];
                    }
                } else {
                    for c1 in 0..9 {
                        b_sum[base_dst + c1] += sum1[base_src + c1];
                        b_cnt[base_dst + c1] += cnt1[base_src + c1];
                    }
                }
            }
            let mut coeffs = [0i8; 272];
            let mut rd_est = lambda_sse * 7.0; // pic_enable + lcu_ctrl + 4b param + 1b type
            let mut any_nz = false;
            for c in 0..num_coeff {
                let (off, j) = solve_esao_offset(b_sum[c], b_cnt[c], lambda_sse);
                coeffs[c] = off;
                rd_est += j;
                if off != 0 {
                    any_nz = true;
                }
            }
            if any_nz {
                cands.push((rd_est, luma_type, param, coeffs));
            }
        }
    }

    if cands.is_empty() {
        return;
    }
    cands.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Exact pixel-level RD evaluation for top candidates across lcu_ctrl modes
    let mut best_gain_rd = 0.0f64; // Must be strictly < 0 to enable
    let mut best_param_m1 = 0u8;
    let mut best_luma_type = 0u8;
    let mut best_lcu_ctrl = false;
    let mut best_set_num = 1u8;
    let mut best_coeffs = [[0i8; 272]; 2];
    let mut best_lcu_en = vec![0u8; num_lcus];
    let mut best_lcu_set = vec![0u8; num_lcus];
    let mut best_luma_type2 = 0u8;
    let mut best_param_m1_2 = 0u8;

    let top_n = cands.len().min(2);
    for &(_, luma_type, param, init_coeffs) in &cands[..top_n] {
        let classes = if luma_type != 0 { 9usize } else { 17usize };
        let num_coeff = classes * param;
        let hdr_bits_1set: f64 = 5.0
            + (0..num_coeff)
                .map(|c| se_bits(i32::from(init_coeffs[c])))
                .sum::<f64>();

        // Mode A: lcu_ctrl = false (all LCUs enabled, set 0)
        let mut lcu_sse_b = Vec::with_capacity(num_lcus);
        let mut lcu_sse_a = Vec::with_capacity(num_lcus);
        let mut tot_delta_sse_all = 0i64;
        for &(x0, x1, y0, y1) in &lcu_units {
            let (sb, sa) = eval_esao_luma_lcu_sse(
                &orig,
                &snap,
                w_y,
                vis_w,
                vis_h,
                x0,
                x1,
                y0,
                y1,
                param,
                luma_type,
                &init_coeffs,
                bd,
            );
            tot_delta_sse_all += sa - sb;
            lcu_sse_b.push(sb);
            lcu_sse_a.push(sa);
        }
        let rd_no_ctrl = (tot_delta_sse_all as f64) + lambda_sse * (2.0 + hdr_bits_1set);
        if rd_no_ctrl < best_gain_rd {
            best_gain_rd = rd_no_ctrl;
            best_param_m1 = (param - 1) as u8;
            best_luma_type = luma_type;
            best_lcu_ctrl = false;
            best_set_num = 1;
            best_coeffs[0] = init_coeffs;
            best_lcu_en.fill(1);
            best_lcu_set.fill(0);
        }

        // Mode B: lcu_ctrl = true, set_num = 1 (with 1 refinement round over enabled LCUs)
        let mut mask = Vec::with_capacity(num_lcus);
        for idx in 0..num_lcus {
            let ds = (lcu_sse_a[idx] - lcu_sse_b[idx]) as f64;
            mask.push(ds + lambda_sse < 0.0);
        }
        if mask.iter().any(|&m| m) && mask.iter().any(|&m| !m) {
            let ref_coeffs = solve_esao_luma_set_from_lcus(
                &orig, &snap, w_y, vis_w, vis_h, &lcu_units, &mask, param, luma_type, bd,
                lambda_sse,
            );
            let mut tot_ds = 0i64;
            let mut en_vec = vec![0u8; num_lcus];
            for (idx, &(x0, x1, y0, y1)) in lcu_units.iter().enumerate() {
                let (sb, sa) = eval_esao_luma_lcu_sse(
                    &orig,
                    &snap,
                    w_y,
                    vis_w,
                    vis_h,
                    x0,
                    x1,
                    y0,
                    y1,
                    param,
                    luma_type,
                    &ref_coeffs,
                    bd,
                );
                if ((sa - sb) as f64) + lambda_sse < 0.0 {
                    en_vec[idx] = 1;
                    tot_ds += sa - sb;
                }
            }
            if en_vec.iter().any(|&e| e != 0) {
                let bits_ref: f64 = 3.0 // pic_enable + lcu_ctrl + set_num
                    + 5.0
                    + (0..num_coeff)
                        .map(|c| se_bits(i32::from(ref_coeffs[c])))
                        .sum::<f64>()
                    + (num_lcus as f64);
                let rd_ctrl1 = (tot_ds as f64) + lambda_sse * bits_ref;
                if rd_ctrl1 < best_gain_rd {
                    best_gain_rd = rd_ctrl1;
                    best_param_m1 = (param - 1) as u8;
                    best_luma_type = luma_type;
                    best_lcu_ctrl = true;
                    best_set_num = 1;
                    best_coeffs[0] = ref_coeffs;
                    best_lcu_en = en_vec;
                    best_lcu_set.fill(0);
                }
            }
        }
    }

    // Mode C: lcu_ctrl = true, set_num = 2 (when >= 4 LCUs; split by LCU residual median)
    if num_lcus >= 4 {
        let &(_, luma_type, param, _) = &cands[0];
        let mut sorted_means = lcu_mean_err.clone();
        sorted_means.sort_by(|a, b| a.total_cmp(b));
        let med = sorted_means[num_lcus / 2];
        let mut m0 = vec![false; num_lcus];
        let mut m1 = vec![false; num_lcus];
        for (idx, &m) in lcu_mean_err.iter().enumerate() {
            if m < med {
                m0[idx] = true;
            } else {
                m1[idx] = true;
            }
        }
        if m0.iter().any(|&v| v) && m1.iter().any(|&v| v) {
            let mut c0 = solve_esao_luma_set_from_lcus(
                &orig, &snap, w_y, vis_w, vis_h, &lcu_units, &m0, param, luma_type, bd,
                lambda_sse,
            );
            let mut c1 = solve_esao_luma_set_from_lcus(
                &orig, &snap, w_y, vis_w, vis_h, &lcu_units, &m1, param, luma_type, bd,
                lambda_sse,
            );
            // 1 reassignment + refinement pass
            m0.fill(false);
            m1.fill(false);
            for (idx, &(x0, x1, y0, y1)) in lcu_units.iter().enumerate() {
                let (sb, sa0) = eval_esao_luma_lcu_sse(
                    &orig, &snap, w_y, vis_w, vis_h, x0, x1, y0, y1, param, luma_type, &c0, bd,
                );
                let (_, sa1) = eval_esao_luma_lcu_sse(
                    &orig, &snap, w_y, vis_w, vis_h, x0, x1, y0, y1, param, luma_type, &c1, bd,
                );
                if sa0 <= sa1 && ((sa0 - sb) as f64) + 2.0 * lambda_sse < 0.0 {
                    m0[idx] = true;
                } else if ((sa1 - sb) as f64) + 2.0 * lambda_sse < 0.0 {
                    m1[idx] = true;
                }
            }
            if m0.iter().any(|&v| v) && m1.iter().any(|&v| v) {
                c0 = solve_esao_luma_set_from_lcus(
                    &orig, &snap, w_y, vis_w, vis_h, &lcu_units, &m0, param, luma_type, bd,
                    lambda_sse,
                );
                c1 = solve_esao_luma_set_from_lcus(
                    &orig, &snap, w_y, vis_w, vis_h, &lcu_units, &m1, param, luma_type, bd,
                    lambda_sse,
                );
                let classes = if luma_type != 0 { 9usize } else { 17usize };
                let num_coeff = classes * param;
                let mut tot_ds = 0i64;
                let mut en_cnt = 0usize;
                let mut en_vec = vec![0u8; num_lcus];
                let mut set_vec = vec![0u8; num_lcus];
                for (idx, &(x0, x1, y0, y1)) in lcu_units.iter().enumerate() {
                    let (sb, sa0) = eval_esao_luma_lcu_sse(
                        &orig, &snap, w_y, vis_w, vis_h, x0, x1, y0, y1, param, luma_type, &c0,
                        bd,
                    );
                    let (_, sa1) = eval_esao_luma_lcu_sse(
                        &orig, &snap, w_y, vis_w, vis_h, x0, x1, y0, y1, param, luma_type, &c1,
                        bd,
                    );
                    let (best_sa, s_id) = if sa0 <= sa1 { (sa0, 0u8) } else { (sa1, 1u8) };
                    let ds = best_sa - sb;
                    if (ds as f64) + 2.0 * lambda_sse < 0.0 {
                        en_vec[idx] = 1;
                        set_vec[idx] = s_id;
                        tot_ds += ds;
                        en_cnt += 1;
                    }
                }
                if en_cnt > 0 {
                    let hdr_bits: f64 = 3.0
                        + 10.0
                        + (0..num_coeff)
                            .map(|c| se_bits(i32::from(c0[c])) + se_bits(i32::from(c1[c])))
                            .sum::<f64>()
                        + (num_lcus as f64)
                        + (en_cnt as f64);
                    let rd_ctrl2 = (tot_ds as f64) + lambda_sse * hdr_bits;
                    if rd_ctrl2 < best_gain_rd {
                        best_gain_rd = rd_ctrl2;
                        best_param_m1 = (param - 1) as u8;
                        best_luma_type = luma_type;
                        best_param_m1_2 = (param - 1) as u8;
                        best_luma_type2 = luma_type;
                        best_lcu_ctrl = true;
                        best_set_num = 2;
                        best_coeffs[0] = c0;
                        best_coeffs[1] = c1;
                        best_lcu_en = en_vec;
                        best_lcu_set = set_vec;
                    }
                }
            }
        }
    }

    if best_gain_rd < 0.0 {
        ph.esao.pic_enable[0] = true;
        ph.esao.lcu_ctrl[0] = best_lcu_ctrl;
        ph.esao.set_num[0] = best_set_num;
        ph.esao.luma_param_minus1[0] = best_param_m1;
        ph.esao.luma_type[0] = best_luma_type;
        if best_set_num > 1 {
            ph.esao.luma_param_minus1[1] = best_param_m1_2;
            ph.esao.luma_type[1] = best_luma_type2;
        }
        ph.esao.coeff[0] = best_coeffs;
        ph.esao.lcu_enable[0] = best_lcu_en;
        ph.esao.lcu_set_idx[0] = best_lcu_set;
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_esao_chroma_lcu_sse(
    orig: &[i32],
    rec: &[i32],
    w_c: usize,
    vis_cw: usize,
    vis_ch: usize,
    cx0: usize,
    cx1: usize,
    cy0: usize,
    cy1: usize,
    tab_val: usize,
    band_mode: bool,
    start_b: usize,
    band_n: usize,
    coeffs: &[i8; 272],
    bit_depth: i32,
) -> (i64, i64) {
    let ex1 = cx1.min(vis_cw);
    let ey1 = cy1.min(vis_ch);
    if cx0 >= ex1 || cy0 >= ey1 {
        return (0, 0);
    }
    let mut eff_coeffs = [0i8; 272];
    if band_mode {
        let end_b = (start_b + band_n).min(tab_val.min(272));
        if start_b < end_b {
            eff_coeffs[start_b..end_b].copy_from_slice(&coeffs[start_b..end_b]);
        }
    } else {
        eff_coeffs = *coeffs;
    }
    esao_chroma_eval_lcu_sse(
        orig, rec, w_c, cx0, ex1, cy0, ey1, tab_val, &eff_coeffs, bit_depth,
    )
}

fn encode_esao_chroma_comp(
    orig_pic: &Avs3Pic,
    rec_pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    comp: usize,
    lambda_sse: f64,
) {
    let cidx = comp - 1;
    let w_y = rec_pic.coded_w;
    let h_y = rec_pic.coded_h;
    let w_c = w_y >> 1;
    let h_c = h_y >> 1;
    let vis_cw = (orig_pic.width >> 1).min(w_c);
    let vis_ch = (orig_pic.height >> 1).min(h_c);
    let bd = rec_pic.bit_depth;
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);
    let num_lcus = lcu_cols * lcu_rows;

    ph.esao.pic_enable[comp] = false;
    ph.esao.lcu_ctrl[comp] = false;
    ph.esao.set_num[comp] = 1;
    ph.esao.lcu_enable[comp] = vec![0u8; num_lcus];
    ph.esao.lcu_set_idx[comp] = vec![0u8; num_lcus];
    if w_c == 0 || h_c == 0 || vis_cw == 0 || vis_ch == 0 {
        return;
    }

    let (orig_buf, rec_buf) = if comp == 1 {
        (&orig_pic.u_buf, &rec_pic.u_buf)
    } else {
        (&orig_pic.v_buf, &rec_pic.v_buf)
    };
    let orig = snapshot_plane(orig_buf, orig_pic.stride_c, orig_pic.margin_c, w_c, h_c);
    let rec = snapshot_plane(rec_buf, rec_pic.stride_c, rec_pic.margin_c, w_c, h_c);

    let levels = 1usize << bd;
    let mut sum_err = vec![0i64; levels];
    let mut cnt = vec![0u32; levels];
    for y in 0..vis_ch {
        let row = y * w_c;
        for x in 0..vis_cw {
            let p = rec[row + x];
            let pu = p as usize;
            sum_err[pu] += i64::from(orig[row + x] - p);
            cnt[pu] += 1;
        }
    }

    let mut lcu_units = Vec::with_capacity(num_lcus);
    for lr in 0..lcu_rows {
        for lc in 0..lcu_cols {
            lcu_units.push(esao_chroma_unit(rec_pic, sqh, lc, lr));
        }
    }

    // Search all 96 EsaoTableUV entries + optional band trimming
    let mut cands: Vec<(f64, usize, bool, usize, usize, [i8; 272])> = Vec::new();
    for (param_idx, &tab_val) in AVS3_ESAO_TABLE_UV.iter().enumerate() {
        let mut b_sum = [0i64; 272];
        let mut b_cnt = [0u32; 272];
        for p in 0..levels {
            let c = (p * tab_val) >> bd;
            b_sum[c] += sum_err[p];
            b_cnt[c] += cnt[p];
        }
        let mut coeffs = [0i8; 272];
        let mut d_sum = 0.0f64;
        let mut first_nz = None;
        let mut last_nz = 0usize;
        for c in 0..tab_val {
            let (off, _) = solve_esao_offset(b_sum[c], b_cnt[c], lambda_sse);
            coeffs[c] = off;
            if off != 0 {
                if first_nz.is_none() {
                    first_nz = Some(c);
                }
                last_nz = c;
                let n = f64::from(b_cnt[c]);
                let o = i32::from(off);
                d_sum += (n * f64::from(o * o)) - 2.0 * f64::from(o) * (b_sum[c] as f64);
            }
        }
        let Some(sb) = first_nz else {
            continue;
        };
        let bn = last_nz - sb + 1;
        let full_bits: f64 = (0..tab_val).map(|c| se_bits(i32::from(coeffs[c]))).sum();
        let band_bits: f64 = ue_bits(sb as u32)
            + ue_bits(bn as u32)
            + (sb..(sb + bn)).map(|c| se_bits(i32::from(coeffs[c]))).sum::<f64>();
        let (use_band, start_b, band_n, coeff_bits) = if band_bits < full_bits {
            (true, sb, bn, band_bits)
        } else {
            (false, 0, tab_val, full_bits)
        };
        let rd_est = d_sum + lambda_sse * (10.0 + coeff_bits);
        cands.push((rd_est, param_idx, use_band, start_b, band_n, coeffs));
    }

    if cands.is_empty() {
        return;
    }
    cands.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut best_gain_rd = 0.0f64;
    let mut best_idx = 0u8;
    let mut best_band_mode = false;
    let mut best_start_b = 0u16;
    let mut best_band_n = 0u16;
    let mut best_lcu_ctrl = false;
    let mut best_coeffs = [0i8; 272];
    let mut best_lcu_en = vec![0u8; num_lcus];

    for &(_, param_idx, band_mode, start_b, band_n, ref init_coeffs) in &cands[..cands.len().min(2)]
    {
        let tab_val = AVS3_ESAO_TABLE_UV[param_idx];
        let coeff_bits: f64 = if band_mode {
            ue_bits(start_b as u32)
                + ue_bits(band_n as u32)
                + (start_b..(start_b + band_n))
                    .map(|c| se_bits(i32::from(init_coeffs[c])))
                    .sum::<f64>()
        } else {
            (0..tab_val)
                .map(|c| se_bits(i32::from(init_coeffs[c])))
                .sum()
        };

        let mut sb_vec = Vec::with_capacity(num_lcus);
        let mut sa_vec = Vec::with_capacity(num_lcus);
        let mut tot_ds_all = 0i64;
        for &(cx0, cx1, cy0, cy1) in &lcu_units {
            let (sb, sa) = eval_esao_chroma_lcu_sse(
                &orig, &rec, w_c, vis_cw, vis_ch, cx0, cx1, cy0, cy1, tab_val, band_mode, start_b,
                band_n, init_coeffs, bd,
            );
            tot_ds_all += sa - sb;
            sb_vec.push(sb);
            sa_vec.push(sa);
        }

        let rd_no_ctrl = (tot_ds_all as f64) + lambda_sse * (10.0 + coeff_bits);
        if rd_no_ctrl < best_gain_rd {
            best_gain_rd = rd_no_ctrl;
            best_idx = param_idx as u8;
            best_band_mode = band_mode;
            best_start_b = start_b as u16;
            best_band_n = band_n as u16;
            best_lcu_ctrl = false;
            best_coeffs = *init_coeffs;
            best_lcu_en.fill(1);
        }

        // Evaluate lcu_ctrl = true
        let mut mask = vec![false; num_lcus];
        let mut any_on = false;
        let mut any_off = false;
        for idx in 0..num_lcus {
            if ((sa_vec[idx] - sb_vec[idx]) as f64) + lambda_sse < 0.0 {
                mask[idx] = true;
                any_on = true;
            } else {
                any_off = true;
            }
        }
        if any_on && any_off {
            let mut b_sum = [0i64; 272];
            let mut b_cnt = [0u32; 272];
            for (idx, &(cx0, cx1, cy0, cy1)) in lcu_units.iter().enumerate() {
                if !mask[idx] {
                    continue;
                }
                let ex1 = cx1.min(vis_cw);
                let ey1 = cy1.min(vis_ch);
                for y in cy0..ey1 {
                    let row = y * w_c;
                    for x in cx0..ex1 {
                        let p = rec[row + x];
                        let c = ((p as usize) * tab_val) >> bd;
                        b_sum[c] += i64::from(orig[row + x] - p);
                        b_cnt[c] += 1;
                    }
                }
            }
            let mut ref_coeffs = [0i8; 272];
            let mut first_nz = None;
            let mut last_nz = 0usize;
            for c in 0..tab_val {
                let (off, _) = solve_esao_offset(b_sum[c], b_cnt[c], lambda_sse);
                ref_coeffs[c] = off;
                if off != 0 {
                    if first_nz.is_none() {
                        first_nz = Some(c);
                    }
                    last_nz = c;
                }
            }
            if let Some(sb_nz) = first_nz {
                let bn_nz = last_nz - sb_nz + 1;
                let full_b: f64 = (0..tab_val).map(|c| se_bits(i32::from(ref_coeffs[c]))).sum();
                let band_b: f64 = ue_bits(sb_nz as u32)
                    + ue_bits(bn_nz as u32)
                    + (sb_nz..(sb_nz + bn_nz))
                        .map(|c| se_bits(i32::from(ref_coeffs[c])))
                        .sum::<f64>();
                let (ubm, usb, ubn, ucb) = if band_b < full_b {
                    (true, sb_nz, bn_nz, band_b)
                } else {
                    (false, 0, tab_val, full_b)
                };
                if ubm {
                    for c in 0..tab_val {
                        if c < usb || c >= usb + ubn {
                            ref_coeffs[c] = 0;
                        }
                    }
                }
                let mut tot_ds = 0i64;
                let mut en_vec = vec![0u8; num_lcus];
                for (idx, &(cx0, cx1, cy0, cy1)) in lcu_units.iter().enumerate() {
                    let (sb, sa) = eval_esao_chroma_lcu_sse(
                        &orig, &rec, w_c, vis_cw, vis_ch, cx0, cx1, cy0, cy1, tab_val, ubm, usb,
                        ubn, &ref_coeffs, bd,
                    );
                    if ((sa - sb) as f64) + lambda_sse < 0.0 {
                        en_vec[idx] = 1;
                        tot_ds += sa - sb;
                    }
                }
                if en_vec.iter().any(|&e| e != 0) {
                    let rd_ctrl =
                        (tot_ds as f64) + lambda_sse * (11.0 + ucb + (num_lcus as f64));
                    if rd_ctrl < best_gain_rd {
                        best_gain_rd = rd_ctrl;
                        best_idx = param_idx as u8;
                        best_band_mode = ubm;
                        best_start_b = usb as u16;
                        best_band_n = ubn as u16;
                        best_lcu_ctrl = true;
                        best_coeffs = ref_coeffs;
                        best_lcu_en = en_vec;
                    }
                }
            }
        }
    }

    if best_gain_rd < 0.0 {
        ph.esao.pic_enable[comp] = true;
        ph.esao.lcu_ctrl[comp] = best_lcu_ctrl;
        ph.esao.set_num[comp] = 1;
        ph.esao.chroma_param_idx[cidx][0] = best_idx;
        ph.esao.chroma_band_mode[cidx][0] = best_band_mode;
        ph.esao.chroma_start_band[cidx][0] = best_start_b;
        ph.esao.chroma_band_num[cidx][0] = best_band_n;
        ph.esao.coeff[comp][0] = best_coeffs;
        ph.esao.lcu_enable[comp] = best_lcu_en;
    }
}

/// Optimize ESAO parameters for `rec` vs `orig` using `lambda_sse`, update `ph.esao`,
/// and apply the winning ESAO filter in-place to `rec`.
pub fn esao_encode_picture(
    orig: &Avs3Pic,
    rec: &mut Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    lambda_sse: f64,
) {
    let num_lcus = sqh.pic_width_in_lcu.max(1) * sqh.pic_height_in_lcu.max(1);
    ph.esao = Default::default();
    for c in 0..3 {
        ph.esao.lcu_enable[c] = vec![0u8; num_lcus];
        ph.esao.lcu_set_idx[c] = vec![0u8; num_lcus];
    }
    if sqh.esao_enable_flag == 0 {
        return;
    }

    encode_esao_luma(orig, rec, sqh, ph, lambda_sse);
    let lam_cb = alf_chroma_lambda(sqh, ph, 1, lambda_sse);
    let lam_cr = alf_chroma_lambda(sqh, ph, 2, lambda_sse);
    encode_esao_chroma_comp(orig, rec, sqh, ph, 1, lam_cb);
    encode_esao_chroma_comp(orig, rec, sqh, ph, 2, lam_cr);

    esao_filter_picture(rec, sqh, ph);
}

/* =========================================================================
 * ALF & EALF Normative Filtering (Section 9.12.1–9.12.5, Tables 127–128)
 * ========================================================================= */

/// Section 9.12.2 Step 2: expand `region_distance` into `alfCoeffIndexTab[FilterNum]`.
fn alf_coeff_index_tab(is_ealf: bool, f_num: usize, region_distance: &[u8; 64]) -> [usize; 64] {
    let max_filters = if is_ealf { 64usize } else { 16usize };
    let f_num = f_num.clamp(1, max_filters);
    let mut tab = [0usize; 64];
    if f_num == max_filters {
        for (i, slot) in tab.iter_mut().take(max_filters).enumerate() {
            *slot = i;
        }
        return tab;
    }
    let mut count = 0usize;
    tab[0] = 0;
    for &dist_raw in region_distance.iter().take(f_num).skip(1) {
        let dist = usize::from(dist_raw).max(1);
        for _ in 0..(dist - 1) {
            if count + 1 < max_filters {
                tab[count + 1] = tab[count];
                count += 1;
            }
        }
        if count + 1 < max_filters {
            tab[count + 1] = tab[count] + 1;
            count += 1;
        }
    }
    let last_val = tab[count];
    for slot in tab.iter_mut().take(max_filters).skip(count) {
        *slot = last_val;
    }
    tab
}

/// Section 9.12.4: compute 1D region ID `0..FilterNum-1` for LCU `(lcu_col, lcu_row)`.
fn alf_luma_region_id(
    sqh: &Avs3Sqh,
    pic: &Avs3Pic,
    is_ealf: bool,
    order: u8,
    lcu_col: usize,
    lcu_row: usize,
) -> usize {
    let lcu = sqh.lcu_size.max(32);
    let x = lcu_col * lcu;
    let y = lcu_row * lcu;

    if !is_ealf {
        let x_interval = ((sqh.pic_width_in_lcu + 1) >> 2) << sqh.lcu_size_log2;
        let y_interval = ((sqh.pic_height_in_lcu + 1) >> 2) << sqh.lcu_size_log2;
        let idx = if x_interval == 0 && y_interval == 0 {
            15
        } else if x_interval == 0 {
            (y / y_interval).min(3) * 4 + 3
        } else if y_interval == 0 {
            (x / x_interval).min(3) + 12
        } else {
            (y / y_interval).min(3) * 4 + (x / x_interval).min(3)
        };
        ALF_REGION_TABLE[idx]
    } else {
        let y_interval = ((sqh.pic_height_in_lcu + 4) / 8) * lcu;
        let x_interval = ((sqh.pic_width_in_lcu + 4) / 8) * lcu;
        let pic_w = pic.coded_w;
        let pic_h = pic.coded_h;

        let y_st_offset = if y_interval == 0 {
            0
        } else {
            let y_cnt = pic_h.div_ceil(y_interval).clamp(1, 8);
            let off = pic_h - y_interval * (y_cnt - 1);
            ((off + lcu / 2) / lcu) * lcu
        };
        let x_st_offset = if x_interval == 0 {
            0
        } else {
            let x_cnt = pic_w.div_ceil(x_interval).clamp(1, 8);
            let off = pic_w - x_interval * (x_cnt - 1);
            ((off + lcu / 2) / lcu) * lcu
        };

        let y_index = if y_interval == 0 {
            7
        } else {
            (y / y_interval).min(7)
        };
        let y_index2 = if y_interval == 0 || y < y_st_offset {
            0
        } else {
            ((y - y_st_offset) / y_interval).min(6) + 1
        };
        let x_index = if x_interval == 0 {
            7
        } else {
            (x / x_interval).min(7)
        };
        let x_index2 = if x_interval == 0 || x < x_st_offset {
            0
        } else {
            ((x - x_st_offset) / x_interval).min(6) + 1
        };

        let ord = usize::from(order & 3);
        let pos = match ord {
            0 => y_index * 8 + x_index,
            1 => y_index * 8 + x_index2,
            2 => y_index2 * 8 + x_index2,
            _ => y_index2 * 8 + x_index,
        };
        EALF_REGION_TABLE[ord][pos]
    }
}

/// Section 9.12.2: reconstruct center tap `C_center = coded_center + (1<<shift) - 2*sum(C0..K-1)`.
#[inline]
fn alf_reconstruct_center(coeffs: &[i16; 15], taps: usize, shift: u32) -> i32 {
    let mut two_sum = 0i32;
    for &c in coeffs.iter().take(taps) {
        two_sum += 2 * i32::from(c);
    }
    i32::from(coeffs[taps]) + (1i32 << shift) - two_sum
}

/// Section 7.2.8: normative range of coded center tap for ALF & EALF.
#[inline]
fn alf_coded_center_bounds(is_ealf: bool, shift: u32) -> (i32, i32) {
    if !is_ealf {
        (-1088, 1071)
    } else {
        match shift {
            5 => (-1824, 1859),
            6 => (-1856, 1827),
            7 => (-1920, 1763),
            _ => (-1856, 1827),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_alf_unit_plane(
    snap: &[i32],
    dst_buf: &mut [Pel],
    stride: usize,
    margin: usize,
    plane_w: usize,
    unit: (usize, usize, usize, usize),
    dom: (usize, usize, usize, usize),
    coeffs: &[i16; 15],
    is_ealf: bool,
    shift: u32,
    max_pel: i32,
) {
    let (u_x0, u_x1, u_y0, u_y1) = unit;
    if u_x0 >= u_x1 || u_y0 >= u_y1 {
        return;
    }
    alf_filter_unit(
        snap, dst_buf, stride, margin, plane_w, unit, dom, coeffs, is_ealf, shift, max_pel,
    );
}

/// Apply normative ALF or EALF filtering in-place to `rec` according to `sqh` and `ph`.
pub fn alf_filter_picture(rec: &mut Avs3Pic, sqh: &Avs3Sqh, ph: &Avs3PicHdr) {
    let en0 = ph.alf.pic_enable[0] || ph.picture_alf_enable_flag[0] != 0;
    let en1 = ph.alf.pic_enable[1] || ph.picture_alf_enable_flag[1] != 0;
    let en2 = ph.alf.pic_enable[2] || ph.picture_alf_enable_flag[2] != 0;
    if !en0 && !en1 && !en2 {
        return;
    }

    let is_ealf = ph.alf.is_ealf || sqh.ealf_enable_flag != 0;
    let max_pel = (1i32 << rec.bit_depth) - 1;
    let w_y = rec.coded_w;
    let h_y = rec.coded_h;
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);

    // Luma
    if en0 && w_y > 0 && h_y > 0 {
        let snap = snapshot_plane(&rec.y_buf, rec.stride_y, rec.margin_y, w_y, h_y);
        let max_filters = if is_ealf { 64usize } else { 16usize };
        let f_num = ph.alf.luma_filter_num.clamp(1, max_filters);
        let idx_tab = alf_coeff_index_tab(is_ealf, f_num, &ph.alf.region_distance);

        for lr in 0..lcu_rows {
            for lc in 0..lcu_cols {
                let lcu_idx = lr * lcu_cols + lc;
                if ph.alf.lcu_enable[0].get(lcu_idx).copied().unwrap_or(1) == 0 {
                    continue;
                }
                let (unit, dom) = alf_unit(rec, sqh, lc, lr, false);
                let reg_id = alf_luma_region_id(sqh, rec, is_ealf, ph.alf.region_order_index, lc, lr);
                let filt_idx = idx_tab[reg_id].min(f_num - 1);
                let shift = if is_ealf {
                    (6 + i32::from(ph.alf.luma_shift_minus6[filt_idx].clamp(-1, 1))) as u32
                } else {
                    6
                };
                filter_alf_unit_plane(
                    &snap,
                    &mut rec.y_buf,
                    rec.stride_y,
                    rec.margin_y,
                    w_y,
                    unit,
                    dom,
                    &ph.alf.luma_coeff[filt_idx],
                    is_ealf,
                    shift,
                    max_pel,
                );
            }
        }
        rec.y_u8_valid = false;
    }

    // Chroma
    let w_c = w_y >> 1;
    let h_c = h_y >> 1;
    if w_c > 0 && h_c > 0 {
        for (comp, enabled) in [(1usize, en1), (2usize, en2)] {
            if !enabled {
                continue;
            }
            let cidx = comp - 1;
            let shift = if is_ealf {
                (6 + i32::from(ph.alf.chroma_shift_minus6[cidx].clamp(-1, 1))) as u32
            } else {
                6
            };
            let coeffs = ph.alf.chroma_coeff[cidx];
            let snap = if comp == 1 {
                snapshot_plane(&rec.u_buf, rec.stride_c, rec.margin_c, w_c, h_c)
            } else {
                snapshot_plane(&rec.v_buf, rec.stride_c, rec.margin_c, w_c, h_c)
            };

            for lr in 0..lcu_rows {
                for lc in 0..lcu_cols {
                    let lcu_idx = lr * lcu_cols + lc;
                    if ph.alf.lcu_enable[comp].get(lcu_idx).copied().unwrap_or(1) == 0 {
                        continue;
                    }
                    let (unit, dom) = alf_unit(rec, sqh, lc, lr, true);
                    let (buf_ref, stride_c, margin_c) = if comp == 1 {
                        (&mut rec.u_buf, rec.stride_c, rec.margin_c)
                    } else {
                        (&mut rec.v_buf, rec.stride_c, rec.margin_c)
                    };
                    filter_alf_unit_plane(
                        &snap,
                        buf_ref,
                        stride_c,
                        margin_c,
                        w_c,
                        unit,
                        dom,
                        &coeffs,
                        is_ealf,
                        shift,
                        max_pel,
                    );
                }
            }
        }
    }
}

/* =========================================================================
 * ALF & EALF Wiener Solver & RD Optimization
 * ========================================================================= */

#[derive(Clone)]
struct AlfStats {
    taps: usize,
    a: [[f64; 14]; 14],
    b: [f64; 14],
    count: u64,
}

impl AlfStats {
    fn new(taps: usize) -> Self {
        Self {
            taps,
            a: [[0.0; 14]; 14],
            b: [0.0; 14],
            count: 0,
        }
    }

    fn add_assign(&mut self, other: &Self) {
        self.count += other.count;
        for i in 0..self.taps {
            self.b[i] += other.b[i];
            for j in 0..self.taps {
                self.a[i][j] += other.a[i][j];
            }
        }
    }

    fn sub(&self, other: &Self) -> Self {
        let mut out = AlfStats::new(self.taps);
        out.count = self.count.saturating_sub(other.count);
        for i in 0..self.taps {
            out.b[i] = self.b[i] - other.b[i];
            for j in 0..self.taps {
                out.a[i][j] = self.a[i][j] - other.a[i][j];
            }
        }
        out
    }
}

/* =========================================================================
 * Temporal ALF/EALF History Pool (0B FPP-Safe, Send + Sync + 'static)
 * ========================================================================= */

const ALF_HIST_LAYERS: usize = 8;
const ALF_HIST_LAYER_CAP: usize = 4;
const ALF_HIST_VIEW_MAX: usize = 4;

#[derive(Debug, Clone)]
struct AlfHistoryEntry {
    seq: u64,
    temporal_id: u8,
    is_ealf: bool,
    luma: Vec<([i16; 15], i8)>,
    chroma: [Option<([i16; 15], i8)>; 2],
}

/// Deterministic per-temporal-layer history of past ALF/EALF filter sets (`Send + Sync + 'static`).
/// Partitioning FIFO eviction strictly by `temporal_id` guarantees that recording `tid = k` frames
/// NEVER evicts any `tid < k` entry, preserving 0B `1T == FPP` determinism across arbitrary GOPs.
#[derive(Debug, Clone, Default)]
pub struct AlfHistory {
    layers: [Vec<AlfHistoryEntry>; ALF_HIST_LAYERS],
    seq: u64,
}

/// Immutable, FPP-safe temporal filter view for a given `(pic_type, temporal_id, is_ealf)`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AlfHistoryView {
    luma: Vec<([i16; 15], i8)>,
    chroma: [Vec<([i16; 15], i8)>; 2],
}

impl AlfHistoryView {
    /// Returns true if no historical luma or chroma filters are available in this view.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.luma.is_empty() && self.chroma[0].is_empty() && self.chroma[1].is_empty()
    }
}

impl AlfHistory {
    /// Create an empty ALF/EALF temporal history pool.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear all stored history buckets (e.g., on scene cut or I-picture).
    #[inline]
    pub fn clear(&mut self) {
        for bucket in &mut self.layers {
            bucket.clear();
        }
        self.seq = 0;
    }

    /// Produce an immutable, 0B FPP-deterministic view of eligible past filters:
    /// - `PicType::I`: always empty (never pollutes a new scene/GOP).
    /// - `temporal_id == 0`: up to 4 most-recent matching-`is_ealf` entries in `layers[0]` (`seq` desc).
    /// - `temporal_id > 0`: strictly `layers[0..tid]` (`entry.temporal_id < temporal_id`), sorted by
    ///   `seq` desc, up to 4 most-recent entries. Because `tid = k` writes only touch `layers[k]`,
    ///   `view_for(B, k)` is mathematically invariant between `1T` sequential and `NT` FPP waves.
    pub fn view_for(&self, pic_type: PicType, temporal_id: u8, is_ealf: bool) -> AlfHistoryView {
        if pic_type == PicType::I {
            return AlfHistoryView::default();
        }
        let mut eligible: Vec<&AlfHistoryEntry> = Vec::new();
        if temporal_id == 0 {
            for entry in &self.layers[0] {
                if entry.is_ealf == is_ealf && entry.temporal_id == 0 {
                    eligible.push(entry);
                }
            }
        } else {
            let max_layer = usize::from(temporal_id).min(ALF_HIST_LAYERS);
            for bucket in &self.layers[0..max_layer] {
                for entry in bucket {
                    if entry.is_ealf == is_ealf && entry.temporal_id < temporal_id {
                        eligible.push(entry);
                    }
                }
            }
        }
        eligible.sort_by(|a, b| b.seq.cmp(&a.seq));

        let mut view = AlfHistoryView::default();
        for entry in eligible.into_iter().take(ALF_HIST_VIEW_MAX) {
            for &lf in &entry.luma {
                if !view.luma.contains(&lf) {
                    view.luma.push(lf);
                }
            }
            for cidx in 0..2 {
                if let Some(cf) = entry.chroma[cidx] {
                    if !view.chroma[cidx].contains(&cf) {
                        view.chroma[cidx].push(cf);
                    }
                }
            }
        }
        view
    }

    /// Record representative ALF/EALF filters from a finished picture header.
    /// Clears all layers first when `pic_type == PicType::I`, and enforces an independent
    /// per-layer FIFO cap of 4 entries (never evicting entries from any other temporal layer).
    pub fn record(&mut self, pic_type: PicType, temporal_id: u8, ph: &Avs3PicHdr) {
        if pic_type == PicType::I {
            self.clear();
        }
        let is_ealf = ph.alf.is_ealf;
        let taps = if is_ealf { 14usize } else { 8usize };
        let max_filters = if is_ealf { 64usize } else { 16usize };

        let mut luma: Vec<([i16; 15], i8)> = Vec::new();
        if ph.alf.pic_enable[0] {
            let f_num = ph.alf.luma_filter_num.clamp(1, max_filters);
            if f_num == 1 {
                let sm6 = if is_ealf {
                    ph.alf.luma_shift_minus6[0].clamp(-1, 1)
                } else {
                    0
                };
                luma.push((ph.alf.luma_coeff[0], sm6));
            } else {
                let idx_tab = alf_coeff_index_tab(is_ealf, f_num, &ph.alf.region_distance);
                let mut reg_cnt = vec![0usize; f_num];
                for &fi in idx_tab.iter().take(max_filters) {
                    reg_cnt[fi.min(f_num - 1)] += 1;
                }
                let mut order_fi: Vec<usize> = (0..f_num).collect();
                order_fi.sort_by(|&a, &b| reg_cnt[b].cmp(&reg_cnt[a]).then_with(|| a.cmp(&b)));
                for fi in order_fi {
                    let c = ph.alf.luma_coeff[fi];
                    let sm6 = if is_ealf {
                        ph.alf.luma_shift_minus6[fi].clamp(-1, 1)
                    } else {
                        0
                    };
                    let non_zero = c.iter().take(taps + 1).any(|&v| v != 0);
                    if non_zero && !luma.contains(&(c, sm6)) {
                        luma.push((c, sm6));
                        if luma.len() >= 2 {
                            break;
                        }
                    }
                }
                if luma.is_empty() {
                    let sm6 = if is_ealf {
                        ph.alf.luma_shift_minus6[0].clamp(-1, 1)
                    } else {
                        0
                    };
                    luma.push((ph.alf.luma_coeff[0], sm6));
                }
            }
        }

        let mut chroma: [Option<([i16; 15], i8)>; 2] = [None, None];
        for (cidx, slot) in chroma.iter_mut().enumerate() {
            if ph.alf.pic_enable[cidx + 1] {
                let sm6 = if is_ealf {
                    ph.alf.chroma_shift_minus6[cidx].clamp(-1, 1)
                } else {
                    0
                };
                *slot = Some((ph.alf.chroma_coeff[cidx], sm6));
            }
        }

        if luma.is_empty() && chroma[0].is_none() && chroma[1].is_none() {
            return;
        }
        self.seq = self.seq.wrapping_add(1);
        let layer_idx = usize::from(temporal_id).min(ALF_HIST_LAYERS - 1);
        let bucket = &mut self.layers[layer_idx];
        if bucket.len() >= ALF_HIST_LAYER_CAP {
            bucket.remove(0);
        }
        bucket.push(AlfHistoryEntry {
            seq: self.seq,
            temporal_id,
            is_ealf,
            luma,
            chroma,
        });
    }
}

/// Step magnitude down to the next lower signed Exp-Golomb (`se(v)`) bit-length boundary `±(2^k - 1)`.
#[inline]
fn golomb_step_down(v: i16) -> i16 {
    let a = v.abs();
    let mag = if a <= 1 {
        0
    } else if a <= 3 {
        1
    } else if a <= 7 {
        3
    } else if a <= 15 {
        7
    } else if a <= 31 {
        15
    } else {
        31
    };
    if v < 0 { -mag } else { mag }
}

/// Sparsify a filter by zeroing weak taps `|c[j]| <= 1` and recomputing a normatively valid `coded_center`.
fn sparsify_alf_filter(coeffs: &[i16; 15], shift_m6: i8, is_ealf: bool) -> ([i16; 15], i8) {
    let taps = if is_ealf { 14usize } else { 8usize };
    let sm6 = if is_ealf { shift_m6.clamp(-1, 1) } else { 0 };
    let shift = (6 + i32::from(sm6)) as u32;
    let mut out = [0i16; 15];
    let mut tap_sum = 0i32;
    for j in 0..taps {
        let v = coeffs[j].clamp(-64, 63);
        out[j] = if v.abs() <= 1 { 0 } else { v };
        tap_sum += i32::from(out[j]);
    }
    let dc0 = (1i32 << shift) - 2 * tap_sum;
    let target_center = dc0.clamp(0, 127);
    let (min_cc, max_cc) = alf_coded_center_bounds(is_ealf, shift);
    out[taps] = (target_center - dc0).clamp(min_cc, max_cc) as i16;
    debug_assert!((0..=127).contains(&alf_reconstruct_center(&out, taps, shift)));
    (out, sm6)
}

/// Realistic CABAC binary-entropy estimate for picture-level LCU enable flags (floor `0.15 * num_lcus`).
#[inline]
fn lcu_flag_bits(n_en: usize, num_lcus: usize) -> f64 {
    if num_lcus == 0 {
        return 0.0;
    }
    let n = num_lcus as f64;
    let p = (n_en as f64) / n;
    let h = if p <= 0.0 || p >= 1.0 {
        0.0
    } else {
        -(p * p.log2() + (1.0 - p) * (1.0 - p).log2())
    };
    (h * n).max(0.15 * n)
}

/// Derive chroma SSE lambda consistent with `derive_chroma_qp(picture_qp, delta_c, bit_depth)`.
/// Returns `luma_lambda_sse` identically whenever `qp_c == qp_y`.
#[inline]
fn alf_chroma_lambda(
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    comp: usize,
    luma_lambda_sse: f64,
) -> f64 {
    let qp_y = i32::from(ph.picture_qp);
    let delta = if comp == 1 {
        i32::from(ph.chroma_quant_param_delta_cb)
    } else {
        i32::from(ph.chroma_quant_param_delta_cr)
    };
    let qp_c = derive_chroma_qp(qp_y, delta, sqh.bit_depth);
    if qp_c == qp_y {
        luma_lambda_sse
    } else {
        luma_lambda_sse * 2.0_f64.powf(f64::from(qp_c - qp_y) / 4.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_alf_lcu_stats(
    orig: &[i32],
    snap: &[i32],
    plane_w: usize,
    vis_w: usize,
    vis_h: usize,
    unit: (usize, usize, usize, usize),
    dom: (usize, usize, usize, usize),
    is_ealf: bool,
) -> AlfStats {
    let taps = if is_ealf { 14usize } else { 8usize };
    let mut stats = AlfStats::new(taps);
    let (u_x0, u_x1, u_y0, u_y1) = unit;
    let ex1 = u_x1.min(vis_w);
    let ey1 = u_y1.min(vis_h);
    if u_x0 >= ex1 || u_y0 >= ey1 {
        return stats;
    }

    let mut a_i64 = [[0i64; 14]; 14];
    let mut b_i64 = [0i64; 14];
    let mut cnt = 0u64;
    alf_collect_lcu_stats(
        orig,
        snap,
        plane_w,
        ex1,
        ey1,
        unit,
        dom,
        is_ealf,
        &mut a_i64,
        &mut b_i64,
        &mut cnt,
    );
    stats.count = cnt;
    for i in 0..taps {
        stats.b[i] = b_i64[i] as f64;
        for j in 0..taps {
            stats.a[i][j] = a_i64[i][j] as f64;
        }
    }
    stats
}

/// Solve symmetric regularized `n x n` linear system `(A + reg*I) x = rhs` via partial-pivot Gauss.
fn solve_linear_system(a: &[[f64; 14]; 14], rhs: &[f64; 14], n: usize, reg: f64) -> [f64; 14] {
    let mut mat = [[0.0f64; 15]; 14];
    for i in 0..n {
        for j in 0..n {
            mat[i][j] = a[i][j];
        }
        mat[i][i] += reg;
        mat[i][n] = rhs[i];
    }

    for col in 0..n {
        let mut piv = col;
        let mut max_val = mat[col][col].abs();
        for (r, row) in mat.iter().enumerate().take(n).skip(col + 1) {
            let v = row[col].abs();
            if v > max_val {
                max_val = v;
                piv = r;
            }
        }
        if max_val < 1e-12 {
            continue;
        }
        if piv != col {
            mat.swap(col, piv);
        }
        let diag = mat[col][col];
        for r in (col + 1)..n {
            let factor = mat[r][col] / diag;
            if factor != 0.0 {
                for c in col..=n {
                    mat[r][c] -= factor * mat[col][c];
                }
            }
        }
    }

    let mut x = [0.0f64; 14];
    for i in (0..n).rev() {
        let diag = mat[i][i];
        if diag.abs() < 1e-12 {
            x[i] = 0.0;
            continue;
        }
        let mut s = mat[i][n];
        for (j, &xj) in x.iter().enumerate().take(n).skip(i + 1) {
            s -= mat[i][j] * xj;
        }
        x[i] = s / diag;
    }
    x
}

/// Evaluate quadratic distortion delta `(C^T A C - 2*(1<<shift)*C^T b) / 2^(2*shift)` + coeff header bits.
#[inline]
fn eval_alf_filter_rd(
    stats: &AlfStats,
    coeffs: &[i16; 15],
    shift: u32,
    is_ealf: bool,
    lambda_sse: f64,
) -> f64 {
    let taps = stats.taps;
    let scale = f64::from(1i32 << shift);
    let inv_s2 = 1.0 / (scale * scale);
    let mut quad = 0.0f64;
    let mut cross = 0.0f64;
    let mut bits = if is_ealf {
        se_bits(i32::from(shift as i32 - 6))
    } else {
        0.0
    };
    for i in 0..=taps {
        bits += se_bits(i32::from(coeffs[i]));
    }
    for i in 0..taps {
        let ci = f64::from(coeffs[i]);
        cross += ci * stats.b[i];
        if ci != 0.0 {
            for j in 0..taps {
                quad += ci * stats.a[i][j] * f64::from(coeffs[j]);
            }
        }
    }
    let delta_sse = (quad - 2.0 * scale * cross) * inv_s2;
    delta_sse + lambda_sse * bits
}

/// Pull quantized taps into legal `actual_center in [0, 127]` and run up to 3 passes of
/// true-argmin coordinate descent including Exp-Golomb step-down candidates (`±(2^k - 1)`).
fn polish_alf_quant_coeffs(
    stats: &AlfStats,
    mut c: [i16; 15],
    shift: u32,
    is_ealf: bool,
    lambda_sse: f64,
) -> ([i16; 15], f64) {
    let taps = stats.taps;
    c[taps] = 0;

    let keep_dc_valid = |arr: &[i16; 15]| -> bool {
        let s: i32 = arr.iter().take(taps).map(|&v| i32::from(v)).sum();
        let dc = (1i32 << shift) - 2 * s;
        (0..=127).contains(&dc)
    };

    // Pull into `[0, 127]` actual_center range if needed while maintaining `coded_center = 0`
    let mut tap_sum: i32 = c.iter().take(taps).map(|&v| i32::from(v)).sum();
    let mut dc0 = (1i32 << shift) - 2 * tap_sum;
    for _ in 0..128 {
        if (0..=127).contains(&dc0) {
            break;
        }
        let dir = if dc0 < 0 { -1i16 } else { 1i16 };
        let mut best_j = None;
        let mut best_j_rd = f64::INFINITY;
        for j in 0..taps {
            let next_v = i32::from(c[j]) + i32::from(dir);
            if !(-64..=63).contains(&next_v) {
                continue;
            }
            c[j] += dir;
            let r = eval_alf_filter_rd(stats, &c, shift, is_ealf, lambda_sse);
            c[j] -= dir;
            if r < best_j_rd {
                best_j_rd = r;
                best_j = Some(j);
            }
        }
        if let Some(j) = best_j {
            c[j] += dir;
            tap_sum += i32::from(dir);
            dc0 = (1i32 << shift) - 2 * tap_sum;
        } else {
            break;
        }
    }

    // True-argmin coordinate-descent integer tap polish (up to 3 passes, early-exit on convergence)
    for _pass in 0..3 {
        let mut changed = false;
        let mut cur_rd = eval_alf_filter_rd(stats, &c, shift, is_ealf, lambda_sse);
        for j in 0..taps {
            let orig_cj = c[j];
            let g_down = golomb_step_down(orig_cj);
            let mut best_cand = orig_cj;
            let mut best_cand_rd = cur_rd;
            for cand in [orig_cj - 1, orig_cj + 1, g_down, 0] {
                if !(-64..=63).contains(&i32::from(cand)) || cand == orig_cj {
                    continue;
                }
                c[j] = cand;
                if !keep_dc_valid(&c) {
                    continue;
                }
                let r = eval_alf_filter_rd(stats, &c, shift, is_ealf, lambda_sse);
                if r < best_cand_rd {
                    best_cand_rd = r;
                    best_cand = cand;
                }
            }
            c[j] = best_cand;
            if best_cand != orig_cj {
                cur_rd = best_cand_rd;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Final safeguard for `actual_center in [0, 127]` and spec `coded_center` bounds
    let tap_sum_final: i32 = c.iter().take(taps).map(|&v| i32::from(v)).sum();
    let dc_final = (1i32 << shift) - 2 * tap_sum_final;
    let target_center = dc_final.clamp(0, 127);
    let (min_cc, max_cc) = alf_coded_center_bounds(is_ealf, shift);
    let coded_center = (target_center - dc_final).clamp(min_cc, max_cc);
    c[taps] = coded_center as i16;
    debug_assert!((0..=127).contains(&alf_reconstruct_center(&c, taps, shift)));

    let rd = eval_alf_filter_rd(stats, &c, shift, is_ealf, lambda_sse);
    (c, rd)
}

/// Solve quantized integer ALF/EALF coefficients strictly satisfying all normative bounds,
/// optionally competing a temporal Bayesian-shrinkage prior candidate `(A + mu*I) w = b*scale + mu*c_hist`.
/// Returns `(coeffs, shift_minus6, estimated_rd_delta_incl_coeff_bits)`.
fn solve_alf_quant_filter_ex(
    stats: &AlfStats,
    is_ealf: bool,
    lambda_sse: f64,
    prior: Option<&([i16; 15], i8)>,
) -> ([i16; 15], i8, f64) {
    let taps = stats.taps;
    if stats.count == 0 {
        return ([0i16; 15], 0, lambda_sse * if is_ealf { 16.0 } else { 9.0 });
    }

    let shift_cands: &[u32] = if is_ealf { &[5, 6, 7] } else { &[6] };
    let mut best_coeffs = [0i16; 15];
    let mut best_shift_m6 = 0i8;
    let mut best_rd = eval_alf_filter_rd(stats, &best_coeffs, 6, is_ealf, lambda_sse);

    let reg = (stats.count as f64) * 5e-4 + 1.0;

    for &shift in shift_cands {
        let scale = f64::from(1i32 << shift);
        let mut rhs = [0.0f64; 14];
        for (r, &bv) in rhs.iter_mut().zip(stats.b.iter()).take(taps) {
            *r = bv * scale;
        }
        let w = solve_linear_system(&stats.a, &rhs, taps, reg);
        let mut c0 = [0i16; 15];
        for j in 0..taps {
            c0[j] = (w[j].round() as i32).clamp(-64, 63) as i16;
        }
        let (c, rd) = polish_alf_quant_coeffs(stats, c0, shift, is_ealf, lambda_sse);
        if rd < best_rd {
            best_rd = rd;
            best_coeffs = c;
            best_shift_m6 = (shift as i32 - 6) as i8;
        }

        // Temporal Bayesian shrinkage candidate toward historical filter prior
        if let Some((c_hist, sm6_hist)) = prior {
            let hist_shift = if is_ealf {
                (6 + i32::from((*sm6_hist).clamp(-1, 1))) as u32
            } else {
                6
            };
            if shift == hist_shift {
                let mu = (stats.count as f64) * 2e-3 + 8.0;
                let mut rhs_p = [0.0f64; 14];
                for j in 0..taps {
                    rhs_p[j] = stats.b[j] * scale + mu * f64::from(c_hist[j]);
                }
                let wp = solve_linear_system(&stats.a, &rhs_p, taps, mu);
                let mut cp0 = [0i16; 15];
                for j in 0..taps {
                    cp0[j] = (wp[j].round() as i32).clamp(-64, 63) as i16;
                }
                let (cp, rdp) = polish_alf_quant_coeffs(stats, cp0, shift, is_ealf, lambda_sse);
                if rdp < best_rd {
                    best_rd = rdp;
                    best_coeffs = cp;
                    best_shift_m6 = (shift as i32 - 6) as i8;
                }
            }
        }
    }

    (best_coeffs, best_shift_m6, best_rd)
}

/// Solve quantized integer ALF/EALF coefficients (zero-prior wrapper over `solve_alf_quant_filter_ex`).
#[allow(dead_code)]
fn solve_alf_quant_filter(
    stats: &AlfStats,
    is_ealf: bool,
    lambda_sse: f64,
) -> ([i16; 15], i8, f64) {
    solve_alf_quant_filter_ex(stats, is_ealf, lambda_sse, None)
}

/// Fast single-solve + integer rounding RD estimate for DP interval table precomputation.
fn fast_alf_interval_rd(stats: &AlfStats, is_ealf: bool, lambda_sse: f64) -> f64 {
    let taps = stats.taps;
    if stats.count == 0 {
        return lambda_sse * if is_ealf { 16.0 } else { 9.0 };
    }
    let zero = [0i16; 15];
    let mut best_rd = eval_alf_filter_rd(stats, &zero, 6, is_ealf, lambda_sse);

    let reg = (stats.count as f64) * 5e-4 + 1.0;
    // Solve unit-scale `(A + reg*I) w_unit = b` once; all shifts scale linearly by `1 << shift`.
    let w_unit = solve_linear_system(&stats.a, &stats.b, taps, reg);
    let shift_cands: &[u32] = if is_ealf { &[5, 6, 7] } else { &[6] };

    for &shift in shift_cands {
        let scale = f64::from(1i32 << shift);
        let mut c = [0i16; 15];
        let mut tap_sum = 0i32;
        for j in 0..taps {
            let v = ((w_unit[j] * scale).round() as i32).clamp(-64, 63);
            c[j] = v as i16;
            tap_sum += v;
        }
        let dc0 = (1i32 << shift) - 2 * tap_sum;
        let target_center = dc0.clamp(0, 127);
        let (min_cc, max_cc) = alf_coded_center_bounds(is_ealf, shift);
        c[taps] = (target_center - dc0).clamp(min_cc, max_cc) as i16;
        let rd = eval_alf_filter_rd(stats, &c, shift, is_ealf, lambda_sse);
        if rd < best_rd {
            best_rd = rd;
        }
    }
    best_rd
}

#[allow(clippy::too_many_arguments)]
fn eval_alf_lcu_sse(
    orig: &[i32],
    snap: &[i32],
    plane_w: usize,
    vis_w: usize,
    vis_h: usize,
    unit: (usize, usize, usize, usize),
    dom: (usize, usize, usize, usize),
    coeffs: &[i16; 15],
    is_ealf: bool,
    shift: u32,
    max_pel: i32,
) -> (i64, i64) {
    let (u_x0, u_x1, u_y0, u_y1) = unit;
    let ex1 = u_x1.min(vis_w);
    let ey1 = u_y1.min(vis_h);
    if u_x0 >= ex1 || u_y0 >= ey1 {
        return (0, 0);
    }

    alf_eval_lcu_sse(
        orig, snap, plane_w, ex1, ey1, unit, dom, coeffs, is_ealf, shift, max_pel,
    )
}

#[derive(Clone)]
struct AlfLumaPlan {
    f_num: usize,
    order: u8,
    region_distance: [u8; 64],
    luma_coeff: [[i16; 15]; 64],
    luma_shift_minus6: [i8; 64],
    est_rd: f64,
}

/// Global-optimal `O(K · M^2)` contiguous-interval DP over non-empty ALF/EALF regions (`K <= 16`).
/// Returns up to 3 distinct fully-polished integer candidate plans sorted by estimated RD ascending.
fn solve_alf_luma_order_dp(
    lcu_stats: &[AlfStats],
    sqh: &Avs3Sqh,
    pic: &Avs3Pic,
    is_ealf: bool,
    order: u8,
    lambda_sse: f64,
    hist_prior: Option<&([i16; 15], i8)>,
) -> Vec<AlfLumaPlan> {
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);
    let max_filters = if is_ealf { 64usize } else { 16usize };
    let taps = if is_ealf { 14usize } else { 8usize };

    let mut reg_stats: Vec<AlfStats> = (0..max_filters).map(|_| AlfStats::new(taps)).collect();
    for lr in 0..lcu_rows {
        for lc in 0..lcu_cols {
            let lcu_idx = lr * lcu_cols + lc;
            let r = alf_luma_region_id(sqh, pic, is_ealf, order, lc, lr);
            reg_stats[r].add_assign(&lcu_stats[lcu_idx]);
        }
    }

    let mut non_empty_r: Vec<usize> = Vec::with_capacity(max_filters);
    for (r, st) in reg_stats.iter().enumerate() {
        if st.count > 0 {
            non_empty_r.push(r);
        }
    }
    let m = non_empty_r.len();
    if m == 0 {
        return Vec::new();
    }

    // Leading empty regions attach to filter 0 (`start_r[0] = 0`); subsequent runs start at their region ID.
    let mut start_r = Vec::with_capacity(m);
    for (idx, &r) in non_empty_r.iter().enumerate() {
        start_r.push(if idx == 0 { 0 } else { r });
    }

    // Prefix sums for `O(1)` interval statistics
    let mut prefix: Vec<AlfStats> = Vec::with_capacity(m + 1);
    prefix.push(AlfStats::new(taps));
    for &r in &non_empty_r {
        let mut next = prefix.last().unwrap().clone();
        next.add_assign(&reg_stats[r]);
        prefix.push(next);
    }

    // Fast continuous Wiener + rounding cost table for all `m*(m+1)/2` contiguous intervals
    let mut cost = vec![vec![f64::INFINITY; m]; m];
    for i in 0..m {
        for j in i..m {
            let interval = prefix[j + 1].sub(&prefix[i]);
            cost[i][j] = fast_alf_interval_rd(&interval, is_ealf, lambda_sse);
        }
    }

    // Exact `O(K * M^2)` DP (`K = m.min(16)`)
    let k_max = m.min(16);
    let mut dp = vec![vec![f64::INFINITY; m]; k_max + 1];
    let mut parent = vec![vec![0usize; m]; k_max + 1];

    for j in 0..m {
        dp[1][j] = cost[0][j];
    }

    for k in 2..=k_max {
        if k == max_filters {
            // Only possible when `m == max_filters`: unique 1-region-per-filter partition, 0 distance bits
            let mut sum = 0.0f64;
            for i in 0..m {
                sum += cost[i][i];
                if i >= 1 {
                    parent[k][i] = i - 1;
                }
            }
            dp[k][m - 1] = sum;
        } else {
            for j in (k - 1)..m {
                let mut best_v = f64::INFINITY;
                let mut best_p = k - 2;
                for p in (k - 2)..j {
                    let prev_start_idx = if k == 2 { 0 } else { parent[k - 1][p] + 1 };
                    let dist = (start_r[p + 1] - start_r[prev_start_idx]) as u32;
                    let v = dp[k - 1][p] + cost[p + 1][j] + lambda_sse * ue_bits(dist);
                    if v < best_v {
                        best_v = v;
                        best_p = p;
                    }
                }
                dp[k][j] = best_v;
                parent[k][j] = best_p;
            }
        }
    }

    let order_bits = if is_ealf { 2.0 } else { 0.0 };
    let mut total_rd = vec![f64::INFINITY; k_max + 1];
    let mut k_best = 1usize;
    let mut best_tot = f64::INFINITY;
    for k in 1..=k_max {
        let tot = dp[k][m - 1] + lambda_sse * (ue_bits((k - 1) as u32) + order_bits);
        total_rd[k] = tot;
        if tot < best_tot {
            best_tot = tot;
            k_best = k;
        }
    }

    // Select up to 3 distinct filter counts: `k_best`, `1`, and `k_alt` (when `k_best > 2`)
    let mut selected_ks: Vec<usize> = Vec::with_capacity(3);
    selected_ks.push(k_best);
    if k_best != 1 {
        selected_ks.push(1);
    }
    if k_best > 2 {
        let mut k_alt = None;
        let mut alt_rd = f64::INFINITY;
        for (k, &trd) in total_rd.iter().enumerate().take(k_max + 1).skip(2) {
            if k != k_best && trd < alt_rd {
                alt_rd = trd;
                k_alt = Some(k);
            }
        }
        if let Some(ka) = k_alt {
            selected_ks.push(ka);
        }
    }

    // Backtrack each chosen `k` and run full integer polish (`solve_alf_quant_filter_ex`)
    let mut plans: Vec<AlfLumaPlan> = Vec::with_capacity(selected_ks.len());
    for k in selected_ks {
        let mut segs: Vec<(usize, usize)> = Vec::with_capacity(k);
        if k == max_filters {
            for i in 0..m {
                segs.push((i, i));
            }
        } else {
            let mut cur_j = m - 1;
            for step in (2..=k).rev() {
                let p = parent[step][cur_j];
                segs.push((p + 1, cur_j));
                cur_j = p;
            }
            segs.push((0, cur_j));
            segs.reverse();
        }

        let mut region_distance = [0u8; 64];
        let mut luma_coeff = [[0i16; 15]; 64];
        let mut luma_shift_minus6 = [0i8; 64];
        let mut rd_total = lambda_sse * (ue_bits((k - 1) as u32) + order_bits);

        for (fi, &(m0, m1)) in segs.iter().enumerate() {
            let mut seg_stats = AlfStats::new(taps);
            for &r in &non_empty_r[m0..=m1] {
                seg_stats.add_assign(&reg_stats[r]);
            }
            let seg_prior = if k == 1 { hist_prior } else { None };
            let (c, sm6, seg_rd) =
                solve_alf_quant_filter_ex(&seg_stats, is_ealf, lambda_sse, seg_prior);
            if fi > 0 && k < max_filters {
                let d = (start_r[m0] - start_r[segs[fi - 1].0]) as u32;
                region_distance[fi] = d as u8;
                rd_total += lambda_sse * ue_bits(d);
            }
            luma_coeff[fi] = c;
            luma_shift_minus6[fi] = sm6;
            rd_total += seg_rd;
        }

        plans.push(AlfLumaPlan {
            f_num: k,
            order,
            region_distance,
            luma_coeff,
            luma_shift_minus6,
            est_rd: rd_total,
        });
    }

    plans.sort_by(|a, b| a.est_rd.total_cmp(&b.est_rd).then_with(|| a.f_num.cmp(&b.f_num)));
    plans
}

/// Shared ST/PAR luma ALF/EALF plan competition, dead-filter pruning, and 2-round LCU refinement.
/// Guarantees 0B exactness between `encode_alf_luma` and `encode_alf_luma_par`.
#[allow(clippy::too_many_arguments)]
fn optimize_alf_luma_common(
    lcu_stats: &[AlfStats],
    sqh: &Avs3Sqh,
    rec_pic: &Avs3Pic,
    ph: &mut Avs3PicHdr,
    is_ealf: bool,
    lambda_sse: f64,
    history: Option<&AlfHistoryView>,
    mut eval_plan_exact: impl FnMut(&AlfLumaPlan) -> (Vec<u8>, Vec<i64>, f64),
) {
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);
    let max_filters = if is_ealf { 64usize } else { 16usize };
    let taps = if is_ealf { 14usize } else { 8usize };
    let order_end = if is_ealf { 4u8 } else { 1u8 };
    let hist_prior = history.and_then(|h| h.luma.first());

    let mut order_results: Vec<(f64, u8, Vec<AlfLumaPlan>)> = Vec::with_capacity(order_end as usize);
    for order in 0..order_end {
        let plans = solve_alf_luma_order_dp(
            lcu_stats, sqh, rec_pic, is_ealf, order, lambda_sse, hist_prior,
        );
        if let Some(first) = plans.first() {
            if first.est_rd.is_finite() {
                order_results.push((first.est_rd, order, plans));
            }
        }
    }
    order_results.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    order_results.truncate(2);

    let mut candidates: Vec<AlfLumaPlan> = Vec::new();
    for (_, _, plans) in order_results {
        candidates.extend(plans);
    }

    // Add temporal history single-filter candidates (as-is + weak-tap sparsified)
    if let Some(hist) = history {
        let mut push_single_cand = |c: [i16; 15], sm6_raw: i8| {
            let sm6 = if is_ealf { sm6_raw.clamp(-1, 1) } else { 0 };
            if !c.iter().take(taps + 1).any(|&v| v != 0) {
                return;
            }
            let dup = candidates.iter().any(|p| {
                p.f_num == 1 && p.luma_shift_minus6[0] == sm6 && p.luma_coeff[0] == c
            });
            if !dup {
                let mut luma_coeff = [[0i16; 15]; 64];
                let mut luma_shift_minus6 = [0i8; 64];
                luma_coeff[0] = c;
                luma_shift_minus6[0] = sm6;
                candidates.push(AlfLumaPlan {
                    f_num: 1,
                    order: 0,
                    region_distance: [0; 64],
                    luma_coeff,
                    luma_shift_minus6,
                    est_rd: 0.0,
                });
            }
        };
        for &(c_hist, sm6_hist) in &hist.luma {
            push_single_cand(c_hist, sm6_hist);
            let (c_sp, sm6_sp) = sparsify_alf_filter(&c_hist, sm6_hist, is_ealf);
            push_single_cand(c_sp, sm6_sp);
        }
    }

    if candidates.is_empty() {
        return;
    }

    let mut best_plan_opt: Option<AlfLumaPlan> = None;
    let mut best_en: Vec<u8> = Vec::new();
    let mut best_ds: Vec<i64> = Vec::new();
    let mut best_rd = f64::INFINITY;

    for cand in candidates {
        let (en, ds, rd) = eval_plan_exact(&cand);
        if rd < best_rd {
            best_rd = rd;
            best_en = en;
            best_ds = ds;
            best_plan_opt = Some(cand);
        }
    }

    let Some(mut plan) = best_plan_opt else {
        return;
    };

    // Dead-filter pruning: merge filters with 0 enabled LCUs or negative net RD contribution into a neighbor
    while plan.f_num > 1 {
        let f_num = plan.f_num;
        let idx_tab = alf_coeff_index_tab(is_ealf, f_num, &plan.region_distance);
        let mut en_cnt = vec![0usize; f_num];
        let mut en_ds = vec![0i64; f_num];
        for lr in 0..lcu_rows {
            for lc in 0..lcu_cols {
                let lcu_idx = lr * lcu_cols + lc;
                if best_en[lcu_idx] != 0 {
                    let reg_id = alf_luma_region_id(sqh, rec_pic, is_ealf, plan.order, lc, lr);
                    let fi = idx_tab[reg_id].min(f_num - 1);
                    en_cnt[fi] += 1;
                    en_ds[fi] += best_ds[lcu_idx];
                }
            }
        }

        let mut worst_dead: Option<(bool, f64, usize)> = None;
        for fi in 0..f_num {
            let mut filt_bits = if fi > 0 && f_num < max_filters {
                ue_bits(u32::from(plan.region_distance[fi]))
            } else {
                0.0
            };
            for j in 0..=taps {
                filt_bits += se_bits(i32::from(plan.luma_coeff[fi][j]));
            }
            if is_ealf {
                filt_bits += se_bits(i32::from(plan.luma_shift_minus6[fi]));
            }
            let net_rd = (en_ds[fi] as f64) + lambda_sse * filt_bits;
            let is_zero = en_cnt[fi] == 0;
            if is_zero || net_rd >= 0.0 {
                let better_pick = match worst_dead {
                    None => true,
                    Some((prev_zero, prev_net, _)) => {
                        (is_zero && !prev_zero) || (is_zero == prev_zero && net_rd > prev_net)
                    }
                };
                if better_pick {
                    worst_dead = Some((is_zero, net_rd, fi));
                }
            }
        }

        let Some((_, _, dead_fi)) = worst_dead else {
            break;
        };

        // Reconstruct current region start boundaries `r_start[0..f_num]`
        let mut r_start = Vec::with_capacity(f_num);
        if f_num == max_filters {
            for fi in 0..f_num {
                r_start.push(fi);
            }
        } else {
            r_start.push(0usize);
            for fi in 1..f_num {
                let prev = *r_start.last().unwrap();
                r_start.push(prev + usize::from(plan.region_distance[fi]).max(1));
            }
        }

        let build_merged = |merge_idx: usize, drop_start_idx: usize| -> AlfLumaPlan {
            let mut new_r_start = r_start.clone();
            new_r_start.remove(drop_start_idx);
            let new_f_num = f_num - 1;

            let mut new_rd_arr = [0u8; 64];
            for i in 1..new_f_num {
                new_rd_arr[i] = (new_r_start[i] - new_r_start[i - 1]) as u8;
            }
            let mut new_coeff = [[0i16; 15]; 64];
            let mut new_sm6 = [0i8; 64];
            for i in 0..merge_idx {
                new_coeff[i] = plan.luma_coeff[i];
                new_sm6[i] = plan.luma_shift_minus6[i];
            }
            for i in (merge_idx + 1)..new_f_num {
                new_coeff[i] = plan.luma_coeff[i + 1];
                new_sm6[i] = plan.luma_shift_minus6[i + 1];
            }

            let seg_r0 = new_r_start[merge_idx];
            let seg_r1 = if merge_idx + 1 < new_f_num {
                new_r_start[merge_idx + 1]
            } else {
                max_filters
            };
            let mut merged_st = AlfStats::new(taps);
            for lr in 0..lcu_rows {
                for lc in 0..lcu_cols {
                    let reg_id = alf_luma_region_id(sqh, rec_pic, is_ealf, plan.order, lc, lr);
                    if reg_id >= seg_r0 && reg_id < seg_r1 {
                        merged_st.add_assign(&lcu_stats[lr * lcu_cols + lc]);
                    }
                }
            }
            let seg_prior = if new_f_num == 1 { hist_prior } else { None };
            let (mc, msm6, _) =
                solve_alf_quant_filter_ex(&merged_st, is_ealf, lambda_sse, seg_prior);
            new_coeff[merge_idx] = mc;
            new_sm6[merge_idx] = msm6;

            AlfLumaPlan {
                f_num: new_f_num,
                order: plan.order,
                region_distance: new_rd_arr,
                luma_coeff: new_coeff,
                luma_shift_minus6: new_sm6,
                est_rd: plan.est_rd,
            }
        };

        let mut best_merge: Option<(AlfLumaPlan, Vec<u8>, Vec<i64>, f64)> = None;
        if dead_fi > 0 {
            let mp = build_merged(dead_fi - 1, dead_fi);
            let (en, ds, rd) = eval_plan_exact(&mp);
            best_merge = Some((mp, en, ds, rd));
        }
        if dead_fi + 1 < f_num {
            let mp = build_merged(dead_fi, dead_fi + 1);
            let (en, ds, rd) = eval_plan_exact(&mp);
            if best_merge.as_ref().is_none_or(|b| rd < b.3) {
                best_merge = Some((mp, en, ds, rd));
            }
        }

        if let Some((mp, en, ds, rd)) = best_merge {
            if rd < best_rd {
                plan = mp;
                best_en = en;
                best_ds = ds;
                best_rd = rd;
                continue;
            }
        }
        break;
    }

    // Up to 2 rounds of enabled-LCU iterative refinement
    for _round in 0..2 {
        if !best_en.iter().any(|&e| e == 0) || !best_en.iter().any(|&e| e != 0) {
            break;
        }
        let idx_tab = alf_coeff_index_tab(is_ealf, plan.f_num, &plan.region_distance);
        let mut filt_stats: Vec<AlfStats> = (0..plan.f_num).map(|_| AlfStats::new(taps)).collect();
        for lr in 0..lcu_rows {
            for lc in 0..lcu_cols {
                let lcu_idx = lr * lcu_cols + lc;
                if best_en[lcu_idx] != 0 {
                    let reg_id = alf_luma_region_id(sqh, rec_pic, is_ealf, plan.order, lc, lr);
                    let fi = idx_tab[reg_id].min(plan.f_num - 1);
                    filt_stats[fi].add_assign(&lcu_stats[lcu_idx]);
                }
            }
        }
        let mut ref_plan = plan.clone();
        let seg_prior = if plan.f_num == 1 { hist_prior } else { None };
        for (fi, st) in filt_stats.iter().enumerate() {
            if st.count > 0 {
                let (c, sm6, _) = solve_alf_quant_filter_ex(st, is_ealf, lambda_sse, seg_prior);
                ref_plan.luma_coeff[fi] = c;
                ref_plan.luma_shift_minus6[fi] = sm6;
            }
        }
        let (ref_en, _ref_ds, ref_rd) = eval_plan_exact(&ref_plan);
        if ref_rd < best_rd {
            let en_same = ref_en == best_en;
            best_rd = ref_rd;
            best_en = ref_en;
            plan = ref_plan;
            if en_same {
                break;
            }
        } else {
            break;
        }
    }

    if best_rd < 0.0 && best_en.iter().any(|&e| e != 0) {
        ph.alf.pic_enable[0] = true;
        ph.picture_alf_enable_flag[0] = 1;
        ph.alf.luma_filter_num = plan.f_num;
        ph.alf.region_order_index = plan.order;
        ph.alf.region_distance = plan.region_distance;
        ph.alf.luma_coeff = plan.luma_coeff;
        ph.alf.luma_shift_minus6 = plan.luma_shift_minus6;
        ph.alf.lcu_enable[0] = best_en;
    }
}

/// Shared ST/PAR chroma ALF/EALF candidate competition (standard, prior shrinkage, raw & sparsified
/// history) and 2-round enabled-LCU refinement. Guarantees 0B exactness between ST and PAR.
#[allow(clippy::too_many_arguments)]
fn optimize_alf_chroma_common(
    lcu_stats: &[AlfStats],
    tot_stats: &AlfStats,
    ph: &mut Avs3PicHdr,
    comp: usize,
    is_ealf: bool,
    lambda_sse: f64,
    history: Option<&AlfHistoryView>,
    mut eval_chroma: impl FnMut(&[i16; 15], i8) -> (Vec<u8>, f64),
) {
    let cidx = comp - 1;
    let taps = if is_ealf { 14usize } else { 8usize };
    let hist_chroma = history.map(|h| h.chroma[cidx].as_slice()).unwrap_or(&[]);

    let mut cands: Vec<([i16; 15], i8)> = Vec::new();
    let mut push_cand = |c: [i16; 15], sm6_raw: i8| {
        let sm6 = if is_ealf { sm6_raw.clamp(-1, 1) } else { 0 };
        if !cands.contains(&(c, sm6)) {
            cands.push((c, sm6));
        }
    };

    let (c_std, sm6_std, _) = solve_alf_quant_filter_ex(tot_stats, is_ealf, lambda_sse, None);
    push_cand(c_std, sm6_std);

    if let Some(prior) = hist_chroma.first() {
        let (c_pr, sm6_pr, _) =
            solve_alf_quant_filter_ex(tot_stats, is_ealf, lambda_sse, Some(prior));
        push_cand(c_pr, sm6_pr);
    }

    for &(ch_c, ch_sm6) in hist_chroma {
        if ch_c.iter().take(taps + 1).any(|&v| v != 0) {
            push_cand(ch_c, ch_sm6);
            let (sp_c, sp_sm6) = sparsify_alf_filter(&ch_c, ch_sm6, is_ealf);
            if sp_c.iter().take(taps + 1).any(|&v| v != 0) {
                push_cand(sp_c, sp_sm6);
            }
        }
    }

    let mut coeffs = c_std;
    let mut shift_m6 = sm6_std;
    let mut best_en = Vec::new();
    let mut best_rd = f64::INFINITY;

    for (c, sm6) in cands {
        let (en, rd) = eval_chroma(&c, sm6);
        if rd < best_rd {
            best_rd = rd;
            best_en = en;
            coeffs = c;
            shift_m6 = sm6;
        }
    }

    // Up to 2 rounds of enabled-LCU iterative refinement
    for _round in 0..2 {
        if !best_en.iter().any(|&e| e == 0) || !best_en.iter().any(|&e| e != 0) {
            break;
        }
        let mut ref_stats = AlfStats::new(taps);
        for (idx, st) in lcu_stats.iter().enumerate() {
            if best_en[idx] != 0 {
                ref_stats.add_assign(st);
            }
        }
        let (rc, rsm6, _) =
            solve_alf_quant_filter_ex(&ref_stats, is_ealf, lambda_sse, hist_chroma.first());
        let (ren, rrd) = eval_chroma(&rc, rsm6);
        if rrd < best_rd {
            let en_same = ren == best_en;
            best_rd = rrd;
            best_en = ren;
            coeffs = rc;
            shift_m6 = rsm6;
            if en_same {
                break;
            }
        } else {
            break;
        }
    }

    if best_rd < 0.0 && best_en.iter().any(|&e| e != 0) {
        ph.alf.pic_enable[comp] = true;
        ph.picture_alf_enable_flag[comp] = 1;
        ph.alf.chroma_coeff[cidx] = coeffs;
        ph.alf.chroma_shift_minus6[cidx] = shift_m6;
        ph.alf.lcu_enable[comp] = best_en;
    }
}

fn encode_alf_luma(
    orig_pic: &Avs3Pic,
    rec_pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    is_ealf: bool,
    lambda_sse: f64,
    history: Option<&AlfHistoryView>,
) {
    let w_y = rec_pic.coded_w;
    let h_y = rec_pic.coded_h;
    let vis_w = orig_pic.width.min(w_y);
    let vis_h = orig_pic.height.min(h_y);
    let max_pel = (1i32 << rec_pic.bit_depth) - 1;
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);
    let num_lcus = lcu_cols * lcu_rows;

    ph.alf.pic_enable[0] = false;
    ph.picture_alf_enable_flag[0] = 0;
    ph.alf.lcu_enable[0] = vec![0u8; num_lcus];
    if w_y == 0 || h_y == 0 || vis_w == 0 || vis_h == 0 {
        return;
    }

    let snap = snapshot_plane(&rec_pic.y_buf, rec_pic.stride_y, rec_pic.margin_y, w_y, h_y);
    let orig = snapshot_plane(&orig_pic.y_buf, orig_pic.stride_y, orig_pic.margin_y, w_y, h_y);

    let mut lcu_units = Vec::with_capacity(num_lcus);
    let mut lcu_doms = Vec::with_capacity(num_lcus);
    let mut lcu_stats = Vec::with_capacity(num_lcus);
    for lr in 0..lcu_rows {
        for lc in 0..lcu_cols {
            let (unit, dom) = alf_unit(rec_pic, sqh, lc, lr, false);
            lcu_stats.push(collect_alf_lcu_stats(
                &orig, &snap, w_y, vis_w, vis_h, unit, dom, is_ealf,
            ));
            lcu_units.push(unit);
            lcu_doms.push(dom);
        }
    }

    let max_filters = if is_ealf { 64usize } else { 16usize };
    let taps = if is_ealf { 14usize } else { 8usize };

    let eval_plan_exact = |p: &AlfLumaPlan| -> (Vec<u8>, Vec<i64>, f64) {
        let idx_tab = alf_coeff_index_tab(is_ealf, p.f_num, &p.region_distance);
        let mut lcu_en = vec![0u8; num_lcus];
        let mut lcu_ds = vec![0i64; num_lcus];
        let mut n_en = 0usize;
        let mut tot_ds = 0i64;
        for lr in 0..lcu_rows {
            for lc in 0..lcu_cols {
                let lcu_idx = lr * lcu_cols + lc;
                let reg_id = alf_luma_region_id(sqh, rec_pic, is_ealf, p.order, lc, lr);
                let fi = idx_tab[reg_id].min(p.f_num - 1);
                let shift = if is_ealf {
                    (6 + i32::from(p.luma_shift_minus6[fi])) as u32
                } else {
                    6
                };
                let (sb, sa) = eval_alf_lcu_sse(
                    &orig,
                    &snap,
                    w_y,
                    vis_w,
                    vis_h,
                    lcu_units[lcu_idx],
                    lcu_doms[lcu_idx],
                    &p.luma_coeff[fi],
                    is_ealf,
                    shift,
                    max_pel,
                );
                let ds = sa - sb;
                lcu_ds[lcu_idx] = ds;
                if (ds as f64) + lambda_sse < 0.0 {
                    lcu_en[lcu_idx] = 1;
                    n_en += 1;
                    tot_ds += ds;
                }
            }
        }
        let mut hdr_bits = 3.0
            + ue_bits((p.f_num - 1) as u32)
            + if is_ealf { 2.0 } else { 0.0 }
            + lcu_flag_bits(n_en, num_lcus);
        for fi in 0..p.f_num {
            if fi > 0 && p.f_num < max_filters {
                hdr_bits += ue_bits(u32::from(p.region_distance[fi]));
            }
            for j in 0..=taps {
                hdr_bits += se_bits(i32::from(p.luma_coeff[fi][j]));
            }
            if is_ealf {
                hdr_bits += se_bits(i32::from(p.luma_shift_minus6[fi]));
            }
        }
        (lcu_en, lcu_ds, (tot_ds as f64) + lambda_sse * hdr_bits)
    };

    optimize_alf_luma_common(
        &lcu_stats,
        sqh,
        rec_pic,
        ph,
        is_ealf,
        lambda_sse,
        history,
        eval_plan_exact,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_alf_chroma_comp(
    orig_pic: &Avs3Pic,
    rec_pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    comp: usize,
    is_ealf: bool,
    lambda_sse: f64,
    history: Option<&AlfHistoryView>,
) {
    let w_y = rec_pic.coded_w;
    let h_y = rec_pic.coded_h;
    let w_c = w_y >> 1;
    let h_c = h_y >> 1;
    let vis_cw = (orig_pic.width >> 1).min(w_c);
    let vis_ch = (orig_pic.height >> 1).min(h_c);
    let max_pel = (1i32 << rec_pic.bit_depth) - 1;
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);
    let num_lcus = lcu_cols * lcu_rows;

    ph.alf.pic_enable[comp] = false;
    ph.picture_alf_enable_flag[comp] = 0;
    ph.alf.lcu_enable[comp] = vec![0u8; num_lcus];
    if w_c == 0 || h_c == 0 || vis_cw == 0 || vis_ch == 0 {
        return;
    }

    let (orig_buf, rec_buf) = if comp == 1 {
        (&orig_pic.u_buf, &rec_pic.u_buf)
    } else {
        (&orig_pic.v_buf, &rec_pic.v_buf)
    };
    let orig = snapshot_plane(orig_buf, orig_pic.stride_c, orig_pic.margin_c, w_c, h_c);
    let snap = snapshot_plane(rec_buf, rec_pic.stride_c, rec_pic.margin_c, w_c, h_c);

    let taps = if is_ealf { 14usize } else { 8usize };
    let mut tot_stats = AlfStats::new(taps);
    let mut lcu_units = Vec::with_capacity(num_lcus);
    let mut lcu_doms = Vec::with_capacity(num_lcus);
    let mut lcu_stats = Vec::with_capacity(num_lcus);

    for lr in 0..lcu_rows {
        for lc in 0..lcu_cols {
            let (unit, dom) = alf_unit(rec_pic, sqh, lc, lr, true);
            let st = collect_alf_lcu_stats(
                &orig, &snap, w_c, vis_cw, vis_ch, unit, dom, is_ealf,
            );
            tot_stats.add_assign(&st);
            lcu_stats.push(st);
            lcu_units.push(unit);
            lcu_doms.push(dom);
        }
    }

    let eval_chroma = |c: &[i16; 15], sm6: i8| -> (Vec<u8>, f64) {
        let shift = if is_ealf {
            (6 + i32::from(sm6)) as u32
        } else {
            6
        };
        let mut lcu_en = vec![0u8; num_lcus];
        let mut n_en = 0usize;
        let mut tot_ds = 0i64;
        for lcu_idx in 0..num_lcus {
            let (sb, sa) = eval_alf_lcu_sse(
                &orig,
                &snap,
                w_c,
                vis_cw,
                vis_ch,
                lcu_units[lcu_idx],
                lcu_doms[lcu_idx],
                c,
                is_ealf,
                shift,
                max_pel,
            );
            let ds = sa - sb;
            if (ds as f64) + lambda_sse < 0.0 {
                lcu_en[lcu_idx] = 1;
                n_en += 1;
                tot_ds += ds;
            }
        }
        let mut hdr_bits =
            lcu_flag_bits(n_en, num_lcus) + if is_ealf { se_bits(i32::from(sm6)) } else { 0.0 };
        for j in 0..=taps {
            hdr_bits += se_bits(i32::from(c[j]));
        }
        (lcu_en, (tot_ds as f64) + lambda_sse * hdr_bits)
    };

    optimize_alf_chroma_common(
        &lcu_stats,
        &tot_stats,
        ph,
        comp,
        is_ealf,
        lambda_sse,
        history,
        eval_chroma,
    );
}

/// Optimize ALF or EALF parameters for `rec` vs `orig` using `lambda_sse` and optional temporal
/// filter history `history`, update `ph.alf` and `ph.picture_alf_enable_flag`, and apply in-place.
pub fn alf_encode_picture_with_hist(
    orig: &Avs3Pic,
    rec: &mut Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    lambda_sse: f64,
    history: Option<&AlfHistoryView>,
) {
    let num_lcus = sqh.pic_width_in_lcu.max(1) * sqh.pic_height_in_lcu.max(1);
    let is_ealf = sqh.ealf_enable_flag != 0;
    ph.alf = Default::default();
    ph.alf.is_ealf = is_ealf;
    ph.picture_alf_enable_flag = [0; 3];
    for c in 0..3 {
        ph.alf.lcu_enable[c] = vec![0u8; num_lcus];
    }
    if sqh.alf_enable_flag == 0 {
        return;
    }

    encode_alf_luma(orig, rec, sqh, ph, is_ealf, lambda_sse, history);
    let lam_cb = alf_chroma_lambda(sqh, ph, 1, lambda_sse);
    let lam_cr = alf_chroma_lambda(sqh, ph, 2, lambda_sse);
    encode_alf_chroma_comp(orig, rec, sqh, ph, 1, is_ealf, lam_cb, history);
    encode_alf_chroma_comp(orig, rec, sqh, ph, 2, is_ealf, lam_cr, history);

    alf_filter_picture(rec, sqh, ph);
}

/// Optimize ALF or EALF parameters for `rec` vs `orig` using `lambda_sse`, update `ph.alf`
/// and `ph.picture_alf_enable_flag`, and apply the winning filter in-place to `rec`.
pub fn alf_encode_picture(
    orig: &Avs3Pic,
    rec: &mut Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    lambda_sse: f64,
) {
    alf_encode_picture_with_hist(orig, rec, sqh, ph, lambda_sse, None);
}

/* =========================================================================
 * CCSAO — Cross-Component SAO (Section 9.11.3, Tables 125–126)
 * ========================================================================= */

/// Table 125: CCSAO band mode luma coordinate offsets (`PictureCcsaoCandIndex in 0..=8`).
const CCSAO_CAND_POS_X: [isize; 9] = [-1, 0, 1, -1, 0, 1, -1, 0, 1];
const CCSAO_CAND_POS_Y: [[isize; 4]; 9] = [
    [-1, 0, 2, 4],
    [-1, 0, 2, 4],
    [-1, 0, 2, 4],
    [0, 0, 2, 4],
    [0, 0, 2, 4],
    [0, 0, 2, 4],
    [1, 1, 2, 4],
    [1, 1, 2, 4],
    [1, 1, 2, 4],
];

/// Table 126: CCSAO edge mode luma coordinate offsets (`PictureCcsaoEdgeType in 0..=3`).
const CCSAO_EDGE_TYPE_X: [[isize; 2]; 4] = [[-1, 1], [0, 0], [-1, 1], [1, -1]];
const CCSAO_EDGE_TYPE_Y: [[[isize; 4]; 2]; 4] = [
    [[0, 0, 2, 4], [0, 0, 2, 4]],
    [[-1, 0, 2, 4], [1, 1, 2, 4]],
    [[-1, 0, 2, 4], [1, 1, 2, 4]],
    [[-1, 0, 2, 4], [1, 1, 2, 4]],
];

/// Section 9.11.3.2: Derive CCSAO chroma unit E3 `(cx0, cx1, cy0, cy1)` and `is_bottom_lcu`.
/// Insets left column and top row by 1 chroma sample at picture (cplf=1) or patch (cplf=0) edges.
#[inline]
fn ccsao_chroma_unit(
    pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    lcu_col: usize,
    lcu_row: usize,
) -> ((usize, usize, usize, usize), bool) {
    let lcu = sqh.lcu_size.max(32);
    let lx = lcu_col * lcu;
    let ly = lcu_row * lcu;
    let rx = (lx + lcu).min(pic.coded_w);
    let by = (ly + lcu).min(pic.coded_h);
    let (dx0, dx1, dy0, dy1) = lcu_patch_bounds_luma(pic, sqh, lcu_col, lcu_row);

    let dom_cx0 = dx0 >> 1;
    let dom_cx1 = dx1 >> 1;
    let dom_cy0 = dy0 >> 1;
    let dom_cy1 = dy1 >> 1;

    let cx_start = (lx >> 1).max(dom_cx0);
    let cy_start = (ly >> 1).max(dom_cy0);
    let cx_end = (rx >> 1).min(dom_cx1);
    let cy_end = (by >> 1).min(dom_cy1);

    let x0 = if cx_start <= dom_cx0 {
        cx_start + 1
    } else {
        cx_start
    };
    let y0 = if cy_start <= dom_cy0 {
        cy_start + 1
    } else {
        cy_start
    };
    let is_bottom_lcu = cy_end >= dom_cy1;
    ((x0, cx_end, y0, cy_end), is_bottom_lcu)
}

#[inline]
fn ccsao_line_index(y_c: usize, lcu_h_c: usize, is_bottom_lcu: bool) -> usize {
    if is_bottom_lcu {
        return 0;
    }
    let ry = y_c % lcu_h_c;
    if ry + 4 >= lcu_h_c {
        lcu_h_c - 1 - ry
    } else {
        0
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn ccsao_band_class(
    dbf_y: &[i32],
    w_y: usize,
    dbf_c: &[i32],
    w_c: usize,
    x_c: usize,
    y_c: usize,
    line_idx: usize,
    cand_idx: usize,
    luma_bands: usize,
    chroma_bands: usize,
    bit_depth: i32,
) -> usize {
    let x_l = ((x_c << 1) as isize + CCSAO_CAND_POS_X[cand_idx]) as usize;
    let y_l = ((y_c << 1) as isize + CCSAO_CAND_POS_Y[cand_idx][line_idx]) as usize;
    let pl = dbf_y[y_l * w_y + x_l] as usize;
    let pc = dbf_c[y_c * w_c + x_c] as usize;
    let band_l = (pl * luma_bands) >> bit_depth;
    let band_c = (pc * chroma_bands) >> bit_depth;
    band_l * chroma_bands + band_c
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn ccsao_edge_class(
    dbf_y: &[i32],
    w_y: usize,
    dbf_c: &[i32],
    w_c: usize,
    x_c: usize,
    y_c: usize,
    line_idx: usize,
    edge_type: usize,
    edge_band_idx: usize,
    edge_thr_idx: usize,
    bit_depth: i32,
) -> usize {
    let x_l = x_c << 1;
    let yc2 = (y_c << 1) as isize;
    let y_l_off = match line_idx {
        3 => 4isize,
        2 => 2isize,
        _ => 0isize,
    };
    let y_l = (yc2 + y_l_off) as usize;
    let pl = dbf_y[y_l * w_y + x_l];
    let a1 = CCSAO_EDGE_TYPE_X[edge_type][0];
    let a2 = CCSAO_EDGE_TYPE_Y[edge_type][0][line_idx];
    let b1 = CCSAO_EDGE_TYPE_X[edge_type][1];
    let b2 = CCSAO_EDGE_TYPE_Y[edge_type][1][line_idx];
    let pa = dbf_y[((yc2 + a2) as usize) * w_y + ((x_l as isize + a1) as usize)];
    let pb = dbf_y[((yc2 + b2) as usize) * w_y + ((x_l as isize + b1) as usize)];
    let diff1 = pl - pa;
    let diff2 = pl - pb;
    let thr = (edge_thr_idx as i32 + 1) * 2;
    let c1 = if diff1 < 0 {
        if diff1 < -thr {
            0usize
        } else {
            1usize
        }
    } else if diff1 < thr {
        2usize
    } else {
        3usize
    };
    let c2 = if diff2 < 0 {
        if diff2 < -thr {
            0usize
        } else {
            1usize
        }
    } else if diff2 < thr {
        2usize
    } else {
        3usize
    };
    let band_num = if edge_band_idx <= 1 {
        edge_band_idx + 1
    } else {
        edge_band_idx - 1
    };
    let band = if edge_band_idx < 2 {
        ((pl as usize) * band_num) >> bit_depth
    } else {
        ((dbf_c[y_c * w_c + x_c] as usize) * band_num) >> bit_depth
    };
    band * 16 + c1 * 4 + c2
}

/// Apply normative CCSAO filtering in-place to `rec` (`Cb`/`Cr`), classifying from post-DBF
/// pre-ESAO `dbf_ref` and adding offsets to post-ESAO `rec` (T/AI 109.2-2021 Section 9.11.3).
pub fn ccsao_filter_picture(dbf_ref: &Avs3Pic, rec: &mut Avs3Pic, sqh: &Avs3Sqh, ph: &Avs3PicHdr) {
    if !ph.ccsao.pic_enable[0] && !ph.ccsao.pic_enable[1] {
        return;
    }

    let w_y = rec.coded_w;
    let h_y = rec.coded_h;
    let w_c = w_y >> 1;
    let h_c = h_y >> 1;
    if w_c == 0 || h_c == 0 {
        return;
    }

    let bd = rec.bit_depth;
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);
    let lcu_h_c = sqh.lcu_size.max(32) >> 1;

    let dbf_y = snapshot_plane(&dbf_ref.y_buf, dbf_ref.stride_y, dbf_ref.margin_y, w_y, h_y);

    for cidx in 0..2 {
        if !ph.ccsao.pic_enable[cidx] {
            continue;
        }
        let dbf_c = if cidx == 0 {
            snapshot_plane(&dbf_ref.u_buf, dbf_ref.stride_c, dbf_ref.margin_c, w_c, h_c)
        } else {
            snapshot_plane(&dbf_ref.v_buf, dbf_ref.stride_c, dbf_ref.margin_c, w_c, h_c)
        };
        let lcu_ctrl = ph.ccsao.lcu_ctrl[cidx];
        let set_num = if lcu_ctrl {
            usize::from(ph.ccsao.set_num[cidx].clamp(1, 4))
        } else {
            1
        };

        for lr in 0..lcu_rows {
            for lc in 0..lcu_cols {
                let lcu_idx = lr * lcu_cols + lc;
                if lcu_ctrl && ph.ccsao.lcu_enable[cidx].get(lcu_idx).copied().unwrap_or(1) == 0 {
                    continue;
                }
                let set_idx = if lcu_ctrl && set_num > 1 {
                    (ph.ccsao.lcu_set_idx[cidx].get(lcu_idx).copied().unwrap_or(0) as usize)
                        .min(set_num - 1)
                } else {
                    0
                };
                let ((x0, x1, y0, y1), is_bottom_lcu) = ccsao_chroma_unit(rec, sqh, lc, lr);
                if x0 >= x1 || y0 >= y1 {
                    continue;
                }

                let mode = ph.ccsao.mode[cidx][set_idx] & 1;
                let offsets = &ph.ccsao.offset[cidx][set_idx];
                let stride_c = rec.stride_c;
                let margin_c = rec.margin_c;
                let dst_buf = if cidx == 0 {
                    &mut rec.u_buf
                } else {
                    &mut rec.v_buf
                };

                if mode == 0 {
                    let cand_idx = usize::from(ph.ccsao.cand_idx[cidx][set_idx].min(8));
                    let luma_bands = usize::from(ph.ccsao.luma_band_minus1[cidx][set_idx].min(15)) + 1;
                    let chroma_bands =
                        usize::from(ph.ccsao.chroma_band_minus1[cidx][set_idx].min(1)) + 1;
                    ccsao_filter_unit(
                        &dbf_y,
                        w_y,
                        &dbf_c,
                        w_c,
                        dst_buf,
                        stride_c,
                        margin_c,
                        x0,
                        x1,
                        y0,
                        y1,
                        is_bottom_lcu,
                        lcu_h_c,
                        0,
                        cand_idx,
                        luma_bands,
                        chroma_bands,
                        luma_bands * chroma_bands,
                        offsets,
                        bd,
                    );
                } else {
                    let edge_type = usize::from(ph.ccsao.edge_type[cidx][set_idx].min(3));
                    let edge_band_idx = usize::from(ph.ccsao.edge_band_idx[cidx][set_idx].min(3));
                    let edge_thr_idx = usize::from(ph.ccsao.edge_thr_idx[cidx][set_idx].min(7));
                    let band_num = if edge_band_idx <= 1 {
                        edge_band_idx + 1
                    } else {
                        edge_band_idx - 1
                    };
                    ccsao_filter_unit(
                        &dbf_y,
                        w_y,
                        &dbf_c,
                        w_c,
                        dst_buf,
                        stride_c,
                        margin_c,
                        x0,
                        x1,
                        y0,
                        y1,
                        is_bottom_lcu,
                        lcu_h_c,
                        1,
                        edge_type,
                        edge_band_idx,
                        edge_thr_idx,
                        band_num * 16,
                        offsets,
                        bd,
                    );
                }
            }
        }
    }
}

#[derive(Clone)]
struct CcsaoCand {
    est_rd: f64,
    mode: u8,
    cand_idx: u8,
    luma_band_m1: u8,
    chroma_band_m1: u8,
    edge_type: u8,
    edge_band_idx: u8,
    edge_thr_idx: u8,
    class_num: usize,
    offsets: [i8; 32],
}

#[allow(clippy::too_many_arguments)]
fn eval_ccsao_lcu_sse(
    orig_c: &[i32],
    rec_c: &[i32],
    dbf_y: &[i32],
    dbf_c: &[i32],
    w_y: usize,
    w_c: usize,
    vis_cw: usize,
    vis_ch: usize,
    unit: (usize, usize, usize, usize),
    is_bottom_lcu: bool,
    lcu_h_c: usize,
    cand: &CcsaoCand,
    bit_depth: i32,
) -> (i64, i64) {
    let (x0, x1, y0, y1) = unit;
    let ex1 = x1.min(vis_cw);
    let ey1 = y1.min(vis_ch);
    if x0 >= ex1 || y0 >= ey1 {
        return (0, 0);
    }
    let (p0, p1, p2) = if cand.mode == 0 {
        (
            usize::from(cand.cand_idx),
            usize::from(cand.luma_band_m1) + 1,
            usize::from(cand.chroma_band_m1) + 1,
        )
    } else {
        (
            usize::from(cand.edge_type),
            usize::from(cand.edge_band_idx),
            usize::from(cand.edge_thr_idx),
        )
    };
    ccsao_eval_lcu_sse(
        orig_c,
        rec_c,
        dbf_y,
        w_y,
        dbf_c,
        w_c,
        x0,
        ex1,
        y0,
        ey1,
        is_bottom_lcu,
        lcu_h_c,
        cand.mode,
        p0,
        p1,
        p2,
        cand.class_num,
        &cand.offsets,
        bit_depth,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_ccsao_offsets_masked(
    orig_c: &[i32],
    rec_c: &[i32],
    dbf_y: &[i32],
    dbf_c: &[i32],
    w_y: usize,
    w_c: usize,
    vis_cw: usize,
    vis_ch: usize,
    lcu_units: &[((usize, usize, usize, usize), bool)],
    lcu_mask: &[bool],
    lcu_h_c: usize,
    cand: &CcsaoCand,
    bit_depth: i32,
    lambda_sse: f64,
) -> [i8; 32] {
    let mut sum_err = [0i64; 32];
    let mut cnt = [0u32; 32];
    for (idx, &(unit, is_bot)) in lcu_units.iter().enumerate() {
        if !lcu_mask[idx] {
            continue;
        }
        let (x0, x1, y0, y1) = unit;
        let ex1 = x1.min(vis_cw);
        let ey1 = y1.min(vis_ch);
        for y_c in y0..ey1 {
            let line_idx = ccsao_line_index(y_c, lcu_h_c, is_bot);
            let row = y_c * w_c;
            for x_c in x0..ex1 {
                let cls = if cand.mode == 0 {
                    ccsao_band_class(
                        dbf_y,
                        w_y,
                        dbf_c,
                        w_c,
                        x_c,
                        y_c,
                        line_idx,
                        usize::from(cand.cand_idx),
                        usize::from(cand.luma_band_m1) + 1,
                        usize::from(cand.chroma_band_m1) + 1,
                        bit_depth,
                    )
                } else {
                    ccsao_edge_class(
                        dbf_y,
                        w_y,
                        dbf_c,
                        w_c,
                        x_c,
                        y_c,
                        line_idx,
                        usize::from(cand.edge_type),
                        usize::from(cand.edge_band_idx),
                        usize::from(cand.edge_thr_idx),
                        bit_depth,
                    )
                };
                sum_err[cls] += i64::from(orig_c[row + x_c] - rec_c[row + x_c]);
                cnt[cls] += 1;
            }
        }
    }
    let mut out = [0i8; 32];
    for cls in 0..cand.class_num {
        let (off, _) = solve_esao_offset(sum_err[cls], cnt[cls], lambda_sse);
        out[cls] = off;
    }
    out
}

fn encode_ccsao_comp(
    orig_pic: &Avs3Pic,
    dbf_y: &[i32],
    dbf_ref: &Avs3Pic,
    rec_pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    cidx: usize,
    lambda_sse: f64,
) {
    let w_y = rec_pic.coded_w;
    let h_y = rec_pic.coded_h;
    let w_c = w_y >> 1;
    let h_c = h_y >> 1;
    let vis_cw = (orig_pic.width >> 1).min(w_c);
    let vis_ch = (orig_pic.height >> 1).min(h_c);
    let bd = rec_pic.bit_depth;
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);
    let num_lcus = lcu_cols * lcu_rows;
    let lcu_h_c = sqh.lcu_size.max(32) >> 1;

    ph.ccsao.pic_enable[cidx] = false;
    ph.ccsao.lcu_ctrl[cidx] = false;
    ph.ccsao.set_num[cidx] = 1;
    ph.ccsao.lcu_enable[cidx] = vec![0u8; num_lcus];
    ph.ccsao.lcu_set_idx[cidx] = vec![0u8; num_lcus];
    if w_c == 0 || h_c == 0 || vis_cw == 0 || vis_ch == 0 {
        return;
    }

    let (orig_buf, dbf_buf, rec_buf) = if cidx == 0 {
        (&orig_pic.u_buf, &dbf_ref.u_buf, &rec_pic.u_buf)
    } else {
        (&orig_pic.v_buf, &dbf_ref.v_buf, &rec_pic.v_buf)
    };
    let orig_c = snapshot_plane(orig_buf, orig_pic.stride_c, orig_pic.margin_c, w_c, h_c);
    let dbf_c = snapshot_plane(dbf_buf, dbf_ref.stride_c, dbf_ref.margin_c, w_c, h_c);
    let rec_c = snapshot_plane(rec_buf, rec_pic.stride_c, rec_pic.margin_c, w_c, h_c);

    let mut lcu_units = Vec::with_capacity(num_lcus);
    for lr in 0..lcu_rows {
        for lc in 0..lcu_cols {
            lcu_units.push(ccsao_chroma_unit(rec_pic, sqh, lc, lr));
        }
    }

    let levels = 1usize << bd;
    let mut best_mode0: Option<CcsaoCand> = None;
    let mut best_mode1: Option<CcsaoCand> = None;

    // Mode 0 (Band): exact (p_luma, chroma_half) histogram folding across all 9 cand positions & 32 band combos
    let mut hist_sum = vec![0i64; levels * 2];
    let mut hist_cnt = vec![0u32; levels * 2];
    for cand_idx in 0usize..9 {
        hist_sum.fill(0);
        hist_cnt.fill(0);
        for &((x0, x1, y0, y1), is_bot) in &lcu_units {
            let ex1 = x1.min(vis_cw);
            let ey1 = y1.min(vis_ch);
            for y_c in y0..ey1 {
                let line_idx = ccsao_line_index(y_c, lcu_h_c, is_bot);
                let y_l = ((y_c << 1) as isize + CCSAO_CAND_POS_Y[cand_idx][line_idx]) as usize;
                let row_y = y_l * w_y;
                let row_c = y_c * w_c;
                for x_c in x0..ex1 {
                    let x_l = ((x_c << 1) as isize + CCSAO_CAND_POS_X[cand_idx]) as usize;
                    let pl = dbf_y[row_y + x_l] as usize;
                    let ch = ((dbf_c[row_c + x_c] as usize) * 2) >> bd;
                    let idx = (pl << 1) + ch;
                    hist_sum[idx] += i64::from(orig_c[row_c + x_c] - rec_c[row_c + x_c]);
                    hist_cnt[idx] += 1;
                }
            }
        }
        for luma_bands in 1usize..=16 {
            let mut b_sum_2 = [0i64; 32];
            let mut b_cnt_2 = [0u32; 32];
            for pl in 0..levels {
                let bl = (pl * luma_bands) >> bd;
                b_sum_2[bl << 1] += hist_sum[pl << 1];
                b_cnt_2[bl << 1] += hist_cnt[pl << 1];
                b_sum_2[(bl << 1) + 1] += hist_sum[(pl << 1) + 1];
                b_cnt_2[(bl << 1) + 1] += hist_cnt[(pl << 1) + 1];
            }
            for chroma_bands in 1usize..=2 {
                let class_num = luma_bands * chroma_bands;
                let mut offsets = [0i8; 32];
                let mut rd_est = lambda_sse * 12.0; // pic_en + lcu_ctrl + 10b mode0 hdr
                let mut any_nz = false;
                for bl in 0..luma_bands {
                    if chroma_bands == 1 {
                        let se = b_sum_2[bl << 1] + b_sum_2[(bl << 1) + 1];
                        let cn = b_cnt_2[bl << 1] + b_cnt_2[(bl << 1) + 1];
                        let (off, j) = solve_esao_offset(se, cn, lambda_sse);
                        offsets[bl] = off;
                        rd_est += j;
                        if off != 0 {
                            any_nz = true;
                        }
                    } else {
                        for bc in 0..2 {
                            let cls = (bl << 1) + bc;
                            let (off, j) = solve_esao_offset(b_sum_2[cls], b_cnt_2[cls], lambda_sse);
                            offsets[cls] = off;
                            rd_est += j;
                            if off != 0 {
                                any_nz = true;
                            }
                        }
                    }
                }
                if any_nz && best_mode0.as_ref().is_none_or(|b| rd_est < b.est_rd) {
                    best_mode0 = Some(CcsaoCand {
                        est_rd: rd_est,
                        mode: 0,
                        cand_idx: cand_idx as u8,
                        luma_band_m1: (luma_bands - 1) as u8,
                        chroma_band_m1: (chroma_bands - 1) as u8,
                        edge_type: 0,
                        edge_band_idx: 0,
                        edge_thr_idx: 0,
                        class_num,
                        offsets,
                    });
                }
            }
        }
    }

    // Mode 1 (Edge): 4 orientations x 8 thresholds x 4 band configs via compact L1-resident histogram
    for edge_type in 0usize..4 {
        let mut e_sum = [[[0i64; 16]; 4]; 8];
        let mut e_cnt = [[[0u32; 16]; 4]; 8];
        let a1 = CCSAO_EDGE_TYPE_X[edge_type][0];
        let b1 = CCSAO_EDGE_TYPE_X[edge_type][1];
        for &((x0, x1, y0, y1), is_bot) in &lcu_units {
            let ex1 = x1.min(vis_cw);
            let ey1 = y1.min(vis_ch);
            for y_c in y0..ey1 {
                let line_idx = ccsao_line_index(y_c, lcu_h_c, is_bot);
                let yc2 = (y_c << 1) as isize;
                let y_l_off = match line_idx {
                    3 => 4isize,
                    2 => 2isize,
                    _ => 0isize,
                };
                let row_y = ((yc2 + y_l_off) as usize) * w_y;
                let row_a = ((yc2 + CCSAO_EDGE_TYPE_Y[edge_type][0][line_idx]) as usize) * w_y;
                let row_b = ((yc2 + CCSAO_EDGE_TYPE_Y[edge_type][1][line_idx]) as usize) * w_y;
                let row_c = y_c * w_c;
                for x_c in x0..ex1 {
                    let x_l = x_c << 1;
                    let pl = dbf_y[row_y + x_l];
                    let pa = dbf_y[row_a + ((x_l as isize + a1) as usize)];
                    let pb = dbf_y[row_b + ((x_l as isize + b1) as usize)];
                    let d1 = pl - pa;
                    let d2 = pl - pb;
                    let lh = ((pl as usize) * 2) >> bd;
                    let ch = ((dbf_c[row_c + x_c] as usize) * 2) >> bd;
                    let bk = (lh << 1) + ch;
                    let err = i64::from(orig_c[row_c + x_c] - rec_c[row_c + x_c]);
                    for thr_idx in 0usize..8 {
                        let thr = (thr_idx as i32 + 1) * 2;
                        let c1 = if d1 < 0 {
                            usize::from(d1 >= -thr)
                        } else if d1 < thr {
                            2
                        } else {
                            3
                        };
                        let c2 = if d2 < 0 {
                            usize::from(d2 >= -thr)
                        } else if d2 < thr {
                            2
                        } else {
                            3
                        };
                        let sub = (c1 << 2) + c2;
                        e_sum[thr_idx][bk][sub] += err;
                        e_cnt[thr_idx][bk][sub] += 1;
                    }
                }
            }
        }
        for thr_idx in 0usize..8 {
            for edge_band_idx in 0usize..4 {
                let band_num = if edge_band_idx <= 1 {
                    edge_band_idx + 1
                } else {
                    edge_band_idx - 1
                };
                let class_num = band_num * 16;
                let mut offsets = [0i8; 32];
                let mut rd_est = lambda_sse * 10.0; // pic_en + lcu_ctrl + 8b mode1 hdr
                let mut any_nz = false;
                for sub in 0usize..16 {
                    if band_num == 1 {
                        let se = e_sum[thr_idx][0][sub]
                            + e_sum[thr_idx][1][sub]
                            + e_sum[thr_idx][2][sub]
                            + e_sum[thr_idx][3][sub];
                        let cn = e_cnt[thr_idx][0][sub]
                            + e_cnt[thr_idx][1][sub]
                            + e_cnt[thr_idx][2][sub]
                            + e_cnt[thr_idx][3][sub];
                        let (off, j) = solve_esao_offset(se, cn, lambda_sse);
                        offsets[sub] = off;
                        rd_est += j;
                        if off != 0 {
                            any_nz = true;
                        }
                    } else if edge_band_idx == 1 {
                        // Luma 2-band (lh=0 -> bk 0,1; lh=1 -> bk 2,3)
                        for lh in 0usize..2 {
                            let se =
                                e_sum[thr_idx][lh << 1][sub] + e_sum[thr_idx][(lh << 1) + 1][sub];
                            let cn =
                                e_cnt[thr_idx][lh << 1][sub] + e_cnt[thr_idx][(lh << 1) + 1][sub];
                            let (off, j) = solve_esao_offset(se, cn, lambda_sse);
                            offsets[lh * 16 + sub] = off;
                            rd_est += j;
                            if off != 0 {
                                any_nz = true;
                            }
                        }
                    } else {
                        // Chroma 2-band (ch=0 -> bk 0,2; ch=1 -> bk 1,3)
                        for ch in 0usize..2 {
                            let se = e_sum[thr_idx][ch][sub] + e_sum[thr_idx][ch + 2][sub];
                            let cn = e_cnt[thr_idx][ch][sub] + e_cnt[thr_idx][ch + 2][sub];
                            let (off, j) = solve_esao_offset(se, cn, lambda_sse);
                            offsets[ch * 16 + sub] = off;
                            rd_est += j;
                            if off != 0 {
                                any_nz = true;
                            }
                        }
                    }
                }
                if any_nz && best_mode1.as_ref().is_none_or(|b| rd_est < b.est_rd) {
                    best_mode1 = Some(CcsaoCand {
                        est_rd: rd_est,
                        mode: 1,
                        cand_idx: 0,
                        luma_band_m1: 0,
                        chroma_band_m1: 0,
                        edge_type: edge_type as u8,
                        edge_band_idx: edge_band_idx as u8,
                        edge_thr_idx: thr_idx as u8,
                        class_num,
                        offsets,
                    });
                }
            }
        }
    }

    let mut top_cands: Vec<CcsaoCand> = Vec::with_capacity(2);
    if let Some(c) = best_mode0 {
        top_cands.push(c);
    }
    if let Some(c) = best_mode1 {
        top_cands.push(c);
    }
    if top_cands.is_empty() {
        return;
    }

    let mut best_gain_rd = 0.0f64;
    let mut best_cand: Option<CcsaoCand> = None;
    let mut best_lcu_ctrl = false;
    let mut best_lcu_en = vec![0u8; num_lcus];

    for cand in &top_cands {
        let mode_bits = if cand.mode == 0 { 10.0 } else { 8.0 };
        let coeff_bits: f64 = (0..cand.class_num)
            .map(|i| se_bits(i32::from(cand.offsets[i])))
            .sum();

        // Mode A: lcu_ctrl = false
        let mut sb_vec = Vec::with_capacity(num_lcus);
        let mut sa_vec = Vec::with_capacity(num_lcus);
        let mut tot_ds_all = 0i64;
        for &(unit, is_bot) in &lcu_units {
            let (sb, sa) = eval_ccsao_lcu_sse(
                &orig_c, &rec_c, dbf_y, &dbf_c, w_y, w_c, vis_cw, vis_ch, unit, is_bot, lcu_h_c,
                cand, bd,
            );
            tot_ds_all += sa - sb;
            sb_vec.push(sb);
            sa_vec.push(sa);
        }
        let rd_no_ctrl = (tot_ds_all as f64) + lambda_sse * (2.0 + mode_bits + coeff_bits);
        if rd_no_ctrl < best_gain_rd {
            best_gain_rd = rd_no_ctrl;
            best_cand = Some(cand.clone());
            best_lcu_ctrl = false;
            best_lcu_en.fill(1);
        }

        // Mode B: lcu_ctrl = true, set_num = 1 (with 1 refinement round over enabled LCUs)
        let mut mask = vec![false; num_lcus];
        let mut any_on = false;
        let mut any_off = false;
        for idx in 0..num_lcus {
            if ((sa_vec[idx] - sb_vec[idx]) as f64) + lambda_sse < 0.0 {
                mask[idx] = true;
                any_on = true;
            } else {
                any_off = true;
            }
        }
        if any_on && any_off {
            let mut ref_cand = cand.clone();
            ref_cand.offsets = solve_ccsao_offsets_masked(
                &orig_c, &rec_c, dbf_y, &dbf_c, w_y, w_c, vis_cw, vis_ch, &lcu_units, &mask,
                lcu_h_c, cand, bd, lambda_sse,
            );
            let mut tot_ds = 0i64;
            let mut en_vec = vec![0u8; num_lcus];
            for (idx, &(unit, is_bot)) in lcu_units.iter().enumerate() {
                let (sb, sa) = eval_ccsao_lcu_sse(
                    &orig_c, &rec_c, dbf_y, &dbf_c, w_y, w_c, vis_cw, vis_ch, unit, is_bot,
                    lcu_h_c, &ref_cand, bd,
                );
                if ((sa - sb) as f64) + lambda_sse < 0.0 {
                    en_vec[idx] = 1;
                    tot_ds += sa - sb;
                }
            }
            if en_vec.iter().any(|&e| e != 0) {
                let ref_bits: f64 = (0..ref_cand.class_num)
                    .map(|i| se_bits(i32::from(ref_cand.offsets[i])))
                    .sum();
                let rd_ctrl = (tot_ds as f64)
                    + lambda_sse * (4.0 + mode_bits + ref_bits + (num_lcus as f64));
                if rd_ctrl < best_gain_rd {
                    best_gain_rd = rd_ctrl;
                    best_cand = Some(ref_cand);
                    best_lcu_ctrl = true;
                    best_lcu_en = en_vec;
                }
            }
        }
    }

    if let Some(winner) = best_cand {
        ph.ccsao.pic_enable[cidx] = true;
        ph.ccsao.lcu_ctrl[cidx] = best_lcu_ctrl;
        ph.ccsao.set_num[cidx] = 1;
        ph.ccsao.mode[cidx][0] = winner.mode;
        ph.ccsao.cand_idx[cidx][0] = winner.cand_idx;
        ph.ccsao.luma_band_minus1[cidx][0] = winner.luma_band_m1;
        ph.ccsao.chroma_band_minus1[cidx][0] = winner.chroma_band_m1;
        ph.ccsao.edge_type[cidx][0] = winner.edge_type;
        ph.ccsao.edge_band_idx[cidx][0] = winner.edge_band_idx;
        ph.ccsao.edge_thr_idx[cidx][0] = winner.edge_thr_idx;
        ph.ccsao.offset[cidx][0] = winner.offsets;
        ph.ccsao.lcu_enable[cidx] = best_lcu_en;
    }
}

/// Optimize CCSAO parameters for `rec` vs `orig` (classifying from post-DBF pre-ESAO `dbf_ref`),
/// update `ph.ccsao`, and apply the winning CCSAO offsets in-place to `rec`.
pub fn ccsao_encode_picture(
    orig: &Avs3Pic,
    dbf_ref: &Avs3Pic,
    rec: &mut Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    lambda_sse: f64,
) {
    let num_lcus = sqh.pic_width_in_lcu.max(1) * sqh.pic_height_in_lcu.max(1);
    ph.ccsao = Default::default();
    for cidx in 0..2 {
        ph.ccsao.lcu_enable[cidx] = vec![0u8; num_lcus];
        ph.ccsao.lcu_set_idx[cidx] = vec![0u8; num_lcus];
    }
    if sqh.ccsao_enable_flag == 0 || rec.coded_w == 0 || rec.coded_h == 0 {
        return;
    }

    let dbf_y = snapshot_plane(
        &dbf_ref.y_buf,
        dbf_ref.stride_y,
        dbf_ref.margin_y,
        rec.coded_w,
        rec.coded_h,
    );
    let lam_cb = alf_chroma_lambda(sqh, ph, 1, lambda_sse);
    let lam_cr = alf_chroma_lambda(sqh, ph, 2, lambda_sse);
    encode_ccsao_comp(orig, &dbf_y, dbf_ref, rec, sqh, ph, 0, lam_cb);
    encode_ccsao_comp(orig, &dbf_y, dbf_ref, rec, sqh, ph, 1, lam_cr);

    ccsao_filter_picture(dbf_ref, rec, sqh, ph);
}

/* =========================================================================
 * Parallel Row-Band Deterministic Loop Filters (P2-2, Zero `unsafe`, `'static` Pool-Ready)
 * ========================================================================= */

/// Persistent-pool dispatch signature (`'static` `Arc` closure, zero `std::thread::scope`, zero `unsafe`).
pub type LfParFor<'a> =
    &'a dyn Fn(usize, std::sync::Arc<dyn Fn(usize) + Send + Sync + 'static>);

/// Run `f(i)` for every `i in 0..n` via `'static` `par_for` and return results strictly ordered `0..n`.
fn par_collect_rows<T: Send + 'static>(
    n: usize,
    par_for: LfParFor<'_>,
    f: impl Fn(usize) -> T + Send + Sync + 'static,
) -> Vec<T> {
    if n <= 1 {
        return (0..n).map(f).collect();
    }
    let slots: std::sync::Arc<Vec<std::sync::Mutex<Option<T>>>> = std::sync::Arc::new(
        (0..n).map(|_| std::sync::Mutex::new(None)).collect(),
    );
    let slots_w = std::sync::Arc::clone(&slots);
    let job: std::sync::Arc<dyn Fn(usize) + Send + Sync + 'static> =
        std::sync::Arc::new(move |i: usize| {
            let val = f(i);
            *slots_w[i].lock().expect("lf row slot poisoned") = Some(val);
        });
    par_for(n, job);
    let slots = std::sync::Arc::try_unwrap(slots)
        .unwrap_or_else(|_| panic!("lf par_for retained Arc reference after return"));
    slots
        .into_iter()
        .map(|s| {
            s.into_inner()
                .expect("lf row slot poisoned")
                .expect("lf row slot missing")
        })
        .collect()
}

/// Deterministic row-band parallel ESAO filter (`0B` identical to `esao_filter_picture`).
pub fn esao_filter_picture_par(
    rec: &mut Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    par_for: LfParFor<'_>,
) {
    use std::sync::Arc;

    if !ph.esao.pic_enable[0] && !ph.esao.pic_enable[1] && !ph.esao.pic_enable[2] {
        return;
    }

    let bd = rec.bit_depth;
    let w_y = rec.coded_w;
    let h_y = rec.coded_h;
    let lcu = sqh.lcu_size.max(32);
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);

    if ph.esao.pic_enable[0] && w_y > 0 && h_y > 0 {
        let snap = Arc::new(snapshot_plane(&rec.y_buf, rec.stride_y, rec.margin_y, w_y, h_y));
        let lcu_ctrl = ph.esao.lcu_ctrl[0];
        let set_num = if lcu_ctrl {
            usize::from(ph.esao.set_num[0].clamp(1, 2))
        } else {
            1
        };
        let mut lcu_jobs: Vec<Option<((usize, usize, usize, usize), usize, u8, usize)>> =
            Vec::with_capacity(lcu_rows * lcu_cols);
        for lr in 0..lcu_rows {
            for lc in 0..lcu_cols {
                let lcu_idx = lr * lcu_cols + lc;
                if lcu_ctrl && ph.esao.lcu_enable[0].get(lcu_idx).copied().unwrap_or(1) == 0 {
                    lcu_jobs.push(None);
                    continue;
                }
                let set_idx = if lcu_ctrl && set_num > 1 {
                    (ph.esao.lcu_set_idx[0].get(lcu_idx).copied().unwrap_or(0) as usize)
                        .min(set_num - 1)
                } else {
                    0
                };
                let param = usize::from(ph.esao.luma_param_minus1[set_idx].min(15)) + 1;
                let luma_type = ph.esao.luma_type[set_idx] & 1;
                let unit = esao_luma_unit(rec, sqh, lc, lr);
                if unit.0 >= unit.1 || unit.2 >= unit.3 {
                    lcu_jobs.push(None);
                } else {
                    lcu_jobs.push(Some((unit, param, luma_type, set_idx)));
                }
            }
        }
        let lcu_jobs = Arc::new(lcu_jobs);
        let coeffs_pair = Arc::new(ph.esao.coeff[0]);

        let row_outputs = par_collect_rows(lcu_rows, par_for, move |lr| {
            let band_y0 = (lr * lcu).min(h_y);
            let band_y1 = ((lr + 1) * lcu).min(h_y);
            let snap_y0 = band_y0.saturating_sub(1);
            let snap_y1 = (band_y1 + 1).min(h_y);
            let snap_band = &snap[snap_y0 * w_y..snap_y1 * w_y];
            let mut band_dst = vec![0 as Pel; (snap_y1 - snap_y0) * w_y];
            let mut rects: Vec<(usize, usize, usize, usize)> = Vec::new();
            for lc in 0..lcu_cols {
                let Some(((x0, x1, y0, y1), param, luma_type, set_idx)) =
                    lcu_jobs[lr * lcu_cols + lc]
                else {
                    continue;
                };
                esao_luma_filter_unit(
                    snap_band,
                    &mut band_dst,
                    w_y,
                    0,
                    w_y,
                    x0,
                    x1,
                    y0 - snap_y0,
                    y1 - snap_y0,
                    param,
                    luma_type,
                    &coeffs_pair[set_idx],
                    bd,
                );
                rects.push((x0, x1, y0, y1));
            }
            (snap_y0, band_dst, rects)
        });

        let stride_y = rec.stride_y;
        let margin_y = rec.margin_y;
        for (snap_y0, band_dst, rects) in row_outputs {
            for (x0, x1, y0, y1) in rects {
                for y in y0..y1 {
                    let src_off = (y - snap_y0) * w_y + x0;
                    let dst_off = (margin_y + y) * stride_y + margin_y + x0;
                    rec.y_buf[dst_off..dst_off + (x1 - x0)]
                        .copy_from_slice(&band_dst[src_off..src_off + (x1 - x0)]);
                }
            }
        }
        rec.y_u8_valid = false;
    }

    let w_c = w_y >> 1;
    let h_c = h_y >> 1;
    if w_c > 0 && h_c > 0 {
        let lcu_h_c = lcu >> 1;
        for comp in 1..=2 {
            if !ph.esao.pic_enable[comp] {
                continue;
            }
            let cidx = comp - 1;
            let lcu_ctrl = ph.esao.lcu_ctrl[comp];
            let set_num = if lcu_ctrl {
                usize::from(ph.esao.set_num[comp].clamp(1, 2))
            } else {
                1
            };
            let stride_c = rec.stride_c;
            let margin_c = rec.margin_c;
            let mut lcu_jobs: Vec<Option<((usize, usize, usize, usize), usize, [i8; 272])>> =
                Vec::with_capacity(lcu_rows * lcu_cols);
            for lr in 0..lcu_rows {
                for lc in 0..lcu_cols {
                    let lcu_idx = lr * lcu_cols + lc;
                    if lcu_ctrl
                        && ph.esao.lcu_enable[comp].get(lcu_idx).copied().unwrap_or(1) == 0
                    {
                        lcu_jobs.push(None);
                        continue;
                    }
                    let set_idx = if lcu_ctrl && set_num > 1 {
                        (ph.esao.lcu_set_idx[comp].get(lcu_idx).copied().unwrap_or(0) as usize)
                            .min(set_num - 1)
                    } else {
                        0
                    };
                    let param_idx = usize::from(ph.esao.chroma_param_idx[cidx][set_idx].min(95));
                    let tab_val = AVS3_ESAO_TABLE_UV[param_idx];
                    let band_mode = ph.esao.chroma_band_mode[cidx][set_idx];
                    let start_b = if band_mode {
                        usize::from(ph.esao.chroma_start_band[cidx][set_idx])
                    } else {
                        0
                    };
                    let band_n = if band_mode {
                        usize::from(ph.esao.chroma_band_num[cidx][set_idx])
                    } else {
                        tab_val
                    };
                    let coeffs = &ph.esao.coeff[comp][set_idx];
                    let cx0 = (lc * lcu) >> 1;
                    let cy0 = (lr * lcu) >> 1;
                    let cx1 = ((lc * lcu + lcu).min(w_y)) >> 1;
                    let cy1 = ((lr * lcu + lcu).min(h_y)) >> 1;
                    if cx0 >= cx1 || cy0 >= cy1 {
                        lcu_jobs.push(None);
                        continue;
                    }
                    let mut eff_coeffs = [0i8; 272];
                    if band_mode {
                        let end_b = (start_b + band_n).min(tab_val.min(272));
                        if start_b < end_b {
                            eff_coeffs[start_b..end_b].copy_from_slice(&coeffs[start_b..end_b]);
                        }
                    } else {
                        eff_coeffs = *coeffs;
                    }
                    lcu_jobs.push(Some(((cx0, cx1, cy0, cy1), tab_val, eff_coeffs)));
                }
            }
            let src_plane: &[Pel] = if comp == 1 { &rec.u_buf } else { &rec.v_buf };
            let mut row_bands: Vec<Vec<Pel>> = Vec::with_capacity(lcu_rows);
            for lr in 0..lcu_rows {
                let cy_base = (lr * lcu_h_c).min(h_c);
                let cy_end = ((lr + 1) * lcu_h_c).min(h_c);
                let mut band = vec![0 as Pel; (cy_end - cy_base) * w_c];
                for y in cy_base..cy_end {
                    let src_off = (margin_c + y) * stride_c + margin_c;
                    let dst_off = (y - cy_base) * w_c;
                    band[dst_off..dst_off + w_c]
                        .copy_from_slice(&src_plane[src_off..src_off + w_c]);
                }
                row_bands.push(band);
            }
            let row_slots: Arc<Vec<std::sync::Mutex<Option<Vec<Pel>>>>> = Arc::new(
                row_bands
                    .into_iter()
                    .map(|b| std::sync::Mutex::new(Some(b)))
                    .collect(),
            );
            let lcu_jobs = Arc::new(lcu_jobs);

            let row_outputs = par_collect_rows(lcu_rows, par_for, move |lr| {
                let cy_base = (lr * lcu_h_c).min(h_c);
                let mut band_dst = row_slots[lr]
                    .lock()
                    .expect("esao chroma band poisoned")
                    .take()
                    .expect("esao chroma band missing");
                let mut rects: Vec<(usize, usize, usize, usize)> = Vec::new();
                for lc in 0..lcu_cols {
                    let Some(((cx0, cx1, cy0, cy1), tab_val, ref eff_coeffs)) =
                        lcu_jobs[lr * lcu_cols + lc]
                    else {
                        continue;
                    };
                    esao_chroma_filter_unit(
                        &mut band_dst,
                        w_c,
                        0,
                        cx0,
                        cx1,
                        cy0 - cy_base,
                        cy1 - cy_base,
                        tab_val,
                        eff_coeffs,
                        bd,
                    );
                    rects.push((cx0, cx1, cy0, cy1));
                }
                (cy_base, band_dst, rects)
            });

            let dst_plane: &mut [Pel] = if comp == 1 {
                &mut rec.u_buf
            } else {
                &mut rec.v_buf
            };
            for (cy_base, band_dst, rects) in row_outputs {
                for (cx0, cx1, cy0, cy1) in rects {
                    for y in cy0..cy1 {
                        let src_off = (y - cy_base) * w_c + cx0;
                        let dst_off = (margin_c + y) * stride_c + margin_c + cx0;
                        dst_plane[dst_off..dst_off + (cx1 - cx0)]
                            .copy_from_slice(&band_dst[src_off..src_off + (cx1 - cx0)]);
                    }
                }
            }
        }
    }
}

fn encode_esao_luma_par(
    orig_pic: &Avs3Pic,
    rec_pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    lambda_sse: f64,
    par_for: LfParFor<'_>,
) {
    use std::sync::Arc;

    let w_y = rec_pic.coded_w;
    let h_y = rec_pic.coded_h;
    let vis_w = orig_pic.width.min(w_y);
    let vis_h = orig_pic.height.min(h_y);
    let bd = rec_pic.bit_depth;
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);
    let num_lcus = lcu_cols * lcu_rows;

    ph.esao.pic_enable[0] = false;
    ph.esao.lcu_ctrl[0] = false;
    ph.esao.set_num[0] = 1;
    ph.esao.lcu_enable[0] = vec![0u8; num_lcus];
    ph.esao.lcu_set_idx[0] = vec![0u8; num_lcus];
    if w_y == 0 || h_y == 0 || vis_w == 0 || vis_h == 0 {
        return;
    }

    let snap = Arc::new(snapshot_plane(&rec_pic.y_buf, rec_pic.stride_y, rec_pic.margin_y, w_y, h_y));
    let orig = Arc::new(snapshot_plane(&orig_pic.y_buf, orig_pic.stride_y, orig_pic.margin_y, w_y, h_y));
    let levels = 1usize << bd;

    let mut lcu_units_vec = Vec::with_capacity(num_lcus);
    for lr in 0..lcu_rows {
        for lc in 0..lcu_cols {
            lcu_units_vec.push(esao_luma_unit(rec_pic, sqh, lc, lr));
        }
    }
    let lcu_units = Arc::new(lcu_units_vec);

    let row_hists = {
        let orig_c = Arc::clone(&orig);
        let snap_c = Arc::clone(&snap);
        let units_c = Arc::clone(&lcu_units);
        par_collect_rows(lcu_rows, par_for, move |lr| {
            let mut r_sum0 = vec![0i64; levels * 17];
            let mut r_cnt0 = vec![0u32; levels * 17];
            let mut r_sum1 = vec![0i64; levels * 9];
            let mut r_cnt1 = vec![0u32; levels * 9];
            let mut r_means = vec![0.0f64; lcu_cols];
            for lc in 0..lcu_cols {
                let (x0, x1, y0, y1) = units_c[lr * lcu_cols + lc];
                let ex1 = x1.min(vis_w);
                let ey1 = y1.min(vis_h);
                let mut lcu_err_acc = 0i64;
                let mut lcu_px = 0usize;
                for y in y0..ey1 {
                    let row = y * w_y;
                    for x in x0..ex1 {
                        let p = snap_c[row + x];
                        let err = i64::from(orig_c[row + x] - p);
                        let (c1_0, c1_1) = esao_luma_c1_pair(&snap_c, w_y, x, y);
                        let pu = p as usize;
                        let idx0 = pu * 17 + c1_0;
                        r_sum0[idx0] += err;
                        r_cnt0[idx0] += 1;
                        let idx1 = pu * 9 + c1_1;
                        r_sum1[idx1] += err;
                        r_cnt1[idx1] += 1;
                        lcu_err_acc += err;
                        lcu_px += 1;
                    }
                }
                if lcu_px > 0 {
                    r_means[lc] = (lcu_err_acc as f64) / (lcu_px as f64);
                }
            }
            (r_sum0, r_cnt0, r_sum1, r_cnt1, r_means)
        })
    };

    let mut sum0 = vec![0i64; levels * 17];
    let mut cnt0 = vec![0u32; levels * 17];
    let mut sum1 = vec![0i64; levels * 9];
    let mut cnt1 = vec![0u32; levels * 9];
    let mut lcu_mean_err = vec![0.0f64; num_lcus];
    for (lr, (rs0, rc0, rs1, rc1, rm)) in row_hists.into_iter().enumerate() {
        for i in 0..sum0.len() {
            sum0[i] += rs0[i];
            cnt0[i] += rc0[i];
        }
        for i in 0..sum1.len() {
            sum1[i] += rs1[i];
            cnt1[i] += rc1[i];
        }
        lcu_mean_err[lr * lcu_cols..(lr + 1) * lcu_cols].copy_from_slice(&rm);
    }

    let mut cands: Vec<(f64, u8, usize, [i8; 272])> = Vec::with_capacity(32);
    for luma_type in 0u8..=1 {
        let classes = if luma_type != 0 { 9usize } else { 17usize };
        for param in 1usize..=16 {
            let num_coeff = classes * param;
            let mut b_sum = [0i64; 272];
            let mut b_cnt = [0u32; 272];
            for p in 0..levels {
                let band = (p * param) >> bd;
                let base_dst = band * classes;
                let base_src = p * classes;
                if luma_type == 0 {
                    for c1 in 0..17 {
                        b_sum[base_dst + c1] += sum0[base_src + c1];
                        b_cnt[base_dst + c1] += cnt0[base_src + c1];
                    }
                } else {
                    for c1 in 0..9 {
                        b_sum[base_dst + c1] += sum1[base_src + c1];
                        b_cnt[base_dst + c1] += cnt1[base_src + c1];
                    }
                }
            }
            let mut coeffs = [0i8; 272];
            let mut rd_est = lambda_sse * 7.0;
            let mut any_nz = false;
            for c in 0..num_coeff {
                let (off, j) = solve_esao_offset(b_sum[c], b_cnt[c], lambda_sse);
                coeffs[c] = off;
                rd_est += j;
                if off != 0 {
                    any_nz = true;
                }
            }
            if any_nz {
                cands.push((rd_est, luma_type, param, coeffs));
            }
        }
    }

    if cands.is_empty() {
        return;
    }
    cands.sort_by(|a, b| a.0.total_cmp(&b.0));

    let eval_all_rows = |param: usize, luma_type: u8, coeffs: [i8; 272]| -> Vec<(i64, i64)> {
        let orig_c = Arc::clone(&orig);
        let snap_c = Arc::clone(&snap);
        let units_c = Arc::clone(&lcu_units);
        let rows = par_collect_rows(lcu_rows, par_for, move |lr| {
            let mut v = Vec::with_capacity(lcu_cols);
            for lc in 0..lcu_cols {
                let (x0, x1, y0, y1) = units_c[lr * lcu_cols + lc];
                v.push(eval_esao_luma_lcu_sse(
                    &orig_c, &snap_c, w_y, vis_w, vis_h, x0, x1, y0, y1, param, luma_type,
                    &coeffs, bd,
                ));
            }
            v
        });
        rows.into_iter().flatten().collect()
    };

    let mut best_gain_rd = 0.0f64;
    let mut best_param_m1 = 0u8;
    let mut best_luma_type = 0u8;
    let mut best_lcu_ctrl = false;
    let mut best_set_num = 1u8;
    let mut best_coeffs = [[0i8; 272]; 2];
    let mut best_lcu_en = vec![0u8; num_lcus];
    let mut best_lcu_set = vec![0u8; num_lcus];
    let mut best_luma_type2 = 0u8;
    let mut best_param_m1_2 = 0u8;

    let top_n = cands.len().min(2);
    for &(_, luma_type, param, init_coeffs) in &cands[..top_n] {
        let classes = if luma_type != 0 { 9usize } else { 17usize };
        let num_coeff = classes * param;
        let hdr_bits_1set: f64 = 5.0
            + (0..num_coeff)
                .map(|c| se_bits(i32::from(init_coeffs[c])))
                .sum::<f64>();

        let pairs = eval_all_rows(param, luma_type, init_coeffs);
        let mut tot_delta_sse_all = 0i64;
        for &(sb, sa) in &pairs {
            tot_delta_sse_all += sa - sb;
        }
        let rd_no_ctrl = (tot_delta_sse_all as f64) + lambda_sse * (2.0 + hdr_bits_1set);
        if rd_no_ctrl < best_gain_rd {
            best_gain_rd = rd_no_ctrl;
            best_param_m1 = (param - 1) as u8;
            best_luma_type = luma_type;
            best_lcu_ctrl = false;
            best_set_num = 1;
            best_coeffs[0] = init_coeffs;
            best_lcu_en.fill(1);
            best_lcu_set.fill(0);
        }

        let mask: Vec<bool> = pairs
            .iter()
            .map(|&(sb, sa)| ((sa - sb) as f64) + lambda_sse < 0.0)
            .collect();
        if mask.iter().any(|&m| m) && mask.iter().any(|&m| !m) {
            let ref_coeffs = solve_esao_luma_set_from_lcus(
                &orig, &snap, w_y, vis_w, vis_h, &lcu_units, &mask, param, luma_type, bd,
                lambda_sse,
            );
            let ref_pairs = eval_all_rows(param, luma_type, ref_coeffs);
            let mut tot_ds = 0i64;
            let mut en_vec = vec![0u8; num_lcus];
            for (idx, &(sb, sa)) in ref_pairs.iter().enumerate() {
                if ((sa - sb) as f64) + lambda_sse < 0.0 {
                    en_vec[idx] = 1;
                    tot_ds += sa - sb;
                }
            }
            if en_vec.iter().any(|&e| e != 0) {
                let bits_ref: f64 = 3.0
                    + 5.0
                    + (0..num_coeff)
                        .map(|c| se_bits(i32::from(ref_coeffs[c])))
                        .sum::<f64>()
                    + (num_lcus as f64);
                let rd_ctrl1 = (tot_ds as f64) + lambda_sse * bits_ref;
                if rd_ctrl1 < best_gain_rd {
                    best_gain_rd = rd_ctrl1;
                    best_param_m1 = (param - 1) as u8;
                    best_luma_type = luma_type;
                    best_lcu_ctrl = true;
                    best_set_num = 1;
                    best_coeffs[0] = ref_coeffs;
                    best_lcu_en = en_vec;
                    best_lcu_set.fill(0);
                }
            }
        }
    }

    if num_lcus >= 4 {
        let &(_, luma_type, param, _) = &cands[0];
        let mut sorted_means = lcu_mean_err.clone();
        sorted_means.sort_by(|a, b| a.total_cmp(b));
        let med = sorted_means[num_lcus / 2];
        let mut m0 = vec![false; num_lcus];
        let mut m1 = vec![false; num_lcus];
        for (idx, &m) in lcu_mean_err.iter().enumerate() {
            if m < med {
                m0[idx] = true;
            } else {
                m1[idx] = true;
            }
        }
        if m0.iter().any(|&v| v) && m1.iter().any(|&v| v) {
            let mut c0 = solve_esao_luma_set_from_lcus(
                &orig, &snap, w_y, vis_w, vis_h, &lcu_units, &m0, param, luma_type, bd,
                lambda_sse,
            );
            let mut c1 = solve_esao_luma_set_from_lcus(
                &orig, &snap, w_y, vis_w, vis_h, &lcu_units, &m1, param, luma_type, bd,
                lambda_sse,
            );
            let p0 = eval_all_rows(param, luma_type, c0);
            let p1 = eval_all_rows(param, luma_type, c1);
            m0.fill(false);
            m1.fill(false);
            for idx in 0..num_lcus {
                let (sb, sa0) = p0[idx];
                let (_, sa1) = p1[idx];
                if sa0 <= sa1 && ((sa0 - sb) as f64) + 2.0 * lambda_sse < 0.0 {
                    m0[idx] = true;
                } else if ((sa1 - sb) as f64) + 2.0 * lambda_sse < 0.0 {
                    m1[idx] = true;
                }
            }
            if m0.iter().any(|&v| v) && m1.iter().any(|&v| v) {
                c0 = solve_esao_luma_set_from_lcus(
                    &orig, &snap, w_y, vis_w, vis_h, &lcu_units, &m0, param, luma_type, bd,
                    lambda_sse,
                );
                c1 = solve_esao_luma_set_from_lcus(
                    &orig, &snap, w_y, vis_w, vis_h, &lcu_units, &m1, param, luma_type, bd,
                    lambda_sse,
                );
                let q0 = eval_all_rows(param, luma_type, c0);
                let q1 = eval_all_rows(param, luma_type, c1);
                let classes = if luma_type != 0 { 9usize } else { 17usize };
                let num_coeff = classes * param;
                let mut tot_ds = 0i64;
                let mut en_cnt = 0usize;
                let mut en_vec = vec![0u8; num_lcus];
                let mut set_vec = vec![0u8; num_lcus];
                for idx in 0..num_lcus {
                    let (sb, sa0) = q0[idx];
                    let (_, sa1) = q1[idx];
                    let (best_sa, s_id) = if sa0 <= sa1 { (sa0, 0u8) } else { (sa1, 1u8) };
                    let ds = best_sa - sb;
                    if (ds as f64) + 2.0 * lambda_sse < 0.0 {
                        en_vec[idx] = 1;
                        set_vec[idx] = s_id;
                        tot_ds += ds;
                        en_cnt += 1;
                    }
                }
                if en_cnt > 0 {
                    let hdr_bits: f64 = 3.0
                        + 10.0
                        + (0..num_coeff)
                            .map(|c| se_bits(i32::from(c0[c])) + se_bits(i32::from(c1[c])))
                            .sum::<f64>()
                        + (num_lcus as f64)
                        + (en_cnt as f64);
                    let rd_ctrl2 = (tot_ds as f64) + lambda_sse * hdr_bits;
                    if rd_ctrl2 < best_gain_rd {
                        best_gain_rd = rd_ctrl2;
                        best_param_m1 = (param - 1) as u8;
                        best_luma_type = luma_type;
                        best_param_m1_2 = (param - 1) as u8;
                        best_luma_type2 = luma_type;
                        best_lcu_ctrl = true;
                        best_set_num = 2;
                        best_coeffs[0] = c0;
                        best_coeffs[1] = c1;
                        best_lcu_en = en_vec;
                        best_lcu_set = set_vec;
                    }
                }
            }
        }
    }

    if best_gain_rd < 0.0 {
        ph.esao.pic_enable[0] = true;
        ph.esao.lcu_ctrl[0] = best_lcu_ctrl;
        ph.esao.set_num[0] = best_set_num;
        ph.esao.luma_param_minus1[0] = best_param_m1;
        ph.esao.luma_type[0] = best_luma_type;
        if best_set_num > 1 {
            ph.esao.luma_param_minus1[1] = best_param_m1_2;
            ph.esao.luma_type[1] = best_luma_type2;
        }
        ph.esao.coeff[0] = best_coeffs;
        ph.esao.lcu_enable[0] = best_lcu_en;
        ph.esao.lcu_set_idx[0] = best_lcu_set;
    }
}

fn encode_esao_chroma_comp_par(
    orig_pic: &Avs3Pic,
    rec_pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    comp: usize,
    lambda_sse: f64,
    par_for: LfParFor<'_>,
) {
    use std::sync::Arc;

    let cidx = comp - 1;
    let w_y = rec_pic.coded_w;
    let h_y = rec_pic.coded_h;
    let w_c = w_y >> 1;
    let h_c = h_y >> 1;
    let vis_cw = (orig_pic.width >> 1).min(w_c);
    let vis_ch = (orig_pic.height >> 1).min(h_c);
    let bd = rec_pic.bit_depth;
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);
    let num_lcus = lcu_cols * lcu_rows;

    ph.esao.pic_enable[comp] = false;
    ph.esao.lcu_ctrl[comp] = false;
    ph.esao.set_num[comp] = 1;
    ph.esao.lcu_enable[comp] = vec![0u8; num_lcus];
    ph.esao.lcu_set_idx[comp] = vec![0u8; num_lcus];
    if w_c == 0 || h_c == 0 || vis_cw == 0 || vis_ch == 0 {
        return;
    }

    let (orig_buf, rec_buf) = if comp == 1 {
        (&orig_pic.u_buf, &rec_pic.u_buf)
    } else {
        (&orig_pic.v_buf, &rec_pic.v_buf)
    };
    let orig = Arc::new(snapshot_plane(orig_buf, orig_pic.stride_c, orig_pic.margin_c, w_c, h_c));
    let rec = Arc::new(snapshot_plane(rec_buf, rec_pic.stride_c, rec_pic.margin_c, w_c, h_c));

    let levels = 1usize << bd;
    let mut sum_err = vec![0i64; levels];
    let mut cnt = vec![0u32; levels];
    for y in 0..vis_ch {
        let row = y * w_c;
        for x in 0..vis_cw {
            let p = rec[row + x];
            let pu = p as usize;
            sum_err[pu] += i64::from(orig[row + x] - p);
            cnt[pu] += 1;
        }
    }

    let mut lcu_units_vec = Vec::with_capacity(num_lcus);
    for lr in 0..lcu_rows {
        for lc in 0..lcu_cols {
            lcu_units_vec.push(esao_chroma_unit(rec_pic, sqh, lc, lr));
        }
    }
    let lcu_units = Arc::new(lcu_units_vec);

    let mut cands: Vec<(f64, usize, bool, usize, usize, [i8; 272])> = Vec::new();
    for (param_idx, &tab_val) in AVS3_ESAO_TABLE_UV.iter().enumerate() {
        let mut b_sum = [0i64; 272];
        let mut b_cnt = [0u32; 272];
        for p in 0..levels {
            let c = (p * tab_val) >> bd;
            b_sum[c] += sum_err[p];
            b_cnt[c] += cnt[p];
        }
        let mut coeffs = [0i8; 272];
        let mut d_sum = 0.0f64;
        let mut first_nz = None;
        let mut last_nz = 0usize;
        for c in 0..tab_val {
            let (off, _) = solve_esao_offset(b_sum[c], b_cnt[c], lambda_sse);
            coeffs[c] = off;
            if off != 0 {
                if first_nz.is_none() {
                    first_nz = Some(c);
                }
                last_nz = c;
                let n = f64::from(b_cnt[c]);
                let o = i32::from(off);
                d_sum += (n * f64::from(o * o)) - 2.0 * f64::from(o) * (b_sum[c] as f64);
            }
        }
        let Some(sb) = first_nz else {
            continue;
        };
        let bn = last_nz - sb + 1;
        let full_bits: f64 = (0..tab_val).map(|c| se_bits(i32::from(coeffs[c]))).sum();
        let band_bits: f64 = ue_bits(sb as u32)
            + ue_bits(bn as u32)
            + (sb..(sb + bn)).map(|c| se_bits(i32::from(coeffs[c]))).sum::<f64>();
        let (use_band, start_b, band_n, coeff_bits) = if band_bits < full_bits {
            (true, sb, bn, band_bits)
        } else {
            (false, 0, tab_val, full_bits)
        };
        let rd_est = d_sum + lambda_sse * (10.0 + coeff_bits);
        cands.push((rd_est, param_idx, use_band, start_b, band_n, coeffs));
    }

    if cands.is_empty() {
        return;
    }
    cands.sort_by(|a, b| a.0.total_cmp(&b.0));

    let eval_all_rows =
        |tab_val: usize, band_mode: bool, start_b: usize, band_n: usize, coeffs: [i8; 272]| {
            let orig_c = Arc::clone(&orig);
            let rec_c = Arc::clone(&rec);
            let units_c = Arc::clone(&lcu_units);
            let rows = par_collect_rows(lcu_rows, par_for, move |lr| {
                let mut v = Vec::with_capacity(lcu_cols);
                for lc in 0..lcu_cols {
                    let (cx0, cx1, cy0, cy1) = units_c[lr * lcu_cols + lc];
                    v.push(eval_esao_chroma_lcu_sse(
                        &orig_c, &rec_c, w_c, vis_cw, vis_ch, cx0, cx1, cy0, cy1, tab_val,
                        band_mode, start_b, band_n, &coeffs, bd,
                    ));
                }
                v
            });
            rows.into_iter().flatten().collect::<Vec<(i64, i64)>>()
        };

    let mut best_gain_rd = 0.0f64;
    let mut best_idx = 0u8;
    let mut best_band_mode = false;
    let mut best_start_b = 0u16;
    let mut best_band_n = 0u16;
    let mut best_lcu_ctrl = false;
    let mut best_coeffs = [0i8; 272];
    let mut best_lcu_en = vec![0u8; num_lcus];

    for &(_, param_idx, band_mode, start_b, band_n, init_coeffs) in &cands[..cands.len().min(2)]
    {
        let tab_val = AVS3_ESAO_TABLE_UV[param_idx];
        let coeff_bits: f64 = if band_mode {
            ue_bits(start_b as u32)
                + ue_bits(band_n as u32)
                + (start_b..(start_b + band_n))
                    .map(|c| se_bits(i32::from(init_coeffs[c])))
                    .sum::<f64>()
        } else {
            (0..tab_val)
                .map(|c| se_bits(i32::from(init_coeffs[c])))
                .sum()
        };
        let pairs = eval_all_rows(tab_val, band_mode, start_b, band_n, init_coeffs);
        let mut tot_ds_all = 0i64;
        for &(sb, sa) in &pairs {
            tot_ds_all += sa - sb;
        }
        let rd_no_ctrl = (tot_ds_all as f64) + lambda_sse * (10.0 + coeff_bits);
        if rd_no_ctrl < best_gain_rd {
            best_gain_rd = rd_no_ctrl;
            best_idx = param_idx as u8;
            best_band_mode = band_mode;
            best_start_b = start_b as u16;
            best_band_n = band_n as u16;
            best_lcu_ctrl = false;
            best_coeffs = init_coeffs;
            best_lcu_en.fill(1);
        }

        let mask: Vec<bool> = pairs
            .iter()
            .map(|&(sb, sa)| ((sa - sb) as f64) + lambda_sse < 0.0)
            .collect();
        if mask.iter().any(|&m| m) && mask.iter().any(|&m| !m) {
            let mut b_sum = [0i64; 272];
            let mut b_cnt = [0u32; 272];
            for (idx, &(cx0, cx1, cy0, cy1)) in lcu_units.iter().enumerate() {
                if !mask[idx] {
                    continue;
                }
                let ex1 = cx1.min(vis_cw);
                let ey1 = cy1.min(vis_ch);
                for y in cy0..ey1 {
                    let row = y * w_c;
                    for x in cx0..ex1 {
                        let p = rec[row + x];
                        let c = ((p as usize) * tab_val) >> bd;
                        b_sum[c] += i64::from(orig[row + x] - p);
                        b_cnt[c] += 1;
                    }
                }
            }
            let mut ref_coeffs = [0i8; 272];
            let mut first_nz = None;
            let mut last_nz = 0usize;
            for c in 0..tab_val {
                let (off, _) = solve_esao_offset(b_sum[c], b_cnt[c], lambda_sse);
                ref_coeffs[c] = off;
                if off != 0 {
                    if first_nz.is_none() {
                        first_nz = Some(c);
                    }
                    last_nz = c;
                }
            }
            if let Some(sb_nz) = first_nz {
                let bn_nz = last_nz - sb_nz + 1;
                let full_b: f64 = (0..tab_val).map(|c| se_bits(i32::from(ref_coeffs[c]))).sum();
                let band_b: f64 = ue_bits(sb_nz as u32)
                    + ue_bits(bn_nz as u32)
                    + (sb_nz..(sb_nz + bn_nz))
                        .map(|c| se_bits(i32::from(ref_coeffs[c])))
                        .sum::<f64>();
                let (ubm, usb, ubn, ucb) = if band_b < full_b {
                    (true, sb_nz, bn_nz, band_b)
                } else {
                    (false, 0, tab_val, full_b)
                };
                if ubm {
                    for c in 0..tab_val {
                        if c < usb || c >= usb + ubn {
                            ref_coeffs[c] = 0;
                        }
                    }
                }
                let ref_pairs = eval_all_rows(tab_val, ubm, usb, ubn, ref_coeffs);
                let mut tot_ds = 0i64;
                let mut en_vec = vec![0u8; num_lcus];
                for (idx, &(sb, sa)) in ref_pairs.iter().enumerate() {
                    if ((sa - sb) as f64) + lambda_sse < 0.0 {
                        en_vec[idx] = 1;
                        tot_ds += sa - sb;
                    }
                }
                if en_vec.iter().any(|&e| e != 0) {
                    let rd_ctrl =
                        (tot_ds as f64) + lambda_sse * (11.0 + ucb + (num_lcus as f64));
                    if rd_ctrl < best_gain_rd {
                        best_gain_rd = rd_ctrl;
                        best_idx = param_idx as u8;
                        best_band_mode = ubm;
                        best_start_b = usb as u16;
                        best_band_n = ubn as u16;
                        best_lcu_ctrl = true;
                        best_coeffs = ref_coeffs;
                        best_lcu_en = en_vec;
                    }
                }
            }
        }
    }

    if best_gain_rd < 0.0 {
        ph.esao.pic_enable[comp] = true;
        ph.esao.lcu_ctrl[comp] = best_lcu_ctrl;
        ph.esao.set_num[comp] = 1;
        ph.esao.chroma_param_idx[cidx][0] = best_idx;
        ph.esao.chroma_band_mode[cidx][0] = best_band_mode;
        ph.esao.chroma_start_band[cidx][0] = best_start_b;
        ph.esao.chroma_band_num[cidx][0] = best_band_n;
        ph.esao.coeff[comp][0] = best_coeffs;
        ph.esao.lcu_enable[comp] = best_lcu_en;
    }
}

/// Deterministic row-band parallel ESAO RD optimization + filtering (`0B` identical to `esao_encode_picture`).
pub fn esao_encode_picture_par(
    orig: &Avs3Pic,
    rec: &mut Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    lambda_sse: f64,
    par_for: LfParFor<'_>,
) {
    let num_lcus = sqh.pic_width_in_lcu.max(1) * sqh.pic_height_in_lcu.max(1);
    ph.esao = Default::default();
    for c in 0..3 {
        ph.esao.lcu_enable[c] = vec![0u8; num_lcus];
        ph.esao.lcu_set_idx[c] = vec![0u8; num_lcus];
    }
    if sqh.esao_enable_flag == 0 {
        return;
    }

    encode_esao_luma_par(orig, rec, sqh, ph, lambda_sse, par_for);
    let lam_cb = alf_chroma_lambda(sqh, ph, 1, lambda_sse);
    let lam_cr = alf_chroma_lambda(sqh, ph, 2, lambda_sse);
    encode_esao_chroma_comp_par(orig, rec, sqh, ph, 1, lam_cb, par_for);
    encode_esao_chroma_comp_par(orig, rec, sqh, ph, 2, lam_cr, par_for);

    esao_filter_picture_par(rec, sqh, ph, par_for);
}

/// Deterministic row-band parallel ALF/EALF filter (`0B` identical to `alf_filter_picture`).
pub fn alf_filter_picture_par(
    rec: &mut Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    par_for: LfParFor<'_>,
) {
    use std::sync::Arc;

    let en0 = ph.alf.pic_enable[0] || ph.picture_alf_enable_flag[0] != 0;
    let en1 = ph.alf.pic_enable[1] || ph.picture_alf_enable_flag[1] != 0;
    let en2 = ph.alf.pic_enable[2] || ph.picture_alf_enable_flag[2] != 0;
    if !en0 && !en1 && !en2 {
        return;
    }

    let is_ealf = ph.alf.is_ealf || sqh.ealf_enable_flag != 0;
    let max_pel = (1i32 << rec.bit_depth) - 1;
    let w_y = rec.coded_w;
    let h_y = rec.coded_h;
    let lcu = sqh.lcu_size.max(32);
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);

    if en0 && w_y > 0 && h_y > 0 {
        let snap = Arc::new(snapshot_plane(&rec.y_buf, rec.stride_y, rec.margin_y, w_y, h_y));
        let max_filters = if is_ealf { 64usize } else { 16usize };
        let f_num = ph.alf.luma_filter_num.clamp(1, max_filters);
        let idx_tab = alf_coeff_index_tab(is_ealf, f_num, &ph.alf.region_distance);

        type AlfJob = ((usize, usize, usize, usize), (usize, usize, usize, usize), usize, u32);
        let mut jobs: Vec<Option<AlfJob>> = Vec::with_capacity(lcu_rows * lcu_cols);
        for lr in 0..lcu_rows {
            for lc in 0..lcu_cols {
                let lcu_idx = lr * lcu_cols + lc;
                if ph.alf.lcu_enable[0].get(lcu_idx).copied().unwrap_or(1) == 0 {
                    jobs.push(None);
                    continue;
                }
                let (unit, dom) = alf_unit(rec, sqh, lc, lr, false);
                if unit.0 >= unit.1 || unit.2 >= unit.3 {
                    jobs.push(None);
                    continue;
                }
                let reg_id = alf_luma_region_id(sqh, rec, is_ealf, ph.alf.region_order_index, lc, lr);
                let filt_idx = idx_tab[reg_id].min(f_num - 1);
                let shift = if is_ealf {
                    (6 + i32::from(ph.alf.luma_shift_minus6[filt_idx].clamp(-1, 1))) as u32
                } else {
                    6
                };
                jobs.push(Some((unit, dom, filt_idx, shift)));
            }
        }
        let jobs = Arc::new(jobs);
        let luma_coeff = Arc::new(ph.alf.luma_coeff);

        let row_outputs = par_collect_rows(lcu_rows, par_for, move |lr| {
            let band_y0 = (lr * lcu).min(h_y);
            let band_y1 = ((lr + 1) * lcu).min(h_y);
            // ALF luma units shift up by 4 rows (Section 9.12.3) plus 3-tap filter radius
            let snap_y0 = band_y0.saturating_sub(7);
            let snap_y1 = (band_y1 + 3).min(h_y);
            let snap_h = snap_y1 - snap_y0;
            let snap_band = &snap[snap_y0 * w_y..snap_y1 * w_y];
            let mut band_dst = vec![0 as Pel; snap_h * w_y];
            let mut rects: Vec<(usize, usize, usize, usize)> = Vec::new();
            for lc in 0..lcu_cols {
                let Some((unit, dom, filt_idx, shift)) = jobs[lr * lcu_cols + lc] else {
                    continue;
                };
                let unit_rel = (unit.0, unit.1, unit.2 - snap_y0, unit.3 - snap_y0);
                let dom_rel = (
                    dom.0,
                    dom.1,
                    dom.2.saturating_sub(snap_y0),
                    dom.3.saturating_sub(snap_y0).min(snap_h),
                );
                filter_alf_unit_plane(
                    snap_band,
                    &mut band_dst,
                    w_y,
                    0,
                    w_y,
                    unit_rel,
                    dom_rel,
                    &luma_coeff[filt_idx],
                    is_ealf,
                    shift,
                    max_pel,
                );
                rects.push(unit);
            }
            (snap_y0, band_dst, rects)
        });

        let stride_y = rec.stride_y;
        let margin_y = rec.margin_y;
        for (snap_y0, band_dst, rects) in row_outputs {
            for (u_x0, u_x1, u_y0, u_y1) in rects {
                for y in u_y0..u_y1 {
                    let src_off = (y - snap_y0) * w_y + u_x0;
                    let dst_off = (margin_y + y) * stride_y + margin_y + u_x0;
                    rec.y_buf[dst_off..dst_off + (u_x1 - u_x0)]
                        .copy_from_slice(&band_dst[src_off..src_off + (u_x1 - u_x0)]);
                }
            }
        }
        rec.y_u8_valid = false;
    }

    let w_c = w_y >> 1;
    let h_c = h_y >> 1;
    if w_c > 0 && h_c > 0 {
        let lcu_h_c = lcu >> 1;
        for (comp, enabled) in [(1usize, en1), (2usize, en2)] {
            if !enabled {
                continue;
            }
            let cidx = comp - 1;
            let shift = if is_ealf {
                (6 + i32::from(ph.alf.chroma_shift_minus6[cidx].clamp(-1, 1))) as u32
            } else {
                6
            };
            let coeffs = ph.alf.chroma_coeff[cidx];
            let snap = Arc::new(if comp == 1 {
                snapshot_plane(&rec.u_buf, rec.stride_c, rec.margin_c, w_c, h_c)
            } else {
                snapshot_plane(&rec.v_buf, rec.stride_c, rec.margin_c, w_c, h_c)
            });

            type AlfCJob = ((usize, usize, usize, usize), (usize, usize, usize, usize));
            let mut jobs: Vec<Option<AlfCJob>> = Vec::with_capacity(lcu_rows * lcu_cols);
            for lr in 0..lcu_rows {
                for lc in 0..lcu_cols {
                    let lcu_idx = lr * lcu_cols + lc;
                    if ph.alf.lcu_enable[comp].get(lcu_idx).copied().unwrap_or(1) == 0 {
                        jobs.push(None);
                        continue;
                    }
                    let (unit, dom) = alf_unit(rec, sqh, lc, lr, true);
                    if unit.0 >= unit.1 || unit.2 >= unit.3 {
                        jobs.push(None);
                    } else {
                        jobs.push(Some((unit, dom)));
                    }
                }
            }
            let jobs = Arc::new(jobs);

            let row_outputs = par_collect_rows(lcu_rows, par_for, move |lr| {
                let band_y0 = (lr * lcu_h_c).min(h_c);
                let band_y1 = ((lr + 1) * lcu_h_c).min(h_c);
                // ALF chroma units shift up by 2 rows (Section 9.12.3) plus 3-tap filter radius
                let snap_y0 = band_y0.saturating_sub(5);
                let snap_y1 = (band_y1 + 3).min(h_c);
                let snap_h = snap_y1 - snap_y0;
                let snap_band = &snap[snap_y0 * w_c..snap_y1 * w_c];
                let mut band_dst = vec![0 as Pel; snap_h * w_c];
                let mut rects: Vec<(usize, usize, usize, usize)> = Vec::new();
                for lc in 0..lcu_cols {
                    let Some((unit, dom)) = jobs[lr * lcu_cols + lc] else {
                        continue;
                    };
                    let unit_rel = (unit.0, unit.1, unit.2 - snap_y0, unit.3 - snap_y0);
                    let dom_rel = (
                        dom.0,
                        dom.1,
                        dom.2.saturating_sub(snap_y0),
                        dom.3.saturating_sub(snap_y0).min(snap_h),
                    );
                    filter_alf_unit_plane(
                        snap_band,
                        &mut band_dst,
                        w_c,
                        0,
                        w_c,
                        unit_rel,
                        dom_rel,
                        &coeffs,
                        is_ealf,
                        shift,
                        max_pel,
                    );
                    rects.push(unit);
                }
                (snap_y0, band_dst, rects)
            });

            let stride_c = rec.stride_c;
            let margin_c = rec.margin_c;
            let dst_plane: &mut [Pel] = if comp == 1 {
                &mut rec.u_buf
            } else {
                &mut rec.v_buf
            };
            for (snap_y0, band_dst, rects) in row_outputs {
                for (u_x0, u_x1, u_y0, u_y1) in rects {
                    for y in u_y0..u_y1 {
                        let src_off = (y - snap_y0) * w_c + u_x0;
                        let dst_off = (margin_c + y) * stride_c + margin_c + u_x0;
                        dst_plane[dst_off..dst_off + (u_x1 - u_x0)]
                            .copy_from_slice(&band_dst[src_off..src_off + (u_x1 - u_x0)]);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_alf_luma_par(
    orig_pic: &Avs3Pic,
    rec_pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    is_ealf: bool,
    lambda_sse: f64,
    par_for: LfParFor<'_>,
    history: Option<&AlfHistoryView>,
) {
    use std::sync::Arc;

    let w_y = rec_pic.coded_w;
    let h_y = rec_pic.coded_h;
    let vis_w = orig_pic.width.min(w_y);
    let vis_h = orig_pic.height.min(h_y);
    let max_pel = (1i32 << rec_pic.bit_depth) - 1;
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);
    let num_lcus = lcu_cols * lcu_rows;

    ph.alf.pic_enable[0] = false;
    ph.picture_alf_enable_flag[0] = 0;
    ph.alf.lcu_enable[0] = vec![0u8; num_lcus];
    if w_y == 0 || h_y == 0 || vis_w == 0 || vis_h == 0 {
        return;
    }

    let snap = Arc::new(snapshot_plane(&rec_pic.y_buf, rec_pic.stride_y, rec_pic.margin_y, w_y, h_y));
    let orig = Arc::new(snapshot_plane(&orig_pic.y_buf, orig_pic.stride_y, orig_pic.margin_y, w_y, h_y));

    let mut lcu_units_vec = Vec::with_capacity(num_lcus);
    let mut lcu_doms_vec = Vec::with_capacity(num_lcus);
    for lr in 0..lcu_rows {
        for lc in 0..lcu_cols {
            let (unit, dom) = alf_unit(rec_pic, sqh, lc, lr, false);
            lcu_units_vec.push(unit);
            lcu_doms_vec.push(dom);
        }
    }
    let lcu_units = Arc::new(lcu_units_vec);
    let lcu_doms = Arc::new(lcu_doms_vec);

    let row_stats = {
        let orig_c = Arc::clone(&orig);
        let snap_c = Arc::clone(&snap);
        let units_c = Arc::clone(&lcu_units);
        let doms_c = Arc::clone(&lcu_doms);
        par_collect_rows(lcu_rows, par_for, move |lr| {
            let mut v = Vec::with_capacity(lcu_cols);
            for lc in 0..lcu_cols {
                let idx = lr * lcu_cols + lc;
                v.push(collect_alf_lcu_stats(
                    &orig_c,
                    &snap_c,
                    w_y,
                    vis_w,
                    vis_h,
                    units_c[idx],
                    doms_c[idx],
                    is_ealf,
                ));
            }
            v
        })
    };
    let lcu_stats: Vec<AlfStats> = row_stats.into_iter().flatten().collect();

    let max_filters = if is_ealf { 64usize } else { 16usize };
    let taps = if is_ealf { 14usize } else { 8usize };

    let eval_plan_exact = |p: &AlfLumaPlan| -> (Vec<u8>, Vec<i64>, f64) {
        let idx_tab = alf_coeff_index_tab(is_ealf, p.f_num, &p.region_distance);
        let mut lcu_fi_shift = Vec::with_capacity(num_lcus);
        for lr in 0..lcu_rows {
            for lc in 0..lcu_cols {
                let reg_id = alf_luma_region_id(sqh, rec_pic, is_ealf, p.order, lc, lr);
                let fi = idx_tab[reg_id].min(p.f_num - 1);
                let shift = if is_ealf {
                    (6 + i32::from(p.luma_shift_minus6[fi])) as u32
                } else {
                    6
                };
                lcu_fi_shift.push((fi, shift));
            }
        }
        let lcu_fi_shift = Arc::new(lcu_fi_shift);
        let luma_coeff = Arc::new(p.luma_coeff);
        let orig_c = Arc::clone(&orig);
        let snap_c = Arc::clone(&snap);
        let units_c = Arc::clone(&lcu_units);
        let doms_c = Arc::clone(&lcu_doms);
        let rows = par_collect_rows(lcu_rows, par_for, move |lr| {
            let mut v = Vec::with_capacity(lcu_cols);
            for lc in 0..lcu_cols {
                let lcu_idx = lr * lcu_cols + lc;
                let (fi, shift) = lcu_fi_shift[lcu_idx];
                v.push(eval_alf_lcu_sse(
                    &orig_c,
                    &snap_c,
                    w_y,
                    vis_w,
                    vis_h,
                    units_c[lcu_idx],
                    doms_c[lcu_idx],
                    &luma_coeff[fi],
                    is_ealf,
                    shift,
                    max_pel,
                ));
            }
            v
        });
        let mut lcu_en = vec![0u8; num_lcus];
        let mut lcu_ds = vec![0i64; num_lcus];
        let mut n_en = 0usize;
        let mut tot_ds = 0i64;
        for (lcu_idx, (sb, sa)) in rows.into_iter().flatten().enumerate() {
            let ds = sa - sb;
            lcu_ds[lcu_idx] = ds;
            if (ds as f64) + lambda_sse < 0.0 {
                lcu_en[lcu_idx] = 1;
                n_en += 1;
                tot_ds += ds;
            }
        }
        let mut hdr_bits = 3.0
            + ue_bits((p.f_num - 1) as u32)
            + if is_ealf { 2.0 } else { 0.0 }
            + lcu_flag_bits(n_en, num_lcus);
        for fi in 0..p.f_num {
            if fi > 0 && p.f_num < max_filters {
                hdr_bits += ue_bits(u32::from(p.region_distance[fi]));
            }
            for j in 0..=taps {
                hdr_bits += se_bits(i32::from(p.luma_coeff[fi][j]));
            }
            if is_ealf {
                hdr_bits += se_bits(i32::from(p.luma_shift_minus6[fi]));
            }
        }
        (lcu_en, lcu_ds, (tot_ds as f64) + lambda_sse * hdr_bits)
    };

    optimize_alf_luma_common(
        &lcu_stats,
        sqh,
        rec_pic,
        ph,
        is_ealf,
        lambda_sse,
        history,
        eval_plan_exact,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_alf_chroma_comp_par(
    orig_pic: &Avs3Pic,
    rec_pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    comp: usize,
    is_ealf: bool,
    lambda_sse: f64,
    par_for: LfParFor<'_>,
    history: Option<&AlfHistoryView>,
) {
    use std::sync::Arc;

    let w_y = rec_pic.coded_w;
    let h_y = rec_pic.coded_h;
    let w_c = w_y >> 1;
    let h_c = h_y >> 1;
    let vis_cw = (orig_pic.width >> 1).min(w_c);
    let vis_ch = (orig_pic.height >> 1).min(h_c);
    let max_pel = (1i32 << rec_pic.bit_depth) - 1;
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);
    let num_lcus = lcu_cols * lcu_rows;

    ph.alf.pic_enable[comp] = false;
    ph.picture_alf_enable_flag[comp] = 0;
    ph.alf.lcu_enable[comp] = vec![0u8; num_lcus];
    if w_c == 0 || h_c == 0 || vis_cw == 0 || vis_ch == 0 {
        return;
    }

    let (orig_buf, rec_buf) = if comp == 1 {
        (&orig_pic.u_buf, &rec_pic.u_buf)
    } else {
        (&orig_pic.v_buf, &rec_pic.v_buf)
    };
    let orig = Arc::new(snapshot_plane(orig_buf, orig_pic.stride_c, orig_pic.margin_c, w_c, h_c));
    let snap = Arc::new(snapshot_plane(rec_buf, rec_pic.stride_c, rec_pic.margin_c, w_c, h_c));

    let taps = if is_ealf { 14usize } else { 8usize };
    let mut lcu_units_vec = Vec::with_capacity(num_lcus);
    let mut lcu_doms_vec = Vec::with_capacity(num_lcus);
    for lr in 0..lcu_rows {
        for lc in 0..lcu_cols {
            let (unit, dom) = alf_unit(rec_pic, sqh, lc, lr, true);
            lcu_units_vec.push(unit);
            lcu_doms_vec.push(dom);
        }
    }
    let lcu_units = Arc::new(lcu_units_vec);
    let lcu_doms = Arc::new(lcu_doms_vec);

    let row_stats = {
        let orig_c = Arc::clone(&orig);
        let snap_c = Arc::clone(&snap);
        let units_c = Arc::clone(&lcu_units);
        let doms_c = Arc::clone(&lcu_doms);
        par_collect_rows(lcu_rows, par_for, move |lr| {
            let mut v = Vec::with_capacity(lcu_cols);
            for lc in 0..lcu_cols {
                let idx = lr * lcu_cols + lc;
                v.push(collect_alf_lcu_stats(
                    &orig_c,
                    &snap_c,
                    w_c,
                    vis_cw,
                    vis_ch,
                    units_c[idx],
                    doms_c[idx],
                    is_ealf,
                ));
            }
            v
        })
    };
    let lcu_stats: Vec<AlfStats> = row_stats.into_iter().flatten().collect();
    let mut tot_stats = AlfStats::new(taps);
    for st in &lcu_stats {
        tot_stats.add_assign(st);
    }

    let eval_chroma = |c: &[i16; 15], sm6: i8| -> (Vec<u8>, f64) {
        let c_val = *c;
        let shift = if is_ealf {
            (6 + i32::from(sm6)) as u32
        } else {
            6
        };
        let orig_c = Arc::clone(&orig);
        let snap_c = Arc::clone(&snap);
        let units_c = Arc::clone(&lcu_units);
        let doms_c = Arc::clone(&lcu_doms);
        let rows = par_collect_rows(lcu_rows, par_for, move |lr| {
            let mut v = Vec::with_capacity(lcu_cols);
            for lc in 0..lcu_cols {
                let lcu_idx = lr * lcu_cols + lc;
                v.push(eval_alf_lcu_sse(
                    &orig_c,
                    &snap_c,
                    w_c,
                    vis_cw,
                    vis_ch,
                    units_c[lcu_idx],
                    doms_c[lcu_idx],
                    &c_val,
                    is_ealf,
                    shift,
                    max_pel,
                ));
            }
            v
        });
        let mut lcu_en = vec![0u8; num_lcus];
        let mut n_en = 0usize;
        let mut tot_ds = 0i64;
        for (lcu_idx, (sb, sa)) in rows.into_iter().flatten().enumerate() {
            let ds = sa - sb;
            if (ds as f64) + lambda_sse < 0.0 {
                lcu_en[lcu_idx] = 1;
                n_en += 1;
                tot_ds += ds;
            }
        }
        let mut hdr_bits =
            lcu_flag_bits(n_en, num_lcus) + if is_ealf { se_bits(i32::from(sm6)) } else { 0.0 };
        for j in 0..=taps {
            hdr_bits += se_bits(i32::from(c_val[j]));
        }
        (lcu_en, (tot_ds as f64) + lambda_sse * hdr_bits)
    };

    optimize_alf_chroma_common(
        &lcu_stats,
        &tot_stats,
        ph,
        comp,
        is_ealf,
        lambda_sse,
        history,
        eval_chroma,
    );
}

/// Deterministic row-band parallel ALF/EALF Wiener optimization + filtering with optional temporal
/// history (`0B` identical to `alf_encode_picture_with_hist`).
pub fn alf_encode_picture_par_with_hist(
    orig: &Avs3Pic,
    rec: &mut Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    lambda_sse: f64,
    par_for: LfParFor<'_>,
    history: Option<&AlfHistoryView>,
) {
    let num_lcus = sqh.pic_width_in_lcu.max(1) * sqh.pic_height_in_lcu.max(1);
    let is_ealf = sqh.ealf_enable_flag != 0;
    ph.alf = Default::default();
    ph.alf.is_ealf = is_ealf;
    ph.picture_alf_enable_flag = [0; 3];
    for c in 0..3 {
        ph.alf.lcu_enable[c] = vec![0u8; num_lcus];
    }
    if sqh.alf_enable_flag == 0 {
        return;
    }

    encode_alf_luma_par(orig, rec, sqh, ph, is_ealf, lambda_sse, par_for, history);
    let lam_cb = alf_chroma_lambda(sqh, ph, 1, lambda_sse);
    let lam_cr = alf_chroma_lambda(sqh, ph, 2, lambda_sse);
    encode_alf_chroma_comp_par(orig, rec, sqh, ph, 1, is_ealf, lam_cb, par_for, history);
    encode_alf_chroma_comp_par(orig, rec, sqh, ph, 2, is_ealf, lam_cr, par_for, history);

    alf_filter_picture_par(rec, sqh, ph, par_for);
}

/// Deterministic row-band parallel ALF/EALF Wiener optimization + filtering (`0B` identical to `alf_encode_picture`).
pub fn alf_encode_picture_par(
    orig: &Avs3Pic,
    rec: &mut Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    lambda_sse: f64,
    par_for: LfParFor<'_>,
) {
    alf_encode_picture_par_with_hist(orig, rec, sqh, ph, lambda_sse, par_for, None);
}

#[derive(Clone)]
struct CcsaoFilterJob {
    unit: (usize, usize, usize, usize),
    is_bottom_lcu: bool,
    mode: u8,
    p0: usize,
    p1: usize,
    p2: usize,
    class_num: usize,
    offsets: [i8; 32],
}

/// Deterministic `Cb`/`Cr`-parallel CCSAO filter (`0B` identical to `ccsao_filter_picture`).
pub fn ccsao_filter_picture_par(
    dbf_ref: &Avs3Pic,
    rec: &mut Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    par_for: LfParFor<'_>,
) {
    use std::sync::Arc;

    if !ph.ccsao.pic_enable[0] && !ph.ccsao.pic_enable[1] {
        return;
    }
    let w_y = rec.coded_w;
    let h_y = rec.coded_h;
    let w_c = w_y >> 1;
    let h_c = h_y >> 1;
    if w_c == 0 || h_c == 0 {
        return;
    }

    let bd = rec.bit_depth;
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);
    let lcu_h_c = sqh.lcu_size.max(32) >> 1;
    let dbf_y = Arc::new(snapshot_plane(&dbf_ref.y_buf, dbf_ref.stride_y, dbf_ref.margin_y, w_y, h_y));
    let stride_c = rec.stride_c;
    let margin_c = rec.margin_c;

    let mut plane_inputs: Vec<Option<(Vec<i32>, crate::simd::AlignedVec<Pel>, Vec<CcsaoFilterJob>)>> =
        Vec::with_capacity(2);
    for cidx in 0..2 {
        if !ph.ccsao.pic_enable[cidx] {
            plane_inputs.push(None);
            continue;
        }
        let (dbf_src, rec_src) = if cidx == 0 {
            (&dbf_ref.u_buf, &rec.u_buf)
        } else {
            (&dbf_ref.v_buf, &rec.v_buf)
        };
        let dbf_c = snapshot_plane(dbf_src, dbf_ref.stride_c, dbf_ref.margin_c, w_c, h_c);
        let out = rec_src.clone();
        let lcu_ctrl = ph.ccsao.lcu_ctrl[cidx];
        let set_num = if lcu_ctrl {
            usize::from(ph.ccsao.set_num[cidx].clamp(1, 4))
        } else {
            1
        };
        let mut jobs = Vec::new();
        for lr in 0..lcu_rows {
            for lc in 0..lcu_cols {
                let lcu_idx = lr * lcu_cols + lc;
                if lcu_ctrl && ph.ccsao.lcu_enable[cidx].get(lcu_idx).copied().unwrap_or(1) == 0 {
                    continue;
                }
                let set_idx = if lcu_ctrl && set_num > 1 {
                    (ph.ccsao.lcu_set_idx[cidx].get(lcu_idx).copied().unwrap_or(0) as usize)
                        .min(set_num - 1)
                } else {
                    0
                };
                let (unit, is_bottom_lcu) = ccsao_chroma_unit(rec, sqh, lc, lr);
                if unit.0 >= unit.1 || unit.2 >= unit.3 {
                    continue;
                }
                let mode = ph.ccsao.mode[cidx][set_idx] & 1;
                let offsets = ph.ccsao.offset[cidx][set_idx];
                if mode == 0 {
                    let cand_idx = usize::from(ph.ccsao.cand_idx[cidx][set_idx].min(8));
                    let luma_bands =
                        usize::from(ph.ccsao.luma_band_minus1[cidx][set_idx].min(15)) + 1;
                    let chroma_bands =
                        usize::from(ph.ccsao.chroma_band_minus1[cidx][set_idx].min(1)) + 1;
                    jobs.push(CcsaoFilterJob {
                        unit,
                        is_bottom_lcu,
                        mode: 0,
                        p0: cand_idx,
                        p1: luma_bands,
                        p2: chroma_bands,
                        class_num: luma_bands * chroma_bands,
                        offsets,
                    });
                } else {
                    let edge_type = usize::from(ph.ccsao.edge_type[cidx][set_idx].min(3));
                    let edge_band_idx = usize::from(ph.ccsao.edge_band_idx[cidx][set_idx].min(3));
                    let edge_thr_idx = usize::from(ph.ccsao.edge_thr_idx[cidx][set_idx].min(7));
                    let band_num = if edge_band_idx <= 1 {
                        edge_band_idx + 1
                    } else {
                        edge_band_idx - 1
                    };
                    jobs.push(CcsaoFilterJob {
                        unit,
                        is_bottom_lcu,
                        mode: 1,
                        p0: edge_type,
                        p1: edge_band_idx,
                        p2: edge_thr_idx,
                        class_num: band_num * 16,
                        offsets,
                    });
                }
            }
        }
        plane_inputs.push(Some((dbf_c, out, jobs)));
    }
    let slots = Arc::new(
        plane_inputs
            .into_iter()
            .map(std::sync::Mutex::new)
            .collect::<Vec<_>>(),
    );

    let planes = par_collect_rows(2, par_for, move |cidx| {
        let Some((dbf_c, mut out, jobs)) = slots[cidx].lock().expect("ccsao slot").take() else {
            return None;
        };
        for j in &jobs {
            let (x0, x1, y0, y1) = j.unit;
            ccsao_filter_unit(
                &dbf_y,
                w_y,
                &dbf_c,
                w_c,
                &mut out,
                stride_c,
                margin_c,
                x0,
                x1,
                y0,
                y1,
                j.is_bottom_lcu,
                lcu_h_c,
                j.mode,
                j.p0,
                j.p1,
                j.p2,
                j.class_num,
                &j.offsets,
                bd,
            );
        }
        Some(out)
    });

    for (cidx, maybe_out) in planes.into_iter().enumerate() {
        if let Some(out) = maybe_out {
            if cidx == 0 {
                rec.u_buf = out;
            } else {
                rec.v_buf = out;
            }
        }
    }
}

fn encode_ccsao_comp_par(
    orig_pic: &Avs3Pic,
    dbf_y: &std::sync::Arc<Vec<i32>>,
    dbf_ref: &Avs3Pic,
    rec_pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    cidx: usize,
    lambda_sse: f64,
    par_for: LfParFor<'_>,
) {
    use std::sync::Arc;

    let w_y = rec_pic.coded_w;
    let h_y = rec_pic.coded_h;
    let w_c = w_y >> 1;
    let h_c = h_y >> 1;
    let vis_cw = (orig_pic.width >> 1).min(w_c);
    let vis_ch = (orig_pic.height >> 1).min(h_c);
    let bd = rec_pic.bit_depth;
    let lcu_cols = sqh.pic_width_in_lcu.max(1);
    let lcu_rows = sqh.pic_height_in_lcu.max(1);
    let num_lcus = lcu_cols * lcu_rows;
    let lcu_h_c = sqh.lcu_size.max(32) >> 1;

    ph.ccsao.pic_enable[cidx] = false;
    ph.ccsao.lcu_ctrl[cidx] = false;
    ph.ccsao.set_num[cidx] = 1;
    ph.ccsao.lcu_enable[cidx] = vec![0u8; num_lcus];
    ph.ccsao.lcu_set_idx[cidx] = vec![0u8; num_lcus];
    if w_c == 0 || h_c == 0 || vis_cw == 0 || vis_ch == 0 {
        return;
    }

    let (orig_buf, dbf_buf, rec_buf) = if cidx == 0 {
        (&orig_pic.u_buf, &dbf_ref.u_buf, &rec_pic.u_buf)
    } else {
        (&orig_pic.v_buf, &dbf_ref.v_buf, &rec_pic.v_buf)
    };
    let orig_c = Arc::new(snapshot_plane(orig_buf, orig_pic.stride_c, orig_pic.margin_c, w_c, h_c));
    let dbf_c = Arc::new(snapshot_plane(dbf_buf, dbf_ref.stride_c, dbf_ref.margin_c, w_c, h_c));
    let rec_c = Arc::new(snapshot_plane(rec_buf, rec_pic.stride_c, rec_pic.margin_c, w_c, h_c));

    let mut lcu_units_vec = Vec::with_capacity(num_lcus);
    for lr in 0..lcu_rows {
        for lc in 0..lcu_cols {
            lcu_units_vec.push(ccsao_chroma_unit(rec_pic, sqh, lc, lr));
        }
    }
    let lcu_units = Arc::new(lcu_units_vec);

    let levels = 1usize << bd;
    let mut best_mode0: Option<CcsaoCand> = None;
    let mut best_mode1: Option<CcsaoCand> = None;

    let mode0_cands = {
        let orig_w = Arc::clone(&orig_c);
        let rec_w = Arc::clone(&rec_c);
        let dbf_yw = Arc::clone(dbf_y);
        let dbf_cw = Arc::clone(&dbf_c);
        let units_w = Arc::clone(&lcu_units);
        par_collect_rows(9, par_for, move |cand_idx| {
            let mut hist_sum = vec![0i64; levels * 2];
            let mut hist_cnt = vec![0u32; levels * 2];
            for &((x0, x1, y0, y1), is_bot) in units_w.iter() {
                let ex1 = x1.min(vis_cw);
                let ey1 = y1.min(vis_ch);
                for y_c in y0..ey1 {
                    let line_idx = ccsao_line_index(y_c, lcu_h_c, is_bot);
                    let y_l = ((y_c << 1) as isize + CCSAO_CAND_POS_Y[cand_idx][line_idx]) as usize;
                    let row_y = y_l * w_y;
                    let row_c = y_c * w_c;
                    for x_c in x0..ex1 {
                        let x_l = ((x_c << 1) as isize + CCSAO_CAND_POS_X[cand_idx]) as usize;
                        let pl = dbf_yw[row_y + x_l] as usize;
                        let ch = ((dbf_cw[row_c + x_c] as usize) * 2) >> bd;
                        let idx = (pl << 1) + ch;
                        hist_sum[idx] += i64::from(orig_w[row_c + x_c] - rec_w[row_c + x_c]);
                        hist_cnt[idx] += 1;
                    }
                }
            }
            let mut local_best: Option<CcsaoCand> = None;
            for luma_bands in 1usize..=16 {
                let mut b_sum_2 = [0i64; 32];
                let mut b_cnt_2 = [0u32; 32];
                for pl in 0..levels {
                    let bl = (pl * luma_bands) >> bd;
                    b_sum_2[bl << 1] += hist_sum[pl << 1];
                    b_cnt_2[bl << 1] += hist_cnt[pl << 1];
                    b_sum_2[(bl << 1) + 1] += hist_sum[(pl << 1) + 1];
                    b_cnt_2[(bl << 1) + 1] += hist_cnt[(pl << 1) + 1];
                }
                for chroma_bands in 1usize..=2 {
                    let class_num = luma_bands * chroma_bands;
                    let mut offsets = [0i8; 32];
                    let mut rd_est = lambda_sse * 12.0;
                    let mut any_nz = false;
                    for bl in 0..luma_bands {
                        if chroma_bands == 1 {
                            let se = b_sum_2[bl << 1] + b_sum_2[(bl << 1) + 1];
                            let cn = b_cnt_2[bl << 1] + b_cnt_2[(bl << 1) + 1];
                            let (off, j) = solve_esao_offset(se, cn, lambda_sse);
                            offsets[bl] = off;
                            rd_est += j;
                            if off != 0 {
                                any_nz = true;
                            }
                        } else {
                            for bc in 0..2 {
                                let cls = (bl << 1) + bc;
                                let (off, j) =
                                    solve_esao_offset(b_sum_2[cls], b_cnt_2[cls], lambda_sse);
                                offsets[cls] = off;
                                rd_est += j;
                                if off != 0 {
                                    any_nz = true;
                                }
                            }
                        }
                    }
                    if any_nz && local_best.as_ref().is_none_or(|b| rd_est < b.est_rd) {
                        local_best = Some(CcsaoCand {
                            est_rd: rd_est,
                            mode: 0,
                            cand_idx: cand_idx as u8,
                            luma_band_m1: (luma_bands - 1) as u8,
                            chroma_band_m1: (chroma_bands - 1) as u8,
                            edge_type: 0,
                            edge_band_idx: 0,
                            edge_thr_idx: 0,
                            class_num,
                            offsets,
                        });
                    }
                }
            }
            local_best
        })
    };
    for cand in mode0_cands.into_iter().flatten() {
        if best_mode0.as_ref().is_none_or(|b| cand.est_rd < b.est_rd) {
            best_mode0 = Some(cand);
        }
    }

    let mode1_cands = {
        let orig_w = Arc::clone(&orig_c);
        let rec_w = Arc::clone(&rec_c);
        let dbf_yw = Arc::clone(dbf_y);
        let dbf_cw = Arc::clone(&dbf_c);
        let units_w = Arc::clone(&lcu_units);
        par_collect_rows(4, par_for, move |edge_type| {
            let mut e_sum = [[[0i64; 16]; 4]; 8];
            let mut e_cnt = [[[0u32; 16]; 4]; 8];
            let a1 = CCSAO_EDGE_TYPE_X[edge_type][0];
            let b1 = CCSAO_EDGE_TYPE_X[edge_type][1];
            for &((x0, x1, y0, y1), is_bot) in units_w.iter() {
                let ex1 = x1.min(vis_cw);
                let ey1 = y1.min(vis_ch);
                for y_c in y0..ey1 {
                    let line_idx = ccsao_line_index(y_c, lcu_h_c, is_bot);
                    let yc2 = (y_c << 1) as isize;
                    let y_l_off = match line_idx {
                        3 => 4isize,
                        2 => 2isize,
                        _ => 0isize,
                    };
                    let row_y = ((yc2 + y_l_off) as usize) * w_y;
                    let row_a = ((yc2 + CCSAO_EDGE_TYPE_Y[edge_type][0][line_idx]) as usize) * w_y;
                    let row_b = ((yc2 + CCSAO_EDGE_TYPE_Y[edge_type][1][line_idx]) as usize) * w_y;
                    let row_c = y_c * w_c;
                    for x_c in x0..ex1 {
                        let x_l = x_c << 1;
                        let pl = dbf_yw[row_y + x_l];
                        let pa = dbf_yw[row_a + ((x_l as isize + a1) as usize)];
                        let pb = dbf_yw[row_b + ((x_l as isize + b1) as usize)];
                        let d1 = pl - pa;
                        let d2 = pl - pb;
                        let lh = ((pl as usize) * 2) >> bd;
                        let ch = ((dbf_cw[row_c + x_c] as usize) * 2) >> bd;
                        let bk = (lh << 1) + ch;
                        let err = i64::from(orig_w[row_c + x_c] - rec_w[row_c + x_c]);
                        for thr_idx in 0usize..8 {
                            let thr = (thr_idx as i32 + 1) * 2;
                            let c1 = if d1 < 0 {
                                usize::from(d1 >= -thr)
                            } else if d1 < thr {
                                2
                            } else {
                                3
                            };
                            let c2 = if d2 < 0 {
                                usize::from(d2 >= -thr)
                            } else if d2 < thr {
                                2
                            } else {
                                3
                            };
                            let sub = (c1 << 2) + c2;
                            e_sum[thr_idx][bk][sub] += err;
                            e_cnt[thr_idx][bk][sub] += 1;
                        }
                    }
                }
            }
            let mut local_best: Option<CcsaoCand> = None;
            for thr_idx in 0usize..8 {
                for edge_band_idx in 0usize..4 {
                    let band_num = if edge_band_idx <= 1 {
                        edge_band_idx + 1
                    } else {
                        edge_band_idx - 1
                    };
                    let class_num = band_num * 16;
                    let mut offsets = [0i8; 32];
                    let mut rd_est = lambda_sse * 10.0;
                    let mut any_nz = false;
                    for sub in 0usize..16 {
                        if band_num == 1 {
                            let se = e_sum[thr_idx][0][sub]
                                + e_sum[thr_idx][1][sub]
                                + e_sum[thr_idx][2][sub]
                                + e_sum[thr_idx][3][sub];
                            let cn = e_cnt[thr_idx][0][sub]
                                + e_cnt[thr_idx][1][sub]
                                + e_cnt[thr_idx][2][sub]
                                + e_cnt[thr_idx][3][sub];
                            let (off, j) = solve_esao_offset(se, cn, lambda_sse);
                            offsets[sub] = off;
                            rd_est += j;
                            if off != 0 {
                                any_nz = true;
                            }
                        } else if edge_band_idx == 1 {
                            for lh in 0usize..2 {
                                let se = e_sum[thr_idx][lh << 1][sub]
                                    + e_sum[thr_idx][(lh << 1) + 1][sub];
                                let cn = e_cnt[thr_idx][lh << 1][sub]
                                    + e_cnt[thr_idx][(lh << 1) + 1][sub];
                                let (off, j) = solve_esao_offset(se, cn, lambda_sse);
                                offsets[lh * 16 + sub] = off;
                                rd_est += j;
                                if off != 0 {
                                    any_nz = true;
                                }
                            }
                        } else {
                            for ch in 0usize..2 {
                                let se = e_sum[thr_idx][ch][sub] + e_sum[thr_idx][ch + 2][sub];
                                let cn = e_cnt[thr_idx][ch][sub] + e_cnt[thr_idx][ch + 2][sub];
                                let (off, j) = solve_esao_offset(se, cn, lambda_sse);
                                offsets[ch * 16 + sub] = off;
                                rd_est += j;
                                if off != 0 {
                                    any_nz = true;
                                }
                            }
                        }
                    }
                    if any_nz && local_best.as_ref().is_none_or(|b| rd_est < b.est_rd) {
                        local_best = Some(CcsaoCand {
                            est_rd: rd_est,
                            mode: 1,
                            cand_idx: 0,
                            luma_band_m1: 0,
                            chroma_band_m1: 0,
                            edge_type: edge_type as u8,
                            edge_band_idx: edge_band_idx as u8,
                            edge_thr_idx: thr_idx as u8,
                            class_num,
                            offsets,
                        });
                    }
                }
            }
            local_best
        })
    };
    for cand in mode1_cands.into_iter().flatten() {
        if best_mode1.as_ref().is_none_or(|b| cand.est_rd < b.est_rd) {
            best_mode1 = Some(cand);
        }
    }

    let mut top_cands: Vec<CcsaoCand> = Vec::with_capacity(2);
    if let Some(c) = best_mode0 {
        top_cands.push(c);
    }
    if let Some(c) = best_mode1 {
        top_cands.push(c);
    }
    if top_cands.is_empty() {
        return;
    }

    let eval_all_rows = |cand: &CcsaoCand| -> Vec<(i64, i64)> {
        let orig_w = Arc::clone(&orig_c);
        let rec_w = Arc::clone(&rec_c);
        let dbf_yw = Arc::clone(dbf_y);
        let dbf_cw = Arc::clone(&dbf_c);
        let units_w = Arc::clone(&lcu_units);
        let cand_owned = cand.clone();
        let rows = par_collect_rows(lcu_rows, par_for, move |lr| {
            let mut v = Vec::with_capacity(lcu_cols);
            for lc in 0..lcu_cols {
                let (unit, is_bot) = units_w[lr * lcu_cols + lc];
                v.push(eval_ccsao_lcu_sse(
                    &orig_w, &rec_w, &dbf_yw, &dbf_cw, w_y, w_c, vis_cw, vis_ch, unit, is_bot,
                    lcu_h_c, &cand_owned, bd,
                ));
            }
            v
        });
        rows.into_iter().flatten().collect()
    };

    let mut best_gain_rd = 0.0f64;
    let mut best_cand: Option<CcsaoCand> = None;
    let mut best_lcu_ctrl = false;
    let mut best_lcu_en = vec![0u8; num_lcus];

    for cand in &top_cands {
        let mode_bits = if cand.mode == 0 { 10.0 } else { 8.0 };
        let coeff_bits: f64 = (0..cand.class_num)
            .map(|i| se_bits(i32::from(cand.offsets[i])))
            .sum();

        let pairs = eval_all_rows(cand);
        let mut tot_ds_all = 0i64;
        for &(sb, sa) in &pairs {
            tot_ds_all += sa - sb;
        }
        let rd_no_ctrl = (tot_ds_all as f64) + lambda_sse * (2.0 + mode_bits + coeff_bits);
        if rd_no_ctrl < best_gain_rd {
            best_gain_rd = rd_no_ctrl;
            best_cand = Some(cand.clone());
            best_lcu_ctrl = false;
            best_lcu_en.fill(1);
        }

        let mask: Vec<bool> = pairs
            .iter()
            .map(|&(sb, sa)| ((sa - sb) as f64) + lambda_sse < 0.0)
            .collect();
        if mask.iter().any(|&m| m) && mask.iter().any(|&m| !m) {
            let mut ref_cand = cand.clone();
            ref_cand.offsets = solve_ccsao_offsets_masked(
                &orig_c, &rec_c, dbf_y, &dbf_c, w_y, w_c, vis_cw, vis_ch, &lcu_units, &mask,
                lcu_h_c, cand, bd, lambda_sse,
            );
            let ref_pairs = eval_all_rows(&ref_cand);
            let mut tot_ds = 0i64;
            let mut en_vec = vec![0u8; num_lcus];
            for (idx, &(sb, sa)) in ref_pairs.iter().enumerate() {
                if ((sa - sb) as f64) + lambda_sse < 0.0 {
                    en_vec[idx] = 1;
                    tot_ds += sa - sb;
                }
            }
            if en_vec.iter().any(|&e| e != 0) {
                let ref_bits: f64 = (0..ref_cand.class_num)
                    .map(|i| se_bits(i32::from(ref_cand.offsets[i])))
                    .sum();
                let rd_ctrl = (tot_ds as f64)
                    + lambda_sse * (4.0 + mode_bits + ref_bits + (num_lcus as f64));
                if rd_ctrl < best_gain_rd {
                    best_gain_rd = rd_ctrl;
                    best_cand = Some(ref_cand);
                    best_lcu_ctrl = true;
                    best_lcu_en = en_vec;
                }
            }
        }
    }

    if let Some(winner) = best_cand {
        ph.ccsao.pic_enable[cidx] = true;
        ph.ccsao.lcu_ctrl[cidx] = best_lcu_ctrl;
        ph.ccsao.set_num[cidx] = 1;
        ph.ccsao.mode[cidx][0] = winner.mode;
        ph.ccsao.cand_idx[cidx][0] = winner.cand_idx;
        ph.ccsao.luma_band_minus1[cidx][0] = winner.luma_band_m1;
        ph.ccsao.chroma_band_minus1[cidx][0] = winner.chroma_band_m1;
        ph.ccsao.edge_type[cidx][0] = winner.edge_type;
        ph.ccsao.edge_band_idx[cidx][0] = winner.edge_band_idx;
        ph.ccsao.edge_thr_idx[cidx][0] = winner.edge_thr_idx;
        ph.ccsao.offset[cidx][0] = winner.offsets;
        ph.ccsao.lcu_enable[cidx] = best_lcu_en;
    }
}

/// Deterministic parallel CCSAO RD optimization + filtering (`0B` identical to `ccsao_encode_picture`).
pub fn ccsao_encode_picture_par(
    orig: &Avs3Pic,
    dbf_ref: &Avs3Pic,
    rec: &mut Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &mut Avs3PicHdr,
    lambda_sse: f64,
    par_for: LfParFor<'_>,
) {
    let num_lcus = sqh.pic_width_in_lcu.max(1) * sqh.pic_height_in_lcu.max(1);
    ph.ccsao = Default::default();
    for cidx in 0..2 {
        ph.ccsao.lcu_enable[cidx] = vec![0u8; num_lcus];
        ph.ccsao.lcu_set_idx[cidx] = vec![0u8; num_lcus];
    }
    if sqh.ccsao_enable_flag == 0 || rec.coded_w == 0 || rec.coded_h == 0 {
        return;
    }

    let dbf_y = std::sync::Arc::new(snapshot_plane(
        &dbf_ref.y_buf,
        dbf_ref.stride_y,
        dbf_ref.margin_y,
        rec.coded_w,
        rec.coded_h,
    ));
    let lam_cb = alf_chroma_lambda(sqh, ph, 1, lambda_sse);
    let lam_cr = alf_chroma_lambda(sqh, ph, 2, lambda_sse);
    encode_ccsao_comp_par(orig, &dbf_y, dbf_ref, rec, sqh, ph, 0, lam_cb, par_for);
    encode_ccsao_comp_par(orig, &dbf_y, dbf_ref, rec, sqh, ph, 1, lam_cr, par_for);

    ccsao_filter_picture_par(dbf_ref, rec, sqh, ph, par_for);
}

/* =========================================================================
 * Unit Tests
 * ========================================================================= */

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hls::{pic_hdr_init, sqh_init};
    use crate::types::{Avs3Cfg, PicType};

    fn make_sqh_and_pics(
        w: usize,
        h: usize,
        bd: i32,
        esao: bool,
        alf: bool,
        ealf: bool,
        cplf: bool,
        patch_cols: usize,
        patch_rows: usize,
    ) -> (Avs3Sqh, Avs3PicHdr, Avs3Pic, Avs3Pic) {
        let mut cfg = Avs3Cfg::default();
        cfg.width = w;
        cfg.height = h;
        cfg.lcu_size = 64;
        cfg.bit_depth = bd;
        cfg.sample_precision = bd;
        cfg.profile_id = if bd == 10 {
            crate::types::AVS3_PROFILE_HIGH_10
        } else {
            crate::types::AVS3_PROFILE_HIGH_8
        };
        cfg.esao_enable = esao;
        cfg.alf_enable = alf;
        cfg.ealf_enable = ealf;
        cfg.cross_patch_lf = cplf;
        cfg.patch_cols = patch_cols;
        cfg.patch_rows = patch_rows;
        let sqh = sqh_init(&cfg).expect("sqh_init");
        let ph = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 26 + 8 * (bd - 8));
        let orig = Avs3Pic::new(w, h, sqh.lcu_size, bd, true);
        let mut rec = Avs3Pic::new(w, h, sqh.lcu_size, bd, true);
        if patch_cols > 1 || patch_rows > 1 {
            for sy in 0..rec.scu_h {
                for sx in 0..rec.scu_w {
                    let lc = (sx << 2) / sqh.lcu_size;
                    let lr = (sy << 2) / sqh.lcu_size;
                    let pc = (lc * patch_cols) / sqh.pic_width_in_lcu.max(1);
                    let pr = (lr * patch_rows) / sqh.pic_height_in_lcu.max(1);
                    rec.scu_hot[sy * rec.scu_w + sx].patch_id = (pr * patch_cols + pc) as u16;
                }
            }
        }
        (sqh, ph, orig, rec)
    }

    fn plane_sse(a: &Avs3Pic, b: &Avs3Pic, comp: usize) -> i64 {
        let mut sse = 0i64;
        if comp == 0 {
            for y in 0..a.height {
                for x in 0..a.width {
                    let d = i32::from(a.y_pixel(x as isize, y as isize))
                        - i32::from(b.y_pixel(x as isize, y as isize));
                    sse += i64::from(d * d);
                }
            }
        } else {
            let cw = a.width >> 1;
            let ch = a.height >> 1;
            for y in 0..ch {
                for x in 0..cw {
                    let va = if comp == 1 {
                        a.u_pixel(x as isize, y as isize)
                    } else {
                        a.v_pixel(x as isize, y as isize)
                    };
                    let vb = if comp == 1 {
                        b.u_pixel(x as isize, y as isize)
                    } else {
                        b.v_pixel(x as isize, y as isize)
                    };
                    let d = i32::from(va) - i32::from(vb);
                    sse += i64::from(d * d);
                }
            }
        }
        sse
    }

    fn fill_textured_pics(orig: &mut Avs3Pic, rec: &mut Avs3Pic, bd: i32) {
        let max_pel = (1i32 << bd) - 1;
        let shift = bd - 8;
        for y in 0..orig.coded_h {
            let oy = orig.y_offset(0, y as isize);
            let ry = rec.y_offset(0, y as isize);
            for x in 0..orig.coded_w {
                let base =
                    ((100 + ((x * 3 + y * 5) % 80)) as i32 * (1 << shift)).clamp(0, max_pel);
                // Reconstruction has systematic slight ringing + intensity bias
                let noise = (((x ^ y) & 3) as i32 - 2) << shift;
                let bias = (if base > (140 << shift) { -3i32 } else { 3i32 }) << shift;
                orig.y_buf[oy + x] = base as Pel;
                rec.y_buf[ry + x] = (base + noise + bias).clamp(0, max_pel) as Pel;
            }
        }
        let cw = orig.coded_w >> 1;
        let ch = orig.coded_h >> 1;
        for y in 0..ch {
            let oc = orig.c_offset(0, y as isize);
            let rc = rec.c_offset(0, y as isize);
            for x in 0..cw {
                let u_base =
                    ((110 + ((x * 5 + y * 2) % 40)) as i32 * (1 << shift)).clamp(0, max_pel);
                let v_base =
                    ((135 - ((x + y * 3) % 40)) as i32 * (1 << shift)).clamp(0, max_pel);
                orig.u_buf[oc + x] = u_base as Pel;
                orig.v_buf[oc + x] = v_base as Pel;
                rec.u_buf[rc + x] = (u_base - (3i32 << shift)).clamp(0, max_pel) as Pel;
                rec.v_buf[rc + x] = (v_base + (2i32 << shift)).clamp(0, max_pel) as Pel;
            }
        }
    }

    #[test]
    fn test_esao_normative_luma_e3_boundary_and_rd_gain() {
        for &(bd, cplf) in &[(8, true), (10, false)] {
            let (sqh, mut ph, mut orig, mut rec) =
                make_sqh_and_pics(144, 88, bd, true, false, false, cplf, 2, 1);
            fill_textured_pics(&mut orig, &mut rec, bd);
            let sse_before_y = plane_sse(&orig, &rec, 0);
            let sse_before_u = plane_sse(&orig, &rec, 1);
            let sse_before_v = plane_sse(&orig, &rec, 2);

            // Sentinel values on patch/pic boundaries that E3 inset must NOT overwrite
            let top_left_before = rec.y_pixel(0, 0);
            let bot_right_before = rec.y_pixel((rec.coded_w - 1) as isize, (rec.coded_h - 1) as isize);

            esao_encode_picture(&orig, &mut rec, &sqh, &mut ph, 1.0);

            assert!(ph.esao.pic_enable[0], "ESAO luma should enable on biased rec");
            assert!(ph.esao.pic_enable[1], "ESAO Cb should enable on biased rec");
            assert!(ph.esao.pic_enable[2], "ESAO Cr should enable on biased rec");
            assert_eq!(rec.y_pixel(0, 0), top_left_before);
            assert_eq!(
                rec.y_pixel((rec.coded_w - 1) as isize, (rec.coded_h - 1) as isize),
                bot_right_before
            );

            // Verify all ESAO coefficients stay within [-15, 15]
            for c in 0..3 {
                for s in 0..usize::from(ph.esao.set_num[c]) {
                    for &v in &ph.esao.coeff[c][s] {
                        assert!((-15..=15).contains(&v), "esao coeff out of range: {v}");
                    }
                }
            }

            assert!(plane_sse(&orig, &rec, 0) < sse_before_y);
            assert!(plane_sse(&orig, &rec, 1) < sse_before_u);
            assert!(plane_sse(&orig, &rec, 2) < sse_before_v);
        }
    }

    #[test]
    fn test_esao_filter_exact_type0_type1_and_cplf_inset() {
        let (sqh, mut ph, _, mut rec) =
            make_sqh_and_pics(128, 64, 8, true, false, false, false, 2, 1);
        for y in 0..64 {
            let r = rec.y_offset(0, y as isize);
            for x in 0..128 {
                rec.y_buf[r + x] = 100;
            }
        }
        // Place distinct pixels at interior x=63 (left patch right edge) & x=64 (right patch left edge)
        // and inside patch interior (x=10, y=10)
        let idx0 = rec.y_offset(10, 10);
        let idx1 = rec.y_offset(63, 10);
        let idx2 = rec.y_offset(64, 10);
        rec.y_buf[idx0] = 90;
        rec.y_buf[idx1] = 90;
        rec.y_buf[idx2] = 90;

        ph.esao.pic_enable = [true, false, false];
        ph.esao.lcu_ctrl = [false, false, false];
        ph.esao.luma_param_minus1[0] = 0; // param = 1
        ph.esao.luma_type[0] = 0; // 8 neighbors, center=90 < 100 for all 8 -> C1 = 16
        ph.esao.coeff[0][0][16] = 7;

        esao_filter_picture(&mut rec, &sqh, &ph);
        // Interior pixel (10,10) gets +7 -> 97
        assert_eq!(rec.y_pixel(10, 10), 97);
        // Patch boundary pixels x=63 and x=64 are inset by E3 when CplfEnableFlag == 0 -> unchanged
        assert_eq!(rec.y_pixel(63, 10), 90);
        assert_eq!(rec.y_pixel(64, 10), 90);
    }

    #[test]
    fn test_alf_and_ealf_encode_filter_and_coeff_invariants() {
        for &(bd, is_ealf, cplf) in &[(8, false, true), (8, true, false), (10, true, true)] {
            let (sqh, mut ph, mut orig, mut rec) = make_sqh_and_pics(
                200,
                136,
                bd,
                false,
                !is_ealf,
                is_ealf,
                cplf,
                2,
                2,
            );
            let max_pel = (1i32 << bd) - 1;
            let shift = bd - 8;
            // Create smooth band-limited orig, and blurred/noisy rec so Wiener ALF helps strongly
            for y in 0..orig.coded_h {
                let oy = orig.y_offset(0, y as isize);
                for x in 0..orig.coded_w {
                    let v = ((128 + (((x * 7 + y * 3) & 31) as i32 - 16) * 2) << shift)
                        .clamp(0, max_pel);
                    orig.y_buf[oy + x] = v as Pel;
                }
            }
            for y in 0..rec.coded_h {
                let ry = rec.y_offset(0, y as isize);
                for x in 0..rec.coded_w {
                    let o = i32::from(orig.y_pixel(x as isize, y as isize));
                    let left = i32::from(orig.y_pixel(x.saturating_sub(1) as isize, y as isize));
                    let up = i32::from(orig.y_pixel(x as isize, y.saturating_sub(1) as isize));
                    // Asymmetric linear distortion curable by symmetric 2D filter
                    let blurred = (2 * o + left + up + 2) >> 2;
                    rec.y_buf[ry + x] = blurred.clamp(0, max_pel) as Pel;
                }
            }
            let cw = orig.coded_w >> 1;
            let ch = orig.coded_h >> 1;
            for y in 0..ch {
                let oc = orig.c_offset(0, y as isize);
                let rc = rec.c_offset(0, y as isize);
                for x in 0..cw {
                    let uo = ((120 + (((x * 5 + y * 5) & 15) as i32 - 8) * 3) << shift)
                        .clamp(0, max_pel);
                    let vo = ((130 + (((x * 3 + y * 7) & 15) as i32 - 8) * 3) << shift)
                        .clamp(0, max_pel);
                    orig.u_buf[oc + x] = uo as Pel;
                    orig.v_buf[oc + x] = vo as Pel;
                    rec.u_buf[rc + x] = ((uo + (120 << shift)) >> 1).clamp(0, max_pel) as Pel;
                    rec.v_buf[rc + x] = ((vo + (130 << shift)) >> 1).clamp(0, max_pel) as Pel;
                }
            }

            let sse_y0 = plane_sse(&orig, &rec, 0);
            let sse_u0 = plane_sse(&orig, &rec, 1);
            let sse_v0 = plane_sse(&orig, &rec, 2);

            let mut rec_replay = rec.clone();
            alf_encode_picture(&orig, &mut rec, &sqh, &mut ph, 0.5);

            // Re-applying alf_filter_picture on pre-ALF rec with solved `ph` must match 0-LSB!
            alf_filter_picture(&mut rec_replay, &sqh, &ph);
            assert_eq!(rec.y_buf, rec_replay.y_buf);
            assert_eq!(rec.u_buf, rec_replay.u_buf);
            assert_eq!(rec.v_buf, rec_replay.v_buf);

            assert!(ph.alf.pic_enable[0], "ALF/EALF luma must enable");
            assert_eq!(ph.picture_alf_enable_flag[0], 1);
            assert!(plane_sse(&orig, &rec, 0) < sse_y0);
            if ph.alf.pic_enable[1] {
                assert!(plane_sse(&orig, &rec, 1) < sse_u0);
            }
            if ph.alf.pic_enable[2] {
                assert!(plane_sse(&orig, &rec, 2) < sse_v0);
            }

            // Normative range checks on all coded and reconstructed ALF coefficients
            let taps = if is_ealf { 14usize } else { 8usize };
            let max_f = if is_ealf { 64usize } else { 16usize };
            assert!((1..=max_f).contains(&ph.alf.luma_filter_num));
            for i in 0..ph.alf.luma_filter_num {
                let s = if is_ealf {
                    assert!((-1..=1).contains(&ph.alf.luma_shift_minus6[i]));
                    (6 + i32::from(ph.alf.luma_shift_minus6[i])) as u32
                } else {
                    6
                };
                for j in 0..taps {
                    assert!((-64..=63).contains(&ph.alf.luma_coeff[i][j]));
                }
                let (lo, hi) = alf_coded_center_bounds(is_ealf, s);
                assert!((lo..=hi).contains(&i32::from(ph.alf.luma_coeff[i][taps])));
                let c_act = alf_reconstruct_center(&ph.alf.luma_coeff[i], taps, s);
                assert!((0..=127).contains(&c_act));
            }
        }
    }

    #[test]
    fn test_alf_identity_filter_no_op_when_lossless() {
        let (sqh, mut ph, orig, mut rec) =
            make_sqh_and_pics(128, 128, 8, true, true, false, true, 1, 1);
        let mut orig = orig;
        fill_textured_pics(&mut orig, &mut rec, 8);
        // Set rec identical to orig
        rec.y_buf = orig.y_buf.clone();
        rec.u_buf = orig.u_buf.clone();
        rec.v_buf = orig.v_buf.clone();

        esao_encode_picture(&orig, &mut rec, &sqh, &mut ph, 10.0);
        assert_eq!(ph.esao.pic_enable, [false, false, false]);
        alf_encode_picture(&orig, &mut rec, &sqh, &mut ph, 10.0);
        assert_eq!(ph.alf.pic_enable, [false, false, false]);
        assert_eq!(ph.picture_alf_enable_flag, [0, 0, 0]);
        assert_eq!(rec.y_buf, orig.y_buf);
    }

    #[test]
    fn test_alf_unit_4row_shift_and_neighbor_clamping() {
        // 256x128 with LCU=64 (4x2 LCUs), 2 patch columns: x < 128 is patch 0, x >= 128 is patch 1
        for &cplf in &[false, true] {
            let (sqh, mut ph, _, mut rec) =
                make_sqh_and_pics(256, 128, 8, false, true, false, cplf, 2, 1);
            for y in 0..128 {
                let r = rec.y_offset(0, y as isize);
                for x in 0..256 {
                    rec.y_buf[r + x] = 100;
                }
            }
            let ch = 64usize;
            let cw = 128usize;
            for y in 0..ch {
                let rc = rec.c_offset(0, y as isize);
                for x in 0..cw {
                    rec.u_buf[rc + x] = 128;
                    rec.v_buf[rc + x] = 128;
                }
            }
            // Place sentinel spike at x=127, y=61 (patch 0, inside row-1 E2 [60..128))
            // and at y=59, x=130 (row-0 E2 [0..60), vertically above row-1 E2 top y=60!)
            let i_left_patch = rec.y_offset(127, 61);
            let i_above_e2 = rec.y_offset(130, 59);
            rec.y_buf[i_left_patch] = 228; // +128 over 100
            rec.y_buf[i_above_e2] = 228;

            // Enable only bottom-row LCU at x=128..192, y=64..128 (lcu_col=2, lcu_row=1 -> idx 6)
            ph.alf.pic_enable = [true, false, false];
            ph.picture_alf_enable_flag = [1, 0, 0];
            ph.alf.is_ealf = false;
            ph.alf.luma_filter_num = 1;
            // Pure horizontal 1-tap symmetric: C7 = 16 -> 16*(p(x-1)+p(x+1)) + 32*p(x) >> 6, coded_C8 = 0
            // Plus vertical tap C3 = 16 -> test vertical clamp at y=60!
            ph.alf.luma_coeff[0][7] = 16;
            ph.alf.luma_coeff[0][3] = 8;
            // Center C8 = 64 - 2*(16 + 8) = 16 -> coded_C8 = 0
            ph.alf.lcu_enable[0] = vec![0; 8];
            ph.alf.lcu_enable[0][6] = 1; // LCU (col=2, row=1) -> E2 is [128..192) x [60..128)

            alf_filter_picture(&mut rec, &sqh, &ph);

            // At (x=128, y=61): horizontal left neighbor is x=127 (spike=228) across patch boundary.
            // When cplf==true, it reads 228 -> out = (16*100 + 16*(228+100) + 8*(100+100) + 32) >> 6 = (8448+32)>>6 = 132.
            // When cplf==false, it clamps x=127 to u_x0=128 (val=100) -> stays 100.
            assert_eq!(rec.y_pixel(128, 61), if cplf { 132 } else { 100 });

            // At (x=130, y=60): top edge of E2. Vertical neighbor y=59 (spike=228) is outside E2 top boundary,
            // so per Section 9.12.5 b) it MUST clamp to y=60 (val=100) regardless of cplf -> stays 100!
            assert_eq!(rec.y_pixel(130, 60), 100);
        }
    }

    #[test]
    fn test_ealf_64reg_multi_filter_region_distance_roundtrip() {
        // 512x512 (8x8 LCUs of size 64 -> 64 regions in EALF)
        let (sqh, mut ph, mut orig, mut rec) =
            make_sqh_and_pics(512, 512, 8, false, true, true, true, 1, 1);
        for y in 0..512 {
            let oy = orig.y_offset(0, y as isize);
            let ry = rec.y_offset(0, y as isize);
            for x in 0..512 {
                let v = (128 + (((x * 7 + y * 5) & 31) as i32 - 16) * 2).clamp(0, 255);
                orig.y_buf[oy + x] = v as Pel;
                // Distinct regional distortion: top half blurred horizontally, bottom half vertically
                let n = if y < 256 {
                    let xl = x.saturating_sub(1);
                    let xr = (x + 1).min(511);
                    let vl = 128 + (((xl * 7 + y * 5) & 31) as i32 - 16) * 2;
                    let vr = 128 + (((xr * 7 + y * 5) & 31) as i32 - 16) * 2;
                    (2 * v + vl + vr + 2) >> 2
                } else {
                    let yt = y.saturating_sub(1);
                    let yb = (y + 1).min(511);
                    let vt = 128 + (((x * 7 + yt * 5) & 31) as i32 - 16) * 2;
                    let vb = 128 + (((x * 7 + yb * 5) & 31) as i32 - 16) * 2;
                    (2 * v + vt + vb + 2) >> 2
                };
                rec.y_buf[ry + x] = n.clamp(0, 255) as Pel;
            }
        }
        let sse0 = plane_sse(&orig, &rec, 0);
        let mut rec_replay = rec.clone();
        alf_encode_picture(&orig, &mut rec, &sqh, &mut ph, 0.25);

        assert!(ph.alf.pic_enable[0]);
        assert!(ph.alf.luma_filter_num > 1, "should use multiple region filters");
        assert!(ph.alf.luma_filter_num <= 64);
        if ph.alf.luma_filter_num < 64 {
            let sum_dist: usize = (1..ph.alf.luma_filter_num)
                .map(|i| usize::from(ph.alf.region_distance[i]))
                .sum();
            assert!(sum_dist <= 63);
        }
        assert!(plane_sse(&orig, &rec, 0) < sse0);

        alf_filter_picture(&mut rec_replay, &sqh, &ph);
        assert_eq!(rec.y_buf, rec_replay.y_buf);
    }

    #[test]
    fn test_ccsao_mode0_mode1_boundary_lineindex_and_rd_gain() {
        for &(bd, cplf) in &[(8i32, true), (10i32, false)] {
            let (mut sqh, mut ph, mut orig, mut rec) =
                make_sqh_and_pics(192, 136, bd, false, false, false, cplf, 2, 2);
            sqh.ccsao_enable_flag = 1;
            let max_pel = (1i32 << bd) - 1;
            let shift = bd - 8;

            // Construct strong luma-correlated chroma error (luma high -> Cb low by -4, Cr high by +4)
            for y in 0..orig.coded_h {
                let oy = orig.y_offset(0, y as isize);
                let ry = rec.y_offset(0, y as isize);
                for x in 0..orig.coded_w {
                    let yv = (if ((x >> 3) + (y >> 3)) & 1 == 0 { 64 } else { 196 }) << shift;
                    orig.y_buf[oy + x] = yv.clamp(0, max_pel) as Pel;
                    rec.y_buf[ry + x] = yv.clamp(0, max_pel) as Pel;
                }
            }
            let cw = orig.coded_w >> 1;
            let ch = orig.coded_h >> 1;
            for cy in 0..ch {
                let oc = orig.c_offset(0, cy as isize);
                let rc = rec.c_offset(0, cy as isize);
                for cx in 0..cw {
                    let y_hi = i32::from(rec.y_pixel((cx << 1) as isize, (cy << 1) as isize))
                        >= (128 << shift);
                    let u_orig = (128i32 << shift) as Pel;
                    let v_orig = (128i32 << shift) as Pel;
                    orig.u_buf[oc + cx] = u_orig;
                    orig.v_buf[oc + cx] = v_orig;
                    let du = if y_hi { -(4i32 << shift) } else { 3i32 << shift };
                    let dv = if y_hi { 5i32 << shift } else { -(3i32 << shift) };
                    rec.u_buf[rc + cx] = (i32::from(u_orig) + du).clamp(0, max_pel) as Pel;
                    rec.v_buf[rc + cx] = (i32::from(v_orig) + dv).clamp(0, max_pel) as Pel;
                }
            }

            let dbf_ref = rec.clone();
            let sse_u0 = plane_sse(&orig, &rec, 1);
            let sse_v0 = plane_sse(&orig, &rec, 2);
            let u_tl_before = rec.u_pixel(0, 0);
            let mut rec_replay = rec.clone();

            ccsao_encode_picture(&orig, &dbf_ref, &mut rec, &sqh, &mut ph, 0.5);

            assert!(ph.ccsao.pic_enable[0], "CCSAO Cb should enable");
            assert!(ph.ccsao.pic_enable[1], "CCSAO Cr should enable");
            // Top-left chroma pixel (0,0) is inset by E3 -> must remain untouched
            assert_eq!(rec.u_pixel(0, 0), u_tl_before);
            assert!(plane_sse(&orig, &rec, 1) < sse_u0);
            assert!(plane_sse(&orig, &rec, 2) < sse_v0);
            for cidx in 0..2 {
                for &v in &ph.ccsao.offset[cidx][0] {
                    assert!((-15..=15).contains(&v));
                }
            }

            // Replaying ccsao_filter_picture on (dbf_ref, pre-CCSAO rec) must match 0-LSB
            ccsao_filter_picture(&dbf_ref, &mut rec_replay, &sqh, &ph);
            assert_eq!(rec.u_buf, rec_replay.u_buf);
            assert_eq!(rec.v_buf, rec_replay.v_buf);
        }

        // Verify exact Mode 1 (Edge) + lineIndex=3 (+4 luma row clamp on non-bottom LCU)
        let (mut sqh, mut ph, _, mut rec) =
            make_sqh_and_pics(128, 128, 8, false, false, false, true, 1, 1);
        sqh.ccsao_enable_flag = 1;
        for y in 0..128 {
            let r = rec.y_offset(0, y as isize);
            for x in 0..128 {
                rec.y_buf[r + x] = 100;
            }
        }
        // Row y_c = 28 (lcu_h_c = 32 -> ry = 28 = 32-4 -> lineIndex = 3 -> yL = 56 + 4 = 60!)
        // Put edge spike at luma (x=10, y=60) so diff1 = 150-100 = +50 >= thr, diff2 = +50 >= thr -> c1=3, c2=3 -> cls=15
        let sp = rec.y_offset(10, 60);
        rec.y_buf[sp] = 150;
        for cy in 0..64 {
            let rc = rec.c_offset(0, cy as isize);
            for cx in 0..64 {
                rec.u_buf[rc + cx] = 120;
            }
        }
        let dbf_ref = rec.clone();
        // Mutate rec.u_buf post-ESAO by +2 to prove CCSAO adds offset to post-ESAO rec, classifying from dbf_ref
        let u_pos = rec.c_offset(5, 28);
        rec.u_buf[u_pos] = 122;

        ph.ccsao.pic_enable = [true, false];
        ph.ccsao.lcu_ctrl = [false, false];
        ph.ccsao.mode[0][0] = 1; // Mode 1 Edge
        ph.ccsao.edge_type[0][0] = 0; // X=[-1, 1], Y=[0,0,2,4]
        ph.ccsao.edge_band_idx[0][0] = 0; // 1 band -> cls = c1*4 + c2
        ph.ccsao.edge_thr_idx[0][0] = 2; // thr = 6
        ph.ccsao.offset[0][0][15] = 7; // c1=3, c2=3

        ccsao_filter_picture(&dbf_ref, &mut rec, &sqh, &ph);
        assert_eq!(rec.u_pixel(5, 28), 129); // 122 + 7 = 129
    }

    #[test]
    fn test_p2_par_loop_filters_bit_exact_st_vs_mt() {
        let mt_par_for = |n: usize, job: std::sync::Arc<dyn Fn(usize) + Send + Sync + 'static>| {
            let handles: Vec<_> = (0..n)
                .map(|i| {
                    let j = std::sync::Arc::clone(&job);
                    std::thread::spawn(move || j(i))
                })
                .collect();
            for h in handles {
                h.join().expect("lf test thread panicked");
            }
        };

        for &(bd, is_ealf, cplf, pcols, prows) in &[
            (8, false, true, 1usize, 1usize),
            (8, true, false, 2, 2),
            (10, false, false, 2, 2),
            (10, true, true, 2, 2),
        ] {
            let (mut sqh, ph_base, mut orig, mut rec_base) =
                make_sqh_and_pics(256, 256, bd, true, true, is_ealf, cplf, pcols, prows);
            sqh.ccsao_enable_flag = 1;
            fill_textured_pics(&mut orig, &mut rec_base, bd);
            // Add non-uniform per-LCU variation so ESAO/CCSAO/ALF enable LCU-ctrl & 2-set refinement
            let shift = bd - 8;
            let max_pel = (1i32 << bd) - 1;
            for y in 0..256 {
                let ry = rec_base.y_offset(0, y as isize);
                for x in 0..256 {
                    let delta = if ((x / 64) + (y / 64)) % 2 == 0 {
                        4i32 << shift
                    } else {
                        -4i32 << shift
                    };
                    let v = i32::from(rec_base.y_buf[ry + x]) + delta;
                    rec_base.y_buf[ry + x] = v.clamp(0, max_pel) as Pel;
                }
            }
            let dbf_ref = rec_base.clone();

            // Single-threaded baseline
            let mut ph_st = ph_base.clone();
            let mut rec_st = rec_base.clone();
            esao_encode_picture(&orig, &mut rec_st, &sqh, &mut ph_st, 1.0);
            ccsao_encode_picture(&orig, &dbf_ref, &mut rec_st, &sqh, &mut ph_st, 1.0);
            alf_encode_picture(&orig, &mut rec_st, &sqh, &mut ph_st, 1.0);

            // Multi-threaded row-band parallel
            let mut ph_mt = ph_base.clone();
            let mut rec_mt = rec_base.clone();
            esao_encode_picture_par(&orig, &mut rec_mt, &sqh, &mut ph_mt, 1.0, &mt_par_for);
            ccsao_encode_picture_par(&orig, &dbf_ref, &mut rec_mt, &sqh, &mut ph_mt, 1.0, &mt_par_for);
            alf_encode_picture_par(&orig, &mut rec_mt, &sqh, &mut ph_mt, 1.0, &mt_par_for);

            assert_eq!(format!("{:?}", ph_st.esao), format!("{:?}", ph_mt.esao), "esao hdr bd={bd} ealf={is_ealf} cplf={cplf}");
            assert_eq!(format!("{:?}", ph_st.ccsao), format!("{:?}", ph_mt.ccsao), "ccsao hdr bd={bd} ealf={is_ealf} cplf={cplf}");
            assert_eq!(format!("{:?}", ph_st.alf), format!("{:?}", ph_mt.alf), "alf hdr bd={bd} ealf={is_ealf} cplf={cplf}");
            assert_eq!(rec_st.y_buf, rec_mt.y_buf, "y_buf bd={bd} ealf={is_ealf} cplf={cplf}");
            assert_eq!(rec_st.u_buf, rec_mt.u_buf, "u_buf bd={bd} ealf={is_ealf} cplf={cplf}");
            assert_eq!(rec_st.v_buf, rec_mt.v_buf, "v_buf bd={bd} ealf={is_ealf} cplf={cplf}");
        }
    }

    #[test]
    fn test_alf_dp_valid_bounds_and_quality() {
        // Verify helper invariants: Golomb boundaries, LCU flag entropy, chroma lambda scaling
        assert_eq!(golomb_step_down(0), 0);
        assert_eq!(golomb_step_down(1), 0);
        assert_eq!(golomb_step_down(-1), 0);
        assert_eq!(golomb_step_down(5), 3);
        assert_eq!(golomb_step_down(-10), -7);
        assert_eq!(golomb_step_down(20), 15);
        assert_eq!(golomb_step_down(-40), -31);
        assert!((lcu_flag_bits(16, 16) - 2.4).abs() < 1e-9);
        assert!((lcu_flag_bits(8, 16) - 16.0).abs() < 1e-9);

        for &(bd, is_ealf) in &[(8i32, false), (8, true), (10, false), (10, true)] {
            let (sqh, mut ph, mut orig, mut rec) =
                make_sqh_and_pics(512, 512, bd, false, true, is_ealf, true, 1, 1);
            let max_pel = (1i32 << bd) - 1;
            let shift = bd - 8;

            // Construct 4 quadrants with distinct spatial blur directions so DP multi-filter excels
            for y in 0..512 {
                let oy = orig.y_offset(0, y as isize);
                for x in 0..512 {
                    let v = ((128 + (((x * 7 + y * 5) & 31) as i32 - 16) * 2) << shift)
                        .clamp(0, max_pel);
                    orig.y_buf[oy + x] = v as Pel;
                }
            }
            for y in 0usize..512 {
                let ry = rec.y_offset(0, y as isize);
                for x in 0usize..512 {
                    let o = i32::from(orig.y_pixel(x as isize, y as isize));
                    let blurred = match (x >= 256, y >= 256) {
                        (false, false) => {
                            let xl = i32::from(orig.y_pixel(x.saturating_sub(1) as isize, y as isize));
                            let xr = i32::from(orig.y_pixel((x + 1).min(511) as isize, y as isize));
                            (2 * o + xl + xr + 2) >> 2
                        }
                        (true, false) => {
                            let yt = i32::from(orig.y_pixel(x as isize, y.saturating_sub(1) as isize));
                            let yb = i32::from(orig.y_pixel(x as isize, (y + 1).min(511) as isize));
                            (2 * o + yt + yb + 2) >> 2
                        }
                        (false, true) => {
                            let tl = i32::from(orig.y_pixel(
                                x.saturating_sub(1) as isize,
                                y.saturating_sub(1) as isize,
                            ));
                            let br = i32::from(orig.y_pixel(
                                (x + 1).min(511) as isize,
                                (y + 1).min(511) as isize,
                            ));
                            (2 * o + tl + br + 2) >> 2
                        }
                        (true, true) => {
                            let tr = i32::from(orig.y_pixel(
                                (x + 1).min(511) as isize,
                                y.saturating_sub(1) as isize,
                            ));
                            let bl = i32::from(orig.y_pixel(
                                x.saturating_sub(1) as isize,
                                (y + 1).min(511) as isize,
                            ));
                            (2 * o + tr + bl + 2) >> 2
                        }
                    };
                    rec.y_buf[ry + x] = blurred.clamp(0, max_pel) as Pel;
                }
            }

            // Exercise chroma lambda with non-zero delta at high QP
            ph.picture_qp = (36 + 8 * (bd - 8)) as u8;
            ph.chroma_quant_param_delta_cb = -2;
            ph.chroma_quant_param_delta_cr = 2;
            let lam_y = 0.5 * f64::from(1i32 << (2 * shift));
            let lam_cb = alf_chroma_lambda(&sqh, &ph, 1, lam_y);
            let lam_cr = alf_chroma_lambda(&sqh, &ph, 2, lam_y);
            assert!(lam_cb < lam_y, "negative cb delta + high QP should lower chroma lambda");
            assert!(lam_cb < lam_cr, "cb delta < cr delta should give lam_cb < lam_cr");

            let sse0 = plane_sse(&orig, &rec, 0);
            let mut rec_replay = rec.clone();
            alf_encode_picture(&orig, &mut rec, &sqh, &mut ph, lam_y);

            assert!(ph.alf.pic_enable[0], "ALF/EALF should enable (bd={bd}, ealf={is_ealf})");
            let max_f = if is_ealf { 64usize } else { 16usize };
            let taps = if is_ealf { 14usize } else { 8usize };
            assert!(ph.alf.luma_filter_num > 1 && ph.alf.luma_filter_num <= max_f);
            if ph.alf.luma_filter_num < max_f {
                let mut sum_dist = 0usize;
                for fi in 1..ph.alf.luma_filter_num {
                    let d = usize::from(ph.alf.region_distance[fi]);
                    assert!(d >= 1, "region_distance must be >= 1");
                    sum_dist += d;
                }
                assert!(sum_dist < max_f, "sum of region_distance must be < {max_f}");
            }
            for fi in 0..ph.alf.luma_filter_num {
                let s = if is_ealf {
                    assert!((-1..=1).contains(&ph.alf.luma_shift_minus6[fi]));
                    (6 + i32::from(ph.alf.luma_shift_minus6[fi])) as u32
                } else {
                    assert_eq!(ph.alf.luma_shift_minus6[fi], 0);
                    6
                };
                for j in 0..taps {
                    assert!((-64..=63).contains(&ph.alf.luma_coeff[fi][j]));
                }
                let (lo, hi) = alf_coded_center_bounds(is_ealf, s);
                assert!((lo..=hi).contains(&i32::from(ph.alf.luma_coeff[fi][taps])));
                let c_act = alf_reconstruct_center(&ph.alf.luma_coeff[fi], taps, s);
                assert!((0..=127).contains(&c_act));
                // Also verify sparsify_alf_filter maintains normative bounds
                let (sp_c, sp_sm6) = sparsify_alf_filter(&ph.alf.luma_coeff[fi], ph.alf.luma_shift_minus6[fi], is_ealf);
                let sp_s = (6 + i32::from(sp_sm6)) as u32;
                let (slo, shi) = alf_coded_center_bounds(is_ealf, sp_s);
                assert!((slo..=shi).contains(&i32::from(sp_c[taps])));
                assert!((0..=127).contains(&alf_reconstruct_center(&sp_c, taps, sp_s)));
            }

            let sse1 = plane_sse(&orig, &rec, 0);
            assert!(sse1 * 10 < sse0 * 9, "DP ALF should cut SSE > 10% (before={sse0}, after={sse1})");

            alf_filter_picture(&mut rec_replay, &sqh, &ph);
            assert_eq!(rec.y_buf, rec_replay.y_buf);
        }
    }

    #[test]
    fn test_alf_history_tid_isolation_and_reuse() {
        fn assert_send_sync_static<T: Send + Sync + 'static>() {}
        assert_send_sync_static::<AlfHistory>();
        assert_send_sync_static::<AlfHistoryView>();

        let mut hist = AlfHistory::new();
        assert!(hist.view_for(PicType::P, 0, true).is_empty());

        let make_ph_with_filter = |is_ealf: bool, tag: i16| -> Avs3PicHdr {
            let mut ph = Avs3PicHdr::default();
            ph.alf.is_ealf = is_ealf;
            ph.alf.pic_enable = [true, true, false];
            ph.alf.luma_filter_num = 1;
            ph.alf.luma_coeff[0][0] = tag;
            ph.alf.chroma_coeff[0][0] = tag;
            ph
        };

        // Record tid=0, tid=1, tid=2, and non-matching is_ealf=false
        hist.record(PicType::I, 0, &make_ph_with_filter(true, 10));
        hist.record(PicType::B, 1, &make_ph_with_filter(true, 11));
        hist.record(PicType::B, 2, &make_ph_with_filter(true, 12));
        hist.record(PicType::B, 0, &make_ph_with_filter(false, 99));
        hist.record(PicType::B, 0, &make_ph_with_filter(true, 20));

        // I-frame must ALWAYS get an empty view
        assert!(hist.view_for(PicType::I, 0, true).is_empty());

        // tid=0 sees ONLY tid==0 matching is_ealf=true (20, 10 — most recent first)
        let v0 = hist.view_for(PicType::P, 0, true);
        assert_eq!(v0.luma.len(), 2);
        assert_eq!(v0.luma[0].0[0], 20);
        assert_eq!(v0.luma[1].0[0], 10);

        // tid=1 sees STRICTLY tid < 1 (i.e. tid==0 only: 20, 10 — NEVER 11 or 12!)
        let v1 = hist.view_for(PicType::B, 1, true);
        assert_eq!(v1.luma.len(), 2);
        assert_eq!(v1.luma[0].0[0], 20);
        assert_eq!(v1.luma[1].0[0], 10);

        // tid=2 sees STRICTLY tid < 2 (i.e. tid==0 and tid==1: 20, 11, 10 — NEVER 12!)
        let v2 = hist.view_for(PicType::B, 2, true);
        assert_eq!(v2.luma.len(), 3);
        assert_eq!(v2.luma[0].0[0], 20);
        assert_eq!(v2.luma[1].0[0], 11);
        assert_eq!(v2.luma[2].0[0], 10);

        // Verify per-layer FIFO cap of 4 and view cap of 4
        for tag in 30..42 {
            hist.record(PicType::P, 0, &make_ph_with_filter(true, tag));
        }
        assert!(hist.layers[0].len() <= ALF_HIST_LAYER_CAP);
        let v0_cap = hist.view_for(PicType::P, 0, true);
        assert_eq!(v0_cap.luma.len(), ALF_HIST_VIEW_MAX);
        assert_eq!(v0_cap.luma[0].0[0], 41);

        // Recording a new I-frame clears all prior history buckets first
        hist.record(PicType::I, 0, &make_ph_with_filter(true, 5));
        let total_entries: usize = hist.layers.iter().map(|b| b.len()).sum();
        assert_eq!(total_entries, 1);
        let v_after_i = hist.view_for(PicType::B, 1, true);
        assert_eq!(v_after_i.luma.len(), 1);
        assert_eq!(v_after_i.luma[0].0[0], 5);

        // End-to-end history reuse on a high-lambda frame: verify normative bounds & 0-LSB replay
        let (sqh, mut ph_ref, mut orig, mut rec_ref) =
            make_sqh_and_pics(192, 128, 8, false, true, true, true, 1, 1);
        fill_textured_pics(&mut orig, &mut rec_ref, 8);
        let mut rec_b = rec_ref.clone();
        alf_encode_picture(&orig, &mut rec_ref, &sqh, &mut ph_ref, 2.0);
        assert!(ph_ref.alf.pic_enable[0]);

        let mut hist2 = AlfHistory::new();
        hist2.record(PicType::I, 0, &ph_ref);
        let view = hist2.view_for(PicType::B, 1, true);
        assert!(!view.is_empty());

        let mut ph_b = ph_ref.clone();
        let mut rec_b_replay = rec_b.clone();
        let sse_before = plane_sse(&orig, &rec_b, 0);
        alf_encode_picture_with_hist(&orig, &mut rec_b, &sqh, &mut ph_b, 25.0, Some(&view));
        alf_filter_picture(&mut rec_b_replay, &sqh, &ph_b);
        assert_eq!(rec_b.y_buf, rec_b_replay.y_buf);
        assert_eq!(rec_b.u_buf, rec_b_replay.u_buf);
        assert_eq!(rec_b.v_buf, rec_b_replay.v_buf);
        if ph_b.alf.pic_enable[0] {
            assert!(plane_sse(&orig, &rec_b, 0) < sse_before);
            for fi in 0..ph_b.alf.luma_filter_num {
                let s = (6 + i32::from(ph_b.alf.luma_shift_minus6[fi])) as u32;
                let (lo, hi) = alf_coded_center_bounds(true, s);
                assert!((lo..=hi).contains(&i32::from(ph_b.alf.luma_coeff[fi][14])));
                assert!((0..=127).contains(&alf_reconstruct_center(&ph_b.alf.luma_coeff[fi], 14, s)));
            }
        }
    }

    #[test]
    fn test_alf_st_vs_par_with_history_exact() {
        let mt_par_for = |n: usize, job: std::sync::Arc<dyn Fn(usize) + Send + Sync + 'static>| {
            let handles: Vec<_> = (0..n)
                .map(|i| {
                    let j = std::sync::Arc::clone(&job);
                    std::thread::spawn(move || j(i))
                })
                .collect();
            for h in handles {
                h.join().expect("lf hist test thread panicked");
            }
        };

        for &(bd, is_ealf) in &[(8i32, false), (8, true), (10, false), (10, true)] {
            let (sqh, mut ph_base, mut orig, mut rec_base) =
                make_sqh_and_pics(256, 256, bd, false, true, is_ealf, false, 2, 2);
            ph_base.picture_qp = (32 + 8 * (bd - 8)) as u8;
            ph_base.chroma_quant_param_delta_cb = -1;
            ph_base.chroma_quant_param_delta_cr = 1;
            fill_textured_pics(&mut orig, &mut rec_base, bd);

            // Seed non-empty AlfHistory from an anchor frame encode
            let mut ph_anchor = ph_base.clone();
            let mut rec_anchor = rec_base.clone();
            alf_encode_picture(&orig, &mut rec_anchor, &sqh, &mut ph_anchor, 1.0);
            let mut hist = AlfHistory::new();
            hist.record(PicType::I, 0, &ph_anchor);
            let view = hist.view_for(PicType::B, 1, is_ealf);
            assert!(!view.is_empty());

            // Perturb rec slightly to simulate a B-frame with spatially varying error
            let shift = bd - 8;
            let max_pel = (1i32 << bd) - 1;
            for y in 0..256 {
                let ry = rec_base.y_offset(0, y as isize);
                for x in 0..256 {
                    let d = if ((x / 64) + (y / 64)) % 2 == 0 {
                        2i32 << shift
                    } else {
                        -(2i32 << shift)
                    };
                    rec_base.y_buf[ry + x] = (i32::from(rec_base.y_buf[ry + x]) + d).clamp(0, max_pel) as Pel;
                }
            }

            let mut ph_st = ph_base.clone();
            let mut rec_st = rec_base.clone();
            alf_encode_picture_with_hist(&orig, &mut rec_st, &sqh, &mut ph_st, 2.0, Some(&view));

            let mut ph_mt = ph_base.clone();
            let mut rec_mt = rec_base.clone();
            alf_encode_picture_par_with_hist(
                &orig,
                &mut rec_mt,
                &sqh,
                &mut ph_mt,
                2.0,
                &mt_par_for,
                Some(&view),
            );

            assert_eq!(
                format!("{:?}", ph_st.alf),
                format!("{:?}", ph_mt.alf),
                "ST vs PAR ph.alf mismatch (bd={bd}, ealf={is_ealf})"
            );
            assert_eq!(rec_st.y_buf, rec_mt.y_buf, "ST vs PAR y_buf mismatch (bd={bd}, ealf={is_ealf})");
            assert_eq!(rec_st.u_buf, rec_mt.u_buf, "ST vs PAR u_buf mismatch (bd={bd}, ealf={is_ealf})");
            assert_eq!(rec_st.v_buf, rec_mt.v_buf, "ST vs PAR v_buf mismatch (bd={bd}, ealf={is_ealf})");
        }
    }

    #[test]
    fn test_alf_history_no_cross_layer_eviction() {
        let make_ph = |is_ealf: bool, tag: i16| -> Avs3PicHdr {
            let mut ph = Avs3PicHdr::default();
            ph.alf.is_ealf = is_ealf;
            ph.alf.pic_enable = [true, true, true];
            ph.alf.luma_filter_num = 1;
            ph.alf.luma_coeff[0][0] = tag;
            ph.alf.chroma_coeff[0][0] = tag;
            ph.alf.chroma_coeff[1][0] = -tag;
            ph
        };

        for &is_ealf in &[false, true] {
            let mut hist = AlfHistory::new();
            // Seed tid=0, tid=1, tid=2 entries across two GOPs
            hist.record(PicType::I, 0, &make_ph(is_ealf, 1));
            hist.record(PicType::B, 0, &make_ph(is_ealf, 2));
            hist.record(PicType::B, 1, &make_ph(is_ealf, 10));
            hist.record(PicType::B, 2, &make_ph(is_ealf, 20));
            hist.record(PicType::B, 2, &make_ph(is_ealf, 21));

            let view_tid3_before = hist.view_for(PicType::B, 3, is_ealf);
            let view_tid2_before = hist.view_for(PicType::B, 2, is_ealf);
            let view_tid1_before = hist.view_for(PicType::B, 1, is_ealf);
            assert_eq!(view_tid3_before.luma.len(), 4);
            assert_eq!(view_tid3_before.luma[0].0[0], 21);
            assert_eq!(view_tid3_before.luma[1].0[0], 20);
            assert_eq!(view_tid3_before.luma[2].0[0], 10);
            assert_eq!(view_tid3_before.luma[3].0[0], 2);

            // Push 12 tid=3 records (would overflow any shared global FIFO)
            for tag in 30..42 {
                hist.record(PicType::B, 3, &make_ph(is_ealf, tag));
                // Every intermediate sequential record MUST leave views for tid <= 3 100% unchanged!
                assert_eq!(hist.view_for(PicType::B, 3, is_ealf), view_tid3_before);
                assert_eq!(hist.view_for(PicType::B, 2, is_ealf), view_tid2_before);
                assert_eq!(hist.view_for(PicType::B, 1, is_ealf), view_tid1_before);
            }
            assert_eq!(hist.layers[3].len(), ALF_HIST_LAYER_CAP);

            // And tid=4 sees the latest 4 entries across layers 0..4 (all from tid=3 here: 41, 40, 39, 38)
            let view_tid4 = hist.view_for(PicType::B, 4, is_ealf);
            assert_eq!(view_tid4.luma.len(), 4);
            assert_eq!(view_tid4.luma[0].0[0], 41);
            assert_eq!(view_tid4.luma[3].0[0], 38);
        }
    }
}
