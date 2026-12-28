//! Normative AVS3 In-Loop Deblocking Filter (T/AI 109.2-2021 Section 9.10,
//! Table 120, and Figure 41).

use crate::simd::{
    dbf_chroma_hor_edge_batch, dbf_chroma_ver_edge_batch, dbf_luma_hor_edge_batch,
    dbf_luma_ver_edge_batch,
};
use crate::tables::derive_chroma_qp;
use crate::types::{
    clip3, is_intra_like, Avs3Pic, Avs3PicHdr, Avs3Sqh, Dpb, Mv, Pel, PredMode, ScuHot, COMP_U,
    COMP_V,
};

/* =========================================================================
 * Table 120: Alpha' and Beta' Threshold Tables (Section 9.10.4)
 * ========================================================================= */

const DBF_ALPHA_TAB: [u8; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4,
    4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 10, 11, 12, 13, 15, 16, 17, 19, 21, 23, 25, 27, 29, 32, 35,
    38, 41, 45, 49, 54, 59,
];

const DBF_BETA_TAB: [u8; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
    4, 4, 5, 5, 5, 6, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 23,
    24, 24, 25, 25, 26, 27,
];

/* =========================================================================
 * Section 9.10.4: Boundary Strength Helpers
 * ========================================================================= */

#[inline]
fn get_ref_slot_safe(dpb: Option<&Dpb>, list: usize, ref_idx: i8) -> Option<usize> {
    let d = dpb?;
    if ref_idx < 0 || (ref_idx as usize) >= d.num_ref_list[list] {
        return None;
    }
    d.ref_list[list][ref_idx as usize]
}

#[inline]
fn same_mv_and_ref(rp: Option<usize>, mvp: Mv, rq: Option<usize>, mvq: Mv) -> bool {
    match (rp, rq) {
        (None, None) => true,
        (Some(a), Some(b)) if a == b => {
            (mvp.x as i32 - mvq.x as i32).abs() < 4 && (mvp.y as i32 - mvq.y as i32).abs() < 4
        }
        _ => false,
    }
}

#[inline]
fn is_bs_zero_by_cu(hp: &ScuHot, hq: &ScuHot, dpb: Option<&Dpb>) -> bool {
    /* Condition a): Both CUs have all zero quantized transform coeffs */
    if hp.cbf_y() != 0 || hq.cbf_y() != 0 {
        return false;
    }
    /* Condition b): Neither CU is Intra (or IBC per Section 9.10.4 b)) */
    if is_intra_like(hp.pred_mode()) || is_intra_like(hq.pred_mode()) {
        return false;
    }
    /* Condition c): Motion similarity between 4x4 luma blocks BP and BQ */
    let p_r0 = get_ref_slot_safe(dpb, 0, hp.ref_idx[0]);
    let p_r1 = get_ref_slot_safe(dpb, 1, hp.ref_idx[1]);
    let q_r0 = get_ref_slot_safe(dpb, 0, hq.ref_idx[0]);
    let q_r1 = get_ref_slot_safe(dpb, 1, hq.ref_idx[1]);

    let p_mv0 = hp.mv[0];
    let p_mv1 = hp.mv[1];
    let q_mv0 = hq.mv[0];
    let q_mv1 = hq.mv[1];

    if same_mv_and_ref(p_r0, p_mv0, q_r0, q_mv0) && same_mv_and_ref(p_r1, p_mv1, q_r1, q_mv1) {
        return true;
    }

    if p_r0 != q_r0
        && p_r1 != q_r1
        && same_mv_and_ref(p_r0, p_mv0, q_r1, q_mv1)
        && same_mv_and_ref(q_r0, q_mv0, p_r1, p_mv1)
    {
        return true;
    }

    false
}

/* =========================================================================
 * Luma & Chroma Edge Drivers (Section 9.10.1 & Figure 41, AVX2 Batched)
 * ========================================================================= */

fn compute_luma_edge_params(
    pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    dpb: Option<&Dpb>,
    x: usize,
    y: usize,
    is_ver: bool,
) -> (usize, [i32; 8], [i32; 8], u8) {
    let bd_shift = sqh.bit_depth - 8;
    let qp_bd_off = 8 * bd_shift;
    let cplf = sqh.cross_patch_loop_filter_enable_flag != 0;

    let len = if is_ver {
        (pic.coded_h - y).min(8)
    } else {
        (pic.coded_w - x).min(8)
    };

    let mut alpha = [0i32; 8];
    let mut beta = [0i32; 8];
    let mut active_mask = 0u8;

    for k in 0..len {
        let (px, py, qx, qy) = if is_ver {
            (x - 1, y + k, x, y + k)
        } else {
            (x + k, y - 1, x + k, y)
        };

        let scu_p = pic.scu_idx(px, py);
        let scu_q = pic.scu_idx(qx, qy);
        let hp = pic.scu_hot[scu_p];
        let hq = pic.scu_hot[scu_q];

        if !cplf && hp.patch_id != hq.patch_id {
            continue;
        }
        if pic.scu_cu_id[scu_p] == pic.scu_cu_id[scu_q] {
            continue;
        }
        /* Section 9.10.2 p.369: Skip deblocking on boundaries of ISC CUs */
        if hp.pred_mode() == PredMode::Isc as u8 || hq.pred_mode() == PredMode::Isc as u8 {
            continue;
        }
        if is_bs_zero_by_cu(&hp, &hq, dpb) {
            continue;
        }

        let qp_av = (hp.qp as i32 + hq.qp as i32 + 1) >> 1;
        let idx_a = clip3(0, 63, qp_av - qp_bd_off + ph.alpha_c_offset as i32) as usize;
        let idx_b = clip3(0, 63, qp_av - qp_bd_off + ph.beta_offset as i32) as usize;
        alpha[k] = (DBF_ALPHA_TAB[idx_a] as i32) << bd_shift;
        beta[k] = (DBF_BETA_TAB[idx_b] as i32) << bd_shift;
        active_mask |= 1u8 << k;
    }

    (len, alpha, beta, active_mask)
}

fn deblock_luma_edge(
    pic: &mut Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    dpb: Option<&Dpb>,
    x: usize,
    y: usize,
    is_ver: bool,
) {
    let (len, alpha, beta, active_mask) = compute_luma_edge_params(pic, sqh, ph, dpb, x, y, is_ver);
    if active_mask == 0 {
        return;
    }

    let dbf_type = ph.deblocking_filter_type;
    let q0_base = pic.y_origin + y * pic.stride_y + x;
    if is_ver {
        dbf_luma_ver_edge_batch(
            &mut pic.y_buf,
            pic.stride_y,
            q0_base,
            len,
            &alpha,
            &beta,
            active_mask,
            dbf_type,
        );
    } else {
        dbf_luma_hor_edge_batch(
            &mut pic.y_buf,
            pic.stride_y,
            q0_base,
            len,
            &alpha,
            &beta,
            active_mask,
            dbf_type,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_chroma_edge_params(
    pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    dpb: Option<&Dpb>,
    comp: usize,
    cx: usize,
    cy: usize,
    is_ver: bool,
) -> (usize, [i32; 8], [i32; 8], u8) {
    let bd_shift = sqh.bit_depth - 8;
    let qp_bd_off = 8 * bd_shift;
    let cplf = sqh.cross_patch_loop_filter_enable_flag != 0;
    let c_delta = if comp == COMP_U {
        ph.chroma_quant_param_delta_cb as i32
    } else {
        ph.chroma_quant_param_delta_cr as i32
    };

    let cw = pic.coded_w >> 1;
    let ch = pic.coded_h >> 1;
    let len = if is_ver {
        (ch - cy).min(8)
    } else {
        (cw - cx).min(8)
    };

    let mut alpha = [0i32; 8];
    let mut beta = [0i32; 8];
    let mut active_mask = 0u8;

    for k in 0..len {
        let (c_px, c_py, c_qx, c_qy) = if is_ver {
            (cx - 1, cy + k, cx, cy + k)
        } else {
            (cx + k, cy - 1, cx + k, cy)
        };

        let scu_p = pic.scu_idx(c_px << 1, c_py << 1);
        let scu_q = pic.scu_idx(c_qx << 1, c_qy << 1);
        let hp = pic.scu_hot[scu_p];
        let hq = pic.scu_hot[scu_q];

        if !cplf && hp.patch_id != hq.patch_id {
            continue;
        }
        if pic.scu_cu_id[scu_p] == pic.scu_cu_id[scu_q] {
            continue;
        }
        /* Section 9.10.2 p.369: Skip deblocking on boundaries of ISC CUs */
        if hp.pred_mode() == PredMode::Isc as u8 || hq.pred_mode() == PredMode::Isc as u8 {
            continue;
        }
        if is_bs_zero_by_cu(&hp, &hq, dpb) {
            continue;
        }

        let qp_p = derive_chroma_qp(hp.qp as i32, c_delta, sqh.bit_depth);
        let qp_q = derive_chroma_qp(hq.qp as i32, c_delta, sqh.bit_depth);
        let qp_av = (qp_p + qp_q + 1) >> 1;
        let idx_a = clip3(0, 63, qp_av - qp_bd_off + ph.alpha_c_offset as i32) as usize;
        let idx_b = clip3(0, 63, qp_av - qp_bd_off + ph.beta_offset as i32) as usize;
        alpha[k] = (DBF_ALPHA_TAB[idx_a] as i32) << bd_shift;
        beta[k] = (DBF_BETA_TAB[idx_b] as i32) << bd_shift;
        active_mask |= 1u8 << k;
    }

    (len, alpha, beta, active_mask)
}

#[allow(clippy::too_many_arguments)]
fn deblock_chroma_edge(
    pic: &mut Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    dpb: Option<&Dpb>,
    comp: usize,
    cx: usize,
    cy: usize,
    is_ver: bool,
) {
    let (len, alpha, beta, active_mask) =
        compute_chroma_edge_params(pic, sqh, ph, dpb, comp, cx, cy, is_ver);
    if active_mask == 0 {
        return;
    }

    let dbf_type = ph.deblocking_filter_type;
    let q0_base = pic.c_origin + cy * pic.stride_c + cx;
    let stride_c = pic.stride_c;
    let plane = if comp == COMP_U {
        &mut pic.u_buf
    } else {
        &mut pic.v_buf
    };
    if is_ver {
        dbf_chroma_ver_edge_batch(
            plane,
            stride_c,
            q0_base,
            len,
            &alpha,
            &beta,
            active_mask,
            dbf_type,
        );
    } else {
        dbf_chroma_hor_edge_batch(
            plane,
            stride_c,
            q0_base,
            len,
            &alpha,
            &beta,
            active_mask,
            dbf_type,
        );
    }
}

/// Apply normative AVS3 Deblocking Filter in-place to `pic` (Section 9.10).
/// No-op when `ph.deblocking_filter_disable_flag != 0`.
pub fn deblock_pic(pic: &mut Avs3Pic, sqh: &Avs3Sqh, ph: &Avs3PicHdr, dpb: Option<&Dpb>) {
    if ph.deblocking_filter_disable_flag != 0 {
        return;
    }

    /* Section 9.10.1 & Figure 41:
     * For each 8x8 filtering block (bx, by) in raster order:
     *   1) Filter RIGHT vertical edge (x = bx + 8, if < coded_w)
     *   2) Filter TOP horizontal edge (y = by, if > 0) */
    let coded_w = pic.coded_w;
    let coded_h = pic.coded_h;
    for by in (0..coded_h).step_by(8) {
        for bx in (0..coded_w).step_by(8) {
            if bx + 8 < coded_w {
                deblock_luma_edge(pic, sqh, ph, dpb, bx + 8, by, true);
            }
            if by > 0 {
                deblock_luma_edge(pic, sqh, ph, dpb, bx, by, false);
            }
        }
    }

    let cw = coded_w >> 1;
    let ch = coded_h >> 1;
    for comp in [COMP_U, COMP_V] {
        for by in (0..ch).step_by(8) {
            for bx in (0..cw).step_by(8) {
                if bx + 8 < cw {
                    deblock_chroma_edge(pic, sqh, ph, dpb, comp, bx + 8, by, true);
                }
                if by > 0 {
                    deblock_chroma_edge(pic, sqh, ph, dpb, comp, bx, by, false);
                }
            }
        }
    }
}

/* =========================================================================
 * P2-2: 0B-Exact Two-Pass Row-Band Parallel DBF Kernels (Zero-unsafe)
 *
 * Normative AVS3 DBF edges sit on 8-pel grids with max read radius 4 (`p3..q3`)
 * and max write radius 3 (`p2..q2`), so:
 *   - Pass 1 (all vertical edges across 8-pel row bands `[y0..y1)`) has zero
 *     inter-band overlap and zero dependency on any horizontal edge;
 *   - Pass 2 (all horizontal edges `y in [e0..e1)` at 8-pel steps, `e0 >= 8`)
 *     only reads/writes rows `[e0 - 4 .. e1 - 4)`, which are 100% disjoint across
 *     bands and 0B bit-exact to Figure 41 raster order!
 * ========================================================================= */

/// Pass 1 (Vertical): Deblock all vertical luma edges in row band `[y0..y1)`
/// (`y0` multiple of 8, `y1 <= pic.coded_h`). Copies source rows from `pic.y_buf`
/// into `band_buf` (resized to `(y1 - y0) * pic.stride_y`) and filters in-place.
pub fn deblock_luma_ver_band(
    pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    dpb: Option<&Dpb>,
    y0: usize,
    y1: usize,
    band_buf: &mut Vec<Pel>,
) {
    let stride = pic.stride_y;
    let src_off = (pic.margin_y + y0) * stride;
    let n_elems = (y1 - y0) * stride;
    band_buf.resize(n_elems, 0);
    band_buf.copy_from_slice(&pic.y_buf[src_off..src_off + n_elems]);

    let coded_w = pic.coded_w;
    let dbf_type = ph.deblocking_filter_type;
    for by in (y0..y1).step_by(8) {
        let local_row = (by - y0) * stride + pic.margin_y;
        for bx in (0..coded_w).step_by(8) {
            if bx + 8 < coded_w {
                let x = bx + 8;
                let (len, alpha, beta, active_mask) =
                    compute_luma_edge_params(pic, sqh, ph, dpb, x, by, true);
                if active_mask != 0 {
                    dbf_luma_ver_edge_batch(
                        band_buf,
                        stride,
                        local_row + x,
                        len,
                        &alpha,
                        &beta,
                        active_mask,
                        dbf_type,
                    );
                }
            }
        }
    }
}

/// Pass 2 (Horizontal): Deblock all horizontal luma edges `by in (e0..e1).step_by(8)`
/// (`e0 >= 8`, `e0` and `e1` multiples of 8, `e1 <= ((pic.coded_h + 7) & !7)`).
/// Copies rows `[e0 - 4 .. e1 - 4)` from `pic.y_buf` into `band_buf` and filters in-place.
pub fn deblock_luma_hor_band(
    pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    dpb: Option<&Dpb>,
    e0: usize,
    e1: usize,
    band_buf: &mut Vec<Pel>,
) {
    let stride = pic.stride_y;
    let r0 = e0 - 4;
    let r1 = e1 - 4;
    let src_off = (pic.margin_y + r0) * stride;
    let n_elems = (r1 - r0) * stride;
    band_buf.resize(n_elems, 0);
    band_buf.copy_from_slice(&pic.y_buf[src_off..src_off + n_elems]);

    let coded_w = pic.coded_w;
    let dbf_type = ph.deblocking_filter_type;
    for by in (e0..e1).step_by(8) {
        if by >= pic.coded_h {
            break;
        }
        let local_row = (by - r0) * stride + pic.margin_y;
        for bx in (0..coded_w).step_by(8) {
            let (len, alpha, beta, active_mask) =
                compute_luma_edge_params(pic, sqh, ph, dpb, bx, by, false);
            if active_mask != 0 {
                dbf_luma_hor_edge_batch(
                    band_buf,
                    stride,
                    local_row + bx,
                    len,
                    &alpha,
                    &beta,
                    active_mask,
                    dbf_type,
                );
            }
        }
    }
}

/// Pass 1 (Vertical): Deblock all vertical chroma (`comp` = `COMP_U` or `COMP_V`) edges
/// in chroma row band `[cy0..cy1)` (`cy0` multiple of 8, `cy1 <= pic.coded_h >> 1`).
#[allow(clippy::too_many_arguments)]
pub fn deblock_chroma_ver_band(
    pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    dpb: Option<&Dpb>,
    comp: usize,
    cy0: usize,
    cy1: usize,
    band_buf: &mut Vec<Pel>,
) {
    let stride = pic.stride_c;
    let src_off = (pic.margin_c + cy0) * stride;
    let n_elems = (cy1 - cy0) * stride;
    let src_plane = if comp == COMP_U {
        &pic.u_buf
    } else {
        &pic.v_buf
    };
    band_buf.resize(n_elems, 0);
    band_buf.copy_from_slice(&src_plane[src_off..src_off + n_elems]);

    let cw = pic.coded_w >> 1;
    let dbf_type = ph.deblocking_filter_type;
    for by in (cy0..cy1).step_by(8) {
        let local_row = (by - cy0) * stride + pic.margin_c;
        for bx in (0..cw).step_by(8) {
            if bx + 8 < cw {
                let cx = bx + 8;
                let (len, alpha, beta, active_mask) =
                    compute_chroma_edge_params(pic, sqh, ph, dpb, comp, cx, by, true);
                if active_mask != 0 {
                    dbf_chroma_ver_edge_batch(
                        band_buf,
                        stride,
                        local_row + cx,
                        len,
                        &alpha,
                        &beta,
                        active_mask,
                        dbf_type,
                    );
                }
            }
        }
    }
}

/// Pass 2 (Horizontal): Deblock all horizontal chroma (`comp` = `COMP_U` or `COMP_V`) edges
/// `by in (e0..e1).step_by(8)` (`e0 >= 8`, multiples of 8).
#[allow(clippy::too_many_arguments)]
pub fn deblock_chroma_hor_band(
    pic: &Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    dpb: Option<&Dpb>,
    comp: usize,
    e0: usize,
    e1: usize,
    band_buf: &mut Vec<Pel>,
) {
    let stride = pic.stride_c;
    let r0 = e0 - 4;
    let r1 = e1 - 4;
    let src_off = (pic.margin_c + r0) * stride;
    let n_elems = (r1 - r0) * stride;
    let src_plane = if comp == COMP_U {
        &pic.u_buf
    } else {
        &pic.v_buf
    };
    band_buf.resize(n_elems, 0);
    band_buf.copy_from_slice(&src_plane[src_off..src_off + n_elems]);

    let cw = pic.coded_w >> 1;
    let ch = pic.coded_h >> 1;
    let dbf_type = ph.deblocking_filter_type;
    for by in (e0..e1).step_by(8) {
        if by >= ch {
            break;
        }
        let local_row = (by - r0) * stride + pic.margin_c;
        for bx in (0..cw).step_by(8) {
            let (len, alpha, beta, active_mask) =
                compute_chroma_edge_params(pic, sqh, ph, dpb, comp, bx, by, false);
            if active_mask != 0 {
                dbf_chroma_hor_edge_batch(
                    band_buf,
                    stride,
                    local_row + bx,
                    len,
                    &alpha,
                    &beta,
                    active_mask,
                    dbf_type,
                );
            }
        }
    }
}

/// Compute 8-row-aligned vertical band ranges `[y0..y1)` covering `[0..height)` across `num_bands`.
pub fn dbf_ver_band_ranges(height: usize, max_bands: usize) -> Vec<(usize, usize)> {
    let n_blocks = (height + 7) / 8;
    if n_blocks == 0 {
        return Vec::new();
    }
    let nb = max_bands.clamp(1, n_blocks);
    let mut ranges = Vec::with_capacity(nb);
    let base = n_blocks / nb;
    let rem = n_blocks % nb;
    let mut cur = 0usize;
    for b in 0..nb {
        let cnt = base + usize::from(b < rem);
        let y0 = cur * 8;
        cur += cnt;
        let y1 = (cur * 8).min(height);
        if y0 < y1 {
            ranges.push((y0, y1));
        }
    }
    ranges
}

/// Compute 8-row-aligned horizontal-edge band ranges `(e0, e1)` covering edges `8, 16, ..., < height`.
/// Each band `(e0, e1)` processes edges `by in (e0..e1).step_by(8)` and maps to rows `[e0 - 4 .. e1 - 4)`.
pub fn dbf_hor_edge_ranges(height: usize, max_bands: usize) -> Vec<(usize, usize)> {
    if height <= 8 {
        return Vec::new();
    }
    let n_edges = (height - 1) / 8; // edges at 8, 16, ..., 8 * n_edges
    if n_edges == 0 {
        return Vec::new();
    }
    let nb = max_bands.clamp(1, n_edges);
    let mut ranges = Vec::with_capacity(nb);
    let base = n_edges / nb;
    let rem = n_edges % nb;
    let mut cur = 1usize; // first edge is 1 * 8 = 8
    for b in 0..nb {
        let cnt = base + usize::from(b < rem);
        let e0 = cur * 8;
        cur += cnt;
        let e1 = cur * 8;
        if e0 < e1 {
            ranges.push((e0, e1));
        }
    }
    ranges
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hls::{pic_hdr_init, sqh_init};
    use crate::types::{Avs3Cfg, PicType, PredMode};

    #[test]
    fn test_dbf_step_edge_filtering() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 32;
        cfg.height = 32;
        cfg.dbf_enable = true;
        let sqh = sqh_init(&cfg).unwrap();
        let ph = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 36);
        let mut pic = Avs3Pic::new(32, 32, 128, 8, true);

        for y in 0..32 {
            for x in 0..32 {
                let off = pic.y_offset(x as isize, y as isize);
                pic.y_buf[off] = if x < 16 { 100 } else { 106 };
                let scu = pic.scu_idx(x, y);
                pic.scu_cu_id[scu] = if x < 16 { 1 } else { 2 };
                pic.scu_hot[scu].set_pred_mode(PredMode::Intra as u8);
                pic.scu_hot[scu].qp = 36;
                pic.scu_hot[scu].set_cbf_y(1);
            }
        }

        deblock_pic(&mut pic, &sqh, &ph, None);
        assert_eq!(pic.y_pixel(7, 0), 100);
        assert_eq!(pic.y_pixel(8, 0), 100);
        assert!(pic.y_pixel(15, 0) > 100);
        assert!(pic.y_pixel(16, 0) < 106);
    }

    #[test]
    fn test_dbf_non_mod16_and_cross_patch() {
        for &cplf in &[false, true] {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 136;
            cfg.height = 136;
            cfg.dbf_enable = true;
            cfg.cross_patch_lf = cplf;
            let sqh = sqh_init(&cfg).unwrap();
            let ph = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 36);
            let mut pic = Avs3Pic::new(136, 136, 128, 8, true);

            for y in 0..136 {
                for x in 0..136 {
                    let off = pic.y_offset(x as isize, y as isize);
                    pic.y_buf[off] = if x < 64 { 90 } else { 96 };
                    let scu = pic.scu_idx(x, y);
                    pic.scu_cu_id[scu] = if x < 64 { 1 } else { 2 };
                    pic.scu_hot[scu].patch_id = if x < 64 { 0 } else { 1 };
                    pic.scu_hot[scu].set_pred_mode(PredMode::Intra as u8);
                    pic.scu_hot[scu].qp = 36;
                    pic.scu_hot[scu].set_cbf_y(1);
                }
            }
            for y in 0..68 {
                for x in 0..68 {
                    let off = pic.c_offset(x as isize, y as isize);
                    pic.u_buf[off] = if x < 32 { 120 } else { 126 };
                    pic.v_buf[off] = if y < 32 { 120 } else { 126 };
                }
            }

            deblock_pic(&mut pic, &sqh, &ph, None);
            if cplf {
                assert!(pic.y_pixel(63, 0) > 90);
                assert!(pic.u_pixel(31, 67) > 120);
            } else {
                assert_eq!(pic.y_pixel(63, 0), 90);
                assert_eq!(pic.u_pixel(31, 67), 120);
            }
        }
    }

    #[test]
    fn test_dbf_skips_isc_edges() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 32;
        cfg.height = 32;
        cfg.dbf_enable = true;
        cfg.isc_enable = true;
        let sqh = sqh_init(&cfg).unwrap();
        let ph = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 36);
        let mut pic = Avs3Pic::new(32, 32, 128, 8, true);

        for y in 0..32 {
            for x in 0..32 {
                let off = pic.y_offset(x as isize, y as isize);
                pic.y_buf[off] = if x < 16 { 100 } else { 106 };
                let scu = pic.scu_idx(x, y);
                pic.scu_cu_id[scu] = if x < 16 { 1 } else { 2 };
                pic.scu_hot[scu].set_pred_mode(if x < 16 {
                    PredMode::Intra as u8
                } else {
                    PredMode::Isc as u8
                });
                pic.scu_hot[scu].qp = 36;
                pic.scu_hot[scu].set_cbf_y(if x < 16 { 1 } else { 0 });
            }
        }
        for y in 0..16 {
            for x in 0..16 {
                let off = pic.c_offset(x as isize, y as isize);
                pic.u_buf[off] = if x < 8 { 120 } else { 126 };
                pic.v_buf[off] = if x < 8 { 120 } else { 126 };
            }
        }

        deblock_pic(&mut pic, &sqh, &ph, None);
        assert_eq!(pic.y_pixel(15, 0), 100);
        assert_eq!(pic.y_pixel(16, 0), 106);
        assert_eq!(pic.u_pixel(7, 0), 120);
        assert_eq!(pic.u_pixel(8, 0), 126);
    }

    #[test]
    fn test_p2_dbf_two_pass_parallel_bit_exact() {
        for &(w, h, bd, dbf_type, cplf) in &[
            (136usize, 136usize, 8i32, 1u8, false),
            (136, 136, 8, 0, true),
            (320, 192, 10, 1, true),
            (256, 128, 8, 1, false),
        ] {
            let mut cfg = Avs3Cfg::default();
            cfg.width = w;
            cfg.height = h;
            cfg.bit_depth = bd;
            cfg.sample_precision = bd;
            cfg.dbf_enable = true;
            cfg.dbf_type = dbf_type;
            cfg.cross_patch_lf = cplf;
            let sqh = sqh_init(&cfg).unwrap();
            let ph = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 32 + 8 * (bd - 8));
            let mut pic_st = Avs3Pic::new(w, h, 128, bd, true);
            let max_v = ((1u32 << bd) - 1) as Pel;
            let sh = (bd - 8) as u32;

            for y in 0..pic_st.coded_h {
                for x in 0..pic_st.coded_w {
                    let bx = x >> 3;
                    let by = y >> 3;
                    let step_v = (((bx * 37 + by * 53 + (x & 7) * 3 + (y & 7) * 2) & 0xFF) as u32) << sh;
                    let off = pic_st.y_offset(x as isize, y as isize);
                    pic_st.y_buf[off] = step_v.min(max_v as u32) as Pel;
                    let scu = pic_st.scu_idx(x, y);
                    pic_st.scu_cu_id[scu] = ((by * 64 + bx) as u32) + 1;
                    pic_st.scu_hot[scu].patch_id = u16::from(x >= (w / 2));
                    pic_st.scu_hot[scu].set_pred_mode(if (bx + by) % 11 == 0 {
                        PredMode::Isc as u8
                    } else {
                        PredMode::Intra as u8
                    });
                    pic_st.scu_hot[scu].qp = (32 + 8 * (bd - 8) + ((bx ^ by) & 3) as i32) as u8;
                    pic_st.scu_hot[scu].set_cbf_y(1);
                }
            }
            for y in 0..(pic_st.coded_h >> 1) {
                for x in 0..(pic_st.coded_w >> 1) {
                    let off = pic_st.c_offset(x as isize, y as isize);
                    pic_st.u_buf[off] = ((((x * 7 + y * 11 + ((x >> 3) * 29)) & 0xFF) as u32) << sh)
                        .min(max_v as u32) as Pel;
                    pic_st.v_buf[off] = ((((x * 13 + y * 5 + ((y >> 3) * 31)) & 0xFF) as u32) << sh)
                        .min(max_v as u32) as Pel;
                }
            }

            let mut pic_mt = pic_st.clone();
            deblock_pic(&mut pic_st, &sqh, &ph, None);

            // Simulate 4-way two-pass parallel DBF using our band kernels
            let sqh_r = &sqh;
            let ph_r = &ph;
            let y_ver_ranges = dbf_ver_band_ranges(pic_mt.coded_h, 4);
            let mut y_bands: Vec<Vec<Pel>> = vec![Vec::new(); y_ver_ranges.len()];
            std::thread::scope(|s| {
                let p_ref = &pic_mt;
                for (buf, &(y0, y1)) in y_bands.iter_mut().zip(y_ver_ranges.iter()) {
                    s.spawn(move || deblock_luma_ver_band(p_ref, sqh_r, ph_r, None, y0, y1, buf));
                }
            });
            for (buf, &(y0, y1)) in y_bands.iter().zip(y_ver_ranges.iter()) {
                let off = (pic_mt.margin_y + y0) * pic_mt.stride_y;
                pic_mt.y_buf[off..off + (y1 - y0) * pic_mt.stride_y].copy_from_slice(buf);
            }

            let y_hor_ranges = dbf_hor_edge_ranges(pic_mt.coded_h, 4);
            let mut y_hbands: Vec<Vec<Pel>> = vec![Vec::new(); y_hor_ranges.len()];
            std::thread::scope(|s| {
                let p_ref = &pic_mt;
                for (buf, &(e0, e1)) in y_hbands.iter_mut().zip(y_hor_ranges.iter()) {
                    s.spawn(move || deblock_luma_hor_band(p_ref, sqh_r, ph_r, None, e0, e1, buf));
                }
            });
            for (buf, &(e0, e1)) in y_hbands.iter().zip(y_hor_ranges.iter()) {
                let off = (pic_mt.margin_y + e0 - 4) * pic_mt.stride_y;
                pic_mt.y_buf[off..off + (e1 - e0) * pic_mt.stride_y].copy_from_slice(buf);
            }

            let ch = pic_mt.coded_h >> 1;
            let c_ver_ranges = dbf_ver_band_ranges(ch, 4);
            let c_hor_ranges = dbf_hor_edge_ranges(ch, 4);
            for comp in [COMP_U, COMP_V] {
                let mut cbands: Vec<Vec<Pel>> = vec![Vec::new(); c_ver_ranges.len()];
                std::thread::scope(|s| {
                    let p_ref = &pic_mt;
                    for (buf, &(y0, y1)) in cbands.iter_mut().zip(c_ver_ranges.iter()) {
                        s.spawn(move || deblock_chroma_ver_band(p_ref, sqh_r, ph_r, None, comp, y0, y1, buf));
                    }
                });
                let stride_c = pic_mt.stride_c;
                let margin_c = pic_mt.margin_c;
                let dst_plane = if comp == COMP_U { &mut pic_mt.u_buf } else { &mut pic_mt.v_buf };
                for (buf, &(y0, y1)) in cbands.iter().zip(c_ver_ranges.iter()) {
                    let off = (margin_c + y0) * stride_c;
                    dst_plane[off..off + (y1 - y0) * stride_c].copy_from_slice(buf);
                }

                let mut chbands: Vec<Vec<Pel>> = vec![Vec::new(); c_hor_ranges.len()];
                std::thread::scope(|s| {
                    let p_ref = &pic_mt;
                    for (buf, &(e0, e1)) in chbands.iter_mut().zip(c_hor_ranges.iter()) {
                        s.spawn(move || deblock_chroma_hor_band(p_ref, sqh_r, ph_r, None, comp, e0, e1, buf));
                    }
                });
                let dst_plane = if comp == COMP_U { &mut pic_mt.u_buf } else { &mut pic_mt.v_buf };
                for (buf, &(e0, e1)) in chbands.iter().zip(c_hor_ranges.iter()) {
                    let off = (margin_c + e0 - 4) * stride_c;
                    dst_plane[off..off + (e1 - e0) * stride_c].copy_from_slice(buf);
                }
            }

            assert_eq!(pic_st.y_buf, pic_mt.y_buf, "DBF 2-pass parallel Y mismatch {w}x{h} {bd}b t={dbf_type} cplf={cplf}");
            assert_eq!(pic_st.u_buf, pic_mt.u_buf, "DBF 2-pass parallel U mismatch {w}x{h} {bd}b t={dbf_type} cplf={cplf}");
            assert_eq!(pic_st.v_buf, pic_mt.v_buf, "DBF 2-pass parallel V mismatch {w}x{h} {bd}b t={dbf_type} cplf={cplf}");
        }
    }
}
