//! Normative AVS3 In-Loop Deblocking Filter (T/AI 109.2-2021 Section 9.10,
//! Table 120, and Figure 41).

use crate::simd::{
    dbf_chroma_hor_edge_batch, dbf_chroma_ver_edge_batch, dbf_luma_hor_edge_batch,
    dbf_luma_ver_edge_batch,
};
use crate::tables::derive_chroma_qp;
use crate::types::{
    clip3, is_intra_like, Avs3Pic, Avs3PicHdr, Avs3Sqh, Dpb, Mv, PredMode, COMP_U, COMP_V,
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

fn is_bs_zero_by_cu(pic: &Avs3Pic, dpb: Option<&Dpb>, scu_p: usize, scu_q: usize) -> bool {
    /* Condition a): Both CUs have all zero quantized transform coeffs */
    if pic.cbf_y[scu_p] != 0 || pic.cbf_y[scu_q] != 0 {
        return false;
    }
    /* Condition b): Neither CU is Intra (or IBC per Section 9.10.4 b)) */
    if is_intra_like(pic.pred_mode[scu_p]) || is_intra_like(pic.pred_mode[scu_q]) {
        return false;
    }
    /* Condition c): Motion similarity between 4x4 luma blocks BP and BQ */
    let p_r0 = get_ref_slot_safe(dpb, 0, pic.ref_idx[0][scu_p]);
    let p_r1 = get_ref_slot_safe(dpb, 1, pic.ref_idx[1][scu_p]);
    let q_r0 = get_ref_slot_safe(dpb, 0, pic.ref_idx[0][scu_q]);
    let q_r1 = get_ref_slot_safe(dpb, 1, pic.ref_idx[1][scu_q]);

    let p_mv0 = pic.mv[0][scu_p];
    let p_mv1 = pic.mv[1][scu_p];
    let q_mv0 = pic.mv[0][scu_q];
    let q_mv1 = pic.mv[1][scu_q];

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

fn deblock_luma_edge(
    pic: &mut Avs3Pic,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    dpb: Option<&Dpb>,
    x: usize,
    y: usize,
    is_ver: bool,
) {
    let bd_shift = sqh.bit_depth - 8;
    let qp_bd_off = 8 * bd_shift;
    let dbf_type = ph.deblocking_filter_type;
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

        if !cplf && pic.patch_id[scu_p] != pic.patch_id[scu_q] {
            continue;
        }
        if pic.cu_id[scu_p] == pic.cu_id[scu_q] {
            continue;
        }
        /* Section 9.10.2 p.369: Skip deblocking on boundaries of ISC CUs */
        if pic.pred_mode[scu_p] == PredMode::Isc as u8
            || pic.pred_mode[scu_q] == PredMode::Isc as u8
        {
            continue;
        }
        if is_bs_zero_by_cu(pic, dpb, scu_p, scu_q) {
            continue;
        }

        let qp_av = (pic.qp_map[scu_p] as i32 + pic.qp_map[scu_q] as i32 + 1) >> 1;
        let idx_a = clip3(0, 63, qp_av - qp_bd_off + ph.alpha_c_offset as i32) as usize;
        let idx_b = clip3(0, 63, qp_av - qp_bd_off + ph.beta_offset as i32) as usize;
        alpha[k] = (DBF_ALPHA_TAB[idx_a] as i32) << bd_shift;
        beta[k] = (DBF_BETA_TAB[idx_b] as i32) << bd_shift;
        active_mask |= 1u8 << k;
    }

    if active_mask == 0 {
        return;
    }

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
    let bd_shift = sqh.bit_depth - 8;
    let qp_bd_off = 8 * bd_shift;
    let dbf_type = ph.deblocking_filter_type;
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

        if !cplf && pic.patch_id[scu_p] != pic.patch_id[scu_q] {
            continue;
        }
        if pic.cu_id[scu_p] == pic.cu_id[scu_q] {
            continue;
        }
        /* Section 9.10.2 p.369: Skip deblocking on boundaries of ISC CUs */
        if pic.pred_mode[scu_p] == PredMode::Isc as u8
            || pic.pred_mode[scu_q] == PredMode::Isc as u8
        {
            continue;
        }
        if is_bs_zero_by_cu(pic, dpb, scu_p, scu_q) {
            continue;
        }

        let qp_p = derive_chroma_qp(pic.qp_map[scu_p] as i32, c_delta, sqh.bit_depth);
        let qp_q = derive_chroma_qp(pic.qp_map[scu_q] as i32, c_delta, sqh.bit_depth);
        let qp_av = (qp_p + qp_q + 1) >> 1;
        let idx_a = clip3(0, 63, qp_av - qp_bd_off + ph.alpha_c_offset as i32) as usize;
        let idx_b = clip3(0, 63, qp_av - qp_bd_off + ph.beta_offset as i32) as usize;
        alpha[k] = (DBF_ALPHA_TAB[idx_a] as i32) << bd_shift;
        beta[k] = (DBF_BETA_TAB[idx_b] as i32) << bd_shift;
        active_mask |= 1u8 << k;
    }

    if active_mask == 0 {
        return;
    }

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
                pic.cu_id[scu] = if x < 16 { 1 } else { 2 };
                pic.pred_mode[scu] = PredMode::Intra as u8;
                pic.qp_map[scu] = 36;
                pic.cbf_y[scu] = 1;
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
                    pic.cu_id[scu] = if x < 64 { 1 } else { 2 };
                    pic.patch_id[scu] = if x < 64 { 0 } else { 1 };
                    pic.pred_mode[scu] = PredMode::Intra as u8;
                    pic.qp_map[scu] = 36;
                    pic.cbf_y[scu] = 1;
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
                pic.cu_id[scu] = if x < 16 { 1 } else { 2 };
                pic.pred_mode[scu] = if x < 16 {
                    PredMode::Intra as u8
                } else {
                    PredMode::Isc as u8
                };
                pic.qp_map[scu] = 36;
                pic.cbf_y[scu] = if x < 16 { 1 } else { 0 };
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
}
