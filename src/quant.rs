//! Clean-room AVS3 High Profile (T/AI 109.2-2021) Quantization, Dequantization,
//! Reconstruction & Distortion Helpers (Sections 9.6.2, 9.9.3, Table 100).

use crate::maec::{MaecEncoder, CTX_SCAN_REGION_X, CTX_SCAN_REGION_Y};
use crate::simd::{
    dequant_block_simd, quant_block_simd, recon_block_u16, sad_u16, satd_u16, sse_u16,
    sub_block_i16,
};
use crate::srcc::{
    est_eg0_cost_q8, est_scan_region_cost_q8, get_scan_order_yx, SrccRegionThresholds,
};
use crate::transform::{fwd_trans_2d, inv_trans_2d, TrType};
use crate::types::{avs3_log2, Coeff, Pel, Res};

/* =========================================================================
 * Normative Table 100 Dequantization Tables & Matching Forward Quant Scales
 * ========================================================================= */

pub const DEQUANT_TAB: [u16; 80] = [
    32768, 36061, 38968, 42495, 46341, 50535, 55437, 60424,
    32932, 35734, 38968, 42495, 46177, 50535, 55109, 59933,
    65535, 35734, 38968, 42577, 46341, 50617, 55027, 60097,
    32809, 35734, 38968, 42454, 46382, 50576, 55109, 60056,
    65535, 35734, 38968, 42495, 46320, 50515, 55109, 60076,
    65535, 35744, 38968, 42495, 46341, 50535, 55099, 60087,
    65535, 35734, 38973, 42500, 46341, 50535, 55109, 60097,
    32771, 35734, 38965, 42497, 46341, 50535, 55109, 60099,
    32768, 36061, 38968, 42495, 46341, 50535, 55437, 60424,
    32932, 35734, 38968, 42495, 46177, 50535, 55109, 59933,
];

pub const DEQUANT_SHIFT: [u8; 80] = [
    14, 14, 14, 14, 14, 14, 14, 14,
    13, 13, 13, 13, 13, 13, 13, 13,
    13, 12, 12, 12, 12, 12, 12, 12,
    11, 11, 11, 11, 11, 11, 11, 11,
    11, 10, 10, 10, 10, 10, 10, 10,
    10,  9,  9,  9,  9,  9,  9,  9,
     9,  8,  8,  8,  8,  8,  8,  8,
     7,  7,  7,  7,  7,  7,  7,  7,
     6,  6,  6,  6,  6,  6,  6,  6,
     5,  5,  5,  5,  5,  5,  5,  5,
];

const QUANT_SCALE: [u32; 80] = [
    32768, 29776, 27554, 25267, 23170, 21247, 19369, 17770,
    32605, 30048, 27554, 25267, 23253, 21247, 19484, 17916,
    16384, 30048, 27554, 25219, 23170, 21213, 19513, 17867,
    32727, 30048, 27554, 25292, 23150, 21230, 19484, 17879,
    16384, 30048, 27554, 25267, 23181, 21256, 19484, 17873,
    16384, 30040, 27554, 25267, 23170, 21247, 19488, 17870,
    16384, 30048, 27551, 25265, 23170, 21247, 19484, 17867,
    32765, 30048, 27557, 25266, 23170, 21247, 19484, 17866,
    32768, 29776, 27554, 25267, 23170, 21247, 19369, 17770,
    32605, 30048, 27554, 25267, 23253, 21247, 19484, 17916,
];


/* =========================================================================
 * Forward Dead-Zone Quantization
 * ========================================================================= */

/// Forward dead-zone scalar quantizer matching `fwd_trans_*` and normative `dequant_block`.
/// - `is_intra`: `true` uses deadzone `f = 1/3`, `false` uses `f = 1/6`.
/// - Zeros coefficients at `x >= 32 || y >= 32`; clamps levels to `[-32768, 32767]`.
/// - Returns number of non-zero quantized coefficients (`nnz`).
pub fn quant_block(
    fwd_coeff: &[i32],
    qcoeff: &mut [Coeff],
    w: usize,
    h: usize,
    qp: i32,
    is_intra: bool,
) -> usize {
    debug_assert!((4..=64).contains(&w) && (4..=64).contains(&h));
    debug_assert!((0..80).contains(&qp));

    let w_lim = w.min(32);
    let h_lim = h.min(32);

    let qpi = qp as usize;
    let q_scale = QUANT_SCALE[qpi] as u64;
    let q_shift = (34 - DEQUANT_SHIFT[qpi] as i32) as u32;

    /* Dead-zone rounding offset: f = 1/3 for Intra, 1/6 for Inter */
    let dz = if is_intra {
        ((1u64 << q_shift) * 171u64) >> 9
    } else {
        ((1u64 << q_shift) * 85u64) >> 9
    };

    if w > 32 || h > 32 {
        qcoeff[..w * h].fill(0);
    }

    quant_block_simd(fwd_coeff, qcoeff, w, w_lim, h_lim, q_scale, q_shift, dz)
}

/* =========================================================================
 * Rate-Distortion Optimized Quantization (RDOQ, coupled with SRCC)
 * ========================================================================= */

/// Measure exact `delta_D + lambda * R` (relative to all-zero block `qcoeff == 0`)
/// over `(0..=sr_x, 0..=sr_y)` using TU-cached read-only MAEC context costs.
#[allow(clippy::too_many_arguments)]
fn rdoq_eval_block_rd(
    fwd_coeff: &[i32],
    qcoeff: &[Coeff],
    w: usize,
    h: usize,
    sr_x: usize,
    sr_y: usize,
    is_chroma: bool,
    srcc_is_intra: bool,
    step_fwd: f64,
    lambda_per_q8: f64,
    ae: &MaecEncoder,
    sig_costs: &mut [(u32, u32); 17],
    cached_sig_base: &mut usize,
    gtx_costs: &[(u32, u32); 17],
) -> (f64, u32) {
    let scan = get_scan_order_yx(sr_x + 1, sr_y + 1);
    let scan_area = scan.len();
    let last_scan_pos = scan_area - 1;
    let last_set = last_scan_pos >> 4;
    let log2_w = avs3_log2(w);
    let reg = SrccRegionThresholds::new(sr_x, sr_y, is_chroma, srcc_is_intra);
    if reg.sig_base != *cached_sig_base {
        ae.fill_ctx_pair_costs_q8(reg.sig_ctx_base(), &mut sig_costs[..reg.sig_len]);
        *cached_sig_base = reg.sig_base;
    }

    let mut bits_q8 = est_scan_region_cost_q8(ae, sr_x, w, is_chroma, CTX_SCAN_REGION_X)
        + est_scan_region_cost_q8(ae, sr_y, h, is_chroma, CTX_SCAN_REGION_Y);
    let mut delta_d = 0.0f64;

    let mut is_last_x = false;
    let mut is_last_y = false;
    let mut first_nz_coded = false;
    let mut pre5_gt0_mask = 0u32;
    let mut pre5_gt1_mask = 0u32;
    let mut pre5_gt2_mask = 0u32;

    for set_idx in (0..=last_set).rev() {
        let set_pos = set_idx << 4;
        let n_start = if set_idx == last_set {
            last_scan_pos - set_pos
        } else {
            15
        };
        let mut set_nz_mask = 0u32;

        for n in (0..=n_start).rev() {
            let code = scan[set_pos + n];
            let px = (code & 31) as usize;
            let py = (code >> 5) as usize;
            let blkpos = (py << log2_w) | px;
            let sig = if qcoeff[blkpos] != 0 { 1u32 } else { 0u32 };

            if !((px == 0 && py == sr_y && !is_last_y) || (py == 0 && px == sr_x && !is_last_x)) {
                let num_gt0 = pre5_gt0_mask.count_ones() as usize;
                let rel = reg.sig_ctx_rel(px, py, num_gt0);
                let (c0, c1) = sig_costs[rel];
                bits_q8 += if sig != 0 { c1 } else { c0 };
            }
            if sig != 0 {
                if px == sr_x {
                    is_last_x = true;
                }
                if py == sr_y {
                    is_last_y = true;
                }
                set_nz_mask |= 1u32 << n;
            }
            pre5_gt0_mask = ((pre5_gt0_mask << 1) | sig) & 0x1F;
        }

        while set_nz_mask != 0 {
            let n = 31 - set_nz_mask.leading_zeros() as usize;
            set_nz_mask &= !(1u32 << n);
            let code = scan[set_pos + n];
            let px = (code & 31) as usize;
            let py = (code >> 5) as usize;
            let blkpos = (py << log2_w) | px;
            let abs_q = (qcoeff[blkpos] as i32).unsigned_abs();
            let abs_c = (fwd_coeff[blkpos] as i64).unsigned_abs() as f64;

            let err_q = abs_c - (abs_q as f64) * step_fwd;
            delta_d += (err_q * err_q - abs_c * abs_c) * (1.0 / 1024.0);

            let num_gt1 = pre5_gt1_mask.count_ones() as usize;
            let num_gt2 = pre5_gt2_mask.count_ones() as usize;
            let (rel_gt1, rel_gt2) = reg.gtx_ctx_rel(first_nz_coded, px, py, num_gt1, num_gt2);
            first_nz_coded = true;

            let (gt1_c0, gt1_c1) = gtx_costs[rel_gt1];
            if abs_q > 1 {
                let (gt2_c0, gt2_c1) = gtx_costs[rel_gt2];
                if abs_q > 2 {
                    bits_q8 += gt1_c1 + gt2_c1 + est_eg0_cost_q8(abs_q - 3);
                } else {
                    bits_q8 += gt1_c1 + gt2_c0;
                }
            } else {
                bits_q8 += gt1_c0;
            }
            bits_q8 += 256; // 1 bypass sign bit
            pre5_gt1_mask = ((pre5_gt1_mask << 1) | u32::from(abs_q > 1)) & 0x1F;
            pre5_gt2_mask = ((pre5_gt2_mask << 1) | u32::from(abs_q > 2)) & 0x1F;
        }
    }

    (delta_d + lambda_per_q8 * (bits_q8 as f64), bits_q8)
}

/// SRCC-coupled Rate-Distortion Optimized Quantization (T/AI 109.2-2021 Table 36 + Table 100).
/// - Deterministic across threads and SIMD flags (`--simd 0|1`, `--threads 1|N`).
/// - Enforces `x >= 32 || y >= 32` zeroing and `[-32767, 32767]` clamping.
/// - Optimizes per-coefficient levels, `(sr_x, sr_y)` scan region, and all-zero `CBF=0` cutoff.
#[allow(clippy::too_many_arguments)]
pub fn quant_block_rdoq(
    fwd_coeff: &[i32],
    qcoeff: &mut [Coeff],
    w: usize,
    h: usize,
    qp: i32,
    is_intra: bool,
    is_chroma: bool,
    srcc_is_intra: bool,
    lambda_sse: f64,
    ae: &MaecEncoder,
) -> usize {
    debug_assert!((4..=64).contains(&w) && (4..=64).contains(&h));
    debug_assert!((0..80).contains(&qp));

    if lambda_sse <= 0.0 {
        return quant_block(fwd_coeff, qcoeff, w, h, qp, is_intra);
    }

    qcoeff[..w * h].fill(0);

    let w_lim = w.min(32);
    let h_lim = h.min(32);
    let qpi = qp as usize;
    let step_fwd = (DEQUANT_TAB[qpi] as f64) * (16.0 / ((1u64 << DEQUANT_SHIFT[qpi]) as f64));
    let inv_step = 1.0 / step_fwd;
    let err_scale = 1.0 / 1024.0;
    let lambda_per_q8 = lambda_sse * (1.0 / 256.0);

    /* Step 1: Identify candidate bounding box `(sr_x0, sr_y0)` where unrounded level > 0.5.
     * Any coeff with |c| / step_fwd <= 0.5 has D(L >= 1) >= D(0) and higher rate, so optimal level = 0. */
    let mut sr_x_cand: isize = -1;
    let mut sr_y_cand: isize = -1;
    for y in 0..h_lim {
        let row = &fwd_coeff[y * w..y * w + w_lim];
        for (x, &c) in row.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let uf = ((c as i64).unsigned_abs() as f64) * inv_step;
            if uf > 0.5 {
                if (x as isize) > sr_x_cand {
                    sr_x_cand = x as isize;
                }
                if (y as isize) > sr_y_cand {
                    sr_y_cand = y as isize;
                }
            }
        }
    }

    if sr_x_cand < 0 || sr_y_cand < 0 {
        return 0;
    }

    /* Step 2: Reverse diagonal scan pass choosing per-coefficient RD-optimal levels */
    let mut sr_x = sr_x_cand as usize;
    let mut sr_y = sr_y_cand as usize;
    let log2_w = avs3_log2(w);
    let scan = get_scan_order_yx(sr_x + 1, sr_y + 1);
    let scan_area = scan.len();
    let last_scan_pos = scan_area - 1;
    let last_set = last_scan_pos >> 4;
    let reg = SrccRegionThresholds::new(sr_x, sr_y, is_chroma, srcc_is_intra);

    let mut sig_costs = [(0u32, 0u32); 17];
    let mut gtx_costs = [(0u32, 0u32); 17];
    ae.fill_ctx_pair_costs_q8(reg.sig_ctx_base(), &mut sig_costs[..reg.sig_len]);
    let mut cached_sig_base = reg.sig_base;
    ae.fill_ctx_pair_costs_q8(reg.gtx_ctx_base(), &mut gtx_costs[..reg.gtx_len]);

    let mut is_last_x = false;
    let mut is_last_y = false;
    let mut first_nz_coded = false;
    let mut pre5_gt0_mask = 0u32;
    let mut pre5_gt1_mask = 0u32;
    let mut pre5_gt2_mask = 0u32;
    let mut nnz = 0usize;
    let mut new_sr_x = 0usize;
    let mut new_sr_y = 0usize;

    for set_idx in (0..=last_set).rev() {
        let set_pos = set_idx << 4;
        let n_start = if set_idx == last_set {
            last_scan_pos - set_pos
        } else {
            15
        };

        for n in (0..=n_start).rev() {
            let code = scan[set_pos + n];
            let px = (code & 31) as usize;
            let py = (code >> 5) as usize;
            let blkpos = (py << log2_w) | px;
            let raw = fwd_coeff[blkpos];
            let abs_c = (raw as i64).unsigned_abs() as f64;
            let uf = abs_c * inv_step;

            let inferred_sig =
                (px == 0 && py == sr_y && !is_last_y) || (py == 0 && px == sr_x && !is_last_x);
            let (sig_c0, sig_c1) = if inferred_sig {
                (0u32, 0u32)
            } else {
                let num_gt0 = pre5_gt0_mask.count_ones() as usize;
                sig_costs[reg.sig_ctx_rel(px, py, num_gt0)]
            };

            let cost_zero = lambda_per_q8 * (sig_c0 as f64); // relative to D(0)
            let mut best_lev = 0u32;
            let mut best_cost = cost_zero;

            if uf > 0.5 {
                let num_gt1 = pre5_gt1_mask.count_ones() as usize;
                let num_gt2 = pre5_gt2_mask.count_ones() as usize;
                let (rel_gt1, rel_gt2) = reg.gtx_ctx_rel(first_nz_coded, px, py, num_gt1, num_gt2);
                let (gt1_c0, gt1_c1) = gtx_costs[rel_gt1];
                let (gt2_c0, gt2_c1) = gtx_costs[rel_gt2];

                let lev_lo = (uf.floor() as u32).max(1).min(32767);
                let lev_hi = (lev_lo + 1).min(32767);
                for cand in [lev_lo, lev_hi] {
                    let err_q = abs_c - (cand as f64) * step_fwd;
                    let delta_d = (err_q * err_q - abs_c * abs_c) * err_scale;
                    let level_q8 = 256
                        + if cand == 1 {
                            gt1_c0
                        } else if cand == 2 {
                            gt1_c1 + gt2_c0
                        } else {
                            gt1_c1 + gt2_c1 + est_eg0_cost_q8(cand - 3)
                        };
                    let j = delta_d + lambda_per_q8 * ((sig_c1 + level_q8) as f64);
                    if j < best_cost {
                        best_cost = j;
                        best_lev = cand;
                    }
                }
            }

            let sig = if best_lev > 0 { 1u32 } else { 0u32 };
            if sig != 0 {
                qcoeff[blkpos] = if raw < 0 {
                    -(best_lev as i32) as Coeff
                } else {
                    best_lev as Coeff
                };
                nnz += 1;
                if px > new_sr_x {
                    new_sr_x = px;
                }
                if py > new_sr_y {
                    new_sr_y = py;
                }
                if px == sr_x {
                    is_last_x = true;
                }
                if py == sr_y {
                    is_last_y = true;
                }
                first_nz_coded = true;
                pre5_gt1_mask = ((pre5_gt1_mask << 1) | u32::from(best_lev > 1)) & 0x1F;
                pre5_gt2_mask = ((pre5_gt2_mask << 1) | u32::from(best_lev > 2)) & 0x1F;
            }
            pre5_gt0_mask = ((pre5_gt0_mask << 1) | sig) & 0x1F;
        }
    }

    if nnz == 0 {
        return 0;
    }

    /* Step 3: Exact (sr_x, sr_y) bounding box already tracked in Step 2 */
    sr_x = new_sr_x;
    sr_y = new_sr_y;

    let recompute_sr = |qc: &[Coeff], xlim: usize, ylim: usize| -> Option<(usize, usize)> {
        let mut mx = -1isize;
        let mut my = -1isize;
        for y in 0..=ylim {
            let row = &qc[y * w..y * w + xlim + 1];
            for (x, &v) in row.iter().enumerate() {
                if v != 0 {
                    mx = mx.max(x as isize);
                    my = my.max(y as isize);
                }
            }
        }
        if mx >= 0 && my >= 0 {
            Some((mx as usize, my as usize))
        } else {
            None
        }
    };

    /* Step 4: Border (sr_x / sr_y) RD pruning — dropping weak outer col/row saves scan_region bits */
    let (mut best_j, _) = rdoq_eval_block_rd(
        fwd_coeff,
        qcoeff,
        w,
        h,
        sr_x,
        sr_y,
        is_chroma,
        srcc_is_intra,
        step_fwd,
        lambda_per_q8,
        ae,
        &mut sig_costs,
        &mut cached_sig_base,
        &gtx_costs,
    );

    loop {
        let mut improved = false;
        if sr_x > 0 {
            let mut saved_x = [0 as Coeff; 32];
            for y in 0..=sr_y {
                saved_x[y] = qcoeff[y * w + sr_x];
                qcoeff[y * w + sr_x] = 0;
            }
            if let Some((nx, ny)) = recompute_sr(qcoeff, sr_x - 1, sr_y) {
                let (j_cand, _) = rdoq_eval_block_rd(
                    fwd_coeff,
                    qcoeff,
                    w,
                    h,
                    nx,
                    ny,
                    is_chroma,
                    srcc_is_intra,
                    step_fwd,
                    lambda_per_q8,
                    ae,
                    &mut sig_costs,
                    &mut cached_sig_base,
                    &gtx_costs,
                );
                if j_cand < best_j {
                    best_j = j_cand;
                    sr_x = nx;
                    sr_y = ny;
                    improved = true;
                } else {
                    for y in 0..=sr_y {
                        qcoeff[y * w + sr_x] = saved_x[y];
                    }
                }
            } else {
                for y in 0..=sr_y {
                    qcoeff[y * w + sr_x] = saved_x[y];
                }
            }
        }
        if !improved && sr_y > 0 {
            let mut saved_y = [0 as Coeff; 32];
            for x in 0..=sr_x {
                saved_y[x] = qcoeff[sr_y * w + x];
                qcoeff[sr_y * w + x] = 0;
            }
            if let Some((nx, ny)) = recompute_sr(qcoeff, sr_x, sr_y - 1) {
                let (j_cand, _) = rdoq_eval_block_rd(
                    fwd_coeff,
                    qcoeff,
                    w,
                    h,
                    nx,
                    ny,
                    is_chroma,
                    srcc_is_intra,
                    step_fwd,
                    lambda_per_q8,
                    ae,
                    &mut sig_costs,
                    &mut cached_sig_base,
                    &gtx_costs,
                );
                if j_cand < best_j {
                    best_j = j_cand;
                    sr_x = nx;
                    sr_y = ny;
                    improved = true;
                } else {
                    for x in 0..=sr_x {
                        qcoeff[sr_y * w + x] = saved_y[x];
                    }
                }
            } else {
                for x in 0..=sr_x {
                    qcoeff[sr_y * w + x] = saved_y[x];
                }
            }
        }
        if !improved {
            break;
        }
    }

    /* Step 5: Block-level CBF=0 decision: if delta_D + lambda * R_srcc >= 0, zero entire TU */
    if best_j >= 0.0 {
        qcoeff[..w * h].fill(0);
        return 0;
    }

    let mut final_nnz = 0usize;
    for y in 0..=sr_y {
        for x in 0..=sr_x {
            if qcoeff[y * w + x] != 0 {
                final_nnz += 1;
            }
        }
    }
    final_nnz
}

/* =========================================================================
 * Normative Dequantization (Section 9.6.2, Table 100)
 * ========================================================================= */

/// Normative Inverse Quantization (Section 9.6.2, flat WQM = 64, WqmShift = 2):
/// - Zeros coefficients at `x >= 32 || y >= 32` (Section 9.2.7.4).
/// - Exact Table 100 `DEQUANT_TAB`/`DEQUANT_SHIFT` with `i64` intermediate & 16-bit clip.
/// - Applies `(c * 181 + 128) >> 8` for non-square blocks with odd `log2(w * h)`.
pub fn dequant_block(
    qcoeff: &[Coeff],
    coeff: &mut [Coeff],
    w: usize,
    h: usize,
    qp: i32,
    bit_depth: i32,
) {
    debug_assert!((4..=64).contains(&w) && (4..=64).contains(&h));
    debug_assert!((0..80).contains(&qp));

    let log2_w = avs3_log2(w);
    let log2_h = avs3_log2(h);
    let m = ((log2_w + log2_h) >> 1) as i32;
    let is_odd = ((log2_w + log2_h) & 1) != 0;

    let qpi = qp as usize;
    let shift1 = m + bit_depth - 14;
    let total_shift = DEQUANT_SHIFT[qpi] as i32 + shift1;
    debug_assert!(total_shift >= 1);

    let dq = DEQUANT_TAB[qpi] as i64;
    let add = 1i64 << (total_shift - 1);

    let w_lim = w.min(32);
    let h_lim = h.min(32);

    if w > 32 || h > 32 {
        coeff[..w * h].fill(0);
    }

    dequant_block_simd(
        qcoeff,
        coeff,
        w,
        w_lim,
        h_lim,
        dq,
        add,
        total_shift,
        is_odd,
    );
}

/* =========================================================================
 * Combined Forward + Inverse TU Pipeline
 * ========================================================================= */

/// Combined TU pipeline using caller-provided scratch or exact-size stack buffers.
#[allow(clippy::too_many_arguments)]
pub fn tq_block(
    res_in: &[Res],
    res_in_stride: usize,
    qcoeff: &mut [Coeff],
    res_rec: Option<(&mut [Res], usize)>,
    w: usize,
    h: usize,
    qp: i32,
    bit_depth: i32,
    is_intra: bool,
    tr_h: TrType,
    tr_v: TrType,
) -> usize {
    if w * h <= 256 {
        let mut fwd_coeff = [0i32; 256];
        let mut dq_coeff = [0 as Coeff; 256];
        let n = w * h;
        fwd_trans_2d(res_in, res_in_stride, &mut fwd_coeff[..n], w, h, tr_h, tr_v);
        let nnz = quant_block(&fwd_coeff[..n], qcoeff, w, h, qp, is_intra);

        if let Some((rec_buf, rec_stride)) = res_rec {
            if nnz == 0 {
                for y in 0..h {
                    rec_buf[y * rec_stride..y * rec_stride + w].fill(0);
                }
            } else {
                dequant_block(qcoeff, &mut dq_coeff[..n], w, h, qp, bit_depth);
                inv_trans_2d(
                    &dq_coeff[..n],
                    rec_buf,
                    rec_stride,
                    w,
                    h,
                    bit_depth,
                    tr_h,
                    tr_v,
                );
            }
        }
        return nnz;
    }

    let mut fwd_coeff = [0i32; 64 * 64];
    let mut dq_coeff = [0 as Coeff; 64 * 64];

    fwd_trans_2d(res_in, res_in_stride, &mut fwd_coeff, w, h, tr_h, tr_v);
    let nnz = quant_block(&fwd_coeff, qcoeff, w, h, qp, is_intra);

    if let Some((rec_buf, rec_stride)) = res_rec {
        if nnz == 0 {
            for y in 0..h {
                rec_buf[y * rec_stride..y * rec_stride + w].fill(0);
            }
        } else {
            dequant_block(qcoeff, &mut dq_coeff, w, h, qp, bit_depth);
            inv_trans_2d(&dq_coeff, rec_buf, rec_stride, w, h, bit_depth, tr_h, tr_v);
        }
    }
    nnz
}

/* =========================================================================
 * Residual, Normative Reconstruction (9.9.3) & Distortion Metrics
 * ========================================================================= */

/// Compute residual: `res[y][x] = orig[y][x] as i16 - pred[y][x] as i16`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sub_block(
    orig: &[Pel],
    orig_stride: usize,
    pred: &[Pel],
    pred_stride: usize,
    res: &mut [Res],
    res_stride: usize,
    w: usize,
    h: usize,
) {
    sub_block_i16(
        orig,
        orig_stride,
        pred,
        pred_stride,
        res,
        res_stride,
        w,
        h,
    );
}

/// Normative reconstruction (Section 9.9.3): `recon[y][x] = Clip1(pred[y][x] + res[y][x])`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn recon_block(
    pred: &[Pel],
    pred_stride: usize,
    res: &[Res],
    res_stride: usize,
    recon: &mut [Pel],
    recon_stride: usize,
    w: usize,
    h: usize,
    bit_depth: i32,
) {
    recon_block_u16(
        pred,
        pred_stride,
        res,
        res_stride,
        recon,
        recon_stride,
        w,
        h,
        bit_depth,
    );
}

/// Sum of Absolute Differences (8-bit and 10-bit safe).
#[inline]
pub fn sad(
    src: &[Pel],
    src_stride: usize,
    ref_buf: &[Pel],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    sad_u16(src, src_stride, ref_buf, ref_stride, w, h)
}

/// Sum of Squared Errors (8-bit and 10-bit safe).
#[inline]
pub fn sse(
    src: &[Pel],
    src_stride: usize,
    ref_buf: &[Pel],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u64 {
    sse_u16(src, src_stride, ref_buf, ref_stride, w, h)
}

/// 4x4 Hadamard Sum of Absolute Transformed Differences (8-bit and 10-bit safe).
#[inline]
pub fn satd(
    src: &[Pel],
    src_stride: usize,
    ref_buf: &[Pel],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    satd_u16(src, src_stride, ref_buf, ref_stride, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::clip3_i64;

    #[test]
    fn test_dequant_exact_section_9_6_2() {
        let sizes = [4usize, 8, 16, 32, 64];
        let test_qs: [i16; 10] = [-32768, -32767, -12345, -100, -1, 0, 1, 100, 12345, 32767];

        for bd in [8i32, 10] {
            let max_qp = 63 + 8 * (bd - 8);
            for &w in &sizes {
                for &h in &sizes {
                    if w > h * 8 || h > w * 8 {
                        continue;
                    }
                    let m = (avs3_log2(w * h) / 2) as i32;
                    let shift1 = m + bd - 14;
                    let is_odd = w == 2 * h || h == 2 * w || w == 8 * h || h == 8 * w;

                    for qp in 0..=max_qp {
                        let mut qbuf = vec![0 as Coeff; w * h];
                        let mut cbuf = vec![0 as Coeff; w * h];
                        for (t, &qv) in test_qs.iter().enumerate() {
                            let x = t % w;
                            let y = (t / w) % h;
                            qbuf[y * w + x] = qv;
                        }
                        if w == 64 {
                            qbuf[35] = 123;
                        }
                        if h == 64 {
                            qbuf[35 * w] = -123;
                        }

                        dequant_block(&qbuf, &mut cbuf, w, h, qp, bd);

                        let total_sh = DEQUANT_SHIFT[qp as usize] as i32 + shift1;
                        let dq = DEQUANT_TAB[qp as usize] as i64;
                        let rnd = 1i64 << (total_sh - 1);

                        for y in 0..h {
                            for x in 0..w {
                                let wqm = if x >= 32 || y >= 32 { 0i64 } else { 64i64 };
                                let tmp = (((qbuf[y * w + x] as i64 * wqm) >> 2) * dq) >> 4;
                                let mut ref_c = clip3_i64(-32768, 32767, (tmp + rnd) >> total_sh);
                                if is_odd {
                                    ref_c = (ref_c * 181 + 128) >> 8;
                                }
                                assert_eq!(
                                    cbuf[y * w + x],
                                    ref_c as Coeff,
                                    "Dequant mismatch bd={bd} {w}x{h} qp={qp} ({x},{y})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_tq_roundtrip_all_sizes() {
        let sizes = [4usize, 8, 16, 32, 64];
        let mut res_in = vec![0 as Res; 64 * 64];
        let mut res_rec = vec![0 as Res; 64 * 64];
        let mut qcoeff = vec![0 as Coeff; 64 * 64];

        for bd in [8i32, 10] {
            let amp = if bd == 8 { 100 } else { 400 };
            for &w in &sizes {
                for &h in &sizes {
                    if w > h * 8 || h > w * 8 {
                        continue;
                    }
                    /* Zero residual */
                    res_in[..w * h].fill(0);
                    let nnz0 = tq_block(
                        &res_in,
                        w,
                        &mut qcoeff,
                        Some((&mut res_rec, w)),
                        w,
                        h,
                        24,
                        bd,
                        true,
                        TrType::Dct2,
                        TrType::Dct2,
                    );
                    assert_eq!(nnz0, 0);
                    assert!(res_rec[..w * h].iter().all(|&v| v == 0));

                    /* Constant residual +amp and -amp at QP=0 */
                    for sgn in [-1, 1] {
                        let val = (sgn * amp) as Res;
                        res_in[..w * h].fill(val);
                        let nnz = tq_block(
                            &res_in,
                            w,
                            &mut qcoeff,
                            Some((&mut res_rec, w)),
                            w,
                            h,
                            0,
                            bd,
                            true,
                            TrType::Dct2,
                            TrType::Dct2,
                        );
                        assert!(nnz >= 1);
                        for y in 0..h {
                            for x in 0..w {
                                if x >= 32 || y >= 32 {
                                    assert_eq!(qcoeff[y * w + x], 0);
                                }
                                assert!((res_rec[y * w + x] as i32 - val as i32).abs() <= 1);
                            }
                        }
                    }

                    /* Smooth 2D sinusoid at QP=0 */
                    for y in 0..h {
                        for x in 0..w {
                            let s = (std::f64::consts::PI * (x as f64 + 0.5) / w as f64).sin()
                                * (std::f64::consts::PI * (y as f64 + 0.5) / h as f64).cos();
                            res_in[y * w + x] = (amp as f64 * s).round() as Res;
                        }
                    }
                    tq_block(
                        &res_in,
                        w,
                        &mut qcoeff,
                        Some((&mut res_rec, w)),
                        w,
                        h,
                        0,
                        bd,
                        true,
                        TrType::Dct2,
                        TrType::Dct2,
                    );
                    let sse_sum: f64 = res_in[..w * h]
                        .iter()
                        .zip(&res_rec[..w * h])
                        .map(|(&a, &b)| {
                            let d = a as f64 - b as f64;
                            d * d
                        })
                        .sum();
                    let rmse = (sse_sum / (w * h) as f64).sqrt();
                    assert!(rmse <= if bd == 8 { 1.5 } else { 3.0 });
                }
            }
        }

        /* DST-VII and DCT-VIII round-trip check */
        let mut rng = 0x1234_5678u32;
        for s in [4usize, 8, 16, 32] {
            for slot in &mut res_in[..s * s] {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                *slot = ((rng % 201) as i32 - 100) as Res;
            }
            tq_block(
                &res_in,
                s,
                &mut qcoeff,
                Some((&mut res_rec, s)),
                s,
                s,
                0,
                8,
                true,
                TrType::Dst7,
                TrType::Dst7,
            );
            let sse_sum: f64 = res_in[..s * s]
                .iter()
                .zip(&res_rec[..s * s])
                .map(|(&a, &b)| {
                    let d = a as f64 - b as f64;
                    d * d
                })
                .sum();
            assert!((sse_sum / (s * s) as f64).sqrt() < 2.0);
        }
    }

    #[test]
    fn test_distortion_and_recon() {
        let a = [200 as Pel; 16 * 16];
        let mut b = [210 as Pel; 16 * 16];
        let mut rec = [0 as Pel; 16 * 16];
        let mut res = [0 as Res; 16 * 16];

        assert_eq!(sad(&a, 16, &b, 16, 16, 16), 2560);
        assert_eq!(sse(&a, 16, &b, 16, 16, 16), 25600);
        assert_eq!(satd(&a, 16, &b, 16, 16, 16), 1280);
        assert_eq!(sad(&a, 16, &a, 16, 16, 16), 0);
        assert_eq!(satd(&a, 16, &a, 16, 16, 16), 0);

        sub_block(&a, 16, &b, 16, &mut res, 16, 16, 16);
        assert_eq!(res[0], -10);
        recon_block(&b, 16, &res, 16, &mut rec, 16, 16, 16, 8);
        assert_eq!(rec[0], 200);

        b[0] = 250;
        res[0] = 20;
        b[1] = 5;
        res[1] = -20;
        recon_block(&b, 16, &res, 16, &mut rec, 16, 2, 1, 8);
        assert_eq!(rec[0], 255);
        assert_eq!(rec[1], 0);

        b[0] = 1020;
        res[0] = 20;
        recon_block(&b, 16, &res, 16, &mut rec, 16, 1, 1, 10);
        assert_eq!(rec[0], 1023);
    }

    #[test]
    fn test_quant_block_rdoq_rd_gain_and_constraints() {
        use crate::srcc::srcc_encode_block;
        use crate::types::PicType;

        let mut rng = 0x9E37_79B9u32;
        let next_u32 = |s: &mut u32| -> u32 {
            let mut x = *s;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *s = x;
            x
        };

        let mut better_or_equal = 0usize;
        let mut total_cases = 0usize;
        let mut dz_j_sum = 0.0f64;
        let mut rdoq_j_sum = 0.0f64;

        let cases = [
            (8usize, 8usize, 8i32, 28i32, true, false),
            (16, 8, 8, 32, false, false),
            (16, 16, 8, 36, true, false),
            (32, 32, 8, 30, false, false),
            (8, 8, 10, 44, true, true),
            (16, 16, 10, 48, false, false),
            (64, 64, 8, 32, false, false),
        ];

        for &(w, h, bd, qp, is_intra, is_chroma) in &cases {
            let pic_type = if is_intra { PicType::I } else { PicType::B };
            let ae = MaecEncoder::new_rdo(pic_type);
            let lambda = 0.68 * 2.0_f64.powf((qp - 12) as f64 / 4.0) * if is_intra { 0.85 } else { 1.15 };

            let n = w * h;
            let mut res_in = vec![0 as Res; n];
            let mut fwd = vec![0i32; n];
            let mut qc_dz = vec![0 as Coeff; n];
            let mut qc_rdoq = vec![0 as Coeff; n];

            let scale = if bd == 10 { 4 } else { 1 };
            for y in 0..h {
                for x in 0..w {
                    let env = 40.0 * (-(x as f64 + y as f64) / (w as f64 * 0.5)).exp();
                    let noise = ((next_u32(&mut rng) % 29) as i32 - 14) * scale;
                    let dc_part = (env * (scale as f64)).round() as i32;
                    res_in[y * w + x] = (dc_part + noise) as Res;
                }
            }

            fwd_trans_2d(&res_in, w, &mut fwd, w, h, TrType::Dct2, TrType::Dct2);
            let nnz_dz = quant_block(&fwd, &mut qc_dz, w, h, qp, is_intra);
            let nnz_rdoq = quant_block_rdoq(
                &fwd,
                &mut qc_rdoq,
                w,
                h,
                qp,
                is_intra,
                is_chroma,
                is_intra,
                lambda,
                &ae,
            );

            /* Verify normative x >= 32 || y >= 32 zeroing */
            for y in 0..h {
                for x in 0..w {
                    if x >= 32 || y >= 32 {
                        assert_eq!(qc_rdoq[y * w + x], 0, "high-freq non-zero at ({x},{y})");
                    }
                    assert!((-32767..=32767).contains(&(qc_rdoq[y * w + x] as i32)));
                }
            }

            let eval_real_rd = |qc: &[Coeff], nnz: usize| -> f64 {
                let mut res_r = vec![0 as Res; n];
                if nnz > 0 {
                    let mut dqc = vec![0 as Coeff; n];
                    dequant_block(qc, &mut dqc, w, h, qp, bd);
                    inv_trans_2d(&dqc, &mut res_r, w, w, h, bd, TrType::Dct2, TrType::Dct2);
                }
                let sse_val: f64 = res_in
                    .iter()
                    .zip(&res_r)
                    .map(|(&a, &b)| {
                        let d = a as f64 - b as f64;
                        d * d
                    })
                    .sum();
                let bits = if nnz == 0 {
                    0.0
                } else {
                    let mut ae_tmp = ae.clone();
                    let b0 = ae_tmp.bits_q8();
                    srcc_encode_block(&mut ae_tmp, qc, w, h, is_chroma, is_intra);
                    ((ae_tmp.bits_q8() - b0) as f64) / 256.0
                };
                sse_val + lambda * bits
            };

            let j_dz = eval_real_rd(&qc_dz, nnz_dz);
            let j_rdoq = eval_real_rd(&qc_rdoq, nnz_rdoq);
            dz_j_sum += j_dz;
            rdoq_j_sum += j_rdoq;
            total_cases += 1;
            if j_rdoq <= j_dz {
                better_or_equal += 1;
            }
        }

        assert!(
            rdoq_j_sum < dz_j_sum,
            "Expected cumulative RDOQ J ({rdoq_j_sum:.1}) < DZ J ({dz_j_sum:.1})"
        );
        assert!(
            better_or_equal == total_cases,
            "Expected RDOQ <= DZ on all blocks ({better_or_equal}/{total_cases})"
        );

        /* Extreme clamping + 64x16 rectangular zeroing + all-zero check */
        let ae_ext = MaecEncoder::new_rdo(PicType::I);
        let mut fwd_ext = vec![0i32; 64 * 16];
        let mut qc_ext = vec![0 as Coeff; 64 * 16];
        fwd_ext[0] = 200_000_000;
        fwd_ext[1] = -200_000_000;
        fwd_ext[40] = 500_000; // x=40 >= 32 -> must remain 0
        let nnz_ext = quant_block_rdoq(&fwd_ext, &mut qc_ext, 64, 16, 0, true, false, true, 0.08, &ae_ext);
        assert_eq!(nnz_ext, 2);
        assert_eq!(qc_ext[0], 32767);
        assert_eq!(qc_ext[1], -32767);
        assert_eq!(qc_ext[40], 0);

        let fwd_zero = vec![0i32; 16 * 16];
        let mut qc_zero = vec![99 as Coeff; 16 * 16];
        assert_eq!(
            quant_block_rdoq(&fwd_zero, &mut qc_zero, 16, 16, 32, false, false, false, 20.0, &ae_ext),
            0
        );
        assert!(qc_zero.iter().all(|&v| v == 0));
    }
}
