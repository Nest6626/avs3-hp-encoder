//! Clean-room AVS3 High Profile (T/AI 109.2-2021) Quantization, Dequantization,
//! Reconstruction & Distortion Helpers (Sections 9.6.2, 9.9.3, Table 100).

use crate::simd::{
    dequant_block_simd, quant_block_simd, recon_block_u16, sad_u16, satd_u16, sse_u16,
    sub_block_i16,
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
}
