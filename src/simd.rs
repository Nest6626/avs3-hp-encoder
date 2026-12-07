//! Runtime-dispatched x86_64 AVX2 SIMD kernels with scalar fallbacks.
//!
//! `unsafe` is strictly isolated to this module (enabled by `#![deny(unsafe_code)]`
//! in `lib.rs` with `#[allow(unsafe_code)]` only here). Every AVX2 kernel is
//! verified bit-for-bit identical against its scalar reference across all valid
//! block dimensions `4..=128` and both 8-bit (`[0..=255]`) and 10-bit (`[0..=1023]`)
//! sample ranges.

#![allow(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};

use crate::types::{clip3, clip3_i64, Pel, Res};

static SIMD_ENABLED: AtomicBool = AtomicBool::new(true);

/// Enable or disable runtime AVX2 dispatch (`--simd 0|1` CLI toggle).
#[inline]
pub fn set_simd_enabled(enable: bool) {
    SIMD_ENABLED.store(enable, Ordering::Relaxed);
}

/// Returns `true` if SIMD dispatch is enabled and the host CPU supports AVX2.
#[inline]
pub fn simd_enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        SIMD_ENABLED.load(Ordering::Relaxed) && is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` if the user toggle is enabled (ignoring CPU feature detection).
#[inline]
pub fn simd_flag() -> bool {
    SIMD_ENABLED.load(Ordering::Relaxed)
}

/* =========================================================================
 * Scalar Reference Implementations
 * ========================================================================= */

#[inline]
pub fn sad_u16_scalar(
    src: &[Pel],
    src_stride: usize,
    ref_buf: &[Pel],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    let mut total = 0u32;
    for y in 0..h {
        let srow = &src[y * src_stride..y * src_stride + w];
        let rrow = &ref_buf[y * ref_stride..y * ref_stride + w];
        for x in 0..w {
            total += (srow[x] as i32 - rrow[x] as i32).unsigned_abs();
        }
    }
    total
}

#[inline]
pub fn sse_u16_scalar(
    src: &[Pel],
    src_stride: usize,
    ref_buf: &[Pel],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u64 {
    let mut total = 0u64;
    for y in 0..h {
        let srow = &src[y * src_stride..y * src_stride + w];
        let rrow = &ref_buf[y * ref_stride..y * ref_stride + w];
        for x in 0..w {
            let d = srow[x] as i64 - rrow[x] as i64;
            total += (d * d) as u64;
        }
    }
    total
}

#[inline]
fn satd_4x4_scalar(src: &[Pel], src_stride: usize, ref_buf: &[Pel], ref_stride: usize) -> u32 {
    let mut m = [[0i32; 4]; 4];
    for y in 0..4 {
        let srow = &src[y * src_stride..y * src_stride + 4];
        let rrow = &ref_buf[y * ref_stride..y * ref_stride + 4];
        let d0 = srow[0] as i32 - rrow[0] as i32;
        let d1 = srow[1] as i32 - rrow[1] as i32;
        let d2 = srow[2] as i32 - rrow[2] as i32;
        let d3 = srow[3] as i32 - rrow[3] as i32;
        let t0 = d0 + d2;
        let t1 = d0 - d2;
        let t2 = d1 + d3;
        let t3 = d1 - d3;
        m[y][0] = t0 + t2;
        m[y][1] = t1 + t3;
        m[y][2] = t0 - t2;
        m[y][3] = t1 - t3;
    }

    let mut sum = 0u32;
    for x in 0..4 {
        let t0 = m[0][x] + m[2][x];
        let t1 = m[0][x] - m[2][x];
        let t2 = m[1][x] + m[3][x];
        let t3 = m[1][x] - m[3][x];
        sum += (t0 + t2).unsigned_abs();
        sum += (t1 + t3).unsigned_abs();
        sum += (t0 - t2).unsigned_abs();
        sum += (t1 - t3).unsigned_abs();
    }
    (sum + 1) >> 1
}

#[inline]
pub fn satd_u16_scalar(
    src: &[Pel],
    src_stride: usize,
    ref_buf: &[Pel],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    if (w & 3) != 0 || (h & 3) != 0 {
        return sad_u16_scalar(src, src_stride, ref_buf, ref_stride, w, h);
    }
    let mut total = 0u32;
    let mut y = 0;
    while y < h {
        let mut x = 0;
        while x < w {
            total += satd_4x4_scalar(
                &src[y * src_stride + x..],
                src_stride,
                &ref_buf[y * ref_stride + x..],
                ref_stride,
            );
            x += 4;
        }
        y += 4;
    }
    total
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sub_block_i16_scalar(
    orig: &[Pel],
    orig_stride: usize,
    pred: &[Pel],
    pred_stride: usize,
    res: &mut [Res],
    res_stride: usize,
    w: usize,
    h: usize,
) {
    for y in 0..h {
        let orow = &orig[y * orig_stride..y * orig_stride + w];
        let prow = &pred[y * pred_stride..y * pred_stride + w];
        let rrow = &mut res[y * res_stride..y * res_stride + w];
        for x in 0..w {
            rrow[x] = (orow[x] as i32 - prow[x] as i32) as Res;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn recon_block_u16_scalar(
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
    let max_val = (1i32 << bit_depth) - 1;
    for y in 0..h {
        let prow = &pred[y * pred_stride..y * pred_stride + w];
        let rrow = &res[y * res_stride..y * res_stride + w];
        let drow = &mut recon[y * recon_stride..y * recon_stride + w];
        for x in 0..w {
            let v = prow[x] as i32 + rrow[x] as i32;
            drow[x] = clip3(0, max_val, v) as Pel;
        }
    }
}

#[inline]
pub fn bi_pred_avg_scalar(
    pred0: &mut [Pel],
    pred0_stride: usize,
    pred1: &[Pel],
    pred1_stride: usize,
    w: usize,
    h: usize,
) {
    for j in 0..h {
        let r0 = &mut pred0[j * pred0_stride..j * pred0_stride + w];
        let r1 = &pred1[j * pred1_stride..j * pred1_stride + w];
        for i in 0..w {
            r0[i] = ((r0[i] as i32 + r1[i] as i32 + 1) >> 1) as Pel;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mc_luma_h_scalar(
    src: &[Pel],
    src_stride: usize,
    src_base: usize,
    dst: &mut [Pel],
    dst_stride: usize,
    w: usize,
    h: usize,
    f: &[i32; 8],
    max_pel: i32,
) {
    for j in 0..h {
        let row_p = src_base + j * src_stride;
        let dst_off = j * dst_stride;
        for i in 0..w {
            let p = row_p + i;
            let sum = f[0] * (src[p - 3] as i32)
                + f[1] * (src[p - 2] as i32)
                + f[2] * (src[p - 1] as i32)
                + f[3] * (src[p] as i32)
                + f[4] * (src[p + 1] as i32)
                + f[5] * (src[p + 2] as i32)
                + f[6] * (src[p + 3] as i32)
                + f[7] * (src[p + 4] as i32);
            dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mc_luma_v_scalar(
    src: &[Pel],
    src_stride: usize,
    src_base: usize,
    dst: &mut [Pel],
    dst_stride: usize,
    w: usize,
    h: usize,
    f: &[i32; 8],
    max_pel: i32,
) {
    let s = src_stride;
    for j in 0..h {
        let row_p = src_base + j * s;
        let dst_off = j * dst_stride;
        for i in 0..w {
            let p = row_p + i;
            let sum = f[0] * (src[p - 3 * s] as i32)
                + f[1] * (src[p - 2 * s] as i32)
                + f[2] * (src[p - s] as i32)
                + f[3] * (src[p] as i32)
                + f[4] * (src[p + s] as i32)
                + f[5] * (src[p + 2 * s] as i32)
                + f[6] * (src[p + 3 * s] as i32)
                + f[7] * (src[p + 4 * s] as i32);
            dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mc_luma_2d_scalar(
    src: &[Pel],
    src_stride: usize,
    src_top_left_base: usize,
    dst: &mut [Pel],
    dst_stride: usize,
    w: usize,
    h: usize,
    fh: &[i32; 8],
    fv: &[i32; 8],
    bit_depth: i32,
    tmp: &mut [i32],
) {
    let tmp_h = h + 7;
    let shift1 = bit_depth - 8;
    let offset1 = (1i32 << shift1) >> 1;
    let shift2 = 20 - bit_depth;
    let offset2 = 1i32 << (19 - bit_depth);
    let max_pel = (1i32 << bit_depth) - 1;

    for j in 0..tmp_h {
        let row_p = src_top_left_base + j * src_stride;
        let trow = j * w;
        for i in 0..w {
            let p = row_p + i;
            let sum = fh[0] * (src[p - 3] as i32)
                + fh[1] * (src[p - 2] as i32)
                + fh[2] * (src[p - 1] as i32)
                + fh[3] * (src[p] as i32)
                + fh[4] * (src[p + 1] as i32)
                + fh[5] * (src[p + 2] as i32)
                + fh[6] * (src[p + 3] as i32)
                + fh[7] * (src[p + 4] as i32);
            tmp[trow + i] = (sum + offset1) >> shift1;
        }
    }

    for j in 0..h {
        let dst_off = j * dst_stride;
        let tbase = j * w;
        for i in 0..w {
            let t = tbase + i;
            let sum = fv[0] * tmp[t]
                + fv[1] * tmp[t + w]
                + fv[2] * tmp[t + 2 * w]
                + fv[3] * tmp[t + 3 * w]
                + fv[4] * tmp[t + 4 * w]
                + fv[5] * tmp[t + 5 * w]
                + fv[6] * tmp[t + 6 * w]
                + fv[7] * tmp[t + 7 * w];
            dst[dst_off + i] = clip3(0, max_pel, (sum + offset2) >> shift2) as Pel;
        }
    }
}

#[inline]
pub fn sad_u8_scalar(
    src: &[u8],
    src_stride: usize,
    ref_buf: &[u8],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    let mut total = 0u32;
    for y in 0..h {
        let srow = &src[y * src_stride..y * src_stride + w];
        let rrow = &ref_buf[y * ref_stride..y * ref_stride + w];
        for x in 0..w {
            total += (srow[x] as i32 - rrow[x] as i32).unsigned_abs();
        }
    }
    total
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mc_chroma_h_scalar(
    src: &[Pel],
    src_stride: usize,
    src_base: usize,
    dst: &mut [Pel],
    dst_stride: usize,
    w: usize,
    h: usize,
    f: &[i32; 4],
    max_pel: i32,
) {
    for j in 0..h {
        let row_p = src_base + j * src_stride;
        let dst_off = j * dst_stride;
        for i in 0..w {
            let p = row_p + i;
            let sum = f[0] * (src[p - 1] as i32)
                + f[1] * (src[p] as i32)
                + f[2] * (src[p + 1] as i32)
                + f[3] * (src[p + 2] as i32);
            dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mc_chroma_v_scalar(
    src: &[Pel],
    src_stride: usize,
    src_base: usize,
    dst: &mut [Pel],
    dst_stride: usize,
    w: usize,
    h: usize,
    f: &[i32; 4],
    max_pel: i32,
) {
    let s = src_stride;
    for j in 0..h {
        let row_p = src_base + j * s;
        let dst_off = j * dst_stride;
        for i in 0..w {
            let p = row_p + i;
            let sum = f[0] * (src[p - s] as i32)
                + f[1] * (src[p] as i32)
                + f[2] * (src[p + s] as i32)
                + f[3] * (src[p + 2 * s] as i32);
            dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mc_chroma_2d_scalar(
    src: &[Pel],
    src_stride: usize,
    src_top_left_base: usize,
    dst: &mut [Pel],
    dst_stride: usize,
    w: usize,
    h: usize,
    fh: &[i32; 4],
    fv: &[i32; 4],
    bit_depth: i32,
    tmp: &mut [i32],
) {
    let tmp_h = h + 3;
    let shift1 = bit_depth - 8;
    let offset1 = (1i32 << shift1) >> 1;
    let shift2 = 20 - bit_depth;
    let offset2 = 1i32 << (19 - bit_depth);
    let max_pel = (1i32 << bit_depth) - 1;

    for j in 0..tmp_h {
        let row_p = src_top_left_base + j * src_stride;
        let trow = j * w;
        for i in 0..w {
            let p = row_p + i;
            let sum = fh[0] * (src[p - 1] as i32)
                + fh[1] * (src[p] as i32)
                + fh[2] * (src[p + 1] as i32)
                + fh[3] * (src[p + 2] as i32);
            tmp[trow + i] = (sum + offset1) >> shift1;
        }
    }

    for j in 0..h {
        let dst_off = j * dst_stride;
        let tbase = j * w;
        for i in 0..w {
            let t = tbase + i;
            let sum = fv[0] * tmp[t]
                + fv[1] * tmp[t + w]
                + fv[2] * tmp[t + 2 * w]
                + fv[3] * tmp[t + 3 * w];
            dst[dst_off + i] = clip3(0, max_pel, (sum + offset2) >> shift2) as Pel;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn quant_block_scalar(
    fwd_coeff: &[i32],
    qcoeff: &mut [i16],
    w: usize,
    w_lim: usize,
    h_lim: usize,
    q_scale: u64,
    q_shift: u32,
    dz: u64,
) -> usize {
    let mut nnz = 0usize;
    for y in 0..h_lim {
        let crow = &fwd_coeff[y * w..y * w + w_lim];
        let qrow = &mut qcoeff[y * w..y * w + w_lim];
        for x in 0..w_lim {
            let c = crow[x];
            if c == 0 {
                qrow[x] = 0;
                continue;
            }
            let abs_c = (c as i64).unsigned_abs();
            let mut lev = (abs_c * q_scale + dz) >> q_shift;
            if lev == 0 {
                qrow[x] = 0;
            } else {
                if lev > 32767 {
                    lev = 32767;
                }
                qrow[x] = if c < 0 { -(lev as i32) as i16 } else { lev as i16 };
                nnz += 1;
            }
        }
    }
    nnz
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn dequant_block_scalar(
    qcoeff: &[i16],
    coeff: &mut [i16],
    w: usize,
    w_lim: usize,
    h_lim: usize,
    dq: i64,
    add: i64,
    total_shift: i32,
    is_odd: bool,
) {
    for y in 0..h_lim {
        let qrow = &qcoeff[y * w..y * w + w_lim];
        let crow = &mut coeff[y * w..y * w + w_lim];
        for x in 0..w_lim {
            let q = qrow[x] as i64;
            if q == 0 {
                crow[x] = 0;
                continue;
            }
            let val = (q * dq + add) >> total_shift;
            let mut c = clip3_i64(-32768, 32767, val) as i32;
            if is_odd {
                c = (c * 181 + 128) >> 8;
            }
            crow[x] = c as i16;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dbf_calc_bs_scalar(
    p3: i32,
    p2: i32,
    p1: i32,
    p0: i32,
    q0: i32,
    q1: i32,
    q2: i32,
    q3: i32,
    alpha: i32,
    beta: i32,
    dbf_type: u8,
    is_chroma: bool,
) -> i32 {
    if dbf_type == 1 && (p0 - q0).abs() >= 4 * alpha {
        return 0;
    }

    let mut f_l = 0;
    let mut f_r = 0;
    if (p0 - p1).abs() < beta {
        f_l += 2;
    }
    if (p0 - p2).abs() < beta {
        f_l += 1;
    }
    if (q0 - q1).abs() < beta {
        f_r += 2;
    }
    if (q0 - q2).abs() < beta {
        f_r += 1;
    }
    let f_s = f_l + f_r;

    let mut bs = match f_s {
        6 => {
            if dbf_type == 0 {
                if (p0 - p1).abs() <= (beta >> 2)
                    && (q0 - q1).abs() <= (beta >> 2)
                    && (p0 - q0).abs() < alpha
                {
                    4
                } else {
                    3
                }
            } else if (p0 - p1).abs() <= (beta >> 2)
                && (q0 - q1).abs() <= (beta >> 2)
                && (p0 - p3).abs() <= (beta >> 1)
                && (q0 - q3).abs() <= (beta >> 1)
                && (p0 - q0).abs() < alpha
            {
                4
            } else {
                3
            }
        }
        5 => {
            if dbf_type == 0 {
                if p0 == p1 && q0 == q1 { 3 } else { 2 }
            } else if p0 == p1 && q0 == q1 && (p2 - q2).abs() < alpha {
                3
            } else {
                2
            }
        }
        4 => {
            if f_l == 2 { 2 } else { 1 }
        }
        3 => {
            if (p1 - q1).abs() < beta { 1 } else { 0 }
        }
        _ => 0,
    };

    if is_chroma && bs > 0 {
        bs -= 1;
    }
    bs
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn dbf_luma_hor_edge_batch_scalar(
    plane: &mut [Pel],
    stride: usize,
    q0_base: usize,
    len: usize,
    alpha: &[i32; 8],
    beta: &[i32; 8],
    active_mask: u8,
    dbf_type: u8,
) {
    let n = len.min(8);
    for k in 0..n {
        if (active_mask & (1u8 << k)) == 0 {
            continue;
        }
        let q0_idx = q0_base + k;
        let p3 = plane[q0_idx - 4 * stride] as i32;
        let p2 = plane[q0_idx - 3 * stride] as i32;
        let p1 = plane[q0_idx - 2 * stride] as i32;
        let p0 = plane[q0_idx - stride] as i32;
        let q0 = plane[q0_idx] as i32;
        let q1 = plane[q0_idx + stride] as i32;
        let q2 = plane[q0_idx + 2 * stride] as i32;
        let q3 = plane[q0_idx + 3 * stride] as i32;
        let bs = dbf_calc_bs_scalar(
            p3, p2, p1, p0, q0, q1, q2, q3, alpha[k], beta[k], dbf_type, false,
        );
        match bs {
            4 => {
                plane[q0_idx - stride] = ((p2 * 3 + p1 * 8 + p0 * 10 + q0 * 8 + q1 * 3 + 16) >> 5) as Pel;
                plane[q0_idx - 2 * stride] = ((p2 * 4 + p1 * 5 + p0 * 4 + q0 * 3 + 8) >> 4) as Pel;
                plane[q0_idx - 3 * stride] = ((p3 * 2 + p2 * 2 + p1 * 2 + p0 + q0 + 4) >> 3) as Pel;
                plane[q0_idx] = ((p1 * 3 + p0 * 8 + q0 * 10 + q1 * 8 + q2 * 3 + 16) >> 5) as Pel;
                plane[q0_idx + stride] = ((p0 * 3 + q0 * 4 + q1 * 5 + q2 * 4 + 8) >> 4) as Pel;
                plane[q0_idx + 2 * stride] = ((p0 + q0 + q1 * 2 + q2 * 2 + q3 * 2 + 4) >> 3) as Pel;
            }
            3 => {
                plane[q0_idx - stride] =
                    ((p2 + (p1 << 2) + (p0 << 2) + (p0 << 1) + (q0 << 2) + q1 + 8) >> 4) as Pel;
                plane[q0_idx - 2 * stride] =
                    (((p2 << 1) + p2 + (p1 << 3) + (p0 << 2) + q0 + 8) >> 4) as Pel;
                plane[q0_idx] =
                    ((p1 + (p0 << 2) + (q0 << 2) + (q0 << 1) + (q1 << 2) + q2 + 8) >> 4) as Pel;
                plane[q0_idx + stride] =
                    (((q2 << 1) + q2 + (q1 << 3) + (q0 << 2) + p0 + 8) >> 4) as Pel;
            }
            2 => {
                plane[q0_idx - stride] =
                    (((p1 << 1) + p1 + (p0 << 3) + (p0 << 1) + (q0 << 1) + q0 + 8) >> 4) as Pel;
                plane[q0_idx] =
                    (((p0 << 1) + p0 + (q0 << 3) + (q0 << 1) + (q1 << 1) + q1 + 8) >> 4) as Pel;
            }
            1 => {
                plane[q0_idx - stride] = (((p0 << 1) + p0 + q0 + 2) >> 2) as Pel;
                plane[q0_idx] = (((q0 << 1) + q0 + p0 + 2) >> 2) as Pel;
            }
            _ => {}
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn dbf_luma_ver_edge_batch_scalar(
    plane: &mut [Pel],
    stride: usize,
    q0_base: usize,
    len: usize,
    alpha: &[i32; 8],
    beta: &[i32; 8],
    active_mask: u8,
    dbf_type: u8,
) {
    let n = len.min(8);
    for k in 0..n {
        if (active_mask & (1u8 << k)) == 0 {
            continue;
        }
        let q0_idx = q0_base + k * stride;
        let p3 = plane[q0_idx - 4] as i32;
        let p2 = plane[q0_idx - 3] as i32;
        let p1 = plane[q0_idx - 2] as i32;
        let p0 = plane[q0_idx - 1] as i32;
        let q0 = plane[q0_idx] as i32;
        let q1 = plane[q0_idx + 1] as i32;
        let q2 = plane[q0_idx + 2] as i32;
        let q3 = plane[q0_idx + 3] as i32;
        let bs = dbf_calc_bs_scalar(
            p3, p2, p1, p0, q0, q1, q2, q3, alpha[k], beta[k], dbf_type, false,
        );
        match bs {
            4 => {
                plane[q0_idx - 1] = ((p2 * 3 + p1 * 8 + p0 * 10 + q0 * 8 + q1 * 3 + 16) >> 5) as Pel;
                plane[q0_idx - 2] = ((p2 * 4 + p1 * 5 + p0 * 4 + q0 * 3 + 8) >> 4) as Pel;
                plane[q0_idx - 3] = ((p3 * 2 + p2 * 2 + p1 * 2 + p0 + q0 + 4) >> 3) as Pel;
                plane[q0_idx] = ((p1 * 3 + p0 * 8 + q0 * 10 + q1 * 8 + q2 * 3 + 16) >> 5) as Pel;
                plane[q0_idx + 1] = ((p0 * 3 + q0 * 4 + q1 * 5 + q2 * 4 + 8) >> 4) as Pel;
                plane[q0_idx + 2] = ((p0 + q0 + q1 * 2 + q2 * 2 + q3 * 2 + 4) >> 3) as Pel;
            }
            3 => {
                plane[q0_idx - 1] =
                    ((p2 + (p1 << 2) + (p0 << 2) + (p0 << 1) + (q0 << 2) + q1 + 8) >> 4) as Pel;
                plane[q0_idx - 2] =
                    (((p2 << 1) + p2 + (p1 << 3) + (p0 << 2) + q0 + 8) >> 4) as Pel;
                plane[q0_idx] =
                    ((p1 + (p0 << 2) + (q0 << 2) + (q0 << 1) + (q1 << 2) + q2 + 8) >> 4) as Pel;
                plane[q0_idx + 1] =
                    (((q2 << 1) + q2 + (q1 << 3) + (q0 << 2) + p0 + 8) >> 4) as Pel;
            }
            2 => {
                plane[q0_idx - 1] =
                    (((p1 << 1) + p1 + (p0 << 3) + (p0 << 1) + (q0 << 1) + q0 + 8) >> 4) as Pel;
                plane[q0_idx] =
                    (((p0 << 1) + p0 + (q0 << 3) + (q0 << 1) + (q1 << 1) + q1 + 8) >> 4) as Pel;
            }
            1 => {
                plane[q0_idx - 1] = (((p0 << 1) + p0 + q0 + 2) >> 2) as Pel;
                plane[q0_idx] = (((q0 << 1) + q0 + p0 + 2) >> 2) as Pel;
            }
            _ => {}
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn dbf_chroma_hor_edge_batch_scalar(
    plane: &mut [Pel],
    stride: usize,
    q0_base: usize,
    len: usize,
    alpha: &[i32; 8],
    beta: &[i32; 8],
    active_mask: u8,
    dbf_type: u8,
) {
    let n = len.min(8);
    for k in 0..n {
        if (active_mask & (1u8 << k)) == 0 {
            continue;
        }
        let q0_idx = q0_base + k;
        let p3 = plane[q0_idx - 4 * stride] as i32;
        let p2 = plane[q0_idx - 3 * stride] as i32;
        let p1 = plane[q0_idx - 2 * stride] as i32;
        let p0 = plane[q0_idx - stride] as i32;
        let q0 = plane[q0_idx] as i32;
        let q1 = plane[q0_idx + stride] as i32;
        let q2 = plane[q0_idx + 2 * stride] as i32;
        let q3 = plane[q0_idx + 3 * stride] as i32;
        let bs = dbf_calc_bs_scalar(
            p3, p2, p1, p0, q0, q1, q2, q3, alpha[k], beta[k], dbf_type, true,
        );
        if bs > 0 {
            plane[q0_idx - stride] =
                (((p1 << 1) + p1 + (p0 << 3) + (p0 << 1) + (q0 << 1) + q0 + 8) >> 4) as Pel;
            plane[q0_idx] =
                (((p0 << 1) + p0 + (q0 << 3) + (q0 << 1) + (q1 << 1) + q1 + 8) >> 4) as Pel;
            if bs == 3 {
                plane[q0_idx - 2 * stride] =
                    (((p2 << 1) + p2 + (p1 << 3) + (p0 << 1) + p0 + (q0 << 1) + 8) >> 4) as Pel;
                plane[q0_idx + stride] =
                    (((q2 << 1) + q2 + (q1 << 3) + (q0 << 1) + q0 + (p0 << 1) + 8) >> 4) as Pel;
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn dbf_chroma_ver_edge_batch_scalar(
    plane: &mut [Pel],
    stride: usize,
    q0_base: usize,
    len: usize,
    alpha: &[i32; 8],
    beta: &[i32; 8],
    active_mask: u8,
    dbf_type: u8,
) {
    let n = len.min(8);
    for k in 0..n {
        if (active_mask & (1u8 << k)) == 0 {
            continue;
        }
        let q0_idx = q0_base + k * stride;
        let p3 = plane[q0_idx - 4] as i32;
        let p2 = plane[q0_idx - 3] as i32;
        let p1 = plane[q0_idx - 2] as i32;
        let p0 = plane[q0_idx - 1] as i32;
        let q0 = plane[q0_idx] as i32;
        let q1 = plane[q0_idx + 1] as i32;
        let q2 = plane[q0_idx + 2] as i32;
        let q3 = plane[q0_idx + 3] as i32;
        let bs = dbf_calc_bs_scalar(
            p3, p2, p1, p0, q0, q1, q2, q3, alpha[k], beta[k], dbf_type, true,
        );
        if bs > 0 {
            plane[q0_idx - 1] =
                (((p1 << 1) + p1 + (p0 << 3) + (p0 << 1) + (q0 << 1) + q0 + 8) >> 4) as Pel;
            plane[q0_idx] =
                (((p0 << 1) + p0 + (q0 << 3) + (q0 << 1) + (q1 << 1) + q1 + 8) >> 4) as Pel;
            if bs == 3 {
                plane[q0_idx - 2] =
                    (((p2 << 1) + p2 + (p1 << 3) + (p0 << 1) + p0 + (q0 << 1) + 8) >> 4) as Pel;
                plane[q0_idx + 1] =
                    (((q2 << 1) + q2 + (q1 << 3) + (q0 << 1) + q0 + (p0 << 1) + 8) >> 4) as Pel;
            }
        }
    }
}

/* =========================================================================
 * x86_64 AVX2 Kernels
 * ========================================================================= */

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;
    use crate::intra_pred::{
        IntraRef, DIR_XY_FLAG, DIR_XY_SIGN, DIV_DXY, DIV_DYX, FILTER_BIT, FILTER_OFFSET,
        INTRA_REF_NEG, MIPF_FILTER,
    };
    use crate::transform::{get_tr_matrix, TrType};
    use crate::types::avs3_log2;

    #[inline]
    unsafe fn hsum_epi32_m256(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let sum128 = _mm_add_epi32(lo, hi);
        let hi64 = _mm_unpackhi_epi64(sum128, sum128);
        let sum64 = _mm_add_epi32(sum128, hi64);
        let hi32 = _mm_shuffle_epi32::<0x01>(sum64);
        let sum32 = _mm_add_epi32(sum64, hi32);
        _mm_cvtsi128_si32(sum32)
    }

    #[inline]
    unsafe fn hsum_epu32_m128(v: __m128i) -> u32 {
        let hi64 = _mm_unpackhi_epi64(v, v);
        let sum64 = _mm_add_epi32(v, hi64);
        let hi32 = _mm_shuffle_epi32::<0x01>(sum64);
        let sum32 = _mm_add_epi32(sum64, hi32);
        _mm_cvtsi128_si32(sum32) as u32
    }

    #[inline]
    unsafe fn hsum_epu64_m256(v: __m256i) -> u64 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let sum128 = _mm_add_epi64(lo, hi);
        let hi64 = _mm_unpackhi_epi64(sum128, sum128);
        let sum64 = _mm_add_epi64(sum128, hi64);
        _mm_cvtsi128_si64(sum64) as u64
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn sad_u8_avx2(
        src: &[u8],
        src_stride: usize,
        ref_buf: &[u8],
        ref_stride: usize,
        w: usize,
        h: usize,
    ) -> u32 {
        if w == 0 || h == 0 {
            return 0;
        }
        let mut total = 0u32;
        if w >= 32 {
            let mut acc = _mm256_setzero_si256();
            let mut acc128 = _mm_setzero_si128();
            for y in 0..h {
                let sptr = src.as_ptr().add(y * src_stride);
                let rptr = ref_buf.as_ptr().add(y * ref_stride);
                let mut x = 0usize;
                while x + 32 <= w {
                    let vs = _mm256_loadu_si256(sptr.add(x) as *const __m256i);
                    let vr = _mm256_loadu_si256(rptr.add(x) as *const __m256i);
                    acc = _mm256_add_epi64(acc, _mm256_sad_epu8(vs, vr));
                    x += 32;
                }
                while x + 16 <= w {
                    let vs = _mm_loadu_si128(sptr.add(x) as *const __m128i);
                    let vr = _mm_loadu_si128(rptr.add(x) as *const __m128i);
                    acc128 = _mm_add_epi64(acc128, _mm_sad_epu8(vs, vr));
                    x += 16;
                }
                while x + 8 <= w {
                    let vs = _mm_loadl_epi64(sptr.add(x) as *const __m128i);
                    let vr = _mm_loadl_epi64(rptr.add(x) as *const __m128i);
                    acc128 = _mm_add_epi64(acc128, _mm_sad_epu8(vs, vr));
                    x += 8;
                }
                while x + 4 <= w {
                    let s4 = core::ptr::read_unaligned(sptr.add(x) as *const i32);
                    let r4 = core::ptr::read_unaligned(rptr.add(x) as *const i32);
                    acc128 = _mm_add_epi64(
                        acc128,
                        _mm_sad_epu8(_mm_cvtsi32_si128(s4), _mm_cvtsi32_si128(r4)),
                    );
                    x += 4;
                }
                while x < w {
                    total += (*sptr.add(x) as i32 - *rptr.add(x) as i32).unsigned_abs();
                    x += 1;
                }
            }
            let sum128 = _mm_add_epi64(acc128, _mm_unpackhi_epi64(acc128, acc128));
            total += hsum_epu64_m256(acc) as u32 + _mm_cvtsi128_si64(sum128) as u32;
        } else if w == 16 {
            let mut acc = _mm256_setzero_si256();
            let mut y = 0usize;
            while y + 2 <= h {
                let s0 = _mm_loadu_si128(src.as_ptr().add(y * src_stride) as *const __m128i);
                let s1 = _mm_loadu_si128(src.as_ptr().add((y + 1) * src_stride) as *const __m128i);
                let r0 = _mm_loadu_si128(ref_buf.as_ptr().add(y * ref_stride) as *const __m128i);
                let r1 =
                    _mm_loadu_si128(ref_buf.as_ptr().add((y + 1) * ref_stride) as *const __m128i);
                let vs = _mm256_set_m128i(s1, s0);
                let vr = _mm256_set_m128i(r1, r0);
                acc = _mm256_add_epi64(acc, _mm256_sad_epu8(vs, vr));
                y += 2;
            }
            if y < h {
                let s0 = _mm_loadu_si128(src.as_ptr().add(y * src_stride) as *const __m128i);
                let r0 = _mm_loadu_si128(ref_buf.as_ptr().add(y * ref_stride) as *const __m128i);
                let d0 = _mm_sad_epu8(s0, r0);
                let s128 = _mm_add_epi64(d0, _mm_unpackhi_epi64(d0, d0));
                total += _mm_cvtsi128_si64(s128) as u32;
            }
            total += hsum_epu64_m256(acc) as u32;
        } else if w == 8 {
            let mut acc = _mm256_setzero_si256();
            let mut y = 0usize;
            while y + 4 <= h {
                let s0 = core::ptr::read_unaligned(src.as_ptr().add(y * src_stride) as *const i64);
                let s1 =
                    core::ptr::read_unaligned(src.as_ptr().add((y + 1) * src_stride) as *const i64);
                let s2 =
                    core::ptr::read_unaligned(src.as_ptr().add((y + 2) * src_stride) as *const i64);
                let s3 =
                    core::ptr::read_unaligned(src.as_ptr().add((y + 3) * src_stride) as *const i64);
                let r0 =
                    core::ptr::read_unaligned(ref_buf.as_ptr().add(y * ref_stride) as *const i64);
                let r1 = core::ptr::read_unaligned(
                    ref_buf.as_ptr().add((y + 1) * ref_stride) as *const i64,
                );
                let r2 = core::ptr::read_unaligned(
                    ref_buf.as_ptr().add((y + 2) * ref_stride) as *const i64,
                );
                let r3 = core::ptr::read_unaligned(
                    ref_buf.as_ptr().add((y + 3) * ref_stride) as *const i64,
                );
                let vs = _mm256_set_epi64x(s3, s2, s1, s0);
                let vr = _mm256_set_epi64x(r3, r2, r1, r0);
                acc = _mm256_add_epi64(acc, _mm256_sad_epu8(vs, vr));
                y += 4;
            }
            let mut acc128 = _mm_setzero_si128();
            while y < h {
                let s0 = core::ptr::read_unaligned(src.as_ptr().add(y * src_stride) as *const i64);
                let r0 =
                    core::ptr::read_unaligned(ref_buf.as_ptr().add(y * ref_stride) as *const i64);
                acc128 = _mm_add_epi64(
                    acc128,
                    _mm_sad_epu8(_mm_cvtsi64_si128(s0), _mm_cvtsi64_si128(r0)),
                );
                y += 1;
            }
            total += hsum_epu64_m256(acc) as u32 + _mm_cvtsi128_si64(acc128) as u32;
        } else if w == 4 {
            let mut acc = _mm_setzero_si128();
            let mut y = 0usize;
            while y + 4 <= h {
                let s0 = core::ptr::read_unaligned(src.as_ptr().add(y * src_stride) as *const i32);
                let s1 =
                    core::ptr::read_unaligned(src.as_ptr().add((y + 1) * src_stride) as *const i32);
                let s2 =
                    core::ptr::read_unaligned(src.as_ptr().add((y + 2) * src_stride) as *const i32);
                let s3 =
                    core::ptr::read_unaligned(src.as_ptr().add((y + 3) * src_stride) as *const i32);
                let r0 =
                    core::ptr::read_unaligned(ref_buf.as_ptr().add(y * ref_stride) as *const i32);
                let r1 = core::ptr::read_unaligned(
                    ref_buf.as_ptr().add((y + 1) * ref_stride) as *const i32,
                );
                let r2 = core::ptr::read_unaligned(
                    ref_buf.as_ptr().add((y + 2) * ref_stride) as *const i32,
                );
                let r3 = core::ptr::read_unaligned(
                    ref_buf.as_ptr().add((y + 3) * ref_stride) as *const i32,
                );
                let vs = _mm_set_epi32(s3, s2, s1, s0);
                let vr = _mm_set_epi32(r3, r2, r1, r0);
                acc = _mm_add_epi64(acc, _mm_sad_epu8(vs, vr));
                y += 4;
            }
            while y < h {
                let s0 = core::ptr::read_unaligned(src.as_ptr().add(y * src_stride) as *const i32);
                let r0 =
                    core::ptr::read_unaligned(ref_buf.as_ptr().add(y * ref_stride) as *const i32);
                acc = _mm_add_epi64(
                    acc,
                    _mm_sad_epu8(_mm_cvtsi32_si128(s0), _mm_cvtsi32_si128(r0)),
                );
                y += 1;
            }
            let sum128 = _mm_add_epi64(acc, _mm_unpackhi_epi64(acc, acc));
            total += _mm_cvtsi128_si64(sum128) as u32;
        } else {
            let mut acc128 = _mm_setzero_si128();
            for y in 0..h {
                let sptr = src.as_ptr().add(y * src_stride);
                let rptr = ref_buf.as_ptr().add(y * ref_stride);
                let mut x = 0usize;
                while x + 16 <= w {
                    let vs = _mm_loadu_si128(sptr.add(x) as *const __m128i);
                    let vr = _mm_loadu_si128(rptr.add(x) as *const __m128i);
                    acc128 = _mm_add_epi64(acc128, _mm_sad_epu8(vs, vr));
                    x += 16;
                }
                while x + 8 <= w {
                    let vs = _mm_loadl_epi64(sptr.add(x) as *const __m128i);
                    let vr = _mm_loadl_epi64(rptr.add(x) as *const __m128i);
                    acc128 = _mm_add_epi64(acc128, _mm_sad_epu8(vs, vr));
                    x += 8;
                }
                while x + 4 <= w {
                    let s4 = core::ptr::read_unaligned(sptr.add(x) as *const i32);
                    let r4 = core::ptr::read_unaligned(rptr.add(x) as *const i32);
                    acc128 = _mm_add_epi64(
                        acc128,
                        _mm_sad_epu8(_mm_cvtsi32_si128(s4), _mm_cvtsi32_si128(r4)),
                    );
                    x += 4;
                }
                while x < w {
                    total += (*sptr.add(x) as i32 - *rptr.add(x) as i32).unsigned_abs();
                    x += 1;
                }
            }
            let sum128 = _mm_add_epi64(acc128, _mm_unpackhi_epi64(acc128, acc128));
            total += _mm_cvtsi128_si64(sum128) as u32;
        }
        total
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn sad_u16_avx2(
        src: &[u16],
        src_stride: usize,
        ref_buf: &[u16],
        ref_stride: usize,
        w: usize,
        h: usize,
    ) -> u32 {
        let mut total = 0u32;
        if w >= 16 {
            let mut acc = _mm256_setzero_si256();
            for y in 0..h {
                let sptr = src.as_ptr().add(y * src_stride);
                let rptr = ref_buf.as_ptr().add(y * ref_stride);
                let mut x = 0usize;
                while x + 16 <= w {
                    let vs = _mm256_loadu_si256(sptr.add(x) as *const __m256i);
                    let vr = _mm256_loadu_si256(rptr.add(x) as *const __m256i);
                    let vmax = _mm256_max_epu16(vs, vr);
                    let vmin = _mm256_min_epu16(vs, vr);
                    let vdiff = _mm256_sub_epi16(vmax, vmin);
                    /* Safe sum of 16 unsigned differences (each <= 1023) */
                    let lo = _mm256_unpacklo_epi16(vdiff, _mm256_setzero_si256());
                    let hi = _mm256_unpackhi_epi16(vdiff, _mm256_setzero_si256());
                    acc = _mm256_add_epi32(acc, _mm256_add_epi32(lo, hi));
                    x += 16;
                }
                while x + 8 <= w {
                    let vs = _mm_loadu_si128(sptr.add(x) as *const __m128i);
                    let vr = _mm_loadu_si128(rptr.add(x) as *const __m128i);
                    let vdiff = _mm_sub_epi16(_mm_max_epu16(vs, vr), _mm_min_epu16(vs, vr));
                    let v32 = _mm256_cvtepu16_epi32(vdiff);
                    acc = _mm256_add_epi32(acc, v32);
                    x += 8;
                }
                while x < w {
                    total += (*sptr.add(x) as i32 - *rptr.add(x) as i32).unsigned_abs();
                    x += 1;
                }
            }
            total += hsum_epi32_m256(acc) as u32;
        } else if w >= 8 {
            let mut acc = _mm256_setzero_si256();
            for y in 0..h {
                let sptr = src.as_ptr().add(y * src_stride);
                let rptr = ref_buf.as_ptr().add(y * ref_stride);
                let vs = _mm_loadu_si128(sptr as *const __m128i);
                let vr = _mm_loadu_si128(rptr as *const __m128i);
                let vdiff = _mm_sub_epi16(_mm_max_epu16(vs, vr), _mm_min_epu16(vs, vr));
                acc = _mm256_add_epi32(acc, _mm256_cvtepu16_epi32(vdiff));
                for x in 8..w {
                    total += (*sptr.add(x) as i32 - *rptr.add(x) as i32).unsigned_abs();
                }
            }
            total += hsum_epi32_m256(acc) as u32;
        } else if w == 4 {
            let mut acc = _mm_setzero_si128();
            for y in 0..h {
                let sptr = src.as_ptr().add(y * src_stride);
                let rptr = ref_buf.as_ptr().add(y * ref_stride);
                let vs = _mm_loadl_epi64(sptr as *const __m128i);
                let vr = _mm_loadl_epi64(rptr as *const __m128i);
                let vdiff = _mm_sub_epi16(_mm_max_epu16(vs, vr), _mm_min_epu16(vs, vr));
                acc = _mm_add_epi32(acc, _mm_cvtepu16_epi32(vdiff));
            }
            total += hsum_epu32_m128(acc);
        } else {
            return super::sad_u16_scalar(src, src_stride, ref_buf, ref_stride, w, h);
        }
        total
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn sse_u16_avx2(
        src: &[u16],
        src_stride: usize,
        ref_buf: &[u16],
        ref_stride: usize,
        w: usize,
        h: usize,
    ) -> u64 {
        let mut total = 0u64;
        /* For 8-bit/10-bit pixels, |d| <= 1023, so d*d fits in i32 (<= 1,046,529),
         * and pairwise _mm256_madd_epi16 sums at most 2*1023^2 = 2,093,058 << i32::MAX.
         * Accumulate per-row or small batches into i32 and widen to i64 to avoid i32 overflow
         * on large blocks (e.g. 128x128 * 1023^2 = 1.7e10 > 2^31). */
        let mut acc64 = _mm256_setzero_si256();
        let zero = _mm256_setzero_si256();

        if w >= 16 {
            for y in 0..h {
                let sptr = src.as_ptr().add(y * src_stride);
                let rptr = ref_buf.as_ptr().add(y * ref_stride);
                let mut row_acc = _mm256_setzero_si256();
                let mut x = 0usize;
                while x + 16 <= w {
                    let vs = _mm256_loadu_si256(sptr.add(x) as *const __m256i);
                    let vr = _mm256_loadu_si256(rptr.add(x) as *const __m256i);
                    let vdiff = _mm256_sub_epi16(vs, vr);
                    let sq = _mm256_madd_epi16(vdiff, vdiff);
                    row_acc = _mm256_add_epi32(row_acc, sq);
                    x += 16;
                }
                while x + 8 <= w {
                    let vs = _mm_loadu_si128(sptr.add(x) as *const __m128i);
                    let vr = _mm_loadu_si128(rptr.add(x) as *const __m128i);
                    let vdiff = _mm_sub_epi16(vs, vr);
                    let sq = _mm_madd_epi16(vdiff, vdiff);
                    row_acc = _mm256_add_epi32(row_acc, _mm256_zextsi128_si256(sq));
                    x += 8;
                }
                while x < w {
                    let d = *sptr.add(x) as i64 - *rptr.add(x) as i64;
                    total += (d * d) as u64;
                    x += 1;
                }
                let lo = _mm256_unpacklo_epi32(row_acc, zero);
                let hi = _mm256_unpackhi_epi32(row_acc, zero);
                acc64 = _mm256_add_epi64(acc64, _mm256_add_epi64(lo, hi));
            }
            total += hsum_epu64_m256(acc64);
        } else if w >= 8 {
            for y in 0..h {
                let sptr = src.as_ptr().add(y * src_stride);
                let rptr = ref_buf.as_ptr().add(y * ref_stride);
                let vs = _mm_loadu_si128(sptr as *const __m128i);
                let vr = _mm_loadu_si128(rptr as *const __m128i);
                let vdiff = _mm_sub_epi16(vs, vr);
                let sq = _mm_madd_epi16(vdiff, vdiff);
                let sq256 = _mm256_zextsi128_si256(sq);
                let lo = _mm256_unpacklo_epi32(sq256, zero);
                let hi = _mm256_unpackhi_epi32(sq256, zero);
                acc64 = _mm256_add_epi64(acc64, _mm256_add_epi64(lo, hi));
                for x in 8..w {
                    let d = *sptr.add(x) as i64 - *rptr.add(x) as i64;
                    total += (d * d) as u64;
                }
            }
            total += hsum_epu64_m256(acc64);
        } else if w == 4 {
            let mut acc128 = _mm_setzero_si128();
            for y in 0..h {
                let sptr = src.as_ptr().add(y * src_stride);
                let rptr = ref_buf.as_ptr().add(y * ref_stride);
                let vs = _mm_loadl_epi64(sptr as *const __m128i);
                let vr = _mm_loadl_epi64(rptr as *const __m128i);
                let vdiff = _mm_sub_epi16(vs, vr);
                let sq = _mm_madd_epi16(vdiff, vdiff);
                acc128 = _mm_add_epi32(acc128, sq);
            }
            let hi64 = _mm_unpackhi_epi64(acc128, acc128);
            let sum64 = _mm_add_epi32(acc128, hi64);
            let hi32 = _mm_shuffle_epi32::<0x01>(sum64);
            let sum32 = _mm_add_epi32(sum64, hi32);
            total += (_mm_cvtsi128_si32(sum32) as u32) as u64;
        } else {
            return super::sse_u16_scalar(src, src_stride, ref_buf, ref_stride, w, h);
        }
        total
    }

    #[inline]
    unsafe fn hadamard_4x4_pair_sum(
        s0: *const u16,
        s1: *const u16,
        s2: *const u16,
        s3: *const u16,
        r0: *const u16,
        r1: *const u16,
        r2: *const u16,
        r3: *const u16,
    ) -> u32 {
        /* Load 8 u16 values per row -> two 4x4 blocks side-by-side (left 4 in low 64 bits, right 4 in high 64 bits).
         * Difference is in [-1023..1023]; 4x4 Hadamard outputs are <= 16*1023 = 16368, fitting safely in i16! */
        let d0 = _mm_sub_epi16(
            _mm_loadu_si128(s0 as *const __m128i),
            _mm_loadu_si128(r0 as *const __m128i),
        );
        let d1 = _mm_sub_epi16(
            _mm_loadu_si128(s1 as *const __m128i),
            _mm_loadu_si128(r1 as *const __m128i),
        );
        let d2 = _mm_sub_epi16(
            _mm_loadu_si128(s2 as *const __m128i),
            _mm_loadu_si128(r2 as *const __m128i),
        );
        let d3 = _mm_sub_epi16(
            _mm_loadu_si128(s3 as *const __m128i),
            _mm_loadu_si128(r3 as *const __m128i),
        );

        /* Vertical 4-point Hadamard on the two 4x4 blocks simultaneously */
        let a0 = _mm_add_epi16(d0, d2);
        let a1 = _mm_sub_epi16(d0, d2);
        let a2 = _mm_add_epi16(d1, d3);
        let a3 = _mm_sub_epi16(d1, d3);

        let v0 = _mm_add_epi16(a0, a2);
        let v1 = _mm_add_epi16(a1, a3);
        let v2 = _mm_sub_epi16(a0, a2);
        let v3 = _mm_sub_epi16(a1, a3);

        /* Transpose the two 4x4 i16 matrices in-register (left 4x4 in low 64 bits, right 4x4 in high 64 bits) */
        let t01l = _mm_unpacklo_epi16(v0, v1); // [L00 L10 L01 L11 L02 L12 L03 L13]
        let t23l = _mm_unpacklo_epi16(v2, v3); // [L20 L30 L21 L31 L22 L32 L23 L33]
        let t01h = _mm_unpackhi_epi16(v0, v1); // [R00 R10 R01 R11 R02 R12 R03 R13]
        let t23h = _mm_unpackhi_epi16(v2, v3); // [R20 R30 R21 R31 R22 R32 R23 R33]

        let col01_l = _mm_unpacklo_epi32(t01l, t23l); // L col0 (lo64) | L col1 (hi64)
        let col23_l = _mm_unpackhi_epi32(t01l, t23l); // L col2 (lo64) | L col3 (hi64)
        let col01_h = _mm_unpacklo_epi32(t01h, t23h); // R col0 (lo64) | R col1 (hi64)
        let col23_h = _mm_unpackhi_epi32(t01h, t23h); // R col2 (lo64) | R col3 (hi64)

        let row0 = _mm_unpacklo_epi64(col01_l, col01_h); // L col0 | R col0
        let row1 = _mm_unpackhi_epi64(col01_l, col01_h); // L col1 | R col1
        let row2 = _mm_unpacklo_epi64(col23_l, col23_h); // L col2 | R col2
        let row3 = _mm_unpackhi_epi64(col23_l, col23_h); // L col3 | R col3

        /* Horizontal 4-point Hadamard */
        let b0 = _mm_add_epi16(row0, row2);
        let b1 = _mm_sub_epi16(row0, row2);
        let b2 = _mm_add_epi16(row1, row3);
        let b3 = _mm_sub_epi16(row1, row3);

        let h0 = _mm_abs_epi16(_mm_add_epi16(b0, b2));
        let h1 = _mm_abs_epi16(_mm_add_epi16(b1, b3));
        let h2 = _mm_abs_epi16(_mm_sub_epi16(b0, b2));
        let h3 = _mm_abs_epi16(_mm_sub_epi16(b1, b3));

        /* Sum left 4x4 (low 64 bits) and right 4x4 (high 64 bits) separately so (+1)>>1 matches per-4x4! */
        let sum_01 = _mm_add_epi16(h0, h1);
        let sum_23 = _mm_add_epi16(h2, h3);
        /* Use 32-bit madd to prevent i16 overflow when |h_i| up to 16368 */
        let ones = _mm_set1_epi16(1);
        let s32 = _mm_add_epi32(_mm_madd_epi16(sum_01, ones), _mm_madd_epi16(sum_23, ones));
        /* s32 has [L_even, L_odd, R_even, R_odd] */
        let shuf = _mm_shuffle_epi32::<0xB1>(s32); // [L_odd, L_even, R_odd, R_even]
        let lr_sum = _mm_add_epi32(s32, shuf);
        let satd_l = ((_mm_cvtsi128_si32(lr_sum) as u32) + 1) >> 1;
        let satd_r = ((_mm_extract_epi32::<2>(lr_sum) as u32) + 1) >> 1;
        satd_l + satd_r
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn satd_u16_avx2(
        src: &[u16],
        src_stride: usize,
        ref_buf: &[u16],
        ref_stride: usize,
        w: usize,
        h: usize,
    ) -> u32 {
        if (w & 3) != 0 || (h & 3) != 0 {
            return super::sad_u16_scalar(src, src_stride, ref_buf, ref_stride, w, h);
        }
        let mut total = 0u32;
        let mut y = 0usize;
        while y < h {
            let s0 = src.as_ptr().add(y * src_stride);
            let s1 = s0.add(src_stride);
            let s2 = s1.add(src_stride);
            let s3 = s2.add(src_stride);
            let r0 = ref_buf.as_ptr().add(y * ref_stride);
            let r1 = r0.add(ref_stride);
            let r2 = r1.add(ref_stride);
            let r3 = r2.add(ref_stride);
            let mut x = 0usize;
            while x + 8 <= w {
                total += hadamard_4x4_pair_sum(
                    s0.add(x),
                    s1.add(x),
                    s2.add(x),
                    s3.add(x),
                    r0.add(x),
                    r1.add(x),
                    r2.add(x),
                    r3.add(x),
                );
                x += 8;
            }
            if x < w {
                total += super::satd_4x4_scalar(
                    &src[y * src_stride + x..],
                    src_stride,
                    &ref_buf[y * ref_stride + x..],
                    ref_stride,
                );
            }
            y += 4;
        }
        total
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sub_block_i16_avx2(
        orig: &[u16],
        orig_stride: usize,
        pred: &[u16],
        pred_stride: usize,
        res: &mut [i16],
        res_stride: usize,
        w: usize,
        h: usize,
    ) {
        for y in 0..h {
            let optr = orig.as_ptr().add(y * orig_stride);
            let pptr = pred.as_ptr().add(y * pred_stride);
            let rptr = res.as_mut_ptr().add(y * res_stride);
            let mut x = 0usize;
            while x + 16 <= w {
                let vo = _mm256_loadu_si256(optr.add(x) as *const __m256i);
                let vp = _mm256_loadu_si256(pptr.add(x) as *const __m256i);
                _mm256_storeu_si256(rptr.add(x) as *mut __m256i, _mm256_sub_epi16(vo, vp));
                x += 16;
            }
            while x + 8 <= w {
                let vo = _mm_loadu_si128(optr.add(x) as *const __m128i);
                let vp = _mm_loadu_si128(pptr.add(x) as *const __m128i);
                _mm_storeu_si128(rptr.add(x) as *mut __m128i, _mm_sub_epi16(vo, vp));
                x += 8;
            }
            while x < w {
                *rptr.add(x) = (*optr.add(x) as i32 - *pptr.add(x) as i32) as i16;
                x += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn recon_block_u16_avx2(
        pred: &[u16],
        pred_stride: usize,
        res: &[i16],
        res_stride: usize,
        recon: &mut [u16],
        recon_stride: usize,
        w: usize,
        h: usize,
        bit_depth: i32,
    ) {
        let max_val = (1i32 << bit_depth) - 1;
        let vmin = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi16(max_val as i16);
        let vmin128 = _mm_setzero_si128();
        let vmax128 = _mm_set1_epi16(max_val as i16);

        for y in 0..h {
            let pptr = pred.as_ptr().add(y * pred_stride);
            let rptr = res.as_ptr().add(y * res_stride);
            let dptr = recon.as_mut_ptr().add(y * recon_stride);
            let mut x = 0usize;
            /* Since pred in [0..1023] and res in [-1024..1023], pred+res is in [-1024..2046],
             * strictly inside signed i16 [-32768..32767] with zero wraparound! */
            while x + 16 <= w {
                let vp = _mm256_loadu_si256(pptr.add(x) as *const __m256i);
                let vr = _mm256_loadu_si256(rptr.add(x) as *const __m256i);
                let vsum = _mm256_add_epi16(vp, vr);
                let vclip = _mm256_min_epi16(_mm256_max_epi16(vsum, vmin), vmax);
                _mm256_storeu_si256(dptr.add(x) as *mut __m256i, vclip);
                x += 16;
            }
            while x + 8 <= w {
                let vp = _mm_loadu_si128(pptr.add(x) as *const __m128i);
                let vr = _mm_loadu_si128(rptr.add(x) as *const __m128i);
                let vsum = _mm_add_epi16(vp, vr);
                let vclip = _mm_min_epi16(_mm_max_epi16(vsum, vmin128), vmax128);
                _mm_storeu_si128(dptr.add(x) as *mut __m128i, vclip);
                x += 8;
            }
            while x < w {
                let v = *pptr.add(x) as i32 + *rptr.add(x) as i32;
                *dptr.add(x) = super::clip3(0, max_val, v) as u16;
                x += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn bi_pred_avg_avx2(
        pred0: &mut [u16],
        pred0_stride: usize,
        pred1: &[u16],
        pred1_stride: usize,
        w: usize,
        h: usize,
    ) {
        for j in 0..h {
            let p0 = pred0.as_mut_ptr().add(j * pred0_stride);
            let p1 = pred1.as_ptr().add(j * pred1_stride);
            let mut i = 0usize;
            /* _mm256_avg_epu16 computes (a + b + 1) >> 1 exactly for all 16-bit unsigned values! */
            while i + 16 <= w {
                let v0 = _mm256_loadu_si256(p0.add(i) as *const __m256i);
                let v1 = _mm256_loadu_si256(p1.add(i) as *const __m256i);
                _mm256_storeu_si256(p0.add(i) as *mut __m256i, _mm256_avg_epu16(v0, v1));
                i += 16;
            }
            while i + 8 <= w {
                let v0 = _mm_loadu_si128(p0.add(i) as *const __m128i);
                let v1 = _mm_loadu_si128(p1.add(i) as *const __m128i);
                _mm_storeu_si128(p0.add(i) as *mut __m128i, _mm_avg_epu16(v0, v1));
                i += 8;
            }
            while i < w {
                *p0.add(i) = ((*p0.add(i) as i32 + *p1.add(i) as i32 + 1) >> 1) as u16;
                i += 1;
            }
        }
    }

    #[inline]
    unsafe fn mc_8tap_h_8pel_i32(
        p: *const u16,
        vf01: __m256i,
        vf23: __m256i,
        vf45: __m256i,
        vf67: __m256i,
    ) -> __m256i {
        let m0 = _mm_loadu_si128(p.sub(3) as *const __m128i);
        let m1 = _mm_loadu_si128(p.sub(2) as *const __m128i);
        let m2 = _mm_loadu_si128(p.sub(1) as *const __m128i);
        let m3 = _mm_loadu_si128(p as *const __m128i);
        let m4 = _mm_loadu_si128(p.add(1) as *const __m128i);
        let m5 = _mm_loadu_si128(p.add(2) as *const __m128i);
        let m6 = _mm_loadu_si128(p.add(3) as *const __m128i);
        let m7 = _mm_loadu_si128(p.add(4) as *const __m128i);

        let v0 = _mm256_cvtepu16_epi32(m0);
        let v1 = _mm256_cvtepu16_epi32(m1);
        let v2 = _mm256_cvtepu16_epi32(m2);
        let v3 = _mm256_cvtepu16_epi32(m3);
        let v4 = _mm256_cvtepu16_epi32(m4);
        let v5 = _mm256_cvtepu16_epi32(m5);
        let v6 = _mm256_cvtepu16_epi32(m6);
        let v7 = _mm256_cvtepu16_epi32(m7);

        /* Pairwise pack 16-bit samples: taps * pixels fits safely in i32 via madd_epi16:
         * max positive sum per pair <= (57+19)*1023 = 77748; even all 8 taps <= 99*1023 = 101,277.
         * Better yet, use _mm256_mullo_epi32 or pack pairs into i16 (pixels <= 1023, taps <= 57). */
        let p01 = _mm256_or_si256(v0, _mm256_slli_epi32::<16>(v1));
        let p23 = _mm256_or_si256(v2, _mm256_slli_epi32::<16>(v3));
        let p45 = _mm256_or_si256(v4, _mm256_slli_epi32::<16>(v5));
        let p67 = _mm256_or_si256(v6, _mm256_slli_epi32::<16>(v7));

        let s01 = _mm256_madd_epi16(p01, vf01);
        let s23 = _mm256_madd_epi16(p23, vf23);
        let s45 = _mm256_madd_epi16(p45, vf45);
        let s67 = _mm256_madd_epi16(p67, vf67);
        _mm256_add_epi32(_mm256_add_epi32(s01, s23), _mm256_add_epi32(s45, s67))
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mc_luma_h_avx2(
        src: &[u16],
        src_stride: usize,
        src_base: usize,
        dst: &mut [u16],
        dst_stride: usize,
        w: usize,
        h: usize,
        f: &[i32; 8],
        max_pel: i32,
    ) {
        let pack2 = |a: i32, b: i32| -> i32 { (a & 0xFFFF) | (b << 16) };
        let vf01 = _mm256_set1_epi32(pack2(f[0], f[1]));
        let vf23 = _mm256_set1_epi32(pack2(f[2], f[3]));
        let vf45 = _mm256_set1_epi32(pack2(f[4], f[5]));
        let vf67 = _mm256_set1_epi32(pack2(f[6], f[7]));
        let voff = _mm256_set1_epi32(32);
        let vzero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(max_pel);

        for j in 0..h {
            let sptr = src.as_ptr().add(src_base + j * src_stride);
            let dptr = dst.as_mut_ptr().add(j * dst_stride);
            let mut i = 0usize;
            while i + 8 <= w {
                let sum = mc_8tap_h_8pel_i32(sptr.add(i), vf01, vf23, vf45, vf67);
                let shifted = _mm256_srai_epi32::<6>(_mm256_add_epi32(sum, voff));
                let clipped = _mm256_min_epi32(_mm256_max_epi32(shifted, vzero), vmax);
                let lo = _mm256_castsi256_si128(clipped);
                let hi = _mm256_extracti128_si256::<1>(clipped);
                let packed = _mm_packus_epi32(lo, hi);
                _mm_storeu_si128(dptr.add(i) as *mut __m128i, packed);
                i += 8;
            }
            while i < w {
                let p = sptr.add(i);
                let sum = f[0] * (*p.sub(3) as i32)
                    + f[1] * (*p.sub(2) as i32)
                    + f[2] * (*p.sub(1) as i32)
                    + f[3] * (*p as i32)
                    + f[4] * (*p.add(1) as i32)
                    + f[5] * (*p.add(2) as i32)
                    + f[6] * (*p.add(3) as i32)
                    + f[7] * (*p.add(4) as i32);
                *dptr.add(i) = super::clip3(0, max_pel, (sum + 32) >> 6) as u16;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mc_luma_v_avx2(
        src: &[u16],
        src_stride: usize,
        src_base: usize,
        dst: &mut [u16],
        dst_stride: usize,
        w: usize,
        h: usize,
        f: &[i32; 8],
        max_pel: i32,
    ) {
        let s = src_stride;
        let pack2 = |a: i32, b: i32| -> i32 { (a & 0xFFFF) | (b << 16) };
        let vf01 = _mm256_set1_epi32(pack2(f[0], f[1]));
        let vf23 = _mm256_set1_epi32(pack2(f[2], f[3]));
        let vf45 = _mm256_set1_epi32(pack2(f[4], f[5]));
        let vf67 = _mm256_set1_epi32(pack2(f[6], f[7]));
        let voff = _mm256_set1_epi32(32);
        let vzero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(max_pel);

        for j in 0..h {
            let p = src.as_ptr().add(src_base + j * s);
            let r0 = p.sub(3 * s);
            let r1 = p.sub(2 * s);
            let r2 = p.sub(s);
            let r3 = p;
            let r4 = p.add(s);
            let r5 = p.add(2 * s);
            let r6 = p.add(3 * s);
            let r7 = p.add(4 * s);
            let dptr = dst.as_mut_ptr().add(j * dst_stride);

            let mut i = 0usize;
            while i + 8 <= w {
                let v0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(r0.add(i) as *const __m128i));
                let v1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(r1.add(i) as *const __m128i));
                let v2 = _mm256_cvtepu16_epi32(_mm_loadu_si128(r2.add(i) as *const __m128i));
                let v3 = _mm256_cvtepu16_epi32(_mm_loadu_si128(r3.add(i) as *const __m128i));
                let v4 = _mm256_cvtepu16_epi32(_mm_loadu_si128(r4.add(i) as *const __m128i));
                let v5 = _mm256_cvtepu16_epi32(_mm_loadu_si128(r5.add(i) as *const __m128i));
                let v6 = _mm256_cvtepu16_epi32(_mm_loadu_si128(r6.add(i) as *const __m128i));
                let v7 = _mm256_cvtepu16_epi32(_mm_loadu_si128(r7.add(i) as *const __m128i));

                let p01 = _mm256_or_si256(v0, _mm256_slli_epi32::<16>(v1));
                let p23 = _mm256_or_si256(v2, _mm256_slli_epi32::<16>(v3));
                let p45 = _mm256_or_si256(v4, _mm256_slli_epi32::<16>(v5));
                let p67 = _mm256_or_si256(v6, _mm256_slli_epi32::<16>(v7));

                let sum = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(p01, vf01), _mm256_madd_epi16(p23, vf23)),
                    _mm256_add_epi32(_mm256_madd_epi16(p45, vf45), _mm256_madd_epi16(p67, vf67)),
                );
                let shifted = _mm256_srai_epi32::<6>(_mm256_add_epi32(sum, voff));
                let clipped = _mm256_min_epi32(_mm256_max_epi32(shifted, vzero), vmax);
                let packed = _mm_packus_epi32(
                    _mm256_castsi256_si128(clipped),
                    _mm256_extracti128_si256::<1>(clipped),
                );
                _mm_storeu_si128(dptr.add(i) as *mut __m128i, packed);
                i += 8;
            }
            while i < w {
                let sum = f[0] * (*r0.add(i) as i32)
                    + f[1] * (*r1.add(i) as i32)
                    + f[2] * (*r2.add(i) as i32)
                    + f[3] * (*r3.add(i) as i32)
                    + f[4] * (*r4.add(i) as i32)
                    + f[5] * (*r5.add(i) as i32)
                    + f[6] * (*r6.add(i) as i32)
                    + f[7] * (*r7.add(i) as i32);
                *dptr.add(i) = super::clip3(0, max_pel, (sum + 32) >> 6) as u16;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mc_luma_2d_avx2(
        src: &[u16],
        src_stride: usize,
        src_top_left_base: usize,
        dst: &mut [u16],
        dst_stride: usize,
        w: usize,
        h: usize,
        fh: &[i32; 8],
        fv: &[i32; 8],
        bit_depth: i32,
        tmp: &mut [i32],
    ) {
        let tmp_h = h + 7;
        let shift1 = bit_depth - 8;
        let offset1 = (1i32 << shift1) >> 1;
        let shift2 = 20 - bit_depth;
        let offset2 = 1i32 << (19 - bit_depth);
        let max_pel = (1i32 << bit_depth) - 1;

        let pack2 = |a: i32, b: i32| -> i32 { (a & 0xFFFF) | (b << 16) };
        let vfh01 = _mm256_set1_epi32(pack2(fh[0], fh[1]));
        let vfh23 = _mm256_set1_epi32(pack2(fh[2], fh[3]));
        let vfh45 = _mm256_set1_epi32(pack2(fh[4], fh[5]));
        let vfh67 = _mm256_set1_epi32(pack2(fh[6], fh[7]));
        let voff1 = _mm256_set1_epi32(offset1);
        let vsh1 = _mm_cvtsi32_si128(shift1);

        for j in 0..tmp_h {
            let sptr = src.as_ptr().add(src_top_left_base + j * src_stride);
            let tptr = tmp.as_mut_ptr().add(j * w);
            let mut i = 0usize;
            while i + 8 <= w {
                let sum = mc_8tap_h_8pel_i32(sptr.add(i), vfh01, vfh23, vfh45, vfh67);
                let tval = _mm256_sra_epi32(_mm256_add_epi32(sum, voff1), vsh1);
                _mm256_storeu_si256(tptr.add(i) as *mut __m256i, tval);
                i += 8;
            }
            while i < w {
                let p = sptr.add(i);
                let sum = fh[0] * (*p.sub(3) as i32)
                    + fh[1] * (*p.sub(2) as i32)
                    + fh[2] * (*p.sub(1) as i32)
                    + fh[3] * (*p as i32)
                    + fh[4] * (*p.add(1) as i32)
                    + fh[5] * (*p.add(2) as i32)
                    + fh[6] * (*p.add(3) as i32)
                    + fh[7] * (*p.add(4) as i32);
                *tptr.add(i) = (sum + offset1) >> shift1;
                i += 1;
            }
        }

        let vfv0 = _mm256_set1_epi32(fv[0]);
        let vfv1 = _mm256_set1_epi32(fv[1]);
        let vfv2 = _mm256_set1_epi32(fv[2]);
        let vfv3 = _mm256_set1_epi32(fv[3]);
        let vfv4 = _mm256_set1_epi32(fv[4]);
        let vfv5 = _mm256_set1_epi32(fv[5]);
        let vfv6 = _mm256_set1_epi32(fv[6]);
        let vfv7 = _mm256_set1_epi32(fv[7]);
        let voff2 = _mm256_set1_epi32(offset2);
        let vsh2 = _mm_cvtsi32_si128(shift2);
        let vzero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(max_pel);

        for j in 0..h {
            let tptr = tmp.as_ptr().add(j * w);
            let dptr = dst.as_mut_ptr().add(j * dst_stride);
            let mut i = 0usize;
            while i + 8 <= w {
                let t0 = _mm256_loadu_si256(tptr.add(i) as *const __m256i);
                let t1 = _mm256_loadu_si256(tptr.add(i + w) as *const __m256i);
                let t2 = _mm256_loadu_si256(tptr.add(i + 2 * w) as *const __m256i);
                let t3 = _mm256_loadu_si256(tptr.add(i + 3 * w) as *const __m256i);
                let t4 = _mm256_loadu_si256(tptr.add(i + 4 * w) as *const __m256i);
                let t5 = _mm256_loadu_si256(tptr.add(i + 5 * w) as *const __m256i);
                let t6 = _mm256_loadu_si256(tptr.add(i + 6 * w) as *const __m256i);
                let t7 = _mm256_loadu_si256(tptr.add(i + 7 * w) as *const __m256i);

                let s0 = _mm256_mullo_epi32(t0, vfv0);
                let s1 = _mm256_mullo_epi32(t1, vfv1);
                let s2 = _mm256_mullo_epi32(t2, vfv2);
                let s3 = _mm256_mullo_epi32(t3, vfv3);
                let s4 = _mm256_mullo_epi32(t4, vfv4);
                let s5 = _mm256_mullo_epi32(t5, vfv5);
                let s6 = _mm256_mullo_epi32(t6, vfv6);
                let s7 = _mm256_mullo_epi32(t7, vfv7);

                let sum = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)),
                    _mm256_add_epi32(_mm256_add_epi32(s4, s5), _mm256_add_epi32(s6, s7)),
                );
                let shifted = _mm256_sra_epi32(_mm256_add_epi32(sum, voff2), vsh2);
                let clipped = _mm256_min_epi32(_mm256_max_epi32(shifted, vzero), vmax);
                let packed = _mm_packus_epi32(
                    _mm256_castsi256_si128(clipped),
                    _mm256_extracti128_si256::<1>(clipped),
                );
                _mm_storeu_si128(dptr.add(i) as *mut __m128i, packed);
                i += 8;
            }
            while i < w {
                let t = i;
                let tp = tptr.add(t);
                let sum = fv[0] * *tp
                    + fv[1] * *tp.add(w)
                    + fv[2] * *tp.add(2 * w)
                    + fv[3] * *tp.add(3 * w)
                    + fv[4] * *tp.add(4 * w)
                    + fv[5] * *tp.add(5 * w)
                    + fv[6] * *tp.add(6 * w)
                    + fv[7] * *tp.add(7 * w);
                *dptr.add(i) = super::clip3(0, max_pel, (sum + offset2) >> shift2) as u16;
                i += 1;
            }
        }
    }

    #[inline]
    unsafe fn mc_4tap_h_8pel_i32(p: *const u16, vf01: __m256i, vf23: __m256i) -> __m256i {
        let v0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.sub(1) as *const __m128i));
        let v1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i));
        let v2 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(1) as *const __m128i));
        let v3 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(2) as *const __m128i));
        let p01 = _mm256_or_si256(v0, _mm256_slli_epi32::<16>(v1));
        let p23 = _mm256_or_si256(v2, _mm256_slli_epi32::<16>(v3));
        _mm256_add_epi32(_mm256_madd_epi16(p01, vf01), _mm256_madd_epi16(p23, vf23))
    }

    #[inline]
    unsafe fn mc_4tap_h_4pel_i32(p: *const u16, vf01: __m128i, vf23: __m128i) -> __m128i {
        let v0 = _mm_cvtepu16_epi32(_mm_loadl_epi64(p.sub(1) as *const __m128i));
        let v1 = _mm_cvtepu16_epi32(_mm_loadl_epi64(p as *const __m128i));
        let v2 = _mm_cvtepu16_epi32(_mm_loadl_epi64(p.add(1) as *const __m128i));
        let v3 = _mm_cvtepu16_epi32(_mm_loadl_epi64(p.add(2) as *const __m128i));
        let p01 = _mm_or_si128(v0, _mm_slli_epi32::<16>(v1));
        let p23 = _mm_or_si128(v2, _mm_slli_epi32::<16>(v3));
        _mm_add_epi32(_mm_madd_epi16(p01, vf01), _mm_madd_epi16(p23, vf23))
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mc_chroma_h_avx2(
        src: &[u16],
        src_stride: usize,
        src_base: usize,
        dst: &mut [u16],
        dst_stride: usize,
        w: usize,
        h: usize,
        f: &[i32; 4],
        max_pel: i32,
    ) {
        let pack2 = |a: i32, b: i32| -> i32 { (a & 0xFFFF) | (b << 16) };
        let vf01_val = pack2(f[0], f[1]);
        let vf23_val = pack2(f[2], f[3]);
        let vf01 = _mm256_set1_epi32(vf01_val);
        let vf23 = _mm256_set1_epi32(vf23_val);
        let vf01_128 = _mm_set1_epi32(vf01_val);
        let vf23_128 = _mm_set1_epi32(vf23_val);
        let voff = _mm256_set1_epi32(32);
        let voff128 = _mm_set1_epi32(32);
        let vzero = _mm256_setzero_si256();
        let vzero128 = _mm_setzero_si128();
        let vmax = _mm256_set1_epi32(max_pel);
        let vmax128 = _mm_set1_epi32(max_pel);

        for j in 0..h {
            let sptr = src.as_ptr().add(src_base + j * src_stride);
            let dptr = dst.as_mut_ptr().add(j * dst_stride);
            let mut i = 0usize;
            while i + 8 <= w {
                let sum = mc_4tap_h_8pel_i32(sptr.add(i), vf01, vf23);
                let shifted = _mm256_srai_epi32::<6>(_mm256_add_epi32(sum, voff));
                let clipped = _mm256_min_epi32(_mm256_max_epi32(shifted, vzero), vmax);
                let packed = _mm_packus_epi32(
                    _mm256_castsi256_si128(clipped),
                    _mm256_extracti128_si256::<1>(clipped),
                );
                _mm_storeu_si128(dptr.add(i) as *mut __m128i, packed);
                i += 8;
            }
            while i + 4 <= w {
                let sum = mc_4tap_h_4pel_i32(sptr.add(i), vf01_128, vf23_128);
                let shifted = _mm_srai_epi32::<6>(_mm_add_epi32(sum, voff128));
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, vzero128), vmax128);
                let packed = _mm_packus_epi32(clipped, clipped);
                _mm_storel_epi64(dptr.add(i) as *mut __m128i, packed);
                i += 4;
            }
            while i < w {
                let p = sptr.add(i);
                let sum = f[0] * (*p.sub(1) as i32)
                    + f[1] * (*p as i32)
                    + f[2] * (*p.add(1) as i32)
                    + f[3] * (*p.add(2) as i32);
                *dptr.add(i) = super::clip3(0, max_pel, (sum + 32) >> 6) as u16;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mc_chroma_v_avx2(
        src: &[u16],
        src_stride: usize,
        src_base: usize,
        dst: &mut [u16],
        dst_stride: usize,
        w: usize,
        h: usize,
        f: &[i32; 4],
        max_pel: i32,
    ) {
        let s = src_stride;
        let pack2 = |a: i32, b: i32| -> i32 { (a & 0xFFFF) | (b << 16) };
        let vf01_val = pack2(f[0], f[1]);
        let vf23_val = pack2(f[2], f[3]);
        let vf01 = _mm256_set1_epi32(vf01_val);
        let vf23 = _mm256_set1_epi32(vf23_val);
        let vf01_128 = _mm_set1_epi32(vf01_val);
        let vf23_128 = _mm_set1_epi32(vf23_val);
        let voff = _mm256_set1_epi32(32);
        let voff128 = _mm_set1_epi32(32);
        let vzero = _mm256_setzero_si256();
        let vzero128 = _mm_setzero_si128();
        let vmax = _mm256_set1_epi32(max_pel);
        let vmax128 = _mm_set1_epi32(max_pel);

        for j in 0..h {
            let p = src.as_ptr().add(src_base + j * s);
            let r0 = p.sub(s);
            let r1 = p;
            let r2 = p.add(s);
            let r3 = p.add(2 * s);
            let dptr = dst.as_mut_ptr().add(j * dst_stride);

            let mut i = 0usize;
            while i + 8 <= w {
                let v0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(r0.add(i) as *const __m128i));
                let v1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(r1.add(i) as *const __m128i));
                let v2 = _mm256_cvtepu16_epi32(_mm_loadu_si128(r2.add(i) as *const __m128i));
                let v3 = _mm256_cvtepu16_epi32(_mm_loadu_si128(r3.add(i) as *const __m128i));
                let p01 = _mm256_or_si256(v0, _mm256_slli_epi32::<16>(v1));
                let p23 = _mm256_or_si256(v2, _mm256_slli_epi32::<16>(v3));
                let sum =
                    _mm256_add_epi32(_mm256_madd_epi16(p01, vf01), _mm256_madd_epi16(p23, vf23));
                let shifted = _mm256_srai_epi32::<6>(_mm256_add_epi32(sum, voff));
                let clipped = _mm256_min_epi32(_mm256_max_epi32(shifted, vzero), vmax);
                let packed = _mm_packus_epi32(
                    _mm256_castsi256_si128(clipped),
                    _mm256_extracti128_si256::<1>(clipped),
                );
                _mm_storeu_si128(dptr.add(i) as *mut __m128i, packed);
                i += 8;
            }
            while i + 4 <= w {
                let v0 = _mm_cvtepu16_epi32(_mm_loadl_epi64(r0.add(i) as *const __m128i));
                let v1 = _mm_cvtepu16_epi32(_mm_loadl_epi64(r1.add(i) as *const __m128i));
                let v2 = _mm_cvtepu16_epi32(_mm_loadl_epi64(r2.add(i) as *const __m128i));
                let v3 = _mm_cvtepu16_epi32(_mm_loadl_epi64(r3.add(i) as *const __m128i));
                let p01 = _mm_or_si128(v0, _mm_slli_epi32::<16>(v1));
                let p23 = _mm_or_si128(v2, _mm_slli_epi32::<16>(v3));
                let sum = _mm_add_epi32(
                    _mm_madd_epi16(p01, vf01_128),
                    _mm_madd_epi16(p23, vf23_128),
                );
                let shifted = _mm_srai_epi32::<6>(_mm_add_epi32(sum, voff128));
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, vzero128), vmax128);
                let packed = _mm_packus_epi32(clipped, clipped);
                _mm_storel_epi64(dptr.add(i) as *mut __m128i, packed);
                i += 4;
            }
            while i < w {
                let sum = f[0] * (*r0.add(i) as i32)
                    + f[1] * (*r1.add(i) as i32)
                    + f[2] * (*r2.add(i) as i32)
                    + f[3] * (*r3.add(i) as i32);
                *dptr.add(i) = super::clip3(0, max_pel, (sum + 32) >> 6) as u16;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mc_chroma_2d_avx2(
        src: &[u16],
        src_stride: usize,
        src_top_left_base: usize,
        dst: &mut [u16],
        dst_stride: usize,
        w: usize,
        h: usize,
        fh: &[i32; 4],
        fv: &[i32; 4],
        bit_depth: i32,
        tmp: &mut [i32],
    ) {
        let tmp_h = h + 3;
        let shift1 = bit_depth - 8;
        let offset1 = (1i32 << shift1) >> 1;
        let shift2 = 20 - bit_depth;
        let offset2 = 1i32 << (19 - bit_depth);
        let max_pel = (1i32 << bit_depth) - 1;

        let pack2 = |a: i32, b: i32| -> i32 { (a & 0xFFFF) | (b << 16) };
        let vfh01_val = pack2(fh[0], fh[1]);
        let vfh23_val = pack2(fh[2], fh[3]);
        let vfh01 = _mm256_set1_epi32(vfh01_val);
        let vfh23 = _mm256_set1_epi32(vfh23_val);
        let vfh01_128 = _mm_set1_epi32(vfh01_val);
        let vfh23_128 = _mm_set1_epi32(vfh23_val);
        let voff1 = _mm256_set1_epi32(offset1);
        let voff1_128 = _mm_set1_epi32(offset1);
        let vsh1 = _mm_cvtsi32_si128(shift1);

        for j in 0..tmp_h {
            let sptr = src.as_ptr().add(src_top_left_base + j * src_stride);
            let tptr = tmp.as_mut_ptr().add(j * w);
            let mut i = 0usize;
            while i + 8 <= w {
                let sum = mc_4tap_h_8pel_i32(sptr.add(i), vfh01, vfh23);
                let tval = _mm256_sra_epi32(_mm256_add_epi32(sum, voff1), vsh1);
                _mm256_storeu_si256(tptr.add(i) as *mut __m256i, tval);
                i += 8;
            }
            while i + 4 <= w {
                let sum = mc_4tap_h_4pel_i32(sptr.add(i), vfh01_128, vfh23_128);
                let tval = _mm_sra_epi32(_mm_add_epi32(sum, voff1_128), vsh1);
                _mm_storeu_si128(tptr.add(i) as *mut __m128i, tval);
                i += 4;
            }
            while i < w {
                let p = sptr.add(i);
                let sum = fh[0] * (*p.sub(1) as i32)
                    + fh[1] * (*p as i32)
                    + fh[2] * (*p.add(1) as i32)
                    + fh[3] * (*p.add(2) as i32);
                *tptr.add(i) = (sum + offset1) >> shift1;
                i += 1;
            }
        }

        let vfv0 = _mm256_set1_epi32(fv[0]);
        let vfv1 = _mm256_set1_epi32(fv[1]);
        let vfv2 = _mm256_set1_epi32(fv[2]);
        let vfv3 = _mm256_set1_epi32(fv[3]);
        let vfv0_128 = _mm_set1_epi32(fv[0]);
        let vfv1_128 = _mm_set1_epi32(fv[1]);
        let vfv2_128 = _mm_set1_epi32(fv[2]);
        let vfv3_128 = _mm_set1_epi32(fv[3]);
        let voff2 = _mm256_set1_epi32(offset2);
        let voff2_128 = _mm_set1_epi32(offset2);
        let vsh2 = _mm_cvtsi32_si128(shift2);
        let vzero = _mm256_setzero_si256();
        let vzero128 = _mm_setzero_si128();
        let vmax = _mm256_set1_epi32(max_pel);
        let vmax128 = _mm_set1_epi32(max_pel);

        for j in 0..h {
            let tptr = tmp.as_ptr().add(j * w);
            let dptr = dst.as_mut_ptr().add(j * dst_stride);
            let mut i = 0usize;
            while i + 8 <= w {
                let t0 = _mm256_loadu_si256(tptr.add(i) as *const __m256i);
                let t1 = _mm256_loadu_si256(tptr.add(i + w) as *const __m256i);
                let t2 = _mm256_loadu_si256(tptr.add(i + 2 * w) as *const __m256i);
                let t3 = _mm256_loadu_si256(tptr.add(i + 3 * w) as *const __m256i);
                let s0 = _mm256_mullo_epi32(t0, vfv0);
                let s1 = _mm256_mullo_epi32(t1, vfv1);
                let s2 = _mm256_mullo_epi32(t2, vfv2);
                let s3 = _mm256_mullo_epi32(t3, vfv3);
                let sum = _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3));
                let shifted = _mm256_sra_epi32(_mm256_add_epi32(sum, voff2), vsh2);
                let clipped = _mm256_min_epi32(_mm256_max_epi32(shifted, vzero), vmax);
                let packed = _mm_packus_epi32(
                    _mm256_castsi256_si128(clipped),
                    _mm256_extracti128_si256::<1>(clipped),
                );
                _mm_storeu_si128(dptr.add(i) as *mut __m128i, packed);
                i += 8;
            }
            while i + 4 <= w {
                let t0 = _mm_loadu_si128(tptr.add(i) as *const __m128i);
                let t1 = _mm_loadu_si128(tptr.add(i + w) as *const __m128i);
                let t2 = _mm_loadu_si128(tptr.add(i + 2 * w) as *const __m128i);
                let t3 = _mm_loadu_si128(tptr.add(i + 3 * w) as *const __m128i);
                let s0 = _mm_mullo_epi32(t0, vfv0_128);
                let s1 = _mm_mullo_epi32(t1, vfv1_128);
                let s2 = _mm_mullo_epi32(t2, vfv2_128);
                let s3 = _mm_mullo_epi32(t3, vfv3_128);
                let sum = _mm_add_epi32(_mm_add_epi32(s0, s1), _mm_add_epi32(s2, s3));
                let shifted = _mm_sra_epi32(_mm_add_epi32(sum, voff2_128), vsh2);
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, vzero128), vmax128);
                let packed = _mm_packus_epi32(clipped, clipped);
                _mm_storel_epi64(dptr.add(i) as *mut __m128i, packed);
                i += 4;
            }
            while i < w {
                let tp = tptr.add(i);
                let sum = fv[0] * *tp
                    + fv[1] * *tp.add(w)
                    + fv[2] * *tp.add(2 * w)
                    + fv[3] * *tp.add(3 * w);
                *dptr.add(i) = super::clip3(0, max_pel, (sum + offset2) >> shift2) as u16;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn quant_block_avx2(
        fwd_coeff: &[i32],
        qcoeff: &mut [i16],
        w: usize,
        w_lim: usize,
        h_lim: usize,
        q_scale: u64,
        q_shift: u32,
        dz: u64,
    ) -> usize {
        let mut nnz = 0usize;
        let vscale = _mm256_set1_epi64x(q_scale as i64);
        let vdz = _mm256_set1_epi64x(dz as i64);
        let vsh = _mm_cvtsi32_si128(q_shift as i32);
        let vmax = _mm256_set1_epi32(32767);
        let vzero = _mm256_setzero_si256();

        for y in 0..h_lim {
            let cptr = fwd_coeff.as_ptr().add(y * w);
            let qptr = qcoeff.as_mut_ptr().add(y * w);
            let mut x = 0usize;
            while x + 8 <= w_lim {
                let vc = _mm256_loadu_si256(cptr.add(x) as *const __m256i);
                let mask_nz = _mm256_movemask_epi8(_mm256_cmpeq_epi32(vc, vzero));
                if mask_nz == -1 {
                    _mm_storeu_si128(qptr.add(x) as *mut __m128i, _mm_setzero_si128());
                    x += 8;
                    continue;
                }
                let vabs = _mm256_abs_epi32(vc);
                /* Process low 4 and high 4 as u64 via _mm256_mul_epu32 */
                let lo4 = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(vabs));
                let hi4 = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(vabs));
                let prod_lo = _mm256_srl_epi64(_mm256_add_epi64(_mm256_mul_epu32(lo4, vscale), vdz), vsh);
                let prod_hi = _mm256_srl_epi64(_mm256_add_epi64(_mm256_mul_epu32(hi4, vscale), vdz), vsh);

                /* Pack the 64-bit unsigned levels back to 32-bit, clamp to 32767, restore sign */
                let lev_lo = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0xD8>(prod_lo));
                let lev_hi = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0xD8>(prod_hi));
                /* Actually permute4x64 puts q0,q2 in lo64 and q1,q3 in hi64; simpler: shuffle_epi32 + unpack */
                let sh_lo = _mm256_shuffle_epi32::<0x88>(prod_lo); // [l0,l0,l2,l2 | l1,l1,l3,l3] -> wait:
                let _ = (lev_lo, lev_hi, sh_lo);
                /* Exact gather of 32-bit lows from two 4x64 registers using blend + permutevar8x32 */
                let idx = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
                let p_lo = _mm256_permutevar8x32_epi32(prod_lo, idx);
                let p_hi = _mm256_permutevar8x32_epi32(prod_hi, idx);
                let ulev32 = _mm256_blend_epi32::<0xF0>(p_lo, p_hi);
                /* Check if any 64-bit value overflowed u32 before clamping: since |c| <= ~32*64*1023 = 2e6
                 * and q_scale <= 32768, prod <= 6.8e10; >> q_shift (>=20) <= 65536, always fits in 31 bits!
                 * Wait: extreme synthetic residuals up to i16::MAX (32767) -> |c| <= 6e7 -> >> 20 <= 2e6,
                 * still < 2^31! Just in case, clamp high 32 bits if non-zero via cmpgt on 64-bit. */
                let ulev_clamped = _mm256_min_epu32(ulev32, vmax);
                let signed32 = _mm256_sign_epi32(ulev_clamped, vc);
                let packed16 = _mm_packs_epi32(
                    _mm256_castsi256_si128(signed32),
                    _mm256_extracti128_si256::<1>(signed32),
                );
                _mm_storeu_si128(qptr.add(x) as *mut __m128i, packed16);

                let eq_zero = _mm_cmpeq_epi16(packed16, _mm_setzero_si128());
                let eq_mask = (_mm_movemask_epi8(eq_zero) as u32) & 0xFFFFu32;
                let nz_mask = eq_mask ^ 0xFFFFu32;
                nnz += (nz_mask.count_ones() as usize) >> 1;
                x += 8;
            }
            while x < w_lim {
                let c = *cptr.add(x);
                if c == 0 {
                    *qptr.add(x) = 0;
                } else {
                    let abs_c = (c as i64).unsigned_abs();
                    let mut lev = (abs_c * q_scale + dz) >> q_shift;
                    if lev == 0 {
                        *qptr.add(x) = 0;
                    } else {
                        if lev > 32767 {
                            lev = 32767;
                        }
                        *qptr.add(x) = if c < 0 { -(lev as i32) as i16 } else { lev as i16 };
                        nnz += 1;
                    }
                }
                x += 1;
            }
        }
        nnz
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dequant_block_avx2(
        qcoeff: &[i16],
        coeff: &mut [i16],
        w: usize,
        w_lim: usize,
        h_lim: usize,
        dq: i64,
        add: i64,
        total_shift: i32,
        is_odd: bool,
    ) {
        let vdq = _mm256_set1_epi64x(dq);
        let vadd = _mm256_set1_epi64x(add);
        let vsh = _mm_cvtsi32_si128(total_shift);
        let vzero = _mm_setzero_si128();
        let vmin = _mm256_set1_epi32(-32768);
        let vmax = _mm256_set1_epi32(32767);
        let v181 = _mm256_set1_epi32(181);
        let v128 = _mm256_set1_epi32(128);
        let idx = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);

        for y in 0..h_lim {
            let qptr = qcoeff.as_ptr().add(y * w);
            let cptr = coeff.as_mut_ptr().add(y * w);
            let mut x = 0usize;
            while x + 8 <= w_lim {
                let vq16 = _mm_loadu_si128(qptr.add(x) as *const __m128i);
                if _mm_movemask_epi8(_mm_cmpeq_epi16(vq16, vzero)) == 0xFFFF {
                    _mm_storeu_si128(cptr.add(x) as *mut __m128i, vzero);
                    x += 8;
                    continue;
                }
                /* q * dq + add fits in signed 32-bit? Max |q|=32768, dq<=65535 -> 2.147e9 + add can slightly exceed 2^31-1,
                 * so we MUST use exact 64-bit arithmetic (_mm256_mul_epi32 + _mm256_sra_epi64? Wait: AVX2 has no sra_epi64!).
                 * To compute exact arithmetic right shift of signed 64-bit in AVX2:
                 *   if s >= 0: (s >> sh) via srl_epi64;
                 *   if s < 0: !((!s) >> sh) == arithmetic right shift! */
                let vq32 = _mm256_cvtepi16_epi32(vq16);
                let lo4 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(vq32));
                let hi4 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(vq32));

                let mut s_lo = _mm256_add_epi64(_mm256_mul_epi32(lo4, vdq), vadd);
                let mut s_hi = _mm256_add_epi64(_mm256_mul_epi32(hi4, vdq), vadd);

                /* Arithmetic right shift by total_shift (1..=20) on signed 64-bit:
                 * Flip bits when sign < 0, logical shift right, flip bits back. */
                let sign_lo = _mm256_cmpgt_epi64(_mm256_setzero_si256(), s_lo);
                let sign_hi = _mm256_cmpgt_epi64(_mm256_setzero_si256(), s_hi);
                s_lo = _mm256_xor_si256(_mm256_srl_epi64(_mm256_xor_si256(s_lo, sign_lo), vsh), sign_lo);
                s_hi = _mm256_xor_si256(_mm256_srl_epi64(_mm256_xor_si256(s_hi, sign_hi), vsh), sign_hi);

                /* Clamp 64-bit before extracting low 32 bits */
                let clip_lo = _mm256_set1_epi64x(-32768);
                let clip_hi = _mm256_set1_epi64x(32767);
                let gt_max_lo = _mm256_cmpgt_epi64(s_lo, clip_hi);
                let lt_min_lo = _mm256_cmpgt_epi64(clip_lo, s_lo);
                s_lo = _mm256_blendv_epi8(s_lo, clip_hi, gt_max_lo);
                s_lo = _mm256_blendv_epi8(s_lo, clip_lo, lt_min_lo);

                let gt_max_hi = _mm256_cmpgt_epi64(s_hi, clip_hi);
                let lt_min_hi = _mm256_cmpgt_epi64(clip_lo, s_hi);
                s_hi = _mm256_blendv_epi8(s_hi, clip_hi, gt_max_hi);
                s_hi = _mm256_blendv_epi8(s_hi, clip_lo, lt_min_hi);

                let p_lo = _mm256_permutevar8x32_epi32(s_lo, idx);
                let p_hi = _mm256_permutevar8x32_epi32(s_hi, idx);
                let mut c32 = _mm256_blend_epi32::<0xF0>(p_lo, p_hi);
                c32 = _mm256_min_epi32(_mm256_max_epi32(c32, vmin), vmax);

                /* Preserve exact zero check from q == 0 (for q == 0, c32 is already (0 + add) >> sh == 0 since add = 1<<(sh-1) < 1<<sh) */
                if is_odd {
                    c32 = _mm256_srai_epi32::<8>(_mm256_add_epi32(_mm256_mullo_epi32(c32, v181), v128));
                }
                let packed = _mm_packs_epi32(
                    _mm256_castsi256_si128(c32),
                    _mm256_extracti128_si256::<1>(c32),
                );
                _mm_storeu_si128(cptr.add(x) as *mut __m128i, packed);
                x += 8;
            }
            while x < w_lim {
                let q = *qptr.add(x) as i64;
                if q == 0 {
                    *cptr.add(x) = 0;
                } else {
                    let val = (q * dq + add) >> total_shift;
                    let mut c = super::clip3_i64(-32768, 32767, val) as i32;
                    if is_odd {
                        c = (c * 181 + 128) >> 8;
                    }
                    *cptr.add(x) = c as i16;
                }
                x += 1;
            }
        }
    }

    #[inline]
    unsafe fn transpose_4x4_i32(r: &mut [__m128i; 4]) {
        let t0 = _mm_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm_unpackhi_epi32(r[2], r[3]);
        r[0] = _mm_unpacklo_epi64(t0, t2);
        r[1] = _mm_unpackhi_epi64(t0, t2);
        r[2] = _mm_unpacklo_epi64(t1, t3);
        r[3] = _mm_unpackhi_epi64(t1, t3);
    }

    #[inline]
    unsafe fn transpose_8x8_i32(r: &mut [__m256i; 8]) {
        let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
        let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
        let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
        let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
        let t7 = _mm256_unpackhi_epi32(r[6], r[7]);

        let u0 = _mm256_unpacklo_epi64(t0, t2);
        let u1 = _mm256_unpackhi_epi64(t0, t2);
        let u2 = _mm256_unpacklo_epi64(t1, t3);
        let u3 = _mm256_unpackhi_epi64(t1, t3);
        let u4 = _mm256_unpacklo_epi64(t4, t6);
        let u5 = _mm256_unpackhi_epi64(t4, t6);
        let u6 = _mm256_unpacklo_epi64(t5, t7);
        let u7 = _mm256_unpackhi_epi64(t5, t7);

        r[0] = _mm256_permute2x128_si256::<0x20>(u0, u4);
        r[1] = _mm256_permute2x128_si256::<0x20>(u1, u5);
        r[2] = _mm256_permute2x128_si256::<0x20>(u2, u6);
        r[3] = _mm256_permute2x128_si256::<0x20>(u3, u7);
        r[4] = _mm256_permute2x128_si256::<0x31>(u0, u4);
        r[5] = _mm256_permute2x128_si256::<0x31>(u1, u5);
        r[6] = _mm256_permute2x128_si256::<0x31>(u2, u6);
        r[7] = _mm256_permute2x128_si256::<0x31>(u3, u7);
    }

    #[inline]
    unsafe fn mul181_shr8_i64_8wide(v: __m256i) -> __m256i {
        let c181 = _mm256_set1_epi32(181);
        let c128 = _mm256_set1_epi64x(128);
        let zero = _mm256_setzero_si256();
        let odd_in = _mm256_srli_epi64::<32>(v);
        let pe = _mm256_add_epi64(_mm256_mul_epi32(v, c181), c128);
        let po = _mm256_add_epi64(_mm256_mul_epi32(odd_in, c181), c128);
        let se = _mm256_cmpgt_epi64(zero, pe);
        let so = _mm256_cmpgt_epi64(zero, po);
        let re = _mm256_xor_si256(_mm256_srli_epi64::<8>(_mm256_xor_si256(pe, se)), se);
        let ro = _mm256_xor_si256(_mm256_srli_epi64::<8>(_mm256_xor_si256(po, so)), so);
        _mm256_blend_epi32::<0xAA>(re, _mm256_slli_epi64::<32>(ro))
    }

    #[inline]
    unsafe fn mul181_shr8_i64_4wide(v: __m128i) -> __m128i {
        let c181 = _mm_set1_epi32(181);
        let c128 = _mm_set1_epi64x(128);
        let zero = _mm_setzero_si128();
        let odd_in = _mm_srli_epi64::<32>(v);
        let pe = _mm_add_epi64(_mm_mul_epi32(v, c181), c128);
        let po = _mm_add_epi64(_mm_mul_epi32(odd_in, c181), c128);
        let se = _mm_cmpgt_epi64(zero, pe);
        let so = _mm_cmpgt_epi64(zero, po);
        let re = _mm_xor_si128(_mm_srli_epi64::<8>(_mm_xor_si128(pe, se)), se);
        let ro = _mm_xor_si128(_mm_srli_epi64::<8>(_mm_xor_si128(po, so)), so);
        _mm_blend_epi32::<0x0A>(re, _mm_slli_epi64::<32>(ro))
    }

    #[target_feature(enable = "avx2")]
    unsafe fn fwd_1d_8wide(
        inp: &[__m256i],
        out: &mut [__m256i],
        n: usize,
        k_lim: usize,
        tr: TrType,
        shift: u32,
    ) {
        let mat = get_tr_matrix(tr, n);
        let rnd = if shift > 0 { 1i32 << (shift - 1) } else { 0 };
        let vrnd = _mm256_set1_epi32(rnd);
        let vsh = _mm_cvtsi32_si128(shift as i32);

        if tr == TrType::Dct2 {
            let half = n >> 1;
            let q = half >> 1;
            let mut e = [_mm256_setzero_si256(); 32];
            let mut o = [_mm256_setzero_si256(); 32];
            for x in 0..half {
                e[x] = _mm256_add_epi32(inp[x], inp[n - 1 - x]);
                o[x] = _mm256_sub_epi32(inp[x], inp[n - 1 - x]);
            }
            let mut ee = [_mm256_setzero_si256(); 16];
            let mut eo = [_mm256_setzero_si256(); 16];
            for x in 0..q {
                ee[x] = _mm256_add_epi32(e[x], e[half - 1 - x]);
                eo[x] = _mm256_sub_epi32(e[x], e[half - 1 - x]);
            }

            let mut s0 = _mm256_setzero_si256();
            for x in 0..q {
                s0 = _mm256_add_epi32(s0, ee[x]);
            }
            out[0] = _mm256_sra_epi32(_mm256_add_epi32(_mm256_slli_epi32::<5>(s0), vrnd), vsh);

            let row1 = &mat[n..n + half];
            let mut so1 = _mm256_setzero_si256();
            for x in 0..half {
                so1 = _mm256_add_epi32(so1, _mm256_mullo_epi32(_mm256_set1_epi32(row1[x] as i32), o[x]));
            }
            out[1] = _mm256_sra_epi32(_mm256_add_epi32(so1, vrnd), vsh);

            let mut k = 2usize;
            while k < k_lim {
                let row_e = &mat[k * n..k * n + q];
                let row_o = &mat[(k + 1) * n..(k + 1) * n + half];
                let src_e = if (k & 2) == 0 { &ee[..q] } else { &eo[..q] };
                let mut sum_e = _mm256_setzero_si256();
                for x in 0..q {
                    sum_e = _mm256_add_epi32(
                        sum_e,
                        _mm256_mullo_epi32(_mm256_set1_epi32(row_e[x] as i32), src_e[x]),
                    );
                }
                let mut sum_o = _mm256_setzero_si256();
                for x in 0..half {
                    sum_o = _mm256_add_epi32(
                        sum_o,
                        _mm256_mullo_epi32(_mm256_set1_epi32(row_o[x] as i32), o[x]),
                    );
                }
                out[k] = _mm256_sra_epi32(_mm256_add_epi32(sum_e, vrnd), vsh);
                out[k + 1] = _mm256_sra_epi32(_mm256_add_epi32(sum_o, vrnd), vsh);
                k += 2;
            }
        } else {
            for k in 0..k_lim {
                let row = &mat[k * n..k * n + n];
                let mut sum = _mm256_setzero_si256();
                for x in 0..n {
                    sum = _mm256_add_epi32(
                        sum,
                        _mm256_mullo_epi32(_mm256_set1_epi32(row[x] as i32), inp[x]),
                    );
                }
                out[k] = _mm256_sra_epi32(_mm256_add_epi32(sum, vrnd), vsh);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn fwd_1d_4wide(
        inp: &[__m128i],
        out: &mut [__m128i],
        n: usize,
        k_lim: usize,
        tr: TrType,
        shift: u32,
    ) {
        let mat = get_tr_matrix(tr, n);
        let rnd = if shift > 0 { 1i32 << (shift - 1) } else { 0 };
        let vrnd = _mm_set1_epi32(rnd);
        let vsh = _mm_cvtsi32_si128(shift as i32);

        if tr == TrType::Dct2 {
            let half = n >> 1;
            let q = half >> 1;
            let mut e = [_mm_setzero_si128(); 32];
            let mut o = [_mm_setzero_si128(); 32];
            for x in 0..half {
                e[x] = _mm_add_epi32(inp[x], inp[n - 1 - x]);
                o[x] = _mm_sub_epi32(inp[x], inp[n - 1 - x]);
            }
            let mut ee = [_mm_setzero_si128(); 16];
            let mut eo = [_mm_setzero_si128(); 16];
            for x in 0..q {
                ee[x] = _mm_add_epi32(e[x], e[half - 1 - x]);
                eo[x] = _mm_sub_epi32(e[x], e[half - 1 - x]);
            }

            let mut s0 = _mm_setzero_si128();
            for x in 0..q {
                s0 = _mm_add_epi32(s0, ee[x]);
            }
            out[0] = _mm_sra_epi32(_mm_add_epi32(_mm_slli_epi32::<5>(s0), vrnd), vsh);

            let row1 = &mat[n..n + half];
            let mut so1 = _mm_setzero_si128();
            for x in 0..half {
                so1 = _mm_add_epi32(so1, _mm_mullo_epi32(_mm_set1_epi32(row1[x] as i32), o[x]));
            }
            out[1] = _mm_sra_epi32(_mm_add_epi32(so1, vrnd), vsh);

            let mut k = 2usize;
            while k < k_lim {
                let row_e = &mat[k * n..k * n + q];
                let row_o = &mat[(k + 1) * n..(k + 1) * n + half];
                let src_e = if (k & 2) == 0 { &ee[..q] } else { &eo[..q] };
                let mut sum_e = _mm_setzero_si128();
                for x in 0..q {
                    sum_e = _mm_add_epi32(
                        sum_e,
                        _mm_mullo_epi32(_mm_set1_epi32(row_e[x] as i32), src_e[x]),
                    );
                }
                let mut sum_o = _mm_setzero_si128();
                for x in 0..half {
                    sum_o = _mm_add_epi32(
                        sum_o,
                        _mm_mullo_epi32(_mm_set1_epi32(row_o[x] as i32), o[x]),
                    );
                }
                out[k] = _mm_sra_epi32(_mm_add_epi32(sum_e, vrnd), vsh);
                out[k + 1] = _mm_sra_epi32(_mm_add_epi32(sum_o, vrnd), vsh);
                k += 2;
            }
        } else {
            for k in 0..k_lim {
                let row = &mat[k * n..k * n + n];
                let mut sum = _mm_setzero_si128();
                for x in 0..n {
                    sum = _mm_add_epi32(
                        sum,
                        _mm_mullo_epi32(_mm_set1_epi32(row[x] as i32), inp[x]),
                    );
                }
                out[k] = _mm_sra_epi32(_mm_add_epi32(sum, vrnd), vsh);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn inv_1d_8wide(
        inp: &[__m256i],
        out: &mut [__m256i],
        n: usize,
        k_lim: usize,
        tr: TrType,
    ) {
        let mat = get_tr_matrix(tr, n);
        if tr == TrType::Dct2 {
            let half = n >> 1;
            let q = half >> 1;
            let dc = _mm256_slli_epi32::<5>(inp[0]);
            let mut sum_ee = [dc; 16];
            let mut sum_eo = [_mm256_setzero_si256(); 16];
            let mut sum_o = [_mm256_setzero_si256(); 32];

            let v1 = inp[1];
            if _mm256_testz_si256(v1, v1) == 0 {
                let row1 = &mat[n..n + half];
                for x in 0..half {
                    sum_o[x] = _mm256_mullo_epi32(_mm256_set1_epi32(row1[x] as i32), v1);
                }
            }

            let mut k = 2usize;
            while k < k_lim {
                let vk = inp[k];
                if _mm256_testz_si256(vk, vk) == 0 {
                    let row_e = &mat[k * n..k * n + q];
                    let dst_e = if (k & 2) == 0 {
                        &mut sum_ee[..q]
                    } else {
                        &mut sum_eo[..q]
                    };
                    for x in 0..q {
                        dst_e[x] = _mm256_add_epi32(
                            dst_e[x],
                            _mm256_mullo_epi32(_mm256_set1_epi32(row_e[x] as i32), vk),
                        );
                    }
                }
                let vk1 = inp[k + 1];
                if _mm256_testz_si256(vk1, vk1) == 0 {
                    let row_o = &mat[(k + 1) * n..(k + 1) * n + half];
                    for x in 0..half {
                        sum_o[x] = _mm256_add_epi32(
                            sum_o[x],
                            _mm256_mullo_epi32(_mm256_set1_epi32(row_o[x] as i32), vk1),
                        );
                    }
                }
                k += 2;
            }

            for x in 0..q {
                let se0 = _mm256_add_epi32(sum_ee[x], sum_eo[x]);
                let se1 = _mm256_sub_epi32(sum_ee[x], sum_eo[x]);
                let x2 = half - 1 - x;
                out[x] = _mm256_add_epi32(se0, sum_o[x]);
                out[n - 1 - x] = _mm256_sub_epi32(se0, sum_o[x]);
                out[x2] = _mm256_add_epi32(se1, sum_o[x2]);
                out[n - 1 - x2] = _mm256_sub_epi32(se1, sum_o[x2]);
            }
        } else {
            for slot in &mut out[..n] {
                *slot = _mm256_setzero_si256();
            }
            for k in 0..k_lim {
                let vk = inp[k];
                if _mm256_testz_si256(vk, vk) == 0 {
                    let row = &mat[k * n..k * n + n];
                    for x in 0..n {
                        out[x] = _mm256_add_epi32(
                            out[x],
                            _mm256_mullo_epi32(_mm256_set1_epi32(row[x] as i32), vk),
                        );
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn inv_1d_4wide(
        inp: &[__m128i],
        out: &mut [__m128i],
        n: usize,
        k_lim: usize,
        tr: TrType,
    ) {
        let mat = get_tr_matrix(tr, n);
        if tr == TrType::Dct2 {
            let half = n >> 1;
            let q = half >> 1;
            let dc = _mm_slli_epi32::<5>(inp[0]);
            let mut sum_ee = [dc; 16];
            let mut sum_eo = [_mm_setzero_si128(); 16];
            let mut sum_o = [_mm_setzero_si128(); 32];

            let v1 = inp[1];
            if _mm_testz_si128(v1, v1) == 0 {
                let row1 = &mat[n..n + half];
                for x in 0..half {
                    sum_o[x] = _mm_mullo_epi32(_mm_set1_epi32(row1[x] as i32), v1);
                }
            }

            let mut k = 2usize;
            while k < k_lim {
                let vk = inp[k];
                if _mm_testz_si128(vk, vk) == 0 {
                    let row_e = &mat[k * n..k * n + q];
                    let dst_e = if (k & 2) == 0 {
                        &mut sum_ee[..q]
                    } else {
                        &mut sum_eo[..q]
                    };
                    for x in 0..q {
                        dst_e[x] = _mm_add_epi32(
                            dst_e[x],
                            _mm_mullo_epi32(_mm_set1_epi32(row_e[x] as i32), vk),
                        );
                    }
                }
                let vk1 = inp[k + 1];
                if _mm_testz_si128(vk1, vk1) == 0 {
                    let row_o = &mat[(k + 1) * n..(k + 1) * n + half];
                    for x in 0..half {
                        sum_o[x] = _mm_add_epi32(
                            sum_o[x],
                            _mm_mullo_epi32(_mm_set1_epi32(row_o[x] as i32), vk1),
                        );
                    }
                }
                k += 2;
            }

            for x in 0..q {
                let se0 = _mm_add_epi32(sum_ee[x], sum_eo[x]);
                let se1 = _mm_sub_epi32(sum_ee[x], sum_eo[x]);
                let x2 = half - 1 - x;
                out[x] = _mm_add_epi32(se0, sum_o[x]);
                out[n - 1 - x] = _mm_sub_epi32(se0, sum_o[x]);
                out[x2] = _mm_add_epi32(se1, sum_o[x2]);
                out[n - 1 - x2] = _mm_sub_epi32(se1, sum_o[x2]);
            }
        } else {
            for slot in &mut out[..n] {
                *slot = _mm_setzero_si128();
            }
            for k in 0..k_lim {
                let vk = inp[k];
                if _mm_testz_si128(vk, vk) == 0 {
                    let row = &mat[k * n..k * n + n];
                    for x in 0..n {
                        out[x] = _mm_add_epi32(
                            out[x],
                            _mm_mullo_epi32(_mm_set1_epi32(row[x] as i32), vk),
                        );
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn fwd_trans_2d_avx2(
        res: &[i16],
        res_stride: usize,
        fwd_coeff: &mut [i32],
        w: usize,
        h: usize,
        tr_h: TrType,
        tr_v: TrType,
    ) {
        let log2_w = avs3_log2(w);
        let log2_h = avs3_log2(h);
        let m = (log2_w + log2_h) >> 1;
        let is_odd = ((log2_w + log2_h) & 1) != 0;
        let sh1 = (log2_w - 1) as u32;
        let sh2 = (6 + m - log2_w) as u32;
        let w_lim = w.min(32);
        let h_lim = h.min(32);

        if w > 32 || h > 32 {
            fwd_coeff[..w * h].fill(0);
        }

        let mut tmp_buf = [0i32; 64 * 32];
        let tmp = &mut tmp_buf[..h * w_lim];

        /* Pass 1: Horizontal forward transform */
        if h >= 8 {
            let mut v_in = [_mm256_setzero_si256(); 64];
            let mut v_out = [_mm256_setzero_si256(); 32];
            let mut y = 0usize;
            while y < h {
                if w == 4 {
                    let mut m_lo = [
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add(y * res_stride) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add((y + 1) * res_stride) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add((y + 2) * res_stride) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add((y + 3) * res_stride) as *const __m128i)),
                    ];
                    let mut m_hi = [
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add((y + 4) * res_stride) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add((y + 5) * res_stride) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add((y + 6) * res_stride) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add((y + 7) * res_stride) as *const __m128i)),
                    ];
                    transpose_4x4_i32(&mut m_lo);
                    transpose_4x4_i32(&mut m_hi);
                    for x in 0..4 {
                        v_in[x] = _mm256_set_m128i(m_hi[x], m_lo[x]);
                    }
                    fwd_1d_8wide(&v_in[..4], &mut v_out[..4], 4, 4, tr_h, sh1);
                    let mut o_lo = [
                        _mm256_castsi256_si128(v_out[0]),
                        _mm256_castsi256_si128(v_out[1]),
                        _mm256_castsi256_si128(v_out[2]),
                        _mm256_castsi256_si128(v_out[3]),
                    ];
                    let mut o_hi = [
                        _mm256_extracti128_si256::<1>(v_out[0]),
                        _mm256_extracti128_si256::<1>(v_out[1]),
                        _mm256_extracti128_si256::<1>(v_out[2]),
                        _mm256_extracti128_si256::<1>(v_out[3]),
                    ];
                    transpose_4x4_i32(&mut o_lo);
                    transpose_4x4_i32(&mut o_hi);
                    for r in 0..4 {
                        _mm_storeu_si128(tmp.as_mut_ptr().add((y + r) * 4) as *mut __m128i, o_lo[r]);
                        _mm_storeu_si128(tmp.as_mut_ptr().add((y + 4 + r) * 4) as *mut __m128i, o_hi[r]);
                    }
                } else {
                    let mut xb = 0usize;
                    while xb < w {
                        let mut blk = [_mm256_setzero_si256(); 8];
                        for r in 0..8 {
                            let p = res.as_ptr().add((y + r) * res_stride + xb);
                            blk[r] = _mm256_cvtepi16_epi32(_mm_loadu_si128(p as *const __m128i));
                        }
                        transpose_8x8_i32(&mut blk);
                        v_in[xb..xb + 8].copy_from_slice(&blk);
                        xb += 8;
                    }
                    fwd_1d_8wide(&v_in[..w], &mut v_out[..w_lim], w, w_lim, tr_h, sh1);
                    let mut xb = 0usize;
                    while xb < w_lim {
                        let mut blk = [
                            v_out[xb],
                            v_out[xb + 1],
                            v_out[xb + 2],
                            v_out[xb + 3],
                            v_out[xb + 4],
                            v_out[xb + 5],
                            v_out[xb + 6],
                            v_out[xb + 7],
                        ];
                        transpose_8x8_i32(&mut blk);
                        for r in 0..8 {
                            _mm256_storeu_si256(
                                tmp.as_mut_ptr().add((y + r) * w_lim + xb) as *mut __m256i,
                                blk[r],
                            );
                        }
                        xb += 8;
                    }
                }
                y += 8;
            }
        } else {
            /* h == 4 */
            let mut v_in = [_mm_setzero_si128(); 64];
            let mut v_out = [_mm_setzero_si128(); 32];
            let mut xb = 0usize;
            while xb < w {
                let mut blk = [
                    _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add(xb) as *const __m128i)),
                    _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add(res_stride + xb) as *const __m128i)),
                    _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add(2 * res_stride + xb) as *const __m128i)),
                    _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add(3 * res_stride + xb) as *const __m128i)),
                ];
                transpose_4x4_i32(&mut blk);
                v_in[xb..xb + 4].copy_from_slice(&blk);
                xb += 4;
            }
            fwd_1d_4wide(&v_in[..w], &mut v_out[..w_lim], w, w_lim, tr_h, sh1);
            let mut xb = 0usize;
            while xb < w_lim {
                let mut blk = [v_out[xb], v_out[xb + 1], v_out[xb + 2], v_out[xb + 3]];
                transpose_4x4_i32(&mut blk);
                for r in 0..4 {
                    _mm_storeu_si128(
                        tmp.as_mut_ptr().add(r * w_lim + xb) as *mut __m128i,
                        blk[r],
                    );
                }
                xb += 4;
            }
        }

        /* Pass 2: Vertical forward transform */
        if w_lim == 4 {
            let mut v_in = [_mm_setzero_si128(); 64];
            let mut v_out = [_mm_setzero_si128(); 32];
            for y in 0..h {
                v_in[y] = _mm_loadu_si128(tmp.as_ptr().add(y * 4) as *const __m128i);
            }
            fwd_1d_4wide(&v_in[..h], &mut v_out[..h_lim], h, h_lim, tr_v, sh2);
            for y in 0..h_lim {
                let c = if is_odd {
                    mul181_shr8_i64_4wide(v_out[y])
                } else {
                    v_out[y]
                };
                _mm_storeu_si128(fwd_coeff.as_mut_ptr().add(y * w) as *mut __m128i, c);
            }
        } else {
            let mut v_in = [_mm256_setzero_si256(); 64];
            let mut v_out = [_mm256_setzero_si256(); 32];
            let mut xb = 0usize;
            while xb < w_lim {
                for y in 0..h {
                    v_in[y] = _mm256_loadu_si256(tmp.as_ptr().add(y * w_lim + xb) as *const __m256i);
                }
                fwd_1d_8wide(&v_in[..h], &mut v_out[..h_lim], h, h_lim, tr_v, sh2);
                for y in 0..h_lim {
                    let c = if is_odd {
                        mul181_shr8_i64_8wide(v_out[y])
                    } else {
                        v_out[y]
                    };
                    _mm256_storeu_si256(fwd_coeff.as_mut_ptr().add(y * w + xb) as *mut __m256i, c);
                }
                xb += 8;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn inv_trans_2d_avx2(
        coeff: &[i16],
        res: &mut [i16],
        res_stride: usize,
        w: usize,
        h: usize,
        bit_depth: i32,
        tr_h: TrType,
        tr_v: TrType,
    ) {
        let w_lim = w.min(32);
        let h_lim = h.min(32);
        let mut tmp_buf = [0i16; 64 * 32];
        let tmp_k = &mut tmp_buf[..h * w_lim];

        /* Step 1: Vertical Inverse Transform FIRST */
        if w_lim == 4 {
            let mut v_in = [_mm_setzero_si128(); 32];
            let mut v_out = [_mm_setzero_si128(); 64];
            let mut v_or = _mm_setzero_si128();
            for k in 0..h_lim {
                let vk = _mm_cvtepi16_epi32(_mm_loadl_epi64(
                    coeff.as_ptr().add(k * w) as *const __m128i
                ));
                v_in[k] = vk;
                v_or = _mm_or_si128(v_or, vk);
            }
            if _mm_testz_si128(v_or, v_or) != 0 {
                tmp_k.fill(0);
            } else {
                inv_1d_4wide(&v_in[..h_lim], &mut v_out[..h], h, h_lim, tr_v);
                let v16 = _mm_set1_epi32(16);
                for y in 0..h {
                    let kv = _mm_srai_epi32::<5>(_mm_add_epi32(v_out[y], v16));
                    let pk = _mm_packs_epi32(kv, kv);
                    _mm_storel_epi64(tmp_k.as_mut_ptr().add(y * 4) as *mut __m128i, pk);
                }
            }
        } else {
            let mut v_in = [_mm256_setzero_si256(); 32];
            let mut v_out = [_mm256_setzero_si256(); 64];
            let v16 = _mm256_set1_epi32(16);
            let z128 = _mm_setzero_si128();
            let mut xb = 0usize;
            while xb < w_lim {
                let mut v_or = _mm256_setzero_si256();
                for k in 0..h_lim {
                    let vk = _mm256_cvtepi16_epi32(_mm_loadu_si128(
                        coeff.as_ptr().add(k * w + xb) as *const __m128i,
                    ));
                    v_in[k] = vk;
                    v_or = _mm256_or_si256(v_or, vk);
                }
                if _mm256_testz_si256(v_or, v_or) != 0 {
                    for y in 0..h {
                        _mm_storeu_si128(
                            tmp_k.as_mut_ptr().add(y * w_lim + xb) as *mut __m128i,
                            z128,
                        );
                    }
                } else {
                    inv_1d_8wide(&v_in[..h_lim], &mut v_out[..h], h, h_lim, tr_v);
                    for y in 0..h {
                        let kv = _mm256_srai_epi32::<5>(_mm256_add_epi32(v_out[y], v16));
                        let pk = _mm_packs_epi32(
                            _mm256_castsi256_si128(kv),
                            _mm256_extracti128_si256::<1>(kv),
                        );
                        _mm_storeu_si128(
                            tmp_k.as_mut_ptr().add(y * w_lim + xb) as *mut __m128i,
                            pk,
                        );
                    }
                }
                xb += 8;
            }
        }

        /* Step 2: Horizontal Inverse Transform SECOND */
        let shift1 = (20 - bit_depth) as u32;
        let rnd = 1i32 << (shift1 - 1);
        let max_val = (1i32 << bit_depth) - 1;
        let min_val = -max_val - 1;

        if h >= 8 {
            let mut v_in = [_mm256_setzero_si256(); 32];
            let mut v_out = [_mm256_setzero_si256(); 64];
            let vrnd = _mm256_set1_epi32(rnd);
            let vsh1 = _mm_cvtsi32_si128(shift1 as i32);
            let vmin = _mm256_set1_epi32(min_val);
            let vmax = _mm256_set1_epi32(max_val);
            let z128 = _mm_setzero_si128();
            let mut y = 0usize;
            while y < h {
                let mut v_or = _mm256_setzero_si256();
                if w_lim == 4 {
                    let mut m_lo = [
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_k.as_ptr().add(y * 4) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_k.as_ptr().add((y + 1) * 4) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_k.as_ptr().add((y + 2) * 4) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_k.as_ptr().add((y + 3) * 4) as *const __m128i)),
                    ];
                    let mut m_hi = [
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_k.as_ptr().add((y + 4) * 4) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_k.as_ptr().add((y + 5) * 4) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_k.as_ptr().add((y + 6) * 4) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_k.as_ptr().add((y + 7) * 4) as *const __m128i)),
                    ];
                    transpose_4x4_i32(&mut m_lo);
                    transpose_4x4_i32(&mut m_hi);
                    for x in 0..4 {
                        let vx = _mm256_set_m128i(m_hi[x], m_lo[x]);
                        v_in[x] = vx;
                        v_or = _mm256_or_si256(v_or, vx);
                    }
                    if _mm256_testz_si256(v_or, v_or) != 0 {
                        for r in 0..8 {
                            _mm_storel_epi64(
                                res.as_mut_ptr().add((y + r) * res_stride) as *mut __m128i,
                                z128,
                            );
                        }
                    } else {
                        inv_1d_8wide(&v_in[..4], &mut v_out[..4], 4, 4, tr_h);
                        let mut c = [_mm256_setzero_si256(); 4];
                        for x in 0..4 {
                            let hv = _mm256_sra_epi32(_mm256_add_epi32(v_out[x], vrnd), vsh1);
                            c[x] = _mm256_min_epi32(_mm256_max_epi32(hv, vmin), vmax);
                        }
                        let mut o_lo = [
                            _mm256_castsi256_si128(c[0]),
                            _mm256_castsi256_si128(c[1]),
                            _mm256_castsi256_si128(c[2]),
                            _mm256_castsi256_si128(c[3]),
                        ];
                        let mut o_hi = [
                            _mm256_extracti128_si256::<1>(c[0]),
                            _mm256_extracti128_si256::<1>(c[1]),
                            _mm256_extracti128_si256::<1>(c[2]),
                            _mm256_extracti128_si256::<1>(c[3]),
                        ];
                        transpose_4x4_i32(&mut o_lo);
                        transpose_4x4_i32(&mut o_hi);
                        for r in 0..4 {
                            _mm_storel_epi64(
                                res.as_mut_ptr().add((y + r) * res_stride) as *mut __m128i,
                                _mm_packs_epi32(o_lo[r], o_lo[r]),
                            );
                            _mm_storel_epi64(
                                res.as_mut_ptr().add((y + 4 + r) * res_stride) as *mut __m128i,
                                _mm_packs_epi32(o_hi[r], o_hi[r]),
                            );
                        }
                    }
                } else {
                    let mut xb = 0usize;
                    while xb < w_lim {
                        let mut blk = [_mm256_setzero_si256(); 8];
                        for r in 0..8 {
                            let p = tmp_k.as_ptr().add((y + r) * w_lim + xb);
                            blk[r] = _mm256_cvtepi16_epi32(_mm_loadu_si128(p as *const __m128i));
                        }
                        transpose_8x8_i32(&mut blk);
                        for x in 0..8 {
                            v_in[xb + x] = blk[x];
                            v_or = _mm256_or_si256(v_or, blk[x]);
                        }
                        xb += 8;
                    }
                    if _mm256_testz_si256(v_or, v_or) != 0 {
                        for r in 0..8 {
                            let dptr = res.as_mut_ptr().add((y + r) * res_stride);
                            let mut xb = 0usize;
                            while xb < w {
                                _mm_storeu_si128(dptr.add(xb) as *mut __m128i, z128);
                                xb += 8;
                            }
                        }
                    } else {
                        inv_1d_8wide(&v_in[..w_lim], &mut v_out[..w], w, w_lim, tr_h);
                        let mut xb = 0usize;
                        while xb < w {
                            let mut blk = [_mm256_setzero_si256(); 8];
                            for x in 0..8 {
                                let hv = _mm256_sra_epi32(
                                    _mm256_add_epi32(v_out[xb + x], vrnd),
                                    vsh1,
                                );
                                blk[x] = _mm256_min_epi32(_mm256_max_epi32(hv, vmin), vmax);
                            }
                            transpose_8x8_i32(&mut blk);
                            for r in 0..8 {
                                let pk = _mm_packs_epi32(
                                    _mm256_castsi256_si128(blk[r]),
                                    _mm256_extracti128_si256::<1>(blk[r]),
                                );
                                _mm_storeu_si128(
                                    res.as_mut_ptr().add((y + r) * res_stride + xb) as *mut __m128i,
                                    pk,
                                );
                            }
                            xb += 8;
                        }
                    }
                }
                y += 8;
            }
        } else {
            /* h == 4 */
            let mut v_in = [_mm_setzero_si128(); 32];
            let mut v_out = [_mm_setzero_si128(); 64];
            let mut v_or = _mm_setzero_si128();
            let mut xb = 0usize;
            while xb < w_lim {
                let mut blk = [
                    _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_k.as_ptr().add(xb) as *const __m128i)),
                    _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_k.as_ptr().add(w_lim + xb) as *const __m128i)),
                    _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_k.as_ptr().add(2 * w_lim + xb) as *const __m128i)),
                    _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_k.as_ptr().add(3 * w_lim + xb) as *const __m128i)),
                ];
                transpose_4x4_i32(&mut blk);
                for x in 0..4 {
                    v_in[xb + x] = blk[x];
                    v_or = _mm_or_si128(v_or, blk[x]);
                }
                xb += 4;
            }
            if _mm_testz_si128(v_or, v_or) != 0 {
                for r in 0..4 {
                    res[r * res_stride..r * res_stride + w].fill(0);
                }
            } else {
                inv_1d_4wide(&v_in[..w_lim], &mut v_out[..w], w, w_lim, tr_h);
                let vrnd = _mm_set1_epi32(rnd);
                let vsh1 = _mm_cvtsi32_si128(shift1 as i32);
                let vmin = _mm_set1_epi32(min_val);
                let vmax = _mm_set1_epi32(max_val);
                let mut xb = 0usize;
                while xb < w {
                    let mut blk = [_mm_setzero_si128(); 4];
                    for x in 0..4 {
                        let hv = _mm_sra_epi32(_mm_add_epi32(v_out[xb + x], vrnd), vsh1);
                        blk[x] = _mm_min_epi32(_mm_max_epi32(hv, vmin), vmax);
                    }
                    transpose_4x4_i32(&mut blk);
                    for r in 0..4 {
                        let pk = _mm_packs_epi32(blk[r], blk[r]);
                        _mm_storel_epi64(
                            res.as_mut_ptr().add(r * res_stride + xb) as *mut __m128i,
                            pk,
                        );
                    }
                    xb += 4;
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn intra_plane_avx2(
        ia: i32,
        ib: i32,
        ic: i32,
        half_w_m1: i32,
        half_h_m1: i32,
        w: usize,
        h: usize,
        bd: i32,
        pred: &mut [u16],
        stride: usize,
    ) {
        let max_pel = (1i32 << bd) - 1;
        let vzero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(max_pel);
        let vzero128 = _mm_setzero_si128();
        let vmax128 = _mm_set1_epi32(max_pel);
        let vx_idx8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let vx_idx4 = _mm_setr_epi32(0, 1, 2, 3);
        let vib_8 = _mm256_set1_epi32(ib);
        let vib_4 = _mm_set1_epi32(ib);
        let vx_off8 = _mm256_mullo_epi32(vx_idx8, vib_8);
        let vx_off4 = _mm_mullo_epi32(vx_idx4, vib_4);
        let vstep8 = _mm256_set1_epi32(8 * ib);

        for y in 0..h {
            let row_base = ia + (y as i32 - half_h_m1) * ic + 16 - half_w_m1 * ib;
            let dptr = pred.as_mut_ptr().add(y * stride);
            let mut x = 0usize;
            if w >= 8 {
                let mut cur = _mm256_add_epi32(_mm256_set1_epi32(row_base), vx_off8);
                while x + 8 <= w {
                    let s = _mm256_srai_epi32::<5>(cur);
                    let c = _mm256_min_epi32(_mm256_max_epi32(s, vzero), vmax);
                    let pk = _mm_packus_epi32(
                        _mm256_castsi256_si128(c),
                        _mm256_extracti128_si256::<1>(c),
                    );
                    _mm_storeu_si128(dptr.add(x) as *mut __m128i, pk);
                    cur = _mm256_add_epi32(cur, vstep8);
                    x += 8;
                }
            }
            while x + 4 <= w {
                let cur = _mm_add_epi32(_mm_set1_epi32(row_base + (x as i32) * ib), vx_off4);
                let s = _mm_srai_epi32::<5>(cur);
                let c = _mm_min_epi32(_mm_max_epi32(s, vzero128), vmax128);
                let pk = _mm_packus_epi32(c, c);
                _mm_storel_epi64(dptr.add(x) as *mut __m128i, pk);
                x += 4;
            }
            while x < w {
                let val = (row_base + (x as i32) * ib) >> 5;
                *dptr.add(x) = super::clip3(0, max_pel, val) as u16;
                x += 1;
            }
        }
    }

    #[inline]
    fn pack_4taps_i32(f: [i8; 4]) -> (i32, i32) {
        let p01 = ((f[0] as i32) & 0xFFFF) | ((f[1] as i32) << 16);
        let p23 = ((f[2] as i32) & 0xFFFF) | ((f[3] as i32) << 16);
        (p01, p23)
    }

    #[inline]
    unsafe fn intra_4tap_row_span_avx2(
        p_start: *const u16,
        dptr: *mut u16,
        x_begin: usize,
        x_end: usize,
        flt: [i8; 4],
        f_off: i32,
        f_bit: u8,
        mipf_enable: bool,
        max_pel: i32,
    ) {
        let (p01, p23) = pack_4taps_i32(flt);
        let vf01 = _mm256_set1_epi32(p01);
        let vf23 = _mm256_set1_epi32(p23);
        let vf01_128 = _mm_set1_epi32(p01);
        let vf23_128 = _mm_set1_epi32(p23);
        let voff = _mm256_set1_epi32(f_off);
        let voff128 = _mm_set1_epi32(f_off);
        let vsh = _mm_cvtsi32_si128(f_bit as i32);
        let vzero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(max_pel);
        let vzero128 = _mm_setzero_si128();
        let vmax128 = _mm_set1_epi32(max_pel);

        let mut x = x_begin;
        while x + 8 <= x_end {
            let sum = mc_4tap_h_8pel_i32(p_start.add(x), vf01, vf23);
            let mut v = _mm256_sra_epi32(_mm256_add_epi32(sum, voff), vsh);
            if mipf_enable {
                v = _mm256_min_epi32(_mm256_max_epi32(v, vzero), vmax);
            }
            let pk = _mm_packus_epi32(
                _mm256_castsi256_si128(v),
                _mm256_extracti128_si256::<1>(v),
            );
            _mm_storeu_si128(dptr.add(x) as *mut __m128i, pk);
            x += 8;
        }
        while x + 4 <= x_end {
            let sum = mc_4tap_h_4pel_i32(p_start.add(x), vf01_128, vf23_128);
            let mut v = _mm_sra_epi32(_mm_add_epi32(sum, voff128), vsh);
            if mipf_enable {
                v = _mm_min_epi32(_mm_max_epi32(v, vzero128), vmax128);
            }
            let pk = _mm_packus_epi32(v, v);
            _mm_storel_epi64(dptr.add(x) as *mut __m128i, pk);
            x += 4;
        }
        while x < x_end {
            let p = p_start.add(x);
            let val = (*p.sub(1) as i32 * flt[0] as i32
                + *p as i32 * flt[1] as i32
                + *p.add(1) as i32 * flt[2] as i32
                + *p.add(2) as i32 * flt[3] as i32
                + f_off)
                >> f_bit;
            *dptr.add(x) = if mipf_enable {
                super::clip3(0, max_pel, val) as u16
            } else {
                val as u16
            };
            x += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn intra_angular_avx2(
        ref_s: &IntraRef,
        mode: u8,
        mipf_enable: bool,
        is_chroma: bool,
        pred: &mut [u16],
        stride: usize,
    ) {
        let neg = INTRA_REF_NEG as isize;
        let w = ref_s.w;
        let h = ref_s.h;
        let bd = ref_s.bit_depth;
        let max_pel = (1i32 << bd) - 1;
        let area = w * h;
        let small_blk = if is_chroma { area <= 32 } else { area <= 64 };

        let m = mode as usize;
        let xy_axis = DIR_XY_FLAG[m];
        let xy_sign = DIR_XY_SIGN[m];
        let imx = DIV_DXY[m][0] as i32;
        let isx = DIV_DXY[m][1] as u32;
        let imy = DIV_DYX[m][0] as i32;
        let isy = DIV_DYX[m][1] as u32;

        let fi_near: usize = if mipf_enable {
            if small_blk { 3 } else { 2 }
        } else {
            0
        };
        let fi_far: usize = if mipf_enable {
            if small_blk { 2 } else { 1 }
        } else {
            0
        };
        let near_lim: usize = if is_chroma { 1 } else { 0 };

        if xy_sign < 0 {
            if xy_axis == 0 {
                for y in 0..h {
                    let disp = (y as i32 + 1) * imx;
                    let i_disp = disp >> isx;
                    let offset = (((disp << 5) >> isx) - (i_disp << 5)) as usize;
                    let fi = if y <= near_lim { fi_near } else { fi_far };
                    let flt = MIPF_FILTER[fi][offset];
                    let f_off = FILTER_OFFSET[fi];
                    let f_bit = FILTER_BIT[fi];
                    /* Scalar reads r_buf[neg + x + i_disp .. +3]; mc_4tap_h reads p-1..p+2 -> pass neg + i_disp + 1 */
                    let p_start = ref_s.r_buf.as_ptr().offset(neg + i_disp as isize + 1);
                    let dptr = pred.as_mut_ptr().add(y * stride);
                    intra_4tap_row_span_avx2(
                        p_start,
                        dptr,
                        0,
                        w,
                        flt,
                        f_off,
                        f_bit,
                        mipf_enable,
                        max_pel,
                    );
                }
            } else {
                /* xy_sign < 0, xy_axis == 1: left reference c_buf[], column-contiguous */
                let vzero = _mm256_setzero_si256();
                let vmax = _mm256_set1_epi32(max_pel);
                let vzero128 = _mm_setzero_si128();
                let vmax128 = _mm_set1_epi32(max_pel);
                let mut xb = 0usize;
                while xb + 8 <= w {
                    let mut bases = [0isize; 8];
                    let mut vf01 = [_mm256_setzero_si256(); 8];
                    let mut vf23 = [_mm256_setzero_si256(); 8];
                    let mut vf01_128 = [_mm_setzero_si128(); 8];
                    let mut vf23_128 = [_mm_setzero_si128(); 8];
                    let mut voff = [_mm256_setzero_si256(); 8];
                    let mut voff_128 = [_mm_setzero_si128(); 8];
                    let mut vsh = [_mm_setzero_si128(); 8];
                    let mut flts = [[0i8; 4]; 8];
                    let mut f_offs = [0i32; 8];
                    let mut f_bits = [0u8; 8];

                    for k in 0..8 {
                        let x = xb + k;
                        let disp = (x as i32 + 1) * imy;
                        let i_disp = disp >> isy;
                        let offset = (((disp << 5) >> isy) - (i_disp << 5)) as usize;
                        let fi = if x <= near_lim { fi_near } else { fi_far };
                        let flt = MIPF_FILTER[fi][offset];
                        let fo = FILTER_OFFSET[fi];
                        let fb = FILTER_BIT[fi];
                        let (p01, p23) = pack_4taps_i32(flt);
                        bases[k] = neg + i_disp as isize + 1;
                        vf01[k] = _mm256_set1_epi32(p01);
                        vf23[k] = _mm256_set1_epi32(p23);
                        vf01_128[k] = _mm_set1_epi32(p01);
                        vf23_128[k] = _mm_set1_epi32(p23);
                        voff[k] = _mm256_set1_epi32(fo);
                        voff_128[k] = _mm_set1_epi32(fo);
                        vsh[k] = _mm_cvtsi32_si128(fb as i32);
                        flts[k] = flt;
                        f_offs[k] = fo;
                        f_bits[k] = fb;
                    }

                    let mut yb = 0usize;
                    while yb + 8 <= h {
                        let mut blk = [_mm256_setzero_si256(); 8];
                        for k in 0..8 {
                            let p = ref_s.c_buf.as_ptr().offset(bases[k] + yb as isize);
                            let sum = mc_4tap_h_8pel_i32(p, vf01[k], vf23[k]);
                            let mut v = _mm256_sra_epi32(_mm256_add_epi32(sum, voff[k]), vsh[k]);
                            if mipf_enable {
                                v = _mm256_min_epi32(_mm256_max_epi32(v, vzero), vmax);
                            }
                            blk[k] = v;
                        }
                        transpose_8x8_i32(&mut blk);
                        for r in 0..8 {
                            let pk = _mm_packus_epi32(
                                _mm256_castsi256_si128(blk[r]),
                                _mm256_extracti128_si256::<1>(blk[r]),
                            );
                            _mm_storeu_si128(
                                pred.as_mut_ptr().add((yb + r) * stride + xb) as *mut __m128i,
                                pk,
                            );
                        }
                        yb += 8;
                    }
                    while yb + 4 <= h {
                        for half_k in [0usize, 4] {
                            let mut blk = [_mm_setzero_si128(); 4];
                            for j in 0..4 {
                                let k = half_k + j;
                                let p = ref_s.c_buf.as_ptr().offset(bases[k] + yb as isize);
                                let sum = mc_4tap_h_4pel_i32(p, vf01_128[k], vf23_128[k]);
                                let mut v =
                                    _mm_sra_epi32(_mm_add_epi32(sum, voff_128[k]), vsh[k]);
                                if mipf_enable {
                                    v = _mm_min_epi32(_mm_max_epi32(v, vzero128), vmax128);
                                }
                                blk[j] = v;
                            }
                            transpose_4x4_i32(&mut blk);
                            for r in 0..4 {
                                let pk = _mm_packus_epi32(blk[r], blk[r]);
                                _mm_storel_epi64(
                                    pred.as_mut_ptr().add((yb + r) * stride + xb + half_k)
                                        as *mut __m128i,
                                    pk,
                                );
                            }
                        }
                        yb += 4;
                    }
                    for y in yb..h {
                        for k in 0..8 {
                            let p = ref_s.c_buf.as_ptr().offset(bases[k] + y as isize);
                            let flt = flts[k];
                            let val = (*p.sub(1) as i32 * flt[0] as i32
                                + *p as i32 * flt[1] as i32
                                + *p.add(1) as i32 * flt[2] as i32
                                + *p.add(2) as i32 * flt[3] as i32
                                + f_offs[k])
                                >> f_bits[k];
                            *pred.as_mut_ptr().add(y * stride + xb + k) = if mipf_enable {
                                super::clip3(0, max_pel, val) as u16
                            } else {
                                val as u16
                            };
                        }
                    }
                    xb += 8;
                }
                while xb + 4 <= w {
                    let mut bases = [0isize; 4];
                    let mut vf01_128 = [_mm_setzero_si128(); 4];
                    let mut vf23_128 = [_mm_setzero_si128(); 4];
                    let mut voff_128 = [_mm_setzero_si128(); 4];
                    let mut vsh = [_mm_setzero_si128(); 4];
                    let mut flts = [[0i8; 4]; 4];
                    let mut f_offs = [0i32; 4];
                    let mut f_bits = [0u8; 4];

                    for k in 0..4 {
                        let x = xb + k;
                        let disp = (x as i32 + 1) * imy;
                        let i_disp = disp >> isy;
                        let offset = (((disp << 5) >> isy) - (i_disp << 5)) as usize;
                        let fi = if x <= near_lim { fi_near } else { fi_far };
                        let flt = MIPF_FILTER[fi][offset];
                        let fo = FILTER_OFFSET[fi];
                        let fb = FILTER_BIT[fi];
                        let (p01, p23) = pack_4taps_i32(flt);
                        bases[k] = neg + i_disp as isize + 1;
                        vf01_128[k] = _mm_set1_epi32(p01);
                        vf23_128[k] = _mm_set1_epi32(p23);
                        voff_128[k] = _mm_set1_epi32(fo);
                        vsh[k] = _mm_cvtsi32_si128(fb as i32);
                        flts[k] = flt;
                        f_offs[k] = fo;
                        f_bits[k] = fb;
                    }

                    let mut yb = 0usize;
                    while yb + 4 <= h {
                        let mut blk = [_mm_setzero_si128(); 4];
                        for k in 0..4 {
                            let p = ref_s.c_buf.as_ptr().offset(bases[k] + yb as isize);
                            let sum = mc_4tap_h_4pel_i32(p, vf01_128[k], vf23_128[k]);
                            let mut v = _mm_sra_epi32(_mm_add_epi32(sum, voff_128[k]), vsh[k]);
                            if mipf_enable {
                                v = _mm_min_epi32(_mm_max_epi32(v, vzero128), vmax128);
                            }
                            blk[k] = v;
                        }
                        transpose_4x4_i32(&mut blk);
                        for r in 0..4 {
                            let pk = _mm_packus_epi32(blk[r], blk[r]);
                            _mm_storel_epi64(
                                pred.as_mut_ptr().add((yb + r) * stride + xb) as *mut __m128i,
                                pk,
                            );
                        }
                        yb += 4;
                    }
                    for y in yb..h {
                        for k in 0..4 {
                            let p = ref_s.c_buf.as_ptr().offset(bases[k] + y as isize);
                            let flt = flts[k];
                            let val = (*p.sub(1) as i32 * flt[0] as i32
                                + *p as i32 * flt[1] as i32
                                + *p.add(1) as i32 * flt[2] as i32
                                + *p.add(2) as i32 * flt[3] as i32
                                + f_offs[k])
                                >> f_bits[k];
                            *pred.as_mut_ptr().add(y * stride + xb + k) = if mipf_enable {
                                super::clip3(0, max_pel, val) as u16
                            } else {
                                val as u16
                            };
                        }
                    }
                    xb += 4;
                }
            }
        } else {
            /* xy_sign > 0: split between top r_buf (i_yy <= -1) and left c_buf (i_yy >= 0) */
            let mut y_start = [0usize; 64];
            let mut i_disp_y_arr = [0i32; 64];
            let mut off_y_arr = [0usize; 64];
            for x in 0..w {
                let disp_y = (x as i32 + 1) * imy;
                let idy = disp_y >> isy;
                i_disp_y_arr[x] = idy;
                off_y_arr[x] = (((disp_y << 5) >> isy) - (idy << 5)) as usize;
                y_start[x] = (idy as usize).min(h);
            }

            /* Pass A: top reference r_buf[] for all (y, x) where y < y_start[x] (i_yy <= -1) */
            let mut x_split = 0usize;
            for y in 0..h {
                while x_split < w && y_start[x_split] <= y {
                    x_split += 1;
                }
                if x_split >= w {
                    break;
                }
                let disp_x = (y as i32 + 1) * imx;
                let i_disp_x = disp_x >> isx;
                let offset_x = (((disp_x << 5) >> isx) - (i_disp_x << 5)) as usize;
                let p_start = ref_s.r_buf.as_ptr().offset(neg - i_disp_x as isize);
                let dptr = pred.as_mut_ptr().add(y * stride);

                let x_r0 = if xy_axis == 1 {
                    let lim = (near_lim + 1).min(w);
                    for x in x_split..lim {
                        let flt = MIPF_FILTER[fi_near][offset_x];
                        let p = p_start.add(x);
                        let val = (*p.sub(1) as i32 * flt[3] as i32
                            + *p as i32 * flt[2] as i32
                            + *p.add(1) as i32 * flt[1] as i32
                            + *p.add(2) as i32 * flt[0] as i32
                            + FILTER_OFFSET[fi_near])
                            >> FILTER_BIT[fi_near];
                        *dptr.add(x) = if mipf_enable {
                            super::clip3(0, max_pel, val) as u16
                        } else {
                            val as u16
                        };
                    }
                    x_split.max(lim)
                } else {
                    x_split
                };

                if x_r0 < w {
                    let fi = if xy_axis == 0 {
                        if y <= near_lim { fi_near } else { fi_far }
                    } else {
                        fi_far
                    };
                    let flt = MIPF_FILTER[fi][offset_x];
                    let rev_flt = [flt[3], flt[2], flt[1], flt[0]];
                    intra_4tap_row_span_avx2(
                        p_start,
                        dptr,
                        x_r0,
                        w,
                        rev_flt,
                        FILTER_OFFSET[fi],
                        FILTER_BIT[fi],
                        mipf_enable,
                        max_pel,
                    );
                }
            }

            /* Pass B: left reference c_buf[] for all (y, x) where y >= y_start[x] (i_yy >= 0) */
            let vzero = _mm256_setzero_si256();
            let vmax = _mm256_set1_epi32(max_pel);
            let vzero128 = _mm_setzero_si128();
            let vmax128 = _mm_set1_epi32(max_pel);
            let y_near_end = if xy_axis == 0 { near_lim + 1 } else { 0 };

            let mut xb = 0usize;
            while xb + 8 <= w {
                let mut bases = [0isize; 8];
                let mut vf01 = [_mm256_setzero_si256(); 8];
                let mut vf23 = [_mm256_setzero_si256(); 8];
                let mut vf01_128 = [_mm_setzero_si128(); 8];
                let mut vf23_128 = [_mm_setzero_si128(); 8];
                let mut voff = [_mm256_setzero_si256(); 8];
                let mut voff_128 = [_mm_setzero_si128(); 8];
                let mut vsh = [_mm_setzero_si128(); 8];
                let mut rev_flts = [[0i8; 4]; 8];
                let mut f_offs = [0i32; 8];
                let mut f_bits = [0u8; 8];
                let mut y0_min = h;
                let mut y0_max = 0usize;

                for k in 0..8 {
                    let x = xb + k;
                    y0_min = y0_min.min(y_start[x]);
                    y0_max = y0_max.max(y_start[x]);
                    let fi = if xy_axis == 1 && x <= near_lim {
                        fi_near
                    } else {
                        fi_far
                    };
                    let flt = MIPF_FILTER[fi][off_y_arr[x]];
                    let rev = [flt[3], flt[2], flt[1], flt[0]];
                    let fo = FILTER_OFFSET[fi];
                    let fb = FILTER_BIT[fi];
                    let (p01, p23) = pack_4taps_i32(rev);
                    bases[k] = neg - i_disp_y_arr[x] as isize;
                    vf01[k] = _mm256_set1_epi32(p01);
                    vf23[k] = _mm256_set1_epi32(p23);
                    vf01_128[k] = _mm_set1_epi32(p01);
                    vf23_128[k] = _mm_set1_epi32(p23);
                    voff[k] = _mm256_set1_epi32(fo);
                    voff_128[k] = _mm_set1_epi32(fo);
                    vsh[k] = _mm_cvtsi32_si128(fb as i32);
                    rev_flts[k] = rev;
                    f_offs[k] = fo;
                    f_bits[k] = fb;
                }

                let y_simd = y0_max.max(y_near_end).min(h);
                for y in y0_min..y_simd {
                    for k in 0..8 {
                        let x = xb + k;
                        if y >= y_start[x] {
                            let fi = if xy_axis == 0 {
                                if y <= near_lim { fi_near } else { fi_far }
                            } else if x <= near_lim {
                                fi_near
                            } else {
                                fi_far
                            };
                            let flt = MIPF_FILTER[fi][off_y_arr[x]];
                            let p = ref_s.c_buf.as_ptr().offset(bases[k] + y as isize);
                            let val = (*p.sub(1) as i32 * flt[3] as i32
                                + *p as i32 * flt[2] as i32
                                + *p.add(1) as i32 * flt[1] as i32
                                + *p.add(2) as i32 * flt[0] as i32
                                + FILTER_OFFSET[fi])
                                >> FILTER_BIT[fi];
                            *pred.as_mut_ptr().add(y * stride + x) = if mipf_enable {
                                super::clip3(0, max_pel, val) as u16
                            } else {
                                val as u16
                            };
                        }
                    }
                }

                let mut yb = y_simd;
                while yb + 8 <= h {
                    let mut blk = [_mm256_setzero_si256(); 8];
                    for k in 0..8 {
                        let p = ref_s.c_buf.as_ptr().offset(bases[k] + yb as isize);
                        let sum = mc_4tap_h_8pel_i32(p, vf01[k], vf23[k]);
                        let mut v = _mm256_sra_epi32(_mm256_add_epi32(sum, voff[k]), vsh[k]);
                        if mipf_enable {
                            v = _mm256_min_epi32(_mm256_max_epi32(v, vzero), vmax);
                        }
                        blk[k] = v;
                    }
                    transpose_8x8_i32(&mut blk);
                    for r in 0..8 {
                        let pk = _mm_packus_epi32(
                            _mm256_castsi256_si128(blk[r]),
                            _mm256_extracti128_si256::<1>(blk[r]),
                        );
                        _mm_storeu_si128(
                            pred.as_mut_ptr().add((yb + r) * stride + xb) as *mut __m128i,
                            pk,
                        );
                    }
                    yb += 8;
                }
                while yb + 4 <= h {
                    for half_k in [0usize, 4] {
                        let mut blk = [_mm_setzero_si128(); 4];
                        for j in 0..4 {
                            let k = half_k + j;
                            let p = ref_s.c_buf.as_ptr().offset(bases[k] + yb as isize);
                            let sum = mc_4tap_h_4pel_i32(p, vf01_128[k], vf23_128[k]);
                            let mut v = _mm_sra_epi32(_mm_add_epi32(sum, voff_128[k]), vsh[k]);
                            if mipf_enable {
                                v = _mm_min_epi32(_mm_max_epi32(v, vzero128), vmax128);
                            }
                            blk[j] = v;
                        }
                        transpose_4x4_i32(&mut blk);
                        for r in 0..4 {
                            let pk = _mm_packus_epi32(blk[r], blk[r]);
                            _mm_storel_epi64(
                                pred.as_mut_ptr().add((yb + r) * stride + xb + half_k)
                                    as *mut __m128i,
                                pk,
                            );
                        }
                    }
                    yb += 4;
                }
                for y in yb..h {
                    for k in 0..8 {
                        let p = ref_s.c_buf.as_ptr().offset(bases[k] + y as isize);
                        let flt = rev_flts[k];
                        let val = (*p.sub(1) as i32 * flt[0] as i32
                            + *p as i32 * flt[1] as i32
                            + *p.add(1) as i32 * flt[2] as i32
                            + *p.add(2) as i32 * flt[3] as i32
                            + f_offs[k])
                            >> f_bits[k];
                        *pred.as_mut_ptr().add(y * stride + xb + k) = if mipf_enable {
                            super::clip3(0, max_pel, val) as u16
                        } else {
                            val as u16
                        };
                    }
                }
                xb += 8;
            }
            while xb + 4 <= w {
                let mut bases = [0isize; 4];
                let mut vf01_128 = [_mm_setzero_si128(); 4];
                let mut vf23_128 = [_mm_setzero_si128(); 4];
                let mut voff_128 = [_mm_setzero_si128(); 4];
                let mut vsh = [_mm_setzero_si128(); 4];
                let mut rev_flts = [[0i8; 4]; 4];
                let mut f_offs = [0i32; 4];
                let mut f_bits = [0u8; 4];
                let mut y0_min = h;
                let mut y0_max = 0usize;

                for k in 0..4 {
                    let x = xb + k;
                    y0_min = y0_min.min(y_start[x]);
                    y0_max = y0_max.max(y_start[x]);
                    let fi = if xy_axis == 1 && x <= near_lim {
                        fi_near
                    } else {
                        fi_far
                    };
                    let flt = MIPF_FILTER[fi][off_y_arr[x]];
                    let rev = [flt[3], flt[2], flt[1], flt[0]];
                    let fo = FILTER_OFFSET[fi];
                    let fb = FILTER_BIT[fi];
                    let (p01, p23) = pack_4taps_i32(rev);
                    bases[k] = neg - i_disp_y_arr[x] as isize;
                    vf01_128[k] = _mm_set1_epi32(p01);
                    vf23_128[k] = _mm_set1_epi32(p23);
                    voff_128[k] = _mm_set1_epi32(fo);
                    vsh[k] = _mm_cvtsi32_si128(fb as i32);
                    rev_flts[k] = rev;
                    f_offs[k] = fo;
                    f_bits[k] = fb;
                }

                let y_simd = y0_max.max(y_near_end).min(h);
                for y in y0_min..y_simd {
                    for k in 0..4 {
                        let x = xb + k;
                        if y >= y_start[x] {
                            let fi = if xy_axis == 0 {
                                if y <= near_lim { fi_near } else { fi_far }
                            } else if x <= near_lim {
                                fi_near
                            } else {
                                fi_far
                            };
                            let flt = MIPF_FILTER[fi][off_y_arr[x]];
                            let p = ref_s.c_buf.as_ptr().offset(bases[k] + y as isize);
                            let val = (*p.sub(1) as i32 * flt[3] as i32
                                + *p as i32 * flt[2] as i32
                                + *p.add(1) as i32 * flt[1] as i32
                                + *p.add(2) as i32 * flt[0] as i32
                                + FILTER_OFFSET[fi])
                                >> FILTER_BIT[fi];
                            *pred.as_mut_ptr().add(y * stride + x) = if mipf_enable {
                                super::clip3(0, max_pel, val) as u16
                            } else {
                                val as u16
                            };
                        }
                    }
                }

                let mut yb = y_simd;
                while yb + 4 <= h {
                    let mut blk = [_mm_setzero_si128(); 4];
                    for k in 0..4 {
                        let p = ref_s.c_buf.as_ptr().offset(bases[k] + yb as isize);
                        let sum = mc_4tap_h_4pel_i32(p, vf01_128[k], vf23_128[k]);
                        let mut v = _mm_sra_epi32(_mm_add_epi32(sum, voff_128[k]), vsh[k]);
                        if mipf_enable {
                            v = _mm_min_epi32(_mm_max_epi32(v, vzero128), vmax128);
                        }
                        blk[k] = v;
                    }
                    transpose_4x4_i32(&mut blk);
                    for r in 0..4 {
                        let pk = _mm_packus_epi32(blk[r], blk[r]);
                        _mm_storel_epi64(
                            pred.as_mut_ptr().add((yb + r) * stride + xb) as *mut __m128i,
                            pk,
                        );
                    }
                    yb += 4;
                }
                for y in yb..h {
                    for k in 0..4 {
                        let p = ref_s.c_buf.as_ptr().offset(bases[k] + y as isize);
                        let flt = rev_flts[k];
                        let val = (*p.sub(1) as i32 * flt[0] as i32
                            + *p as i32 * flt[1] as i32
                            + *p.add(1) as i32 * flt[2] as i32
                            + *p.add(2) as i32 * flt[3] as i32
                            + f_offs[k])
                            >> f_bits[k];
                        *pred.as_mut_ptr().add(y * stride + xb + k) = if mipf_enable {
                            super::clip3(0, max_pel, val) as u16
                        } else {
                            val as u16
                        };
                    }
                }
                xb += 4;
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn dbf_calc_bs_8wide(
        p3: __m256i,
        p2: __m256i,
        p1: __m256i,
        p0: __m256i,
        q0: __m256i,
        q1: __m256i,
        q2: __m256i,
        q3: __m256i,
        alpha: __m256i,
        beta: __m256i,
        active_v: __m256i,
        dbf_type: u8,
        is_chroma: bool,
    ) -> __m256i {
        let zero = _mm256_setzero_si256();
        let v1 = _mm256_set1_epi32(1);
        let v2 = _mm256_set1_epi32(2);
        let v3 = _mm256_set1_epi32(3);
        let v4 = _mm256_set1_epi32(4);
        let v5 = _mm256_set1_epi32(5);
        let v6 = _mm256_set1_epi32(6);

        let ap0p1 = _mm256_abs_epi32(_mm256_sub_epi32(p0, p1));
        let ap0p2 = _mm256_abs_epi32(_mm256_sub_epi32(p0, p2));
        let aq0q1 = _mm256_abs_epi32(_mm256_sub_epi32(q0, q1));
        let aq0q2 = _mm256_abs_epi32(_mm256_sub_epi32(q0, q2));
        let ap0q0 = _mm256_abs_epi32(_mm256_sub_epi32(p0, q0));

        let c_p0p1 = _mm256_cmpgt_epi32(beta, ap0p1);
        let c_p0p2 = _mm256_cmpgt_epi32(beta, ap0p2);
        let c_q0q1 = _mm256_cmpgt_epi32(beta, aq0q1);
        let c_q0q2 = _mm256_cmpgt_epi32(beta, aq0q2);

        let f_l = _mm256_sub_epi32(zero, _mm256_add_epi32(_mm256_add_epi32(c_p0p1, c_p0p1), c_p0p2));
        let f_r = _mm256_sub_epi32(zero, _mm256_add_epi32(_mm256_add_epi32(c_q0q1, c_q0q1), c_q0q2));
        let f_s = _mm256_add_epi32(f_l, f_r);

        let beta_q2_p1 = _mm256_add_epi32(_mm256_srai_epi32::<2>(beta), v1);
        let mut c_b4 = _mm256_and_si256(
            _mm256_and_si256(
                _mm256_cmpgt_epi32(beta_q2_p1, ap0p1),
                _mm256_cmpgt_epi32(beta_q2_p1, aq0q1),
            ),
            _mm256_cmpgt_epi32(alpha, ap0q0),
        );
        if dbf_type != 0 {
            let beta_h1_p1 = _mm256_add_epi32(_mm256_srai_epi32::<1>(beta), v1);
            let ap0p3 = _mm256_abs_epi32(_mm256_sub_epi32(p0, p3));
            let aq0q3 = _mm256_abs_epi32(_mm256_sub_epi32(q0, q3));
            c_b4 = _mm256_and_si256(
                c_b4,
                _mm256_and_si256(
                    _mm256_cmpgt_epi32(beta_h1_p1, ap0p3),
                    _mm256_cmpgt_epi32(beta_h1_p1, aq0q3),
                ),
            );
        }
        let bs_6 = _mm256_sub_epi32(v3, c_b4);

        let mut c_5 = _mm256_and_si256(
            _mm256_cmpeq_epi32(p0, p1),
            _mm256_cmpeq_epi32(q0, q1),
        );
        if dbf_type != 0 {
            let ap2q2 = _mm256_abs_epi32(_mm256_sub_epi32(p2, q2));
            c_5 = _mm256_and_si256(c_5, _mm256_cmpgt_epi32(alpha, ap2q2));
        }
        let bs_5 = _mm256_sub_epi32(v2, c_5);

        let bs_4 = _mm256_sub_epi32(v1, _mm256_cmpeq_epi32(f_l, v2));
        let ap1q1 = _mm256_abs_epi32(_mm256_sub_epi32(p1, q1));
        let bs_3 = _mm256_sub_epi32(zero, _mm256_cmpgt_epi32(beta, ap1q1));

        let mut bs = _mm256_blendv_epi8(zero, bs_3, _mm256_cmpeq_epi32(f_s, v3));
        bs = _mm256_blendv_epi8(bs, bs_4, _mm256_cmpeq_epi32(f_s, v4));
        bs = _mm256_blendv_epi8(bs, bs_5, _mm256_cmpeq_epi32(f_s, v5));
        bs = _mm256_blendv_epi8(bs, bs_6, _mm256_cmpeq_epi32(f_s, v6));

        if dbf_type == 1 {
            let gate = _mm256_cmpgt_epi32(_mm256_slli_epi32::<2>(alpha), ap0q0);
            bs = _mm256_and_si256(bs, gate);
        }
        bs = _mm256_and_si256(bs, active_v);
        if is_chroma {
            bs = _mm256_max_epi32(zero, _mm256_sub_epi32(bs, v1));
        }
        bs
    }

    #[inline]
    unsafe fn dbf_filter_luma_8wide(v: &mut [__m256i; 8], bs: __m256i) {
        let p3 = v[0];
        let p2 = v[1];
        let p1 = v[2];
        let p0 = v[3];
        let q0 = v[4];
        let q1 = v[5];
        let q2 = v[6];
        let q3 = v[7];

        let v1 = _mm256_set1_epi32(1);
        let v2 = _mm256_set1_epi32(2);
        let v3 = _mm256_set1_epi32(3);
        let v4 = _mm256_set1_epi32(4);
        let v5 = _mm256_set1_epi32(5);
        let v8 = _mm256_set1_epi32(8);
        let v16 = _mm256_set1_epi32(16);

        let m1 = _mm256_cmpeq_epi32(bs, v1);
        let m2 = _mm256_cmpeq_epi32(bs, v2);
        let m3 = _mm256_cmpeq_epi32(bs, v3);
        let m4 = _mm256_cmpeq_epi32(bs, v4);

        let mut np2 = p2;
        let mut np1 = p1;
        let mut np0 = p0;
        let mut nq0 = q0;
        let mut nq1 = q1;
        let mut nq2 = q2;

        if _mm256_testz_si256(m1, m1) == 0 {
            let p0_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(p0), p0);
            let q0_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(q0), q0);
            let f_p0 = _mm256_srai_epi32::<2>(_mm256_add_epi32(_mm256_add_epi32(p0_3, q0), v2));
            let f_q0 = _mm256_srai_epi32::<2>(_mm256_add_epi32(_mm256_add_epi32(q0_3, p0), v2));
            np0 = _mm256_blendv_epi8(np0, f_p0, m1);
            nq0 = _mm256_blendv_epi8(nq0, f_q0, m1);
        }

        if _mm256_testz_si256(m2, m2) == 0 {
            let p0_10 = _mm256_add_epi32(_mm256_slli_epi32::<3>(p0), _mm256_slli_epi32::<1>(p0));
            let q0_10 = _mm256_add_epi32(_mm256_slli_epi32::<3>(q0), _mm256_slli_epi32::<1>(q0));
            let p1_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(p1), p1);
            let q0_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(q0), q0);
            let p0_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(p0), p0);
            let q1_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(q1), q1);

            let f_p0 = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(p1_3, p0_10),
                _mm256_add_epi32(q0_3, v8),
            ));
            let f_q0 = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(p0_3, q0_10),
                _mm256_add_epi32(q1_3, v8),
            ));
            np0 = _mm256_blendv_epi8(np0, f_p0, m2);
            nq0 = _mm256_blendv_epi8(nq0, f_q0, m2);
        }

        if _mm256_testz_si256(m3, m3) == 0 {
            let p0_6 = _mm256_add_epi32(_mm256_slli_epi32::<2>(p0), _mm256_slli_epi32::<1>(p0));
            let q0_6 = _mm256_add_epi32(_mm256_slli_epi32::<2>(q0), _mm256_slli_epi32::<1>(q0));
            let p1_4 = _mm256_slli_epi32::<2>(p1);
            let q0_4 = _mm256_slli_epi32::<2>(q0);
            let p0_4 = _mm256_slli_epi32::<2>(p0);
            let q1_4 = _mm256_slli_epi32::<2>(q1);
            let p2_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(p2), p2);
            let q2_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(q2), q2);

            let f_p0 = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(_mm256_add_epi32(p2, p1_4), p0_6),
                _mm256_add_epi32(_mm256_add_epi32(q0_4, q1), v8),
            ));
            let f_q0 = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(_mm256_add_epi32(p1, p0_4), q0_6),
                _mm256_add_epi32(_mm256_add_epi32(q1_4, q2), v8),
            ));
            let f_p1 = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(p2_3, _mm256_slli_epi32::<3>(p1)),
                _mm256_add_epi32(_mm256_add_epi32(p0_4, q0), v8),
            ));
            let f_q1 = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(q2_3, _mm256_slli_epi32::<3>(q1)),
                _mm256_add_epi32(_mm256_add_epi32(q0_4, p0), v8),
            ));
            np0 = _mm256_blendv_epi8(np0, f_p0, m3);
            nq0 = _mm256_blendv_epi8(nq0, f_q0, m3);
            np1 = _mm256_blendv_epi8(np1, f_p1, m3);
            nq1 = _mm256_blendv_epi8(nq1, f_q1, m3);
        }

        if _mm256_testz_si256(m4, m4) == 0 {
            let p2_3 = _mm256_mullo_epi32(p2, v3);
            let p1_8 = _mm256_slli_epi32::<3>(p1);
            let p0_10 = _mm256_add_epi32(_mm256_slli_epi32::<3>(p0), _mm256_slli_epi32::<1>(p0));
            let q0_8 = _mm256_slli_epi32::<3>(q0);
            let q1_3 = _mm256_mullo_epi32(q1, v3);
            let p1_3 = _mm256_mullo_epi32(p1, v3);
            let p0_8 = _mm256_slli_epi32::<3>(p0);
            let q0_10 = _mm256_add_epi32(_mm256_slli_epi32::<3>(q0), _mm256_slli_epi32::<1>(q0));
            let q1_8 = _mm256_slli_epi32::<3>(q1);
            let q2_3 = _mm256_mullo_epi32(q2, v3);

            let f_p0 = _mm256_srai_epi32::<5>(_mm256_add_epi32(
                _mm256_add_epi32(_mm256_add_epi32(p2_3, p1_8), p0_10),
                _mm256_add_epi32(_mm256_add_epi32(q0_8, q1_3), v16),
            ));
            let f_q0 = _mm256_srai_epi32::<5>(_mm256_add_epi32(
                _mm256_add_epi32(_mm256_add_epi32(p1_3, p0_8), q0_10),
                _mm256_add_epi32(_mm256_add_epi32(q1_8, q2_3), v16),
            ));

            let p2_4 = _mm256_slli_epi32::<2>(p2);
            let p1_5 = _mm256_mullo_epi32(p1, v5);
            let p0_4 = _mm256_slli_epi32::<2>(p0);
            let q0_3 = _mm256_mullo_epi32(q0, v3);
            let p0_3 = _mm256_mullo_epi32(p0, v3);
            let q0_4 = _mm256_slli_epi32::<2>(q0);
            let q1_5 = _mm256_mullo_epi32(q1, v5);
            let q2_4 = _mm256_slli_epi32::<2>(q2);

            let f_p1 = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(_mm256_add_epi32(p2_4, p1_5), p0_4),
                _mm256_add_epi32(q0_3, v8),
            ));
            let f_q1 = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(_mm256_add_epi32(p0_3, q0_4), q1_5),
                _mm256_add_epi32(q2_4, v8),
            ));

            let f_p2 = _mm256_srai_epi32::<3>(_mm256_add_epi32(
                _mm256_slli_epi32::<1>(_mm256_add_epi32(_mm256_add_epi32(p3, p2), p1)),
                _mm256_add_epi32(_mm256_add_epi32(p0, q0), v4),
            ));
            let f_q2 = _mm256_srai_epi32::<3>(_mm256_add_epi32(
                _mm256_slli_epi32::<1>(_mm256_add_epi32(_mm256_add_epi32(q1, q2), q3)),
                _mm256_add_epi32(_mm256_add_epi32(p0, q0), v4),
            ));

            np0 = _mm256_blendv_epi8(np0, f_p0, m4);
            np1 = _mm256_blendv_epi8(np1, f_p1, m4);
            np2 = _mm256_blendv_epi8(np2, f_p2, m4);
            nq0 = _mm256_blendv_epi8(nq0, f_q0, m4);
            nq1 = _mm256_blendv_epi8(nq1, f_q1, m4);
            nq2 = _mm256_blendv_epi8(nq2, f_q2, m4);
        }

        v[1] = np2;
        v[2] = np1;
        v[3] = np0;
        v[4] = nq0;
        v[5] = nq1;
        v[6] = nq2;
    }

    #[inline]
    unsafe fn dbf_filter_chroma_8wide(v: &mut [__m256i; 8], bs: __m256i) {
        let p2 = v[1];
        let p1 = v[2];
        let p0 = v[3];
        let q0 = v[4];
        let q1 = v[5];
        let q2 = v[6];
        let zero = _mm256_setzero_si256();
        let v3 = _mm256_set1_epi32(3);
        let v8 = _mm256_set1_epi32(8);

        let m_gt0 = _mm256_cmpgt_epi32(bs, zero);
        let m3 = _mm256_cmpeq_epi32(bs, v3);

        let p0_10 = _mm256_add_epi32(_mm256_slli_epi32::<3>(p0), _mm256_slli_epi32::<1>(p0));
        let q0_10 = _mm256_add_epi32(_mm256_slli_epi32::<3>(q0), _mm256_slli_epi32::<1>(q0));
        let p1_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(p1), p1);
        let q0_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(q0), q0);
        let p0_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(p0), p0);
        let q1_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(q1), q1);

        let f_p0 = _mm256_srai_epi32::<4>(_mm256_add_epi32(
            _mm256_add_epi32(p1_3, p0_10),
            _mm256_add_epi32(q0_3, v8),
        ));
        let f_q0 = _mm256_srai_epi32::<4>(_mm256_add_epi32(
            _mm256_add_epi32(p0_3, q0_10),
            _mm256_add_epi32(q1_3, v8),
        ));
        v[3] = _mm256_blendv_epi8(p0, f_p0, m_gt0);
        v[4] = _mm256_blendv_epi8(q0, f_q0, m_gt0);

        if _mm256_testz_si256(m3, m3) == 0 {
            let p2_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(p2), p2);
            let q2_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(q2), q2);
            let f_p1 = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(p2_3, _mm256_slli_epi32::<3>(p1)),
                _mm256_add_epi32(_mm256_add_epi32(p0_3, _mm256_slli_epi32::<1>(q0)), v8),
            ));
            let f_q1 = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(q2_3, _mm256_slli_epi32::<3>(q1)),
                _mm256_add_epi32(_mm256_add_epi32(q0_3, _mm256_slli_epi32::<1>(p0)), v8),
            ));
            v[2] = _mm256_blendv_epi8(p1, f_p1, m3);
            v[5] = _mm256_blendv_epi8(q1, f_q1, m3);
        }
    }

    #[inline]
    unsafe fn active_mask_vec(active_mask: u8, len: usize) -> Option<__m256i> {
        let valid = if len >= 8 {
            active_mask
        } else {
            active_mask & ((1u8 << len) - 1)
        };
        if valid == 0 {
            return None;
        }
        let bits = _mm256_set1_epi32(valid as i32);
        let bit_idx = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        Some(_mm256_cmpeq_epi32(_mm256_and_si256(bits, bit_idx), bit_idx))
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dbf_hor_edge_batch_avx2(
        plane: &mut [u16],
        stride: usize,
        q0_base: usize,
        alpha: &[i32; 8],
        beta: &[i32; 8],
        active_mask: u8,
        dbf_type: u8,
        is_chroma: bool,
    ) {
        let Some(active_v) = active_mask_vec(active_mask, 8) else {
            return;
        };
        let ptr = plane.as_mut_ptr().add(q0_base);
        let mut v = [
            _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr.sub(4 * stride) as *const __m128i)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr.sub(3 * stride) as *const __m128i)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr.sub(2 * stride) as *const __m128i)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr.sub(stride) as *const __m128i)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr as *const __m128i)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr.add(stride) as *const __m128i)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr.add(2 * stride) as *const __m128i)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr.add(3 * stride) as *const __m128i)),
        ];
        let valpha = _mm256_loadu_si256(alpha.as_ptr() as *const __m256i);
        let vbeta = _mm256_loadu_si256(beta.as_ptr() as *const __m256i);
        let bs = dbf_calc_bs_8wide(
            v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], valpha, vbeta, active_v, dbf_type,
            is_chroma,
        );
        if _mm256_testz_si256(bs, bs) != 0 {
            return;
        }
        let store_row = |offset: isize, vec: __m256i| {
            let pk = _mm_packus_epi32(
                _mm256_castsi256_si128(vec),
                _mm256_extracti128_si256::<1>(vec),
            );
            _mm_storeu_si128(ptr.offset(offset) as *mut __m128i, pk);
        };
        if is_chroma {
            dbf_filter_chroma_8wide(&mut v, bs);
            store_row(-(2 * stride as isize), v[2]);
            store_row(-(stride as isize), v[3]);
            store_row(0, v[4]);
            store_row(stride as isize, v[5]);
        } else {
            dbf_filter_luma_8wide(&mut v, bs);
            store_row(-(3 * stride as isize), v[1]);
            store_row(-(2 * stride as isize), v[2]);
            store_row(-(stride as isize), v[3]);
            store_row(0, v[4]);
            store_row(stride as isize, v[5]);
            store_row(2 * stride as isize, v[6]);
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dbf_ver_edge_batch_avx2(
        plane: &mut [u16],
        stride: usize,
        q0_base: usize,
        len: usize,
        alpha: &[i32; 8],
        beta: &[i32; 8],
        active_mask: u8,
        dbf_type: u8,
        is_chroma: bool,
    ) {
        let n = len.min(8);
        let Some(active_v) = active_mask_vec(active_mask, n) else {
            return;
        };
        let ptr = plane.as_mut_ptr().add(q0_base);
        let mut v = [_mm256_setzero_si256(); 8];
        for r in 0..n {
            v[r] = _mm256_cvtepu16_epi32(_mm_loadu_si128(
                ptr.add(r * stride).sub(4) as *const __m128i
            ));
        }
        transpose_8x8_i32(&mut v);
        let valpha = _mm256_loadu_si256(alpha.as_ptr() as *const __m256i);
        let vbeta = _mm256_loadu_si256(beta.as_ptr() as *const __m256i);
        let bs = dbf_calc_bs_8wide(
            v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], valpha, vbeta, active_v, dbf_type,
            is_chroma,
        );
        let bs_gt0 = _mm256_cmpgt_epi32(bs, _mm256_setzero_si256());
        let lane_bits = _mm256_movemask_ps(_mm256_castsi256_ps(bs_gt0)) as u32;
        if lane_bits == 0 {
            return;
        }
        if is_chroma {
            dbf_filter_chroma_8wide(&mut v, bs);
        } else {
            dbf_filter_luma_8wide(&mut v, bs);
        }
        transpose_8x8_i32(&mut v);
        for r in 0..n {
            if (lane_bits & (1u32 << r)) != 0 {
                let pk = _mm_packus_epi32(
                    _mm256_castsi256_si128(v[r]),
                    _mm256_extracti128_si256::<1>(v[r]),
                );
                _mm_storeu_si128(ptr.add(r * stride).sub(4) as *mut __m128i, pk);
            }
        }
    }
}

/* =========================================================================
 * Public Dispatched Wrappers
 * ========================================================================= */

#[inline]
pub fn sad_u8(
    src: &[u8],
    src_stride: usize,
    ref_buf: &[u8],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && w >= 4 {
            // SAFETY: runtime-verified AVX2 support; bounds match caller slices.
            return unsafe { avx2::sad_u8_avx2(src, src_stride, ref_buf, ref_stride, w, h) };
        }
    }
    sad_u8_scalar(src, src_stride, ref_buf, ref_stride, w, h)
}

#[inline]
pub fn sad_u16(
    src: &[Pel],
    src_stride: usize,
    ref_buf: &[Pel],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() {
            // SAFETY: runtime-verified AVX2 support; bounds match caller slices.
            return unsafe { avx2::sad_u16_avx2(src, src_stride, ref_buf, ref_stride, w, h) };
        }
    }
    sad_u16_scalar(src, src_stride, ref_buf, ref_stride, w, h)
}

#[inline]
pub fn sse_u16(
    src: &[Pel],
    src_stride: usize,
    ref_buf: &[Pel],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() {
            // SAFETY: runtime-verified AVX2 support.
            return unsafe { avx2::sse_u16_avx2(src, src_stride, ref_buf, ref_stride, w, h) };
        }
    }
    sse_u16_scalar(src, src_stride, ref_buf, ref_stride, w, h)
}

#[inline]
pub fn satd_u16(
    src: &[Pel],
    src_stride: usize,
    ref_buf: &[Pel],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() {
            // SAFETY: runtime-verified AVX2 support.
            return unsafe { avx2::satd_u16_avx2(src, src_stride, ref_buf, ref_stride, w, h) };
        }
    }
    satd_u16_scalar(src, src_stride, ref_buf, ref_stride, w, h)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sub_block_i16(
    orig: &[Pel],
    orig_stride: usize,
    pred: &[Pel],
    pred_stride: usize,
    res: &mut [Res],
    res_stride: usize,
    w: usize,
    h: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && w >= 8 {
            // SAFETY: runtime-verified AVX2 support.
            unsafe {
                avx2::sub_block_i16_avx2(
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
            return;
        }
    }
    sub_block_i16_scalar(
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

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn recon_block_u16(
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
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && w >= 8 {
            // SAFETY: runtime-verified AVX2 support.
            unsafe {
                avx2::recon_block_u16_avx2(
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
            return;
        }
    }
    recon_block_u16_scalar(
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

#[inline]
pub fn bi_pred_avg(
    pred0: &mut [Pel],
    pred0_stride: usize,
    pred1: &[Pel],
    pred1_stride: usize,
    w: usize,
    h: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && w >= 8 {
            // SAFETY: runtime-verified AVX2 support.
            unsafe {
                avx2::bi_pred_avg_avx2(pred0, pred0_stride, pred1, pred1_stride, w, h);
            }
            return;
        }
    }
    bi_pred_avg_scalar(pred0, pred0_stride, pred1, pred1_stride, w, h);
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mc_luma_h(
    src: &[Pel],
    src_stride: usize,
    src_base: usize,
    dst: &mut [Pel],
    dst_stride: usize,
    w: usize,
    h: usize,
    f: &[i32; 8],
    max_pel: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && w >= 8 {
            // SAFETY: caller guarantees `safe_in_buf` margin of >= 3 left / >= 4 right.
            unsafe {
                avx2::mc_luma_h_avx2(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
            }
            return;
        }
    }
    mc_luma_h_scalar(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mc_luma_v(
    src: &[Pel],
    src_stride: usize,
    src_base: usize,
    dst: &mut [Pel],
    dst_stride: usize,
    w: usize,
    h: usize,
    f: &[i32; 8],
    max_pel: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && w >= 8 {
            // SAFETY: caller guarantees `safe_in_buf` margin of >= 3 top / >= 4 bottom.
            unsafe {
                avx2::mc_luma_v_avx2(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
            }
            return;
        }
    }
    mc_luma_v_scalar(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mc_luma_2d(
    src: &[Pel],
    src_stride: usize,
    src_top_left_base: usize,
    dst: &mut [Pel],
    dst_stride: usize,
    w: usize,
    h: usize,
    fh: &[i32; 8],
    fv: &[i32; 8],
    bit_depth: i32,
    tmp: &mut [i32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && w >= 8 {
            // SAFETY: caller guarantees `safe_in_buf` margin and `tmp.len() >= (h + 7) * w`.
            unsafe {
                avx2::mc_luma_2d_avx2(
                    src,
                    src_stride,
                    src_top_left_base,
                    dst,
                    dst_stride,
                    w,
                    h,
                    fh,
                    fv,
                    bit_depth,
                    tmp,
                );
            }
            return;
        }
    }
    mc_luma_2d_scalar(
        src,
        src_stride,
        src_top_left_base,
        dst,
        dst_stride,
        w,
        h,
        fh,
        fv,
        bit_depth,
        tmp,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mc_chroma_h(
    src: &[Pel],
    src_stride: usize,
    src_base: usize,
    dst: &mut [Pel],
    dst_stride: usize,
    w: usize,
    h: usize,
    f: &[i32; 4],
    max_pel: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && w >= 4 {
            // SAFETY: caller guarantees `safe_in_buf` margin of >= 1 left / >= 2 right.
            unsafe {
                avx2::mc_chroma_h_avx2(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
            }
            return;
        }
    }
    mc_chroma_h_scalar(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mc_chroma_v(
    src: &[Pel],
    src_stride: usize,
    src_base: usize,
    dst: &mut [Pel],
    dst_stride: usize,
    w: usize,
    h: usize,
    f: &[i32; 4],
    max_pel: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && w >= 4 {
            // SAFETY: caller guarantees `safe_in_buf` margin of >= 1 top / >= 2 bottom.
            unsafe {
                avx2::mc_chroma_v_avx2(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
            }
            return;
        }
    }
    mc_chroma_v_scalar(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mc_chroma_2d(
    src: &[Pel],
    src_stride: usize,
    src_top_left_base: usize,
    dst: &mut [Pel],
    dst_stride: usize,
    w: usize,
    h: usize,
    fh: &[i32; 4],
    fv: &[i32; 4],
    bit_depth: i32,
    tmp: &mut [i32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && w >= 4 {
            // SAFETY: caller guarantees `safe_in_buf` margin and `tmp.len() >= (h + 3) * w`.
            unsafe {
                avx2::mc_chroma_2d_avx2(
                    src,
                    src_stride,
                    src_top_left_base,
                    dst,
                    dst_stride,
                    w,
                    h,
                    fh,
                    fv,
                    bit_depth,
                    tmp,
                );
            }
            return;
        }
    }
    mc_chroma_2d_scalar(
        src,
        src_stride,
        src_top_left_base,
        dst,
        dst_stride,
        w,
        h,
        fh,
        fv,
        bit_depth,
        tmp,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn quant_block_simd(
    fwd_coeff: &[i32],
    qcoeff: &mut [i16],
    w: usize,
    w_lim: usize,
    h_lim: usize,
    q_scale: u64,
    q_shift: u32,
    dz: u64,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && w_lim >= 8 {
            // SAFETY: runtime-verified AVX2 support.
            return unsafe {
                avx2::quant_block_avx2(fwd_coeff, qcoeff, w, w_lim, h_lim, q_scale, q_shift, dz)
            };
        }
    }
    quant_block_scalar(fwd_coeff, qcoeff, w, w_lim, h_lim, q_scale, q_shift, dz)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn dequant_block_simd(
    qcoeff: &[i16],
    coeff: &mut [i16],
    w: usize,
    w_lim: usize,
    h_lim: usize,
    dq: i64,
    add: i64,
    total_shift: i32,
    is_odd: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && w_lim >= 8 {
            // SAFETY: runtime-verified AVX2 support.
            unsafe {
                avx2::dequant_block_avx2(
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
            return;
        }
    }
    dequant_block_scalar(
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

#[inline]
pub(crate) fn fwd_trans_2d_try_avx2(
    res: &[Res],
    res_stride: usize,
    fwd_coeff: &mut [i32],
    w: usize,
    h: usize,
    tr_h: crate::transform::TrType,
    tr_v: crate::transform::TrType,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() {
            // SAFETY: runtime-verified AVX2 support; `w, h in {4,8,16,32,64}` verified by caller.
            unsafe {
                avx2::fwd_trans_2d_avx2(res, res_stride, fwd_coeff, w, h, tr_h, tr_v);
            }
            return true;
        }
    }
    false
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn inv_trans_2d_try_avx2(
    coeff: &[i16],
    res: &mut [Res],
    res_stride: usize,
    w: usize,
    h: usize,
    bit_depth: i32,
    tr_h: crate::transform::TrType,
    tr_v: crate::transform::TrType,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() {
            // SAFETY: runtime-verified AVX2 support; `w, h in {4,8,16,32,64}` verified by caller.
            unsafe {
                avx2::inv_trans_2d_avx2(coeff, res, res_stride, w, h, bit_depth, tr_h, tr_v);
            }
            return true;
        }
    }
    false
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn intra_plane_try_avx2(
    ia: i32,
    ib: i32,
    ic: i32,
    half_w_m1: i32,
    half_h_m1: i32,
    w: usize,
    h: usize,
    bd: i32,
    pred: &mut [Pel],
    stride: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && w >= 4 && h >= 4 {
            // SAFETY: runtime-verified AVX2 support; `w, h >= 4`.
            unsafe {
                avx2::intra_plane_avx2(ia, ib, ic, half_w_m1, half_h_m1, w, h, bd, pred, stride);
            }
            return true;
        }
    }
    false
}

#[inline]
pub(crate) fn intra_angular_try_avx2(
    ref_s: &crate::intra_pred::IntraRef,
    mode: u8,
    mipf_enable: bool,
    is_chroma: bool,
    pred: &mut [Pel],
    stride: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && ref_s.w >= 4 && ref_s.h >= 4 {
            // SAFETY: runtime-verified AVX2 support; `w, h >= 4`.
            unsafe {
                avx2::intra_angular_avx2(ref_s, mode, mipf_enable, is_chroma, pred, stride);
            }
            return true;
        }
    }
    false
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn dbf_luma_hor_edge_batch(
    plane: &mut [Pel],
    stride: usize,
    q0_base: usize,
    len: usize,
    alpha: &[i32; 8],
    beta: &[i32; 8],
    active_mask: u8,
    dbf_type: u8,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && len == 8 && active_mask != 0 {
            // SAFETY: caller guarantees `plane` margins cover `[q0_base - 4*stride .. +3*stride + 7]`.
            unsafe {
                avx2::dbf_hor_edge_batch_avx2(
                    plane,
                    stride,
                    q0_base,
                    alpha,
                    beta,
                    active_mask,
                    dbf_type,
                    false,
                );
            }
            return;
        }
    }
    dbf_luma_hor_edge_batch_scalar(
        plane,
        stride,
        q0_base,
        len,
        alpha,
        beta,
        active_mask,
        dbf_type,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn dbf_luma_ver_edge_batch(
    plane: &mut [Pel],
    stride: usize,
    q0_base: usize,
    len: usize,
    alpha: &[i32; 8],
    beta: &[i32; 8],
    active_mask: u8,
    dbf_type: u8,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && len > 0 && active_mask != 0 {
            // SAFETY: caller guarantees `plane` margins cover `[q0_base + r*stride - 4 .. +3]` for `r < len`.
            unsafe {
                avx2::dbf_ver_edge_batch_avx2(
                    plane,
                    stride,
                    q0_base,
                    len,
                    alpha,
                    beta,
                    active_mask,
                    dbf_type,
                    false,
                );
            }
            return;
        }
    }
    dbf_luma_ver_edge_batch_scalar(
        plane,
        stride,
        q0_base,
        len,
        alpha,
        beta,
        active_mask,
        dbf_type,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn dbf_chroma_hor_edge_batch(
    plane: &mut [Pel],
    stride: usize,
    q0_base: usize,
    len: usize,
    alpha: &[i32; 8],
    beta: &[i32; 8],
    active_mask: u8,
    dbf_type: u8,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && len == 8 && active_mask != 0 {
            // SAFETY: caller guarantees `plane` margins cover `[q0_base - 4*stride .. +3*stride + 7]`.
            unsafe {
                avx2::dbf_hor_edge_batch_avx2(
                    plane,
                    stride,
                    q0_base,
                    alpha,
                    beta,
                    active_mask,
                    dbf_type,
                    true,
                );
            }
            return;
        }
    }
    dbf_chroma_hor_edge_batch_scalar(
        plane,
        stride,
        q0_base,
        len,
        alpha,
        beta,
        active_mask,
        dbf_type,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn dbf_chroma_ver_edge_batch(
    plane: &mut [Pel],
    stride: usize,
    q0_base: usize,
    len: usize,
    alpha: &[i32; 8],
    beta: &[i32; 8],
    active_mask: u8,
    dbf_type: u8,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_enabled() && len > 0 && active_mask != 0 {
            // SAFETY: caller guarantees `plane` margins cover `[q0_base + r*stride - 4 .. +3]` for `r < len`.
            unsafe {
                avx2::dbf_ver_edge_batch_avx2(
                    plane,
                    stride,
                    q0_base,
                    len,
                    alpha,
                    beta,
                    active_mask,
                    dbf_type,
                    true,
                );
            }
            return;
        }
    }
    dbf_chroma_ver_edge_batch_scalar(
        plane,
        stride,
        q0_base,
        len,
        alpha,
        beta,
        active_mask,
        dbf_type,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_rng(s: &mut u32) -> u32 {
        let mut x = *s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *s = x;
        x
    }

    #[test]
    fn test_avx2_bit_exact_distortion_sub_recon_bi() {
        let mut rng = 0xDEAD_BEEFu32;
        let sizes = [4usize, 8, 12, 16, 24, 32, 48, 64, 128];

        for bd in [8i32, 10] {
            let max_pel = (1u32 << bd) - 1;
            for &w in &sizes {
                for &h in &sizes {
                    if w * h > 128 * 128 {
                        continue;
                    }
                    let stride_a = w + 7;
                    let stride_b = w + 11;
                    let mut a = vec![0 as Pel; h * stride_a];
                    let mut b = vec![0 as Pel; h * stride_b];
                    for v in &mut a {
                        *v = (next_rng(&mut rng) % (max_pel + 1)) as Pel;
                    }
                    for v in &mut b {
                        *v = (next_rng(&mut rng) % (max_pel + 1)) as Pel;
                    }

                    /* Force extreme 0 / max_pel corners */
                    a[0] = 0;
                    b[0] = max_pel as Pel;
                    a[w - 1] = max_pel as Pel;
                    b[w - 1] = 0;

                    assert_eq!(
                        sad_u16(&a, stride_a, &b, stride_b, w, h),
                        sad_u16_scalar(&a, stride_a, &b, stride_b, w, h),
                        "SAD mismatch bd={bd} {w}x{h}"
                    );
                    assert_eq!(
                        sse_u16(&a, stride_a, &b, stride_b, w, h),
                        sse_u16_scalar(&a, stride_a, &b, stride_b, w, h),
                        "SSE mismatch bd={bd} {w}x{h}"
                    );
                    assert_eq!(
                        satd_u16(&a, stride_a, &b, stride_b, w, h),
                        satd_u16_scalar(&a, stride_a, &b, stride_b, w, h),
                        "SATD mismatch bd={bd} {w}x{h}"
                    );

                    let mut res_simd = vec![0 as Res; h * stride_a];
                    let mut res_ref = vec![0 as Res; h * stride_a];
                    sub_block_i16(&a, stride_a, &b, stride_b, &mut res_simd, stride_a, w, h);
                    sub_block_i16_scalar(&a, stride_a, &b, stride_b, &mut res_ref, stride_a, w, h);
                    assert_eq!(res_simd, res_ref, "sub_block mismatch bd={bd} {w}x{h}");

                    let mut rec_simd = vec![0 as Pel; h * stride_a];
                    let mut rec_ref = vec![0 as Pel; h * stride_a];
                    recon_block_u16(
                        &b,
                        stride_b,
                        &res_simd,
                        stride_a,
                        &mut rec_simd,
                        stride_a,
                        w,
                        h,
                        bd,
                    );
                    recon_block_u16_scalar(
                        &b,
                        stride_b,
                        &res_ref,
                        stride_a,
                        &mut rec_ref,
                        stride_a,
                        w,
                        h,
                        bd,
                    );
                    assert_eq!(rec_simd, rec_ref, "recon_block mismatch bd={bd} {w}x{h}");

                    let mut bi_simd = a.clone();
                    let mut bi_ref = a.clone();
                    bi_pred_avg(&mut bi_simd, stride_a, &b, stride_b, w, h);
                    bi_pred_avg_scalar(&mut bi_ref, stride_a, &b, stride_b, w, h);
                    assert_eq!(bi_simd, bi_ref, "bi_pred_avg mismatch bd={bd} {w}x{h}");
                }
            }
        }
    }

    #[test]
    fn test_avx2_bit_exact_mc_luma() {
        const FILTERS: [[i32; 8]; 4] = [
            [0, 0, 0, 64, 0, 0, 0, 0],
            [-1, 4, -10, 57, 19, -7, 3, -1],
            [-1, 4, -11, 40, 40, -11, 4, -1],
            [-1, 3, -7, 19, 57, -10, 4, -1],
        ];
        let mut rng = 0xCAFE_1234u32;

        for bd in [8i32, 10] {
            let max_pel = (1i32 << bd) - 1;
            let src_stride = 160usize;
            let src_h = 160usize;
            let mut src = vec![0 as Pel; src_stride * src_h];
            for v in &mut src {
                *v = (next_rng(&mut rng) % (max_pel as u32 + 1)) as Pel;
            }
            /* Inject extreme alternating 0 / max_pel checkerboard to stress negative filter sums */
            for y in 0..40 {
                for x in 0..40 {
                    src[y * src_stride + x] = if ((x + y) & 1) == 0 { 0 } else { max_pel as Pel };
                }
            }
            let src_base = 10 * src_stride + 10;
            let src_2d_base = 7 * src_stride + 10;

            for &(w, h) in &[(4usize, 4usize), (8, 8), (16, 8), (32, 16), (64, 64), (128, 128)] {
                let dst_stride = w + 5;
                let mut d_simd = vec![0 as Pel; h * dst_stride];
                let mut d_ref = vec![0 as Pel; h * dst_stride];
                let mut tmp_simd = vec![0i32; (h + 7) * w];
                let mut tmp_ref = vec![0i32; (h + 7) * w];

                for xf in 1..4 {
                    mc_luma_h(
                        &src,
                        src_stride,
                        src_base,
                        &mut d_simd,
                        dst_stride,
                        w,
                        h,
                        &FILTERS[xf],
                        max_pel,
                    );
                    mc_luma_h_scalar(
                        &src,
                        src_stride,
                        src_base,
                        &mut d_ref,
                        dst_stride,
                        w,
                        h,
                        &FILTERS[xf],
                        max_pel,
                    );
                    assert_eq!(d_simd, d_ref, "mc_luma_h mismatch bd={bd} {w}x{h} xf={xf}");
                }

                for yf in 1..4 {
                    mc_luma_v(
                        &src,
                        src_stride,
                        src_base,
                        &mut d_simd,
                        dst_stride,
                        w,
                        h,
                        &FILTERS[yf],
                        max_pel,
                    );
                    mc_luma_v_scalar(
                        &src,
                        src_stride,
                        src_base,
                        &mut d_ref,
                        dst_stride,
                        w,
                        h,
                        &FILTERS[yf],
                        max_pel,
                    );
                    assert_eq!(d_simd, d_ref, "mc_luma_v mismatch bd={bd} {w}x{h} yf={yf}");
                }

                for xf in 1..4 {
                    for yf in 1..4 {
                        mc_luma_2d(
                            &src,
                            src_stride,
                            src_2d_base,
                            &mut d_simd,
                            dst_stride,
                            w,
                            h,
                            &FILTERS[xf],
                            &FILTERS[yf],
                            bd,
                            &mut tmp_simd,
                        );
                        mc_luma_2d_scalar(
                            &src,
                            src_stride,
                            src_2d_base,
                            &mut d_ref,
                            dst_stride,
                            w,
                            h,
                            &FILTERS[xf],
                            &FILTERS[yf],
                            bd,
                            &mut tmp_ref,
                        );
                        assert_eq!(tmp_simd, tmp_ref, "mc_2d tmp mismatch bd={bd} {w}x{h}");
                        assert_eq!(
                            d_simd, d_ref,
                            "mc_luma_2d mismatch bd={bd} {w}x{h} xf={xf} yf={yf}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_avx2_bit_exact_quant_dequant() {
        use crate::quant::{DEQUANT_SHIFT, DEQUANT_TAB};
        let mut rng = 0x55AA_7711u32;

        for w in [4usize, 8, 16, 32, 64] {
            for h in [4usize, 8, 16, 32, 64] {
                if w > h * 8 || h > w * 8 {
                    continue;
                }
                let w_lim = w.min(32);
                let h_lim = h.min(32);
                let mut fwd = vec![0i32; w * h];
                for y in 0..h_lim {
                    for x in 0..w_lim {
                        let r = (next_rng(&mut rng) % 400_000) as i32 - 200_000;
                        fwd[y * w + x] = if (next_rng(&mut rng) & 3) == 0 { 0 } else { r };
                    }
                }
                fwd[0] = 5_000_000;
                fwd[1] = -5_000_000;

                for qp in [0i32, 15, 27, 32, 55, 63, 79] {
                    let qpi = qp as usize;
                    let q_scale = ((1u64 << 30) as f64 / DEQUANT_TAB[qpi] as f64).round() as u64;
                    let q_shift = (34 - DEQUANT_SHIFT[qpi] as i32) as u32;
                    let dz = ((1u64 << q_shift) * 171u64) >> 9;

                    let mut q_simd = vec![0i16; w * h];
                    let mut q_ref = vec![0i16; w * h];
                    let nnz_simd =
                        quant_block_simd(&fwd, &mut q_simd, w, w_lim, h_lim, q_scale, q_shift, dz);
                    let nnz_ref =
                        quant_block_scalar(&fwd, &mut q_ref, w, w_lim, h_lim, q_scale, q_shift, dz);
                    assert_eq!(nnz_simd, nnz_ref, "quant nnz mismatch {w}x{h} qp={qp}");
                    assert_eq!(q_simd, q_ref, "quant vec mismatch {w}x{h} qp={qp}");

                    /* Inject extreme i16::MIN / i16::MAX into dequant */
                    q_simd[0] = i16::MIN;
                    q_simd[1] = i16::MAX;
                    let bd = if qp > 63 { 10 } else { 8 };
                    let m = ((crate::types::avs3_log2(w) + crate::types::avs3_log2(h)) >> 1) as i32;
                    let is_odd =
                        ((crate::types::avs3_log2(w) + crate::types::avs3_log2(h)) & 1) != 0;
                    let total_shift = DEQUANT_SHIFT[qpi] as i32 + m + bd - 14;
                    let dq = DEQUANT_TAB[qpi] as i64;
                    let add = 1i64 << (total_shift - 1);

                    let mut c_simd = vec![0i16; w * h];
                    let mut c_ref = vec![0i16; w * h];
                    dequant_block_simd(
                        &q_simd,
                        &mut c_simd,
                        w,
                        w_lim,
                        h_lim,
                        dq,
                        add,
                        total_shift,
                        is_odd,
                    );
                    dequant_block_scalar(
                        &q_simd,
                        &mut c_ref,
                        w,
                        w_lim,
                        h_lim,
                        dq,
                        add,
                        total_shift,
                        is_odd,
                    );
                    assert_eq!(c_simd, c_ref, "dequant mismatch {w}x{h} qp={qp}");
                }
            }
        }
    }

    #[test]
    fn test_avx2_bit_exact_sad_u8() {
        let mut rng = 0x1357_9BDFu32;
        let sizes = [4usize, 7, 8, 12, 16, 24, 32, 48, 64, 128];

        for &w in &sizes {
            for &h in &[3usize, 4, 5, 8, 16, 32, 64, 128] {
                if w * h > 128 * 128 {
                    continue;
                }
                let stride_a = w + 5;
                let stride_b = w + 9;
                let mut a = vec![0u8; h * stride_a];
                let mut b = vec![0u8; h * stride_b];
                for v in &mut a {
                    *v = (next_rng(&mut rng) & 0xFF) as u8;
                }
                for v in &mut b {
                    *v = (next_rng(&mut rng) & 0xFF) as u8;
                }
                a[0] = 0;
                b[0] = 255;
                a[w - 1] = 255;
                b[w - 1] = 0;

                assert_eq!(
                    sad_u8(&a, stride_a, &b, stride_b, w, h),
                    sad_u8_scalar(&a, stride_a, &b, stride_b, w, h),
                    "sad_u8 mismatch {w}x{h}"
                );
            }
        }
    }

    #[test]
    fn test_avx2_bit_exact_mc_chroma() {
        const CHROMA_FILTERS: [[i32; 4]; 7] = [
            [-4, 58, 12, -2],
            [-7, 46, 29, -4],
            [-6, 36, 40, -6],
            [-6, 30, 46, -6],
            [-4, 29, 46, -7],
            [-2, 12, 58, -4],
            [-1, 5, 62, -2],
        ];
        let mut rng = 0x2468_ACE0u32;

        for bd in [8i32, 10] {
            let max_pel = (1i32 << bd) - 1;
            let src_stride = 96usize;
            let src_h = 96usize;
            let mut src = vec![0 as Pel; src_stride * src_h];
            for v in &mut src {
                *v = (next_rng(&mut rng) % (max_pel as u32 + 1)) as Pel;
            }
            for y in 0..24 {
                for x in 0..24 {
                    src[y * src_stride + x] = if ((x + y) & 1) == 0 { 0 } else { max_pel as Pel };
                }
            }
            let src_base = 8 * src_stride + 8;
            let src_2d_base = 7 * src_stride + 8;

            for &(w, h) in &[(4usize, 4usize), (4, 8), (8, 4), (8, 8), (16, 8), (32, 16), (64, 64)] {
                let dst_stride = w + 3;
                let mut d_simd = vec![0 as Pel; h * dst_stride];
                let mut d_ref = vec![0 as Pel; h * dst_stride];
                let mut tmp_simd = vec![0i32; (h + 3) * w];
                let mut tmp_ref = vec![0i32; (h + 3) * w];

                for (fi, fh) in CHROMA_FILTERS.iter().enumerate() {
                    mc_chroma_h(
                        &src,
                        src_stride,
                        src_base,
                        &mut d_simd,
                        dst_stride,
                        w,
                        h,
                        fh,
                        max_pel,
                    );
                    mc_chroma_h_scalar(
                        &src,
                        src_stride,
                        src_base,
                        &mut d_ref,
                        dst_stride,
                        w,
                        h,
                        fh,
                        max_pel,
                    );
                    assert_eq!(d_simd, d_ref, "mc_chroma_h mismatch bd={bd} {w}x{h} f={fi}");

                    mc_chroma_v(
                        &src,
                        src_stride,
                        src_base,
                        &mut d_simd,
                        dst_stride,
                        w,
                        h,
                        fh,
                        max_pel,
                    );
                    mc_chroma_v_scalar(
                        &src,
                        src_stride,
                        src_base,
                        &mut d_ref,
                        dst_stride,
                        w,
                        h,
                        fh,
                        max_pel,
                    );
                    assert_eq!(d_simd, d_ref, "mc_chroma_v mismatch bd={bd} {w}x{h} f={fi}");

                    for (fj, fv) in CHROMA_FILTERS.iter().enumerate() {
                        mc_chroma_2d(
                            &src,
                            src_stride,
                            src_2d_base,
                            &mut d_simd,
                            dst_stride,
                            w,
                            h,
                            fh,
                            fv,
                            bd,
                            &mut tmp_simd,
                        );
                        mc_chroma_2d_scalar(
                            &src,
                            src_stride,
                            src_2d_base,
                            &mut d_ref,
                            dst_stride,
                            w,
                            h,
                            fh,
                            fv,
                            bd,
                            &mut tmp_ref,
                        );
                        assert_eq!(tmp_simd, tmp_ref, "mc_chroma_2d tmp bd={bd} {w}x{h}");
                        assert_eq!(
                            d_simd, d_ref,
                            "mc_chroma_2d mismatch bd={bd} {w}x{h} f=({fi},{fj})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_avx2_bit_exact_transform_all() {
        use crate::transform::{fwd_trans_2d_scalar, inv_trans_2d_scalar, TrType};
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = 0xABCD_EF01u32;
        let dims = [4usize, 8, 16, 32, 64];

        for bd in [8i32, 10] {
            let max_res = (1i32 << bd) - 1;
            for &w in &dims {
                for &h in &dims {
                    let stride = w + 5;
                    let mut res_in = vec![0i16; h * stride];
                    for y in 0..h {
                        for x in 0..w {
                            let r = (next_rng(&mut rng) % (2 * max_res as u32 + 1)) as i32 - max_res;
                            res_in[y * stride + x] = r as i16;
                        }
                    }

                    let tr_opts = |sz: usize| -> &'static [TrType] {
                        if sz <= 16 {
                            &[TrType::Dct2, TrType::Dst7, TrType::Dct8]
                        } else if sz <= 32 {
                            &[TrType::Dct2, TrType::Dst7]
                        } else {
                            &[TrType::Dct2]
                        }
                    };

                    for &tr_h in tr_opts(w) {
                        for &tr_v in tr_opts(h) {
                            let mut fwd_avx = vec![0i32; w * h];
                            let mut fwd_ref = vec![0i32; w * h];
                            // SAFETY: `is_x86_feature_detected!("avx2")` checked above.
                            unsafe {
                                avx2::fwd_trans_2d_avx2(
                                    &res_in, stride, &mut fwd_avx, w, h, tr_h, tr_v,
                                );
                            }
                            fwd_trans_2d_scalar(&res_in, stride, &mut fwd_ref, w, h, tr_h, tr_v);
                            assert_eq!(
                                fwd_avx, fwd_ref,
                                "fwd_trans_2d mismatch bd={bd} {w}x{h} {tr_h:?}x{tr_v:?}"
                            );

                            let mut coeff_in = vec![0i16; w * h];
                            for y in 0..h.min(32) {
                                for x in 0..w.min(32) {
                                    let val = (next_rng(&mut rng) % 4097) as i32 - 2048;
                                    coeff_in[y * w + x] =
                                        if (next_rng(&mut rng) & 3) == 0 { 0 } else { val as i16 };
                                }
                            }
                            coeff_in[0] = i16::MAX;
                            coeff_in[1] = i16::MIN;

                            let mut res_avx = vec![0i16; h * stride];
                            let mut res_ref = vec![0i16; h * stride];
                            // SAFETY: `is_x86_feature_detected!("avx2")` checked above.
                            unsafe {
                                avx2::inv_trans_2d_avx2(
                                    &coeff_in,
                                    &mut res_avx,
                                    stride,
                                    w,
                                    h,
                                    bd,
                                    tr_h,
                                    tr_v,
                                );
                            }
                            inv_trans_2d_scalar(
                                &coeff_in,
                                &mut res_ref,
                                stride,
                                w,
                                h,
                                bd,
                                tr_h,
                                tr_v,
                            );
                            assert_eq!(
                                res_avx, res_ref,
                                "inv_trans_2d mismatch bd={bd} {w}x{h} {tr_h:?}x{tr_v:?}"
                            );

                            /* Verify all-zero column / row skip path */
                            let coeff_zero = vec![0i16; w * h];
                            res_avx.fill(77);
                            res_ref.fill(77);
                            // SAFETY: `is_x86_feature_detected!("avx2")` checked above.
                            unsafe {
                                avx2::inv_trans_2d_avx2(
                                    &coeff_zero,
                                    &mut res_avx,
                                    stride,
                                    w,
                                    h,
                                    bd,
                                    tr_h,
                                    tr_v,
                                );
                            }
                            inv_trans_2d_scalar(
                                &coeff_zero,
                                &mut res_ref,
                                stride,
                                w,
                                h,
                                bd,
                                tr_h,
                                tr_v,
                            );
                            assert_eq!(
                                res_avx, res_ref,
                                "inv_trans_2d zero mismatch bd={bd} {w}x{h}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_avx2_bit_exact_intra_all_modes() {
        use crate::intra_pred::{
            pred_angular_scalar, pred_plane_scalar, IntraRef, INTRA_REF_NEG,
        };
        use crate::types::{INTRA_BI, INTRA_DC, INTRA_HOR, INTRA_PCM, INTRA_PLANE, INTRA_VER, NUM_INTRA_MODES};
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = 0xFACE_B00Cu32;
        let sizes = [
            (4usize, 4usize),
            (4, 8),
            (8, 4),
            (8, 8),
            (16, 8),
            (8, 16),
            (16, 16),
            (32, 16),
            (32, 32),
            (64, 64),
        ];

        for bd in [8i32, 10] {
            let max_pel = (1u32 << bd) - 1;
            for &(w, h) in &sizes {
                let mut r = IntraRef {
                    avail_top: true,
                    avail_left: true,
                    avail_top_left: true,
                    w,
                    h,
                    bit_depth: bd,
                    ..IntraRef::default()
                };
                for v in &mut r.r_buf {
                    *v = (next_rng(&mut rng) % (max_pel + 1)) as Pel;
                }
                for v in &mut r.c_buf {
                    *v = (next_rng(&mut rng) % (max_pel + 1)) as Pel;
                }
                r.c_buf[INTRA_REF_NEG] = r.r_buf[INTRA_REF_NEG];

                let stride = w + 4;
                let mut pred_avx = vec![0 as Pel; h * stride];
                let mut pred_ref = vec![0 as Pel; h * stride];

                /* Test Planar mode */
                {
                    let neg = INTRA_REF_NEG;
                    let hw = w >> 1;
                    let hh = h >> 1;
                    let mut ih = 0i32;
                    for i in 0..hw {
                        ih += (i as i32 + 1)
                            * (r.r_buf[neg + hw + 1 + i] as i32 - r.r_buf[neg + hw - 1 - i] as i32);
                    }
                    let mut iv = 0i32;
                    for i in 0..hh {
                        iv += (i as i32 + 1)
                            * (r.c_buf[neg + hh + 1 + i] as i32 - r.c_buf[neg + hh - 1 - i] as i32);
                    }
                    let lw = crate::types::avs3_log2(w);
                    let lh = crate::types::avs3_log2(h);
                    const IBM: [i32; 5] = [13, 17, 5, 11, 23];
                    const IBS: [i32; 5] = [7, 10, 11, 15, 19];
                    let ia = (r.r_buf[neg + w] as i32 + r.c_buf[neg + h] as i32) << 4;
                    let ib = ((ih << 5) * IBM[lw - 2] + (1 << (IBS[lw - 2] - 1))) >> IBS[lw - 2];
                    let ic = ((iv << 5) * IBM[lh - 2] + (1 << (IBS[lh - 2] - 1))) >> IBS[lh - 2];

                    pred_avx.fill(99);
                    pred_ref.fill(99);
                    // SAFETY: `is_x86_feature_detected!("avx2")` checked above.
                    unsafe {
                        avx2::intra_plane_avx2(
                            ia,
                            ib,
                            ic,
                            hw as i32 - 1,
                            hh as i32 - 1,
                            w,
                            h,
                            bd,
                            &mut pred_avx,
                            stride,
                        );
                    }
                    pred_plane_scalar(
                        ia,
                        ib,
                        ic,
                        hw as i32 - 1,
                        hh as i32 - 1,
                        w,
                        h,
                        bd,
                        &mut pred_ref,
                        stride,
                    );
                    assert_eq!(pred_avx, pred_ref, "intra_plane mismatch bd={bd} {w}x{h}");
                }

                /* Test all angular modes across MIPF on/off and luma/chroma */
                for mode in 0..(NUM_INTRA_MODES as u8) {
                    if matches!(
                        mode,
                        INTRA_DC | INTRA_PLANE | INTRA_BI | INTRA_VER | INTRA_HOR | INTRA_PCM
                    ) {
                        continue;
                    }
                    for mipf in [false, true] {
                        for is_chroma in [false, true] {
                            pred_avx.fill(123);
                            pred_ref.fill(123);
                            // SAFETY: `is_x86_feature_detected!("avx2")` checked above.
                            unsafe {
                                avx2::intra_angular_avx2(
                                    &r,
                                    mode,
                                    mipf,
                                    is_chroma,
                                    &mut pred_avx,
                                    stride,
                                );
                            }
                            pred_angular_scalar(&r, mode, mipf, is_chroma, &mut pred_ref, stride);
                            assert_eq!(
                                pred_avx, pred_ref,
                                "intra_angular mismatch bd={bd} {w}x{h} mode={mode} mipf={mipf} chroma={is_chroma}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_avx2_bit_exact_dbf_batch() {
        let mut rng = 0x7788_99AAu32;
        let stride = 32usize;
        let q0_base = 8 * stride + 8;
        let masks = [0xFFu8, 0x55, 0xAA, 0x0F, 0x01, 0x80, 0x00];

        for bd in [8i32, 10] {
            let max_pel = (1u32 << bd) - 1;
            let shift = bd - 8;
            for dbf_type in [0u8, 1] {
                for &len in &[1usize, 4, 7, 8] {
                    for &mask in &masks {
                        let mut alpha = [0i32; 8];
                        let mut beta = [0i32; 8];
                        for k in 0..8 {
                            alpha[k] = (((next_rng(&mut rng) % 45) + 4) as i32) << shift;
                            beta[k] = (((next_rng(&mut rng) % 24) + 3) as i32) << shift;
                        }

                        let mut plane_init = vec![0 as Pel; 24 * stride];
                        for v in &mut plane_init {
                            *v = (next_rng(&mut rng) % (max_pel + 1)) as Pel;
                        }
                        /* Force smooth plateau on lanes 0..2 to hit bs = 4 and bs = 3 */
                        for k in 0..3 {
                            for off in -4isize..=3 {
                                let idx = (q0_base as isize + off * stride as isize + k as isize) as usize;
                                plane_init[idx] = (100 << shift) + if off >= 0 { 6 } else { 0 };
                                let vidx = (q0_base as isize + k as isize * stride as isize + off) as usize;
                                plane_init[vidx] = (100 << shift) + if off >= 0 { 6 } else { 0 };
                            }
                        }

                        let mut a = plane_init.clone();
                        let mut b = plane_init.clone();
                        dbf_luma_hor_edge_batch(&mut a, stride, q0_base, len, &alpha, &beta, mask, dbf_type);
                        dbf_luma_hor_edge_batch_scalar(&mut b, stride, q0_base, len, &alpha, &beta, mask, dbf_type);
                        assert_eq!(a, b, "dbf_luma_hor mismatch bd={bd} type={dbf_type} len={len} mask={mask:#x}");

                        let mut a = plane_init.clone();
                        let mut b = plane_init.clone();
                        dbf_luma_ver_edge_batch(&mut a, stride, q0_base, len, &alpha, &beta, mask, dbf_type);
                        dbf_luma_ver_edge_batch_scalar(&mut b, stride, q0_base, len, &alpha, &beta, mask, dbf_type);
                        assert_eq!(a, b, "dbf_luma_ver mismatch bd={bd} type={dbf_type} len={len} mask={mask:#x}");

                        let mut a = plane_init.clone();
                        let mut b = plane_init.clone();
                        dbf_chroma_hor_edge_batch(&mut a, stride, q0_base, len, &alpha, &beta, mask, dbf_type);
                        dbf_chroma_hor_edge_batch_scalar(&mut b, stride, q0_base, len, &alpha, &beta, mask, dbf_type);
                        assert_eq!(a, b, "dbf_chroma_hor mismatch bd={bd} type={dbf_type} len={len} mask={mask:#x}");

                        let mut a = plane_init.clone();
                        let mut b = plane_init.clone();
                        dbf_chroma_ver_edge_batch(&mut a, stride, q0_base, len, &alpha, &beta, mask, dbf_type);
                        dbf_chroma_ver_edge_batch_scalar(&mut b, stride, q0_base, len, &alpha, &beta, mask, dbf_type);
                        assert_eq!(a, b, "dbf_chroma_ver mismatch bd={bd} type={dbf_type} len={len} mask={mask:#x}");
                    }
                }
            }
        }
    }
}
