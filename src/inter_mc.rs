//! Inter Motion Compensation (8-tap 1/4-pel luma, 4-tap 1/8-pel chroma, bi-pred
//! synthesis, and 4-subblock SbTMVP per T/AI 109.2-2021 Section 9.8) and Fast
//! Motion Estimation (multi-scale diamond + preset-driven subpel refinement).

use crate::preset::MeSubpel;
use crate::simd::{
    bi_pred_avg, mc_chroma_2d, mc_chroma_h, mc_chroma_v, mc_luma_2d, mc_luma_h, mc_luma_v, sad_u16,
    sad_u8,
};
use crate::tables::{AVS3_CHROMA_FILTER_32, AVS3_LUMA_FILTER_16};
use crate::types::{
    clip3, Avs3Pic, CuInfo, Dpb, InterDir, Mv, Pel, PicType, TreeComp, AVS3_MAX_LCU_SIZE, COMP_U,
    COMP_V,
};

/* =========================================================================
 * Reusable Zero-Allocation MC / ME Scratch Buffers
 * ========================================================================= */

pub struct MeScratch {
    pub pred_buf: Vec<Pel>,
    pub pred0: Vec<Pel>,
    pub pred1: Vec<Pel>,
    pub cand_buf: Vec<Pel>,
    pub bi_tmp: Vec<Pel>,
    pub tmp_mc: Vec<i32>,
}

impl Default for MeScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl MeScratch {
    pub fn new() -> Self {
        let max_y = AVS3_MAX_LCU_SIZE * AVS3_MAX_LCU_SIZE;
        let max_tmp = (AVS3_MAX_LCU_SIZE + 7) * AVS3_MAX_LCU_SIZE;
        Self {
            pred_buf: vec![0; max_y],
            pred0: vec![0; max_y],
            pred1: vec![0; max_y],
            cand_buf: vec![0; max_y],
            bi_tmp: vec![0; max_y],
            tmp_mc: vec![0; max_tmp],
        }
    }
}

/// Check if an MV keeps luma (and 8-tap subpel / chroma) fetch strictly to the
/// left of `max_ref_x` (used by Periodic Intra Refresh to prevent dirty reference).
#[inline]
pub fn mv_respects_max_ref_x(x: usize, w: usize, mv: Mv, max_ref_x: Option<i32>) -> bool {
    let Some(lim) = max_ref_x else {
        return true;
    };
    let fx = ((x as i32) << 2) + (mv.x as i32);
    let ix = fx >> 2;
    let x_frac = fx & 3;
    /* Luma 8-tap filter reads up to ix + w - 1 + 4 = ix + w + 3 when fractional;
     * chroma 4-tap filter reads up to floor(fx/8) + w/2 + 1 <= (ix + w + 4)/2. */
    let right_reach = if x_frac == 0 {
        ix + (w as i32)
    } else {
        ix + (w as i32) + 4
    };
    right_reach <= lim
}

/* =========================================================================
 * Normative Interpolation Filter Tables (Sections 9.8.2.5.2 & 9.8.2.6.2)
 * ========================================================================= */

const LUMA_FILTER: [[i32; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 57, 19, -7, 3, -1],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [-1, 3, -7, 19, 57, -10, 4, -1],
];

const CHROMA_FILTER: [[i32; 4]; 8] = [
    [0, 64, 0, 0],
    [-4, 62, 6, 0],
    [-6, 56, 15, -1],
    [-5, 47, 25, -3],
    [-4, 36, 36, -4],
    [-3, 25, 47, -5],
    [-1, 15, 56, -6],
    [0, 6, 62, -4],
];

/* =========================================================================
 * Normative Luma 8-Tap Motion Compensation (Section 9.8.2.5.2)
 * ========================================================================= */

#[allow(clippy::too_many_arguments)]
pub fn mc_luma_uni_with_tmp(
    ref_pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mv: Mv,
    bit_depth: i32,
    dst: &mut [Pel],
    dst_stride: usize,
    tmp_mc: &mut [i32],
) {
    let fx = ((x as i32) << 2) + (mv.x as i32);
    let fy = ((y as i32) << 2) + (mv.y as i32);
    let ix = fx >> 2;
    let iy = fy >> 2;
    let x_frac = (fx & 3) as usize;
    let y_frac = (fy & 3) as usize;

    let src = &ref_pic.y_buf;
    let origin = ref_pic.y_origin;
    let src_stride = ref_pic.stride_y;
    let ref_w = ref_pic.coded_w as i32;
    let ref_h = ref_pic.coded_h as i32;
    let max_pel = (1i32 << bit_depth) - 1;
    let margin = ref_pic.margin_y as i32;

    if x_frac == 0 && y_frac == 0 {
        if ix >= -margin
            && ix + (w as i32) <= ref_w + margin
            && iy >= -margin
            && iy + (h as i32) <= ref_h + margin
        {
            let base_x = (ix + margin) as usize;
            let base_y = (iy + margin) as usize;
            for j in 0..h {
                let s0 = (base_y + j) * src_stride + base_x;
                let d0 = j * dst_stride;
                dst[d0..d0 + w].copy_from_slice(&src[s0..s0 + w]);
            }
        } else {
            for j in 0..h {
                let ry = clip3(0, ref_h - 1, iy + j as i32) as usize;
                let row_off = origin + ry * src_stride;
                let dst_off = j * dst_stride;
                if ix >= 0 && ix + (w as i32) <= ref_w {
                    let rx0 = ix as usize;
                    dst[dst_off..dst_off + w].copy_from_slice(&src[row_off + rx0..row_off + rx0 + w]);
                } else {
                    for i in 0..w {
                        let rx = clip3(0, ref_w - 1, ix + i as i32) as usize;
                        dst[dst_off + i] = src[row_off + rx];
                    }
                }
            }
        }
        return;
    }

    let safe_in_buf = (ix - 3 >= -margin)
        && (ix + (w as i32) + 3 < ref_w + margin)
        && (iy - 3 >= -margin)
        && (iy + (h as i32) + 3 < ref_h + margin);

    if y_frac == 0 {
        let f = &LUMA_FILTER[x_frac];
        if safe_in_buf {
            let src_base = ((iy + margin) as usize) * src_stride + ((ix + margin) as usize);
            mc_luma_h(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
        } else {
            for j in 0..h {
                let ry = clip3(0, ref_h - 1, iy + j as i32) as usize;
                let row_off = origin + ry * src_stride;
                let dst_off = j * dst_stride;
                for i in 0..w {
                    let mut sum = 0i32;
                    for k in 0..8 {
                        let rx = clip3(0, ref_w - 1, ix + i as i32 + k as i32 - 3) as usize;
                        sum += f[k] * (src[row_off + rx] as i32);
                    }
                    dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
                }
            }
        }
        return;
    }

    if x_frac == 0 {
        let f = &LUMA_FILTER[y_frac];
        if safe_in_buf {
            let src_base = ((iy + margin) as usize) * src_stride + ((ix + margin) as usize);
            mc_luma_v(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
        } else {
            for j in 0..h {
                let dst_off = j * dst_stride;
                let mut rys = [0usize; 8];
                for k in 0..8 {
                    rys[k] = origin
                        + (clip3(0, ref_h - 1, iy + j as i32 + k as i32 - 3) as usize) * src_stride;
                }
                for i in 0..w {
                    let rx = clip3(0, ref_w - 1, ix + i as i32) as usize;
                    let mut sum = 0i32;
                    for k in 0..8 {
                        sum += f[k] * (src[rys[k] + rx] as i32);
                    }
                    dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
                }
            }
        }
        return;
    }

    /* 2D separable 8-tap filter (Section 9.8.2.5.2) */
    let fh = &LUMA_FILTER[x_frac];
    let fv = &LUMA_FILTER[y_frac];
    let tmp_len = (h + 7) * w;
    if safe_in_buf {
        let src_tl = ((iy - 3 + margin) as usize) * src_stride + ((ix + margin) as usize);
        mc_luma_2d(
            src,
            src_stride,
            src_tl,
            dst,
            dst_stride,
            w,
            h,
            fh,
            fv,
            bit_depth,
            &mut tmp_mc[..tmp_len],
        );
        return;
    }

    let tmp_h = h + 7;
    let shift1 = bit_depth - 8;
    let offset1 = (1i32 << shift1) >> 1;
    let shift2 = 20 - bit_depth;
    let offset2 = 1i32 << (19 - bit_depth);
    let tmp = &mut tmp_mc[..tmp_len];

    for j in 0..tmp_h {
        let ry = clip3(0, ref_h - 1, iy + j as i32 - 3) as usize;
        let trow = j * w;
        let row_off = origin + ry * src_stride;
        for i in 0..w {
            let mut sum = 0i32;
            for k in 0..8 {
                let rx = clip3(0, ref_w - 1, ix + i as i32 + k as i32 - 3) as usize;
                sum += fh[k] * (src[row_off + rx] as i32);
            }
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

#[allow(clippy::too_many_arguments)]
pub fn mc_luma_uni(
    ref_pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mv: Mv,
    bit_depth: i32,
    dst: &mut [Pel],
    dst_stride: usize,
) {
    let mut tmp = vec![0i32; (h + 7) * w];
    mc_luma_uni_with_tmp(ref_pic, x, y, w, h, mv, bit_depth, dst, dst_stride, &mut tmp);
}

/* =========================================================================
 * Normative Chroma 4-Tap Motion Compensation (Section 9.8.2.6.2)
 * ========================================================================= */

#[allow(clippy::too_many_arguments)]
pub fn mc_chroma_uni_with_tmp(
    ref_pic: &Avs3Pic,
    comp: usize,
    x_luma: usize,
    y_luma: usize,
    w_luma: usize,
    h_luma: usize,
    mv: Mv,
    bit_depth: i32,
    dst: &mut [Pel],
    dst_stride: usize,
    tmp_mc: &mut [i32],
) {
    let cw = w_luma >> 1;
    let ch = h_luma >> 1;
    let fx = ((x_luma as i32) << 2) + (mv.x as i32); // 1/8-pel chroma units
    let fy = ((y_luma as i32) << 2) + (mv.y as i32);
    let ix = fx >> 3;
    let iy = fy >> 3;
    let dx = (fx & 7) as usize;
    let dy = (fy & 7) as usize;

    let (src, origin, src_stride) = ref_pic.plane_buf(comp);
    let ref_cw = (ref_pic.coded_w >> 1) as i32;
    let ref_ch = (ref_pic.coded_h >> 1) as i32;
    let margin = ref_pic.margin_c as i32;
    let max_pel = (1i32 << bit_depth) - 1;

    let safe_in_buf = (ix - 1 >= -margin)
        && (ix + (cw as i32) + 1 < ref_cw + margin)
        && (iy - 1 >= -margin)
        && (iy + (ch as i32) + 1 < ref_ch + margin);

    if dx == 0 && dy == 0 {
        if ix >= -margin
            && ix + (cw as i32) <= ref_cw + margin
            && iy >= -margin
            && iy + (ch as i32) <= ref_ch + margin
        {
            let base_x = (ix + margin) as usize;
            let base_y = (iy + margin) as usize;
            for j in 0..ch {
                let s0 = (base_y + j) * src_stride + base_x;
                let d0 = j * dst_stride;
                dst[d0..d0 + cw].copy_from_slice(&src[s0..s0 + cw]);
            }
        } else {
            for j in 0..ch {
                let ry = clip3(0, ref_ch - 1, iy + j as i32) as usize;
                let row_off = origin + ry * src_stride;
                let dst_off = j * dst_stride;
                for i in 0..cw {
                    let rx = clip3(0, ref_cw - 1, ix + i as i32) as usize;
                    dst[dst_off + i] = src[row_off + rx];
                }
            }
        }
        return;
    }

    if dy == 0 {
        let f = &CHROMA_FILTER[dx];
        if safe_in_buf {
            let src_base = ((iy + margin) as usize) * src_stride + ((ix + margin) as usize);
            mc_chroma_h(src, src_stride, src_base, dst, dst_stride, cw, ch, f, max_pel);
        } else {
            for j in 0..ch {
                let ry = clip3(0, ref_ch - 1, iy + j as i32) as usize;
                let row_off = origin + ry * src_stride;
                let dst_off = j * dst_stride;
                for i in 0..cw {
                    let x0 = clip3(0, ref_cw - 1, ix + i as i32 - 1) as usize;
                    let x1 = clip3(0, ref_cw - 1, ix + i as i32) as usize;
                    let x2 = clip3(0, ref_cw - 1, ix + i as i32 + 1) as usize;
                    let x3 = clip3(0, ref_cw - 1, ix + i as i32 + 2) as usize;
                    let sum = f[0] * (src[row_off + x0] as i32)
                        + f[1] * (src[row_off + x1] as i32)
                        + f[2] * (src[row_off + x2] as i32)
                        + f[3] * (src[row_off + x3] as i32);
                    dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
                }
            }
        }
        return;
    }

    if dx == 0 {
        let f = &CHROMA_FILTER[dy];
        let s = src_stride;
        if safe_in_buf {
            let src_base = ((iy + margin) as usize) * s + ((ix + margin) as usize);
            mc_chroma_v(src, s, src_base, dst, dst_stride, cw, ch, f, max_pel);
        } else {
            for j in 0..ch {
                let dst_off = j * dst_stride;
                let r0 = origin + (clip3(0, ref_ch - 1, iy + j as i32 - 1) as usize) * s;
                let r1 = origin + (clip3(0, ref_ch - 1, iy + j as i32) as usize) * s;
                let r2 = origin + (clip3(0, ref_ch - 1, iy + j as i32 + 1) as usize) * s;
                let r3 = origin + (clip3(0, ref_ch - 1, iy + j as i32 + 2) as usize) * s;
                for i in 0..cw {
                    let rx = clip3(0, ref_cw - 1, ix + i as i32) as usize;
                    let sum = f[0] * (src[r0 + rx] as i32)
                        + f[1] * (src[r1 + rx] as i32)
                        + f[2] * (src[r2 + rx] as i32)
                        + f[3] * (src[r3 + rx] as i32);
                    dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
                }
            }
        }
        return;
    }

    /* 2D separable 4-tap chroma filter (Section 9.8.2.6.2) */
    let tmp_h = ch + 3;
    let fh = &CHROMA_FILTER[dx];
    let fv = &CHROMA_FILTER[dy];

    if safe_in_buf {
        let src_tl = ((iy - 1 + margin) as usize) * src_stride + ((ix + margin) as usize);
        mc_chroma_2d(
            src,
            src_stride,
            src_tl,
            dst,
            dst_stride,
            cw,
            ch,
            fh,
            fv,
            bit_depth,
            &mut tmp_mc[..tmp_h * cw],
        );
        return;
    }

    let tmp = &mut tmp_mc[..tmp_h * cw];
    let shift1 = bit_depth - 8;
    let offset1 = (1i32 << shift1) >> 1;
    let shift2 = 20 - bit_depth;
    let offset2 = 1i32 << (19 - bit_depth);

    for j in 0..tmp_h {
        let ry = clip3(0, ref_ch - 1, iy + j as i32 - 1) as usize;
        let row_off = origin + ry * src_stride;
        let trow = j * cw;
        for i in 0..cw {
            let x0 = clip3(0, ref_cw - 1, ix + i as i32 - 1) as usize;
            let x1 = clip3(0, ref_cw - 1, ix + i as i32) as usize;
            let x2 = clip3(0, ref_cw - 1, ix + i as i32 + 1) as usize;
            let x3 = clip3(0, ref_cw - 1, ix + i as i32 + 2) as usize;
            let sum = fh[0] * (src[row_off + x0] as i32)
                + fh[1] * (src[row_off + x1] as i32)
                + fh[2] * (src[row_off + x2] as i32)
                + fh[3] * (src[row_off + x3] as i32);
            tmp[trow + i] = (sum + offset1) >> shift1;
        }
    }

    for j in 0..ch {
        let dst_off = j * dst_stride;
        let tbase = j * cw;
        for i in 0..cw {
            let t = tbase + i;
            let sum = fv[0] * tmp[t]
                + fv[1] * tmp[t + cw]
                + fv[2] * tmp[t + 2 * cw]
                + fv[3] * tmp[t + 3 * cw];
            dst[dst_off + i] = clip3(0, max_pel, (sum + offset2) >> shift2) as Pel;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mc_chroma_uni(
    ref_pic: &Avs3Pic,
    comp: usize,
    x_luma: usize,
    y_luma: usize,
    w_luma: usize,
    h_luma: usize,
    mv: Mv,
    bit_depth: i32,
    dst: &mut [Pel],
    dst_stride: usize,
) {
    let cw = w_luma >> 1;
    let ch = h_luma >> 1;
    let mut tmp = vec![0i32; (ch + 3) * cw];
    mc_chroma_uni_with_tmp(
        ref_pic, comp, x_luma, y_luma, w_luma, h_luma, mv, bit_depth, dst, dst_stride, &mut tmp,
    );
}

/* =========================================================================
 * Normative Block & SbTMVP Prediction Synthesis (Section 9.8.3.3)
 * ========================================================================= */

#[allow(clippy::too_many_arguments)]
fn inter_pred_rect_scratch(
    dpb: &Dpb,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    dir: InterDir,
    ref_idx: [i8; 2],
    mv: [Mv; 2],
    bit_depth: i32,
    mut pred_y: Option<(&mut [Pel], usize)>,
    mut pred_u: Option<(&mut [Pel], usize)>,
    mut pred_v: Option<(&mut [Pel], usize)>,
    scratch: &mut MeScratch,
) {
    match dir {
        InterDir::L0 => {
            let ref0 = dpb.ref_pic(0, ref_idx[0] as usize).expect("missing L0 ref");
            if let Some((py, sy)) = pred_y.as_mut() {
                mc_luma_uni_with_tmp(
                    ref0,
                    x,
                    y,
                    w,
                    h,
                    mv[0],
                    bit_depth,
                    py,
                    *sy,
                    &mut scratch.tmp_mc,
                );
            }
            if let Some((pu, su)) = pred_u.as_mut() {
                mc_chroma_uni_with_tmp(
                    ref0,
                    COMP_U,
                    x,
                    y,
                    w,
                    h,
                    mv[0],
                    bit_depth,
                    pu,
                    *su,
                    &mut scratch.tmp_mc,
                );
            }
            if let Some((pv, sv)) = pred_v.as_mut() {
                mc_chroma_uni_with_tmp(
                    ref0,
                    COMP_V,
                    x,
                    y,
                    w,
                    h,
                    mv[0],
                    bit_depth,
                    pv,
                    *sv,
                    &mut scratch.tmp_mc,
                );
            }
        }
        InterDir::L1 => {
            let ref1 = dpb.ref_pic(1, ref_idx[1] as usize).expect("missing L1 ref");
            if let Some((py, sy)) = pred_y.as_mut() {
                mc_luma_uni_with_tmp(
                    ref1,
                    x,
                    y,
                    w,
                    h,
                    mv[1],
                    bit_depth,
                    py,
                    *sy,
                    &mut scratch.tmp_mc,
                );
            }
            if let Some((pu, su)) = pred_u.as_mut() {
                mc_chroma_uni_with_tmp(
                    ref1,
                    COMP_U,
                    x,
                    y,
                    w,
                    h,
                    mv[1],
                    bit_depth,
                    pu,
                    *su,
                    &mut scratch.tmp_mc,
                );
            }
            if let Some((pv, sv)) = pred_v.as_mut() {
                mc_chroma_uni_with_tmp(
                    ref1,
                    COMP_V,
                    x,
                    y,
                    w,
                    h,
                    mv[1],
                    bit_depth,
                    pv,
                    *sv,
                    &mut scratch.tmp_mc,
                );
            }
        }
        InterDir::Bi => {
            let ref0 = dpb.ref_pic(0, ref_idx[0] as usize).expect("missing L0 ref");
            let ref1 = dpb.ref_pic(1, ref_idx[1] as usize).expect("missing L1 ref");

            if let Some((py, sy)) = pred_y.as_mut() {
                let area = w * h;
                let buf1 = &mut scratch.cand_buf[..area];
                mc_luma_uni_with_tmp(
                    ref0,
                    x,
                    y,
                    w,
                    h,
                    mv[0],
                    bit_depth,
                    py,
                    *sy,
                    &mut scratch.tmp_mc,
                );
                mc_luma_uni_with_tmp(
                    ref1,
                    x,
                    y,
                    w,
                    h,
                    mv[1],
                    bit_depth,
                    buf1,
                    w,
                    &mut scratch.tmp_mc,
                );
                bi_pred_avg(py, *sy, buf1, w, w, h);
            }

            let cw = w >> 1;
            let ch = h >> 1;
            let carea = cw * ch;
            if let Some((pu, su)) = pred_u.as_mut() {
                let cbuf1 = &mut scratch.cand_buf[..carea];
                mc_chroma_uni_with_tmp(
                    ref0,
                    COMP_U,
                    x,
                    y,
                    w,
                    h,
                    mv[0],
                    bit_depth,
                    pu,
                    *su,
                    &mut scratch.tmp_mc,
                );
                mc_chroma_uni_with_tmp(
                    ref1,
                    COMP_U,
                    x,
                    y,
                    w,
                    h,
                    mv[1],
                    bit_depth,
                    cbuf1,
                    cw,
                    &mut scratch.tmp_mc,
                );
                bi_pred_avg(pu, *su, cbuf1, cw, cw, ch);
            }
            if let Some((pv, sv)) = pred_v.as_mut() {
                let cbuf1 = &mut scratch.cand_buf[..carea];
                mc_chroma_uni_with_tmp(
                    ref0,
                    COMP_V,
                    x,
                    y,
                    w,
                    h,
                    mv[0],
                    bit_depth,
                    pv,
                    *sv,
                    &mut scratch.tmp_mc,
                );
                mc_chroma_uni_with_tmp(
                    ref1,
                    COMP_V,
                    x,
                    y,
                    w,
                    h,
                    mv[1],
                    bit_depth,
                    cbuf1,
                    cw,
                    &mut scratch.tmp_mc,
                );
                bi_pred_avg(pv, *sv, cbuf1, cw, cw, ch);
            }
        }
    }
}

/// Zero-allocation full CU/subblock inter prediction for Y/U/V (L0, L1, BI, and 4-subblock SbTMVP).
pub fn inter_pred_cu_scratch(
    dpb: &Dpb,
    cu: &CuInfo,
    bit_depth: i32,
    mut pred_y: Option<(&mut [Pel], usize)>,
    mut pred_u: Option<(&mut [Pel], usize)>,
    mut pred_v: Option<(&mut [Pel], usize)>,
    scratch: &mut MeScratch,
) {
    if cu.tree_comp == TreeComp::Chroma || cu.sbtmvp_flag == 0 {
        inter_pred_rect_scratch(
            dpb,
            cu.x,
            cu.y,
            cu.w,
            cu.h,
            cu.inter_dir,
            cu.ref_idx,
            cu.mv,
            bit_depth,
            pred_y,
            pred_u,
            pred_v,
            scratch,
        );
        return;
    }

    /* Section 9.8.2.1 & 9.8.3.1: 4 subblocks (W/2 x H/2), idx 0=TL, 1=TR, 2=BL, 3=BR */
    let hw = cu.w >> 1;
    let hh = cu.h >> 1;
    let chw = hw >> 1;
    let chh = hh >> 1;

    for sb in 0..4 {
        let sx_off = if (sb & 1) != 0 { hw } else { 0 };
        let sy_off = if (sb & 2) != 0 { hh } else { 0 };
        let cx_off = if (sb & 1) != 0 { chw } else { 0 };
        let cy_off = if (sb & 2) != 0 { chh } else { 0 };

        let sdir = if cu.sub_ref_idx[sb][0] >= 0 && cu.sub_ref_idx[sb][1] >= 0 {
            InterDir::Bi
        } else if cu.sub_ref_idx[sb][1] >= 0 {
            InterDir::L1
        } else {
            InterDir::L0
        };

        let sub_y = pred_y
            .as_mut()
            .map(|(buf, stride)| (&mut buf[sy_off * *stride + sx_off..], *stride));
        let sub_u = pred_u
            .as_mut()
            .map(|(buf, stride)| (&mut buf[cy_off * *stride + cx_off..], *stride));
        let sub_v = pred_v
            .as_mut()
            .map(|(buf, stride)| (&mut buf[cy_off * *stride + cx_off..], *stride));

        inter_pred_rect_scratch(
            dpb,
            cu.x + sx_off,
            cu.y + sy_off,
            hw,
            hh,
            sdir,
            cu.sub_ref_idx[sb],
            cu.sub_mv[sb],
            bit_depth,
            sub_y,
            sub_u,
            sub_v,
            scratch,
        );
    }
}

/// Convenience wrapper for callers without a pre-allocated `MeScratch`.
pub fn inter_pred_cu(
    dpb: &Dpb,
    cu: &CuInfo,
    bit_depth: i32,
    pred_y: Option<(&mut [Pel], usize)>,
    pred_u: Option<(&mut [Pel], usize)>,
    pred_v: Option<(&mut [Pel], usize)>,
) {
    let mut scratch = MeScratch::new();
    inter_pred_cu_scratch(dpb, cu, bit_depth, pred_y, pred_u, pred_v, &mut scratch);
}

/* =========================================================================
 * AWP Weight Derivation & Blending (Section 9.8.3.4, Tables 115–117)
 * ========================================================================= */

/// Derive AWP luma weights (`w * h`) and chroma weights (`(w/2) * (h/2)`) in `0..=8`
/// into pre-allocated slices (T/AI 109.2-2021 Section 9.8.3.4.2, Tables 115–117).
pub fn awp_derive_weights_into(
    awp_idx: u8,
    w: usize,
    h: usize,
    pic_type: PicType,
    refine_idx: u8,
    w_y: &mut [u8],
    w_uv: &mut [u8],
) {
    let wi = w as i32;
    let hi = h as i32;
    let step_index = (i32::from(awp_idx) >> 3) - 3;
    let mod_ang = i32::from(awp_idx) % 8;
    let angle_index = match mod_ang {
        2 => 7,
        6 => 8,
        _ => mod_ang & 1,
    };
    let angle_area = mod_ang >> 1;

    let vl = if angle_area < 2 {
        (hi + (wi >> angle_index)) << 1
    } else {
        (wi + (hi >> angle_index)) << 1
    };

    let is_p = pic_type == PicType::P;
    let refine = (refine_idx & 1) != 0;
    let shift = if is_p {
        3
    } else if refine {
        2
    } else {
        0
    };
    let sub_base = if is_p || refine { 3 } else { 6 };
    let sub_diag = if is_p || refine { 1 } else { 4 };
    let fp = match angle_area {
        0 | 3 => (vl >> 1) - sub_base + step_index * ((vl >> 3) - 1),
        1 => (vl >> 1) - sub_diag + step_index * ((vl >> 3) - 1) - ((wi << 1) >> angle_index),
        _ => (vl >> 1) - sub_diag + step_index * ((vl >> 3) - 1) - ((hi << 1) >> angle_index),
    };

    for y in 0..h {
        let yi = y as i32;
        let row = y * w;
        for x in 0..w {
            let xi = x as i32;
            let tp = if !is_p {
                match angle_area {
                    0 => (yi << 1) + ((xi << 1) >> angle_index),
                    1 => (yi << 1) - ((xi << 1) >> angle_index),
                    2 => (xi << 1) - ((yi << 1) >> angle_index),
                    _ => (xi << 1) + ((yi << 1) >> angle_index),
                }
            } else {
                let bx = ((xi >> 2) << 3) + 4;
                let by = ((yi >> 2) << 3) + 4;
                match angle_area {
                    0 => by + (bx >> angle_index),
                    1 => by - (bx >> angle_index),
                    2 => bx - (by >> angle_index),
                    _ => bx + (by >> angle_index),
                }
            };
            w_y[row + x] = clip3(0, 8, (tp - fp) << shift) as u8;
        }
    }

    let cw = w >> 1;
    let ch = h >> 1;
    if is_p {
        for cy in 0..ch {
            let ly = (cy >> 2) << 3;
            let dst_row = cy * cw;
            let src_row = ly * w;
            for cx in 0..cw {
                w_uv[dst_row + cx] = w_y[src_row + ((cx >> 2) << 3)];
            }
        }
    } else {
        for cy in 0..ch {
            let dst_row = cy * cw;
            let src_row = (cy << 1) * w;
            for cx in 0..cw {
                w_uv[dst_row + cx] = w_y[src_row + (cx << 1)];
            }
        }
    }
}

/// Allocate and return `(w_y, w_uv)` AWP blending weights (`0..=8`).
pub fn awp_derive_weights(
    awp_idx: u8,
    w: usize,
    h: usize,
    pic_type: PicType,
    refine_idx: u8,
) -> (Vec<u8>, Vec<u8>) {
    let mut w_y = vec![0u8; w * h];
    let mut w_uv = vec![0u8; (w >> 1) * (h >> 1)];
    awp_derive_weights_into(awp_idx, w, h, pic_type, refine_idx, &mut w_y, &mut w_uv);
    (w_y, w_uv)
}

#[inline]
fn awp_blend_plane(
    pred0: &[Pel],
    s0: usize,
    pred1: &[Pel],
    s1: usize,
    dst: &mut [Pel],
    ds: usize,
    weights: &[u8],
    pw: usize,
    ph: usize,
) {
    for y in 0..ph {
        let r0 = y * s0;
        let r1 = y * s1;
        let rd = y * ds;
        let rw = y * pw;
        for x in 0..pw {
            let wt = i32::from(weights[rw + x]);
            let p0 = i32::from(pred0[r0 + x]);
            let p1 = i32::from(pred1[r1 + x]);
            dst[rd + x] = ((p0 * wt + p1 * (8 - wt) + 4) >> 3) as Pel;
        }
    }
}

/// Section 9.8.3.4.3: Luma AWP weighted prediction blending (`(P0*w + P1*(8-w) + 4) >> 3`).
pub fn awp_blend_luma(
    pred0: &[Pel],
    s0: usize,
    pred1: &[Pel],
    s1: usize,
    dst: &mut [Pel],
    ds: usize,
    weights_y: &[u8],
    w: usize,
    h: usize,
) {
    awp_blend_plane(pred0, s0, pred1, s1, dst, ds, weights_y, w, h);
}

/// Section 9.8.3.4.3: Chroma AWP weighted prediction blending (`(P0*w + P1*(8-w) + 4) >> 3`).
pub fn awp_blend_chroma(
    pred0: &[Pel],
    s0: usize,
    pred1: &[Pel],
    s1: usize,
    dst: &mut [Pel],
    ds: usize,
    weights_uv: &[u8],
    cw: usize,
    ch: usize,
) {
    awp_blend_plane(pred0, s0, pred1, s1, dst, ds, weights_uv, cw, ch);
}

/* =========================================================================
 * Affine Motion Compensation (1/16-pel Luma, 1/32-pel Chroma, Subblocks)
 * ========================================================================= */

/// Section 9.8.2.5.4 (Table 112): 8-tap 1/16-pel luma interpolation (`mv16` in 1/16-pel units).
#[allow(clippy::too_many_arguments)]
pub fn mc_luma_16pel(
    ref_pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mv16: [i32; 2],
    bit_depth: i32,
    dst: &mut [Pel],
    dst_stride: usize,
    tmp_mc: &mut [i32],
) {
    let fx = ((x as i32) << 4) + mv16[0];
    let fy = ((y as i32) << 4) + mv16[1];
    let ix = fx >> 4;
    let iy = fy >> 4;
    let dx = (fx & 15) as usize;
    let dy = (fy & 15) as usize;

    let src = &ref_pic.y_buf;
    let origin = ref_pic.y_origin;
    let src_stride = ref_pic.stride_y;
    let ref_w = ref_pic.coded_w as i32;
    let ref_h = ref_pic.coded_h as i32;
    let max_pel = (1i32 << bit_depth) - 1;
    let margin = ref_pic.margin_y as i32;

    if dx == 0 && dy == 0 {
        if ix >= -margin
            && ix + (w as i32) <= ref_w + margin
            && iy >= -margin
            && iy + (h as i32) <= ref_h + margin
        {
            let base_x = (ix + margin) as usize;
            let base_y = (iy + margin) as usize;
            for j in 0..h {
                let s0 = (base_y + j) * src_stride + base_x;
                let d0 = j * dst_stride;
                dst[d0..d0 + w].copy_from_slice(&src[s0..s0 + w]);
            }
        } else {
            for j in 0..h {
                let ry = clip3(0, ref_h - 1, iy + j as i32) as usize;
                let row_off = origin + ry * src_stride;
                let dst_off = j * dst_stride;
                for i in 0..w {
                    let rx = clip3(0, ref_w - 1, ix + i as i32) as usize;
                    dst[dst_off + i] = src[row_off + rx];
                }
            }
        }
        return;
    }

    let safe_in_buf = (ix - 3 >= -margin)
        && (ix + (w as i32) + 3 < ref_w + margin)
        && (iy - 3 >= -margin)
        && (iy + (h as i32) + 3 < ref_h + margin);

    if dy == 0 {
        let f = &AVS3_LUMA_FILTER_16[dx];
        if safe_in_buf {
            let base_x = (ix + margin) as usize;
            let base_y = (iy + margin) as usize;
            for j in 0..h {
                let row_off = (base_y + j) * src_stride + base_x;
                let dst_off = j * dst_stride;
                for i in 0..w {
                    let s = row_off + i - 3;
                    let sum = f[0] * (src[s] as i32)
                        + f[1] * (src[s + 1] as i32)
                        + f[2] * (src[s + 2] as i32)
                        + f[3] * (src[s + 3] as i32)
                        + f[4] * (src[s + 4] as i32)
                        + f[5] * (src[s + 5] as i32)
                        + f[6] * (src[s + 6] as i32)
                        + f[7] * (src[s + 7] as i32);
                    dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
                }
            }
        } else {
            for j in 0..h {
                let ry = clip3(0, ref_h - 1, iy + j as i32) as usize;
                let row_off = origin + ry * src_stride;
                let dst_off = j * dst_stride;
                for i in 0..w {
                    let mut sum = 0i32;
                    for (k, &fk) in f.iter().enumerate() {
                        let rx = clip3(0, ref_w - 1, ix + i as i32 + k as i32 - 3) as usize;
                        sum += fk * (src[row_off + rx] as i32);
                    }
                    dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
                }
            }
        }
        return;
    }

    if dx == 0 {
        let f = &AVS3_LUMA_FILTER_16[dy];
        if safe_in_buf {
            let base_x = (ix + margin) as usize;
            let base_y = (iy + margin - 3) as usize;
            for j in 0..h {
                let dst_off = j * dst_stride;
                let r0 = (base_y + j) * src_stride + base_x;
                for i in 0..w {
                    let p = r0 + i;
                    let sum = f[0] * (src[p] as i32)
                        + f[1] * (src[p + src_stride] as i32)
                        + f[2] * (src[p + 2 * src_stride] as i32)
                        + f[3] * (src[p + 3 * src_stride] as i32)
                        + f[4] * (src[p + 4 * src_stride] as i32)
                        + f[5] * (src[p + 5 * src_stride] as i32)
                        + f[6] * (src[p + 6 * src_stride] as i32)
                        + f[7] * (src[p + 7 * src_stride] as i32);
                    dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
                }
            }
        } else {
            for j in 0..h {
                let dst_off = j * dst_stride;
                let mut rys = [0usize; 8];
                for k in 0..8 {
                    rys[k] = origin
                        + (clip3(0, ref_h - 1, iy + j as i32 + k as i32 - 3) as usize) * src_stride;
                }
                for i in 0..w {
                    let rx = clip3(0, ref_w - 1, ix + i as i32) as usize;
                    let mut sum = 0i32;
                    for k in 0..8 {
                        sum += f[k] * (src[rys[k] + rx] as i32);
                    }
                    dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
                }
            }
        }
        return;
    }

    let fh = &AVS3_LUMA_FILTER_16[dx];
    let fv = &AVS3_LUMA_FILTER_16[dy];
    let tmp_h = h + 7;
    let tmp = &mut tmp_mc[..tmp_h * w];
    let shift1 = bit_depth - 8;
    let offset1 = (1i32 << shift1) >> 1;
    let shift2 = 20 - bit_depth;
    let offset2 = 1i32 << (19 - bit_depth);

    if safe_in_buf {
        let base_x = (ix + margin) as usize;
        let base_y = (iy + margin - 3) as usize;
        for j in 0..tmp_h {
            let row_off = (base_y + j) * src_stride + base_x;
            let trow = j * w;
            for i in 0..w {
                let s = row_off + i - 3;
                let sum = fh[0] * (src[s] as i32)
                    + fh[1] * (src[s + 1] as i32)
                    + fh[2] * (src[s + 2] as i32)
                    + fh[3] * (src[s + 3] as i32)
                    + fh[4] * (src[s + 4] as i32)
                    + fh[5] * (src[s + 5] as i32)
                    + fh[6] * (src[s + 6] as i32)
                    + fh[7] * (src[s + 7] as i32);
                tmp[trow + i] = (sum + offset1) >> shift1;
            }
        }
    } else {
        for j in 0..tmp_h {
            let ry = clip3(0, ref_h - 1, iy + j as i32 - 3) as usize;
            let row_off = origin + ry * src_stride;
            let trow = j * w;
            for i in 0..w {
                let mut sum = 0i32;
                for (k, &fk) in fh.iter().enumerate() {
                    let rx = clip3(0, ref_w - 1, ix + i as i32 + k as i32 - 3) as usize;
                    sum += fk * (src[row_off + rx] as i32);
                }
                tmp[trow + i] = (sum + offset1) >> shift1;
            }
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

/// Section 9.8.2.6.3 (Table 114): 4-tap 1/32-pel chroma interpolation (`mv32` in 1/32-pel chroma units).
#[allow(clippy::too_many_arguments)]
pub fn mc_chroma_32pel(
    ref_pic: &Avs3Pic,
    comp: usize,
    x_luma: usize,
    y_luma: usize,
    w_luma: usize,
    h_luma: usize,
    mv32: [i32; 2],
    bit_depth: i32,
    dst: &mut [Pel],
    dst_stride: usize,
    tmp_mc: &mut [i32],
) {
    let cw = w_luma >> 1;
    let ch = h_luma >> 1;
    let fx = ((x_luma as i32) << 4) + mv32[0];
    let fy = ((y_luma as i32) << 4) + mv32[1];
    let ix = fx >> 5;
    let iy = fy >> 5;
    let dx = (fx & 31) as usize;
    let dy = (fy & 31) as usize;

    let (src, origin, src_stride) = ref_pic.plane_buf(comp);
    let ref_cw = (ref_pic.coded_w >> 1) as i32;
    let ref_ch = (ref_pic.coded_h >> 1) as i32;
    let margin = ref_pic.margin_c as i32;
    let max_pel = (1i32 << bit_depth) - 1;

    if dx == 0 && dy == 0 {
        if ix >= -margin
            && ix + (cw as i32) <= ref_cw + margin
            && iy >= -margin
            && iy + (ch as i32) <= ref_ch + margin
        {
            let base_x = (ix + margin) as usize;
            let base_y = (iy + margin) as usize;
            for j in 0..ch {
                let s0 = (base_y + j) * src_stride + base_x;
                let d0 = j * dst_stride;
                dst[d0..d0 + cw].copy_from_slice(&src[s0..s0 + cw]);
            }
        } else {
            for j in 0..ch {
                let ry = clip3(0, ref_ch - 1, iy + j as i32) as usize;
                let row_off = origin + ry * src_stride;
                let dst_off = j * dst_stride;
                for i in 0..cw {
                    let rx = clip3(0, ref_cw - 1, ix + i as i32) as usize;
                    dst[dst_off + i] = src[row_off + rx];
                }
            }
        }
        return;
    }

    let safe_in_buf = (ix - 1 >= -margin)
        && (ix + (cw as i32) + 1 < ref_cw + margin)
        && (iy - 1 >= -margin)
        && (iy + (ch as i32) + 1 < ref_ch + margin);

    if dy == 0 {
        let f = &AVS3_CHROMA_FILTER_32[dx];
        if safe_in_buf {
            let base_x = (ix + margin) as usize;
            let base_y = (iy + margin) as usize;
            for j in 0..ch {
                let row_off = (base_y + j) * src_stride + base_x;
                let dst_off = j * dst_stride;
                for i in 0..cw {
                    let s = row_off + i - 1;
                    let sum = f[0] * (src[s] as i32)
                        + f[1] * (src[s + 1] as i32)
                        + f[2] * (src[s + 2] as i32)
                        + f[3] * (src[s + 3] as i32);
                    dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
                }
            }
        } else {
            for j in 0..ch {
                let ry = clip3(0, ref_ch - 1, iy + j as i32) as usize;
                let row_off = origin + ry * src_stride;
                let dst_off = j * dst_stride;
                for i in 0..cw {
                    let x0 = clip3(0, ref_cw - 1, ix + i as i32 - 1) as usize;
                    let x1 = clip3(0, ref_cw - 1, ix + i as i32) as usize;
                    let x2 = clip3(0, ref_cw - 1, ix + i as i32 + 1) as usize;
                    let x3 = clip3(0, ref_cw - 1, ix + i as i32 + 2) as usize;
                    let sum = f[0] * (src[row_off + x0] as i32)
                        + f[1] * (src[row_off + x1] as i32)
                        + f[2] * (src[row_off + x2] as i32)
                        + f[3] * (src[row_off + x3] as i32);
                    dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
                }
            }
        }
        return;
    }

    if dx == 0 {
        let f = &AVS3_CHROMA_FILTER_32[dy];
        let s = src_stride;
        if safe_in_buf {
            let base_x = (ix + margin) as usize;
            let base_y = (iy + margin - 1) as usize;
            for j in 0..ch {
                let dst_off = j * dst_stride;
                let r0 = (base_y + j) * s + base_x;
                for i in 0..cw {
                    let p = r0 + i;
                    let sum = f[0] * (src[p] as i32)
                        + f[1] * (src[p + s] as i32)
                        + f[2] * (src[p + 2 * s] as i32)
                        + f[3] * (src[p + 3 * s] as i32);
                    dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
                }
            }
        } else {
            for j in 0..ch {
                let dst_off = j * dst_stride;
                let r0 = origin + (clip3(0, ref_ch - 1, iy + j as i32 - 1) as usize) * s;
                let r1 = origin + (clip3(0, ref_ch - 1, iy + j as i32) as usize) * s;
                let r2 = origin + (clip3(0, ref_ch - 1, iy + j as i32 + 1) as usize) * s;
                let r3 = origin + (clip3(0, ref_ch - 1, iy + j as i32 + 2) as usize) * s;
                for i in 0..cw {
                    let rx = clip3(0, ref_cw - 1, ix + i as i32) as usize;
                    let sum = f[0] * (src[r0 + rx] as i32)
                        + f[1] * (src[r1 + rx] as i32)
                        + f[2] * (src[r2 + rx] as i32)
                        + f[3] * (src[r3 + rx] as i32);
                    dst[dst_off + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
                }
            }
        }
        return;
    }

    let fh = &AVS3_CHROMA_FILTER_32[dx];
    let fv = &AVS3_CHROMA_FILTER_32[dy];
    let tmp_h = ch + 3;
    let tmp = &mut tmp_mc[..tmp_h * cw];
    let shift1 = bit_depth - 8;
    let offset1 = (1i32 << shift1) >> 1;
    let shift2 = 20 - bit_depth;
    let offset2 = 1i32 << (19 - bit_depth);

    if safe_in_buf {
        let base_x = (ix + margin) as usize;
        let base_y = (iy + margin - 1) as usize;
        for j in 0..tmp_h {
            let row_off = (base_y + j) * src_stride + base_x;
            let trow = j * cw;
            for i in 0..cw {
                let s = row_off + i - 1;
                let sum = fh[0] * (src[s] as i32)
                    + fh[1] * (src[s + 1] as i32)
                    + fh[2] * (src[s + 2] as i32)
                    + fh[3] * (src[s + 3] as i32);
                tmp[trow + i] = (sum + offset1) >> shift1;
            }
        }
    } else {
        for j in 0..tmp_h {
            let ry = clip3(0, ref_ch - 1, iy + j as i32 - 1) as usize;
            let row_off = origin + ry * src_stride;
            let trow = j * cw;
            for i in 0..cw {
                let x0 = clip3(0, ref_cw - 1, ix + i as i32 - 1) as usize;
                let x1 = clip3(0, ref_cw - 1, ix + i as i32) as usize;
                let x2 = clip3(0, ref_cw - 1, ix + i as i32 + 1) as usize;
                let x3 = clip3(0, ref_cw - 1, ix + i as i32 + 2) as usize;
                let sum = fh[0] * (src[row_off + x0] as i32)
                    + fh[1] * (src[row_off + x1] as i32)
                    + fh[2] * (src[row_off + x2] as i32)
                    + fh[3] * (src[row_off + x3] as i32);
                tmp[trow + i] = (sum + offset1) >> shift1;
            }
        }
    }

    for j in 0..ch {
        let dst_off = j * dst_stride;
        let tbase = j * cw;
        for i in 0..cw {
            let t = tbase + i;
            let sum = fv[0] * tmp[t]
                + fv[1] * tmp[t + cw]
                + fv[2] * tmp[t + 2 * cw]
                + fv[3] * tmp[t + 3 * cw];
            dst[dst_off + i] = clip3(0, max_pel, (sum + offset2) >> shift2) as Pel;
        }
    }
}

/// Section 9.8.2.1 & 9.8.2.3.2: Affine subblock motion compensation for Y/U/V.
/// `subblock_size` is 4 (`!BI && affine_subblock_size_flag == 0`) or 8 (`BI || flag == 1`).
/// `mv_l0` / `mv_l1` store 1/16-pel MVs row-major `[j * (w/sub) + i]`.
#[allow(clippy::too_many_arguments)]
pub fn mc_affine_block(
    dpb: &Dpb,
    x_e: usize,
    y_e: usize,
    w: usize,
    h: usize,
    inter_dir: InterDir,
    ref_idx: [i8; 2],
    subblock_size: usize,
    mv_l0: &[[i32; 2]],
    mv_l1: &[[i32; 2]],
    bit_depth: i32,
    mut pred_y: Option<(&mut [Pel], usize)>,
    mut pred_u: Option<(&mut [Pel], usize)>,
    mut pred_v: Option<(&mut [Pel], usize)>,
    scratch: &mut MeScratch,
) {
    let sb = if inter_dir == InterDir::Bi {
        8usize
    } else {
        subblock_size
    };
    let sub_w_num = w / sb;
    let sub_h_num = h / sb;

    // Luma subblocks
    if let Some((py, sy_stride)) = pred_y.as_mut() {
        let sb_area = sb * sb;
        for j in 0..sub_h_num {
            for i in 0..sub_w_num {
                let idx = j * sub_w_num + i;
                let sx = x_e + i * sb;
                let sy = y_e + j * sb;
                let dst_off = (j * sb) * *sy_stride + i * sb;
                match inter_dir {
                    InterDir::L0 => {
                        let ref0 = dpb.ref_pic(0, ref_idx[0] as usize).expect("ref0");
                        mc_luma_16pel(
                            ref0,
                            sx,
                            sy,
                            sb,
                            sb,
                            mv_l0[idx],
                            bit_depth,
                            &mut py[dst_off..],
                            *sy_stride,
                            &mut scratch.tmp_mc,
                        );
                    }
                    InterDir::L1 => {
                        let ref1 = dpb.ref_pic(1, ref_idx[1] as usize).expect("ref1");
                        mc_luma_16pel(
                            ref1,
                            sx,
                            sy,
                            sb,
                            sb,
                            mv_l1[idx],
                            bit_depth,
                            &mut py[dst_off..],
                            *sy_stride,
                            &mut scratch.tmp_mc,
                        );
                    }
                    InterDir::Bi => {
                        let ref0 = dpb.ref_pic(0, ref_idx[0] as usize).expect("ref0");
                        let ref1 = dpb.ref_pic(1, ref_idx[1] as usize).expect("ref1");
                        let buf1 = &mut scratch.cand_buf[..sb_area];
                        mc_luma_16pel(
                            ref0,
                            sx,
                            sy,
                            sb,
                            sb,
                            mv_l0[idx],
                            bit_depth,
                            &mut py[dst_off..],
                            *sy_stride,
                            &mut scratch.tmp_mc,
                        );
                        mc_luma_16pel(
                            ref1,
                            sx,
                            sy,
                            sb,
                            sb,
                            mv_l1[idx],
                            bit_depth,
                            buf1,
                            sb,
                            &mut scratch.tmp_mc,
                        );
                        bi_pred_avg(&mut py[dst_off..], *sy_stride, buf1, sb, sb, sb);
                    }
                }
            }
        }
    }

    // Chroma subblocks (Section 9.8.2.1 b): 4x4 chroma when sb=8; 4x4 chroma using averaged 2x2 MVs when sb=4)
    if pred_u.is_none() && pred_v.is_none() {
        return;
    }
    let avg4 = |mvs: &[[i32; 2]], ti: usize, tj: usize| -> [i32; 2] {
        let m00 = mvs[tj * sub_w_num + ti];
        let m10 = mvs[tj * sub_w_num + ti + 1];
        let m01 = mvs[(tj + 1) * sub_w_num + ti];
        let m11 = mvs[(tj + 1) * sub_w_num + ti + 1];
        [
            (m00[0] + m10[0] + m01[0] + m11[0] + 2) >> 2,
            (m00[1] + m10[1] + m01[1] + m11[1] + 2) >> 2,
        ]
    };

    let c_step_sub = if sb == 8 { 1usize } else { 2usize };
    let sw_luma = sb * c_step_sub; // always 8 -> 4x4 chroma
    let sh_luma = sb * c_step_sub;
    let cw_sub = sw_luma >> 1;
    let ch_sub = sh_luma >> 1;
    let c_area = cw_sub * ch_sub;

    for tj in (0..sub_h_num).step_by(c_step_sub) {
        for ti in (0..sub_w_num).step_by(c_step_sub) {
            let sx = x_e + ti * sb;
            let sy = y_e + tj * sb;
            let cx_off = (ti * sb) >> 1;
            let cy_off = (tj * sb) >> 1;
            let (mvc0, mvc1) = if sb == 8 {
                let idx = tj * sub_w_num + ti;
                (
                    if inter_dir != InterDir::L1 { mv_l0[idx] } else { [0, 0] },
                    if inter_dir != InterDir::L0 { mv_l1[idx] } else { [0, 0] },
                )
            } else {
                (
                    if inter_dir != InterDir::L1 {
                        avg4(mv_l0, ti, tj)
                    } else {
                        [0, 0]
                    },
                    if inter_dir != InterDir::L0 {
                        avg4(mv_l1, ti, tj)
                    } else {
                        [0, 0]
                    },
                )
            };

            let mut run_chroma_comp = |comp: usize, pc: &mut [Pel], sc_stride: usize| {
                let dst_off = cy_off * sc_stride + cx_off;
                match inter_dir {
                    InterDir::L0 => {
                        let ref0 = dpb.ref_pic(0, ref_idx[0] as usize).expect("ref0");
                        mc_chroma_32pel(
                            ref0,
                            comp,
                            sx,
                            sy,
                            sw_luma,
                            sh_luma,
                            mvc0,
                            bit_depth,
                            &mut pc[dst_off..],
                            sc_stride,
                            &mut scratch.tmp_mc,
                        );
                    }
                    InterDir::L1 => {
                        let ref1 = dpb.ref_pic(1, ref_idx[1] as usize).expect("ref1");
                        mc_chroma_32pel(
                            ref1,
                            comp,
                            sx,
                            sy,
                            sw_luma,
                            sh_luma,
                            mvc1,
                            bit_depth,
                            &mut pc[dst_off..],
                            sc_stride,
                            &mut scratch.tmp_mc,
                        );
                    }
                    InterDir::Bi => {
                        let ref0 = dpb.ref_pic(0, ref_idx[0] as usize).expect("ref0");
                        let ref1 = dpb.ref_pic(1, ref_idx[1] as usize).expect("ref1");
                        let cbuf1 = &mut scratch.cand_buf[..c_area];
                        mc_chroma_32pel(
                            ref0,
                            comp,
                            sx,
                            sy,
                            sw_luma,
                            sh_luma,
                            mvc0,
                            bit_depth,
                            &mut pc[dst_off..],
                            sc_stride,
                            &mut scratch.tmp_mc,
                        );
                        mc_chroma_32pel(
                            ref1,
                            comp,
                            sx,
                            sy,
                            sw_luma,
                            sh_luma,
                            mvc1,
                            bit_depth,
                            cbuf1,
                            cw_sub,
                            &mut scratch.tmp_mc,
                        );
                        bi_pred_avg(&mut pc[dst_off..], sc_stride, cbuf1, cw_sub, cw_sub, ch_sub);
                    }
                }
            };
            if let Some((pu, su)) = pred_u.as_mut() {
                run_chroma_comp(COMP_U, pu, *su);
            }
            if let Some((pv, sv)) = pred_v.as_mut() {
                run_chroma_comp(COMP_V, pv, *sv);
            }
        }
    }
}

/* =========================================================================
 * Fast Motion Estimation (Diamond Integer + Preset Subpel Refinement)
 * ========================================================================= */

#[inline]
fn estimate_mvd_bits_comp(mvd: i32) -> i32 {
    let a = mvd.abs();
    if a == 0 {
        return 1;
    }
    let mut bits = 2;
    let mut v = (a + 1) as u32;
    while v > 1 {
        v >>= 1;
        bits += 2;
    }
    bits
}

#[inline]
fn mv_rate_cost(mv: Mv, mvp: Mv, lambda_mv: f64) -> u64 {
    let bits = estimate_mvd_bits_comp(mv.x as i32 - mvp.x as i32)
        + estimate_mvd_bits_comp(mv.y as i32 - mvp.y as i32);
    (lambda_mv * (bits as f64) + 0.5) as u64
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sad_int_pel(
    orig_pic: &Avs3Pic,
    ref_pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mvx_int: i32,
    mvy_int: i32,
) -> u64 {
    let orig = &orig_pic.y_buf;
    let o_orig = orig_pic.y_origin;
    let o_stride = orig_pic.stride_y;
    let rbuf = &ref_pic.y_buf;
    let r_orig = ref_pic.y_origin;
    let r_stride = ref_pic.stride_y;
    let ref_w = ref_pic.coded_w as i32;
    let ref_h = ref_pic.coded_h as i32;
    let margin = ref_pic.margin_y as i32;
    let rx0 = x as i32 + mvx_int;
    let ry0 = y as i32 + mvy_int;

    if rx0 >= -margin
        && rx0 + w as i32 <= ref_w + margin
        && ry0 >= -margin
        && ry0 + h as i32 <= ref_h + margin
    {
        let o_base = o_orig + y * o_stride + x;
        let r_base = ((ry0 + margin) as usize) * r_stride + ((rx0 + margin) as usize);
        if orig_pic.has_y_u8() && ref_pic.has_y_u8() {
            return sad_u8(
                &orig_pic.y_buf_u8[o_base..],
                o_stride,
                &ref_pic.y_buf_u8[r_base..],
                r_stride,
                w,
                h,
            ) as u64;
        }
        return sad_u16(&orig[o_base..], o_stride, &rbuf[r_base..], r_stride, w, h) as u64;
    }

    let mut sad = 0u64;
    for j in 0..h {
        let orow = &orig[o_orig + (y + j) * o_stride + x..o_orig + (y + j) * o_stride + x + w];
        let ry = clip3(0, ref_h - 1, ry0 + j as i32) as usize;
        let rbase = r_orig + ry * r_stride;
        for i in 0..w {
            let rx = clip3(0, ref_w - 1, rx0 + i as i32) as usize;
            sad += (orow[i] as i32 - rbuf[rbase + rx] as i32).unsigned_abs() as u64;
        }
    }
    sad
}

#[inline]
fn sad_block_pic_buf(
    orig_pic: &Avs3Pic,
    x: usize,
    y: usize,
    pred: &[Pel],
    w: usize,
    h: usize,
) -> u64 {
    let o_base = orig_pic.y_origin + y * orig_pic.stride_y + x;
    sad_u16(&orig_pic.y_buf[o_base..], orig_pic.stride_y, pred, w, w, h) as u64
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sad_int_pel_coarse4(
    orig_pic: &Avs3Pic,
    ref_pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mvx_int: i32,
    mvy_int: i32,
) -> u64 {
    let h4 = h >> 2;
    let o_stride = orig_pic.stride_y;
    let r_stride = ref_pic.stride_y;
    let ref_w = ref_pic.coded_w as i32;
    let ref_h = ref_pic.coded_h as i32;
    let margin = ref_pic.margin_y as i32;
    let rx0 = x as i32 + mvx_int;
    let ry0 = y as i32 + mvy_int;

    if rx0 >= -margin
        && rx0 + w as i32 <= ref_w + margin
        && ry0 >= -margin
        && ry0 + h as i32 <= ref_h + margin
    {
        let o_base = orig_pic.y_origin + y * o_stride + x;
        let r_base = ((ry0 + margin) as usize) * r_stride + ((rx0 + margin) as usize);
        let s = if orig_pic.has_y_u8() && ref_pic.has_y_u8() {
            sad_u8(
                &orig_pic.y_buf_u8[o_base..],
                o_stride * 4,
                &ref_pic.y_buf_u8[r_base..],
                r_stride * 4,
                w,
                h4,
            ) as u64
        } else {
            sad_u16(
                &orig_pic.y_buf[o_base..],
                o_stride * 4,
                &ref_pic.y_buf[r_base..],
                r_stride * 4,
                w,
                h4,
            ) as u64
        };
        return s << 2;
    }

    let orig = &orig_pic.y_buf;
    let rbuf = &ref_pic.y_buf;
    let mut sad = 0u64;
    for j in 0..h4 {
        let jj = j << 2;
        let orow = &orig[orig_pic.y_origin + (y + jj) * o_stride + x
            ..orig_pic.y_origin + (y + jj) * o_stride + x + w];
        let ry = clip3(0, ref_h - 1, ry0 + jj as i32) as usize;
        let rbase = ref_pic.y_origin + ry * r_stride;
        for i in 0..w {
            let rx = clip3(0, ref_w - 1, rx0 + i as i32) as usize;
            sad += (orow[i] as i32 - rbuf[rbase + rx] as i32).unsigned_abs() as u64;
        }
    }
    sad << 2
}

/// Fast uni-directional motion search returning `(best_mv, best_cost)` with
/// zero heap allocation, preset-controlled subpel depth, optional hierarchical
/// coarse grid seeding (`Fast..Placebo`), and optional PIR `max_ref_x`.
#[allow(clippy::too_many_arguments)]
pub fn me_search_uni_fast(
    orig_pic: &Avs3Pic,
    ref_pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mvp: Mv,
    start_cands: &[Mv],
    bit_depth: i32,
    lambda_mv: f64,
    search_range: i32,
    me_subpel: MeSubpel,
    hierarchical_me: bool,
    max_ref_x: Option<i32>,
    scratch: &mut MeScratch,
) -> (Mv, u64) {
    let xi = x as i32;
    let yi = y as i32;
    let min_ix = (-xi - 16).max((mvp.x as i32 >> 2) - search_range);
    let mut max_ix = (ref_pic.coded_w as i32 - xi + 16).min((mvp.x as i32 >> 2) + search_range);
    if let Some(lim) = max_ref_x {
        max_ix = max_ix.min(lim - xi - w as i32);
    }
    let max_ix = max_ix.max(min_ix);
    let min_iy = (-yi - 16).max((mvp.y as i32 >> 2) - search_range);
    let max_iy = (ref_pic.coded_h as i32 - yi + 16).min((mvp.y as i32 >> 2) + search_range);

    let mvp_ix = ((mvp.x as i32) + if mvp.x >= 0 { 2 } else { -2 }) / 4;
    let mvp_iy = ((mvp.y as i32) + if mvp.y >= 0 { 2 } else { -2 }) / 4;
    let mut best_ix = clip3(min_ix, max_ix, mvp_ix);
    let mut best_iy = clip3(min_iy, max_iy, mvp_iy);
    let mut best_mv = Mv::new((best_ix << 2) as i16, (best_iy << 2) as i16);
    let mut best_cost = sad_int_pel(orig_pic, ref_pic, x, y, w, h, best_ix, best_iy)
        + mv_rate_cost(best_mv, mvp, lambda_mv);

    /* Zero MV start (skip if identical to MVP integer start) */
    let zx = clip3(min_ix, max_ix, 0);
    let zy = clip3(min_iy, max_iy, 0);
    if zx != best_ix || zy != best_iy {
        let zmv = Mv::new((zx << 2) as i16, (zy << 2) as i16);
        let c =
            sad_int_pel(orig_pic, ref_pic, x, y, w, h, zx, zy) + mv_rate_cost(zmv, mvp, lambda_mv);
        if c < best_cost {
            best_cost = c;
            best_ix = zx;
            best_iy = zy;
        }
    }

    /* Additional caller-provided start candidates (deduplicated) */
    let mut tested = [(best_ix, best_iy); 14];
    let mut n_tested = 1usize;
    if zx != best_ix || zy != best_iy {
        tested[1] = (zx, zy);
        n_tested = 2;
    }
    for &sc in start_cands {
        let cx = clip3(min_ix, max_ix, (sc.x as i32) >> 2);
        let cy = clip3(min_iy, max_iy, (sc.y as i32) >> 2);
        if tested[..n_tested].iter().any(|&(tx, ty)| tx == cx && ty == cy) {
            continue;
        }
        if n_tested < tested.len() {
            tested[n_tested] = (cx, cy);
            n_tested += 1;
        }
        let cmv = Mv::new((cx << 2) as i16, (cy << 2) as i16);
        let c =
            sad_int_pel(orig_pic, ref_pic, x, y, w, h, cx, cy) + mv_rate_cost(cmv, mvp, lambda_mv);
        if c < best_cost {
            best_cost = c;
            best_ix = cx;
            best_iy = cy;
        }
    }

    /* Hierarchical 4x-decimated wide coarse grid seed (Fast..Placebo, >=16x16 blocks)
     * Catches large fast-motion jumps while strictly respecting [min_ix..=max_ix] (incl. PIR)
     * and remaining 0-byte identical between SIMD and scalar. */
    if hierarchical_me && w >= 16 && h >= 16 && search_range >= 24 {
        let c_step = (search_range / 3).clamp(8, 24);
        let center_x = best_ix;
        let center_y = best_iy;
        let mut coarse_best_x = center_x;
        let mut coarse_best_y = center_y;
        let mut coarse_best_cost = sad_int_pel_coarse4(
            orig_pic,
            ref_pic,
            x,
            y,
            w,
            h,
            center_x,
            center_y,
        ) + mv_rate_cost(
            Mv::new((center_x << 2) as i16, (center_y << 2) as i16),
            mvp,
            lambda_mv,
        );
        for gy in -2i32..=2i32 {
            let cy = center_y + gy * c_step;
            if cy < min_iy || cy > max_iy {
                continue;
            }
            for gx in -2i32..=2i32 {
                if gx == 0 && gy == 0 {
                    continue;
                }
                let cx = center_x + gx * c_step;
                if cx < min_ix || cx > max_ix {
                    continue;
                }
                let cmv = Mv::new((cx << 2) as i16, (cy << 2) as i16);
                let c = sad_int_pel_coarse4(orig_pic, ref_pic, x, y, w, h, cx, cy)
                    + mv_rate_cost(cmv, mvp, lambda_mv);
                if c < coarse_best_cost {
                    coarse_best_cost = c;
                    coarse_best_x = cx;
                    coarse_best_y = cy;
                }
            }
        }
        if coarse_best_x != best_ix || coarse_best_y != best_iy {
            let cmv = Mv::new((coarse_best_x << 2) as i16, (coarse_best_y << 2) as i16);
            let full_c = sad_int_pel(orig_pic, ref_pic, x, y, w, h, coarse_best_x, coarse_best_y)
                + mv_rate_cost(cmv, mvp, lambda_mv);
            if full_c < best_cost {
                best_cost = full_c;
                best_ix = coarse_best_x;
                best_iy = coarse_best_y;
            }
        }
    }

    /* Multi-scale diamond integer search scaled by preset search_range */
    const STEPS_SMALL: [i32; 3] = [4, 2, 1];
    const STEPS_MED: [i32; 4] = [8, 4, 2, 1];
    const STEPS_LARGE: [i32; 5] = [16, 8, 4, 2, 1];
    let (steps, max_iters): (&[i32], usize) = if search_range <= 16 {
        (&STEPS_SMALL, 4)
    } else if search_range <= 32 {
        (&STEPS_MED, 6)
    } else {
        (&STEPS_LARGE, 8)
    };
    const D_DX: [i32; 4] = [-1, 1, 0, 0];
    const D_DY: [i32; 4] = [0, 0, -1, 1];

    for &step in steps {
        if step > search_range {
            continue;
        }
        let mut improved = true;
        let mut iters = 0usize;
        while improved && iters < max_iters {
            improved = false;
            iters += 1;
            let cur_x = best_ix;
            let cur_y = best_iy;
            for d in 0..4 {
                let nx = cur_x + D_DX[d] * step;
                let ny = cur_y + D_DY[d] * step;
                if nx < min_ix || nx > max_ix || ny < min_iy || ny > max_iy {
                    continue;
                }
                let nmv = Mv::new((nx << 2) as i16, (ny << 2) as i16);
                let c = sad_int_pel(orig_pic, ref_pic, x, y, w, h, nx, ny)
                    + mv_rate_cost(nmv, mvp, lambda_mv);
                if c < best_cost {
                    best_cost = c;
                    best_ix = nx;
                    best_iy = ny;
                    improved = true;
                }
            }
        }
    }

    best_mv = Mv::new((best_ix << 2) as i16, (best_iy << 2) as i16);
    if me_subpel == MeSubpel::None {
        return (best_mv, best_cost);
    }

    /* Subpel refinement (zero-alloc via MeScratch) */
    let area = w * h;
    if ((mvp.x & 3) != 0 || (mvp.y & 3) != 0) && mv_respects_max_ref_x(x, w, mvp, max_ref_x) {
        mc_luma_uni_with_tmp(
            ref_pic,
            x,
            y,
            w,
            h,
            mvp,
            bit_depth,
            &mut scratch.pred_buf[..area],
            w,
            &mut scratch.tmp_mc,
        );
        let c = sad_block_pic_buf(orig_pic, x, y, &scratch.pred_buf[..area], w, h)
            + mv_rate_cost(mvp, mvp, lambda_mv);
        if c < best_cost {
            best_cost = c;
            best_mv = mvp;
        }
    }

    const SUB4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    const SUB8: [(i32, i32); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];

    let (scales, offsets): (&[i32], &[(i32, i32)]) = match me_subpel {
        MeSubpel::None => (&[], &[]),
        MeSubpel::Half4 => (&[2i32], &SUB4),
        MeSubpel::Qpel4 => (&[2i32, 1i32], &SUB4),
        MeSubpel::Qpel8 => (&[2i32, 1i32], &SUB8),
    };

    for &scale in scales {
        let center = best_mv;
        for &(ox, oy) in offsets {
            let nx = center.x as i32 + ox * scale;
            let ny = center.y as i32 + oy * scale;
            if !(-32768..=32767).contains(&nx) || !(-32768..=32767).contains(&ny) {
                continue;
            }
            let cand = Mv::new(nx as i16, ny as i16);
            if !mv_respects_max_ref_x(x, w, cand, max_ref_x) {
                continue;
            }
            mc_luma_uni_with_tmp(
                ref_pic,
                x,
                y,
                w,
                h,
                cand,
                bit_depth,
                &mut scratch.pred_buf[..area],
                w,
                &mut scratch.tmp_mc,
            );
            let c = sad_block_pic_buf(orig_pic, x, y, &scratch.pred_buf[..area], w, h)
                + mv_rate_cost(cand, mvp, lambda_mv);
            if c < best_cost {
                best_cost = c;
                best_mv = cand;
            }
        }
    }

    (best_mv, best_cost)
}

/// Convenience wrapper matching legacy signature.
#[allow(clippy::too_many_arguments)]
pub fn me_search_uni(
    orig_pic: &Avs3Pic,
    ref_pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mvp: Mv,
    start_cands: &[Mv],
    bit_depth: i32,
    lambda_mv: f64,
    search_range: i32,
) -> (Mv, u64) {
    let mut scratch = MeScratch::new();
    me_search_uni_fast(
        orig_pic,
        ref_pic,
        x,
        y,
        w,
        h,
        mvp,
        start_cands,
        bit_depth,
        lambda_mv,
        search_range,
        MeSubpel::Qpel8,
        false,
        None,
        &mut scratch,
    )
}

#[inline]
fn bi_pred_sad_scratch(
    orig_pic: &Avs3Pic,
    x: usize,
    y: usize,
    p0: &[Pel],
    p1: &[Pel],
    w: usize,
    h: usize,
    bi_tmp: &mut [Pel],
) -> u64 {
    let area = w * h;
    bi_tmp[..area].copy_from_slice(&p0[..area]);
    bi_pred_avg(&mut bi_tmp[..area], w, &p1[..area], w, w, h);
    sad_block_pic_buf(orig_pic, x, y, &bi_tmp[..area], w, h)
}

/// Zero-allocation bi-prediction alternating half-pel / quarter-pel refinement.
#[allow(clippy::too_many_arguments)]
pub fn me_refine_bi_fast(
    orig_pic: &Avs3Pic,
    ref0: &Avs3Pic,
    ref1: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mvp0: Mv,
    mvp1: Mv,
    mv0_io: &mut Mv,
    mv1_io: &mut Mv,
    bit_depth: i32,
    lambda_mv: f64,
    iters: usize,
    max_ref_x: Option<i32>,
    scratch: &mut MeScratch,
) -> u64 {
    if iters == 0 {
        return 0;
    }

    let area = w * h;
    let mut mv0 = *mv0_io;
    let mut mv1 = *mv1_io;

    mc_luma_uni_with_tmp(
        ref0,
        x,
        y,
        w,
        h,
        mv0,
        bit_depth,
        &mut scratch.pred0[..area],
        w,
        &mut scratch.tmp_mc,
    );
    mc_luma_uni_with_tmp(
        ref1,
        x,
        y,
        w,
        h,
        mv1,
        bit_depth,
        &mut scratch.pred1[..area],
        w,
        &mut scratch.tmp_mc,
    );

    let mut best_cost = bi_pred_sad_scratch(
        orig_pic,
        x,
        y,
        &scratch.pred0[..area],
        &scratch.pred1[..area],
        w,
        h,
        &mut scratch.bi_tmp[..area],
    ) + mv_rate_cost(mv0, mvp0, lambda_mv)
        + mv_rate_cost(mv1, mvp1, lambda_mv);

    const OFFS: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

    for _ in 0..iters {
        let mut any_improved = false;
        for scale in [2i32, 1i32] {
            let c0 = mv0;
            for &(ox, oy) in &OFFS {
                let nx = c0.x as i32 + ox * scale;
                let ny = c0.y as i32 + oy * scale;
                if !(-32768..=32767).contains(&nx) || !(-32768..=32767).contains(&ny) {
                    continue;
                }
                let nmv = Mv::new(nx as i16, ny as i16);
                if !mv_respects_max_ref_x(x, w, nmv, max_ref_x) {
                    continue;
                }
                mc_luma_uni_with_tmp(
                    ref0,
                    x,
                    y,
                    w,
                    h,
                    nmv,
                    bit_depth,
                    &mut scratch.cand_buf[..area],
                    w,
                    &mut scratch.tmp_mc,
                );
                let cost = bi_pred_sad_scratch(
                    orig_pic,
                    x,
                    y,
                    &scratch.cand_buf[..area],
                    &scratch.pred1[..area],
                    w,
                    h,
                    &mut scratch.bi_tmp[..area],
                ) + mv_rate_cost(nmv, mvp0, lambda_mv)
                    + mv_rate_cost(mv1, mvp1, lambda_mv);
                if cost < best_cost {
                    best_cost = cost;
                    mv0 = nmv;
                    scratch.pred0[..area].copy_from_slice(&scratch.cand_buf[..area]);
                    any_improved = true;
                }
            }

            let c1 = mv1;
            for &(ox, oy) in &OFFS {
                let nx = c1.x as i32 + ox * scale;
                let ny = c1.y as i32 + oy * scale;
                if !(-32768..=32767).contains(&nx) || !(-32768..=32767).contains(&ny) {
                    continue;
                }
                let nmv = Mv::new(nx as i16, ny as i16);
                if !mv_respects_max_ref_x(x, w, nmv, max_ref_x) {
                    continue;
                }
                mc_luma_uni_with_tmp(
                    ref1,
                    x,
                    y,
                    w,
                    h,
                    nmv,
                    bit_depth,
                    &mut scratch.cand_buf[..area],
                    w,
                    &mut scratch.tmp_mc,
                );
                let cost = bi_pred_sad_scratch(
                    orig_pic,
                    x,
                    y,
                    &scratch.pred0[..area],
                    &scratch.cand_buf[..area],
                    w,
                    h,
                    &mut scratch.bi_tmp[..area],
                ) + mv_rate_cost(mv0, mvp0, lambda_mv)
                    + mv_rate_cost(nmv, mvp1, lambda_mv);
                if cost < best_cost {
                    best_cost = cost;
                    mv1 = nmv;
                    scratch.pred1[..area].copy_from_slice(&scratch.cand_buf[..area]);
                    any_improved = true;
                }
            }
        }
        if !any_improved {
            break;
        }
    }

    *mv0_io = mv0;
    *mv1_io = mv1;
    best_cost
}

#[allow(clippy::too_many_arguments)]
pub fn me_refine_bi(
    orig_pic: &Avs3Pic,
    ref0: &Avs3Pic,
    ref1: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mvp0: Mv,
    mvp1: Mv,
    mv0_io: &mut Mv,
    mv1_io: &mut Mv,
    bit_depth: i32,
    lambda_mv: f64,
) -> u64 {
    let mut scratch = MeScratch::new();
    me_refine_bi_fast(
        orig_pic,
        ref0,
        ref1,
        x,
        y,
        w,
        h,
        mvp0,
        mvp1,
        mv0_io,
        mv1_io,
        bit_depth,
        lambda_mv,
        1,
        None,
        &mut scratch,
    )
}

/// Zero-allocation joint Symmetric MVD (SMVD) bi-prediction search for B-frames
/// (`ref_idx = [0, 0]`, `mvd1 = Clip3(-32768, 32767, -mvd0)` under active `amvr_idx`).
/// Returns `Some((mv0, mv1, best_cost))` if at least one PIR-legal symmetric pair exists.
#[allow(clippy::too_many_arguments)]
pub fn me_search_smvd_fast(
    orig_pic: &Avs3Pic,
    ref0: &Avs3Pic,
    ref1: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mvp0: Mv,
    mvp1: Mv,
    amvr_idx: u8,
    seed_mvds: &[(i32, i32)],
    bit_depth: i32,
    lambda_mv: f64,
    refine_iters: usize,
    max_ref_x: Option<i32>,
    scratch: &mut MeScratch,
) -> Option<(Mv, Mv, u64)> {
    let area = w * h;
    let amvr = amvr_idx.min(4);

    let eval_q = |qx: i32, qy: i32, sc: &mut MeScratch| -> Option<(Mv, Mv, u64)> {
        let dx0 = clip3(-32768, 32767, qx);
        let dy0 = clip3(-32768, 32767, qy);
        let dx1 = clip3(-32768, 32767, -dx0);
        let dy1 = clip3(-32768, 32767, -dy0);
        let mv0 = Mv::new(
            clip3(-32768, 32767, mvp0.x as i32 + (dx0 << amvr)) as i16,
            clip3(-32768, 32767, mvp0.y as i32 + (dy0 << amvr)) as i16,
        );
        let mv1 = Mv::new(
            clip3(-32768, 32767, mvp1.x as i32 + (dx1 << amvr)) as i16,
            clip3(-32768, 32767, mvp1.y as i32 + (dy1 << amvr)) as i16,
        );
        if !mv_respects_max_ref_x(x, w, mv0, max_ref_x)
            || !mv_respects_max_ref_x(x, w, mv1, max_ref_x)
        {
            return None;
        }
        mc_luma_uni_with_tmp(
            ref0,
            x,
            y,
            w,
            h,
            mv0,
            bit_depth,
            &mut sc.pred0[..area],
            w,
            &mut sc.tmp_mc,
        );
        mc_luma_uni_with_tmp(
            ref1,
            x,
            y,
            w,
            h,
            mv1,
            bit_depth,
            &mut sc.pred1[..area],
            w,
            &mut sc.tmp_mc,
        );
        let sad = bi_pred_sad_scratch(
            orig_pic,
            x,
            y,
            &sc.pred0[..area],
            &sc.pred1[..area],
            w,
            h,
            &mut sc.bi_tmp[..area],
        );
        let bits = estimate_mvd_bits_comp(dx0) + estimate_mvd_bits_comp(dy0);
        let rate = (lambda_mv * (bits as f64) + 0.5) as u64;
        Some((mv0, mv1, sad + rate))
    };

    let mut tested = [(0i32, 0i32); 12];
    let mut n_tested = 0usize;
    let mut best: Option<(i32, i32, Mv, Mv, u64)> = None;

    let mut try_seed = |qx: i32, qy: i32| {
        let qx = clip3(-32768, 32767, qx);
        let qy = clip3(-32768, 32767, qy);
        if tested[..n_tested].iter().any(|&(tx, ty)| tx == qx && ty == qy) {
            return;
        }
        if n_tested < tested.len() {
            tested[n_tested] = (qx, qy);
            n_tested += 1;
        }
        if let Some((mv0, mv1, cost)) = eval_q(qx, qy, scratch) {
            if best.is_none_or(|b| cost < b.4) {
                best = Some((qx, qy, mv0, mv1, cost));
            }
        }
    };

    try_seed(0, 0);
    for &(sx, sy) in seed_mvds {
        try_seed(sx, sy);
    }

    let (mut best_qx, mut best_qy, mut best_mv0, mut best_mv1, mut best_cost) = best?;

    if refine_iters > 0 {
        const STEPS_0_FULL: [i32; 3] = [4, 2, 1];
        const STEPS_0_FAST: [i32; 2] = [2, 1];
        const STEPS_1: [i32; 2] = [2, 1];
        const STEPS_COARSE: [i32; 1] = [1];
        const D4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

        let steps: &[i32] = if amvr == 0 {
            if refine_iters >= 2 {
                &STEPS_0_FULL
            } else {
                &STEPS_0_FAST
            }
        } else if amvr == 1 {
            &STEPS_1
        } else {
            &STEPS_COARSE
        };

        for &st in steps {
            let mut it = 0usize;
            while it < refine_iters.min(3) {
                it += 1;
                let cx = best_qx;
                let cy = best_qy;
                let mut improved = false;
                for &(ox, oy) in &D4 {
                    let nx = cx + ox * st;
                    let ny = cy + oy * st;
                    if let Some((mv0, mv1, cost)) = eval_q(nx, ny, scratch) {
                        if cost < best_cost {
                            best_qx = nx;
                            best_qy = ny;
                            best_mv0 = mv0;
                            best_mv1 = mv1;
                            best_cost = cost;
                            improved = true;
                        }
                    }
                }
                if !improved {
                    break;
                }
            }
        }
    }

    Some((best_mv0, best_mv1, best_cost))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::set_simd_enabled;
    use crate::yuv_io::pic_pad_border;

    #[test]
    fn test_mc_constant_8bit_and_10bit() {
        for &bd in &[8i32, 10i32] {
            let mut ref_pic = Avs3Pic::new(64, 64, 128, bd, false);
            let val: Pel = if bd == 10 { 701 } else { 173 };
            let coded_w = ref_pic.coded_w;
            for y in 0..ref_pic.coded_h {
                let row = &mut ref_pic.y_row_mut(y as isize)[..coded_w];
                row.fill(val);
            }
            for y in 0..(ref_pic.coded_h >> 1) {
                let cw = ref_pic.coded_w >> 1;
                ref_pic.u_row_mut(y as isize)[..cw].fill(val);
                ref_pic.v_row_mut(y as isize)[..cw].fill(val - 50);
            }
            pic_pad_border(&mut ref_pic);

            let mut dst = [0 as Pel; 16 * 16];
            for fy in 0..4 {
                for fx in 0..4 {
                    let mv = Mv::new(fx - 80, fy - 80);
                    mc_luma_uni(&ref_pic, 0, 0, 16, 16, mv, bd, &mut dst, 16);
                    assert!(dst.iter().all(|&p| p == val));
                }
            }
            let mut cdst = [0 as Pel; 8 * 8];
            for dy in 0..8 {
                for dx in 0..8 {
                    let mv = Mv::new(dx + 300, dy - 200);
                    mc_chroma_uni(&ref_pic, COMP_U, 0, 0, 16, 16, mv, bd, &mut cdst, 8);
                    assert!(cdst.iter().all(|&p| p == val));
                    mc_chroma_uni(&ref_pic, COMP_V, 0, 0, 16, 16, mv, bd, &mut cdst, 8);
                    assert!(cdst.iter().all(|&p| p == val - 50));
                }
            }
        }
    }

    #[test]
    fn test_mc_simd_vs_scalar_exact() {
        let mut ref_pic = Avs3Pic::new(128, 128, 128, 10, false);
        for y in 0..128 {
            let row = ref_pic.y_row_mut(y as isize);
            for x in 0..128 {
                row[x] = (((x * 13 + y * 29) ^ (x * y)) & 1023) as Pel;
            }
        }
        pic_pad_border(&mut ref_pic);

        let mut d_simd = vec![0 as Pel; 32 * 32];
        let mut d_scal = vec![0 as Pel; 32 * 32];
        let mut scratch = MeScratch::new();

        for fy in 0..4 {
            for fx in 0..4 {
                let mv = Mv::new(12 + fx, -8 + fy);
                set_simd_enabled(true);
                mc_luma_uni_with_tmp(
                    &ref_pic,
                    16,
                    16,
                    32,
                    32,
                    mv,
                    10,
                    &mut d_simd,
                    32,
                    &mut scratch.tmp_mc,
                );
                set_simd_enabled(false);
                mc_luma_uni_with_tmp(
                    &ref_pic,
                    16,
                    16,
                    32,
                    32,
                    mv,
                    10,
                    &mut d_scal,
                    32,
                    &mut scratch.tmp_mc,
                );
                assert_eq!(d_simd, d_scal, "MC SIMD vs scalar mismatch fx={fx} fy={fy}");
            }
        }
        set_simd_enabled(true);
    }

    #[test]
    fn test_mc_chroma_and_hier_me_simd_exact() {
        let mut orig = Avs3Pic::new(128, 128, 128, 8, false);
        let mut ref_pic = Avs3Pic::new(128, 128, 128, 8, false);
        let sample_fn = |x: usize, y: usize| -> Pel {
            let dx = x as i32 - 52;
            let dy = y as i32 - 44;
            let blob = (220 - ((dx * dx + dy * dy) >> 4)).max(16);
            clip3(0, 255, blob + ((x as i32 + y as i32 * 2) >> 2)) as Pel
        };
        for y in 0..128 {
            let orow = orig.y_row_mut(y as isize);
            let rrow = ref_pic.y_row_mut(y as isize);
            for x in 0..128 {
                rrow[x] = sample_fn(x, y);
                orow[x] = sample_fn((x + 20).min(127), (y + 12).min(127));
            }
        }
        for y in 0..64 {
            let ur = ref_pic.u_row_mut(y as isize);
            for x in 0..64 {
                ur[x] = (((x * 19 + y * 23) ^ (x + y)) & 255) as Pel;
            }
        }
        pic_pad_border(&mut ref_pic);
        orig.sync_y_u8();
        ref_pic.sync_y_u8();

        let mut c_simd = vec![0 as Pel; 16 * 16];
        let mut c_scal = vec![0 as Pel; 16 * 16];
        let mut scratch = MeScratch::new();
        for dy in 0..8 {
            for dx in 0..8 {
                let mv = Mv::new(8 + dx, -8 + dy);
                set_simd_enabled(true);
                mc_chroma_uni_with_tmp(
                    &ref_pic, COMP_U, 16, 16, 32, 32, mv, 8, &mut c_simd, 16, &mut scratch.tmp_mc,
                );
                set_simd_enabled(false);
                mc_chroma_uni_with_tmp(
                    &ref_pic, COMP_U, 16, 16, 32, 32, mv, 8, &mut c_scal, 16, &mut scratch.tmp_mc,
                );
                assert_eq!(c_simd, c_scal, "Chroma MC SIMD vs scalar mismatch dx={dx} dy={dy}");
            }
        }

        /* Hierarchical coarse ME + sad_u8: finds (20, 12) shift & is SIMD-vs-scalar exact */
        set_simd_enabled(true);
        let (mv_s1, c_s1) = me_search_uni_fast(
            &orig, &ref_pic, 16, 16, 32, 32, Mv::ZERO, &[], 8, 1.0, 48, MeSubpel::Qpel4, true,
            None, &mut scratch,
        );
        set_simd_enabled(false);
        let (mv_s0, c_s0) = me_search_uni_fast(
            &orig, &ref_pic, 16, 16, 32, 32, Mv::ZERO, &[], 8, 1.0, 48, MeSubpel::Qpel4, true,
            None, &mut scratch,
        );
        set_simd_enabled(true);
        assert_eq!(mv_s1, mv_s0);
        assert_eq!(c_s1, c_s0);
        assert_eq!(mv_s1, Mv::new(20 * 4, 12 * 4));
    }

    #[test]
    fn test_awp_weights_and_blend() {
        for &(w, h) in &[(8usize, 8usize), (16, 32), (64, 64)] {
            for &pic_type in &[PicType::B, PicType::P] {
                for &refine in &[0u8, 1u8] {
                    for idx in 0u8..56 {
                        let (wy, wuv) = awp_derive_weights(idx, w, h, pic_type, refine);
                        assert_eq!(wy.len(), w * h);
                        assert_eq!(wuv.len(), (w >> 1) * (h >> 1));
                        assert!(wy.iter().all(|&v| v <= 8));
                        assert!(wuv.iter().all(|&v| v <= 8));
                    }
                }
            }
        }

        // Verify chroma P vs B sampling and blending formula
        let (wy_b, wuv_b) = awp_derive_weights(24, 16, 16, PicType::B, 0);
        for cy in 0..8 {
            for cx in 0..8 {
                assert_eq!(wuv_b[cy * 8 + cx], wy_b[(cy * 2) * 16 + (cx * 2)]);
            }
        }
        let (wy_p, wuv_p) = awp_derive_weights(25, 16, 16, PicType::P, 0);
        for cy in 0..8 {
            for cx in 0..8 {
                assert_eq!(wuv_p[cy * 8 + cx], wy_p[((cy >> 2) << 3) * 16 + ((cx >> 2) << 3)]);
            }
        }
        // P-picture uses Table 99 threshold (`tP >= fP_t99`, i.e., refine=1 fP with shift=3):
        // 8x8 AwpIndex=32 (step=+1, area=0, angle=0): fP=17 -> at (x=4, y=4), bx=12,by=12,tP=24 -> w=8;
        // at (x=0, y=4), bx=4,by=12,tP=16 < 17 -> w=0!
        let (wy_p8, _) = awp_derive_weights(32, 8, 8, PicType::P, 0);
        assert_eq!(wy_p8[4 * 8], 0);
        assert_eq!(wy_p8[4 * 8 + 4], 8);

        let p0 = vec![100 as Pel; 16 * 16];
        let p1 = vec![200 as Pel; 16 * 16];
        let mut dst = vec![0 as Pel; 16 * 16];
        awp_blend_luma(&p0, 16, &p1, 16, &mut dst, 16, &wy_b, 16, 16);
        for i in 0..256 {
            let wt = i32::from(wy_b[i]);
            assert_eq!(i32::from(dst[i]), (100 * wt + 200 * (8 - wt) + 4) >> 3);
        }
    }

    #[test]
    fn test_affine_mc_16pel_32pel_and_subblocks() {
        for &bd in &[8i32, 10i32] {
            let max_pel = (1i32 << bd) - 1;
            let shift = bd - 8;
            let mut ref_pic = Avs3Pic::new(96, 96, 64, bd, false);
            for y in 0..96 {
                let row = ref_pic.y_row_mut(y as isize);
                for x in 0..96 {
                    row[x] = ((((x * 7 + y * 11 + 17) & 255) as i32) << shift).min(max_pel) as Pel;
                }
            }
            for cy in 0..48 {
                let ur = ref_pic.u_row_mut(cy as isize);
                for cx in 0..48 {
                    ur[cx] =
                        ((((cx * 13 + cy * 5 + 31) & 255) as i32) << shift).min(max_pel) as Pel;
                }
                let vr = ref_pic.v_row_mut(cy as isize);
                for cx in 0..48 {
                    vr[cx] =
                        ((((cx * 9 + cy * 17 + 71) & 255) as i32) << shift).min(max_pel) as Pel;
                }
            }
            pic_pad_border(&mut ref_pic);

            let mut scratch = MeScratch::new();
            let mut out16 = vec![0 as Pel; 16 * 16];
            let mut out4 = vec![0 as Pel; 16 * 16];
            // Exact match between 1/16-pel and 1/4-pel at integer (0) and half-pel (2*4=8) multiples
            for &qpel in &[0i16, 2, -4, 6] {
                let mv4 = Mv::new(qpel, qpel);
                let mv16 = [i32::from(qpel) * 4, i32::from(qpel) * 4];
                mc_luma_uni_with_tmp(
                    &ref_pic, 16, 16, 16, 16, mv4, bd, &mut out4, 16, &mut scratch.tmp_mc,
                );
                mc_luma_16pel(
                    &ref_pic, 16, 16, 16, 16, mv16, bd, &mut out16, 16, &mut scratch.tmp_mc,
                );
                assert_eq!(out16, out4, "1/16 vs 1/4 luma mismatch bd={bd} qpel={qpel}");
            }

            // Exact match between 1/32-pel and 1/8-pel chroma at 0 and half-pel (4*4=16) multiples
            let mut c32 = vec![0 as Pel; 8 * 8];
            let mut c8 = vec![0 as Pel; 8 * 8];
            for &epel in &[0i16, 4, -8, 12] {
                let mv8 = Mv::new(epel, epel);
                let mv32 = [i32::from(epel) * 4, i32::from(epel) * 4];
                mc_chroma_uni_with_tmp(
                    &ref_pic, COMP_U, 16, 16, 16, 16, mv8, bd, &mut c8, 8, &mut scratch.tmp_mc,
                );
                mc_chroma_32pel(
                    &ref_pic, COMP_U, 16, 16, 16, 16, mv32, bd, &mut c32, 8, &mut scratch.tmp_mc,
                );
                assert_eq!(c32, c8, "1/32 vs 1/8 chroma mismatch bd={bd} epel={epel}");
            }

            // Verify all 16x16 luma and 32x32 chroma fractional offsets execute cleanly
            for dy in [0, 3, 8, 13] {
                for dx in [0, 5, 8, 14] {
                    mc_luma_16pel(
                        &ref_pic, 0, 0, 8, 8, [-16 + dx, -16 + dy], bd, &mut out16, 8,
                        &mut scratch.tmp_mc,
                    );
                    assert!(out16[..64].iter().all(|&p| i32::from(p) <= max_pel));
                }
            }
            for dy in [0, 7, 16, 29] {
                for dx in [0, 11, 16, 31] {
                    mc_chroma_32pel(
                        &ref_pic, COMP_V, 0, 0, 8, 8, [-32 + dx, -32 + dy], bd, &mut c32, 4,
                        &mut scratch.tmp_mc,
                    );
                    assert!(c32[..16].iter().all(|&p| i32::from(p) <= max_pel));
                }
            }

            // Verify mc_affine_block 4x4 subblock uni-pred & 8x8 bi-pred chroma MV averaging
            let mut dpb = Dpb::new(4);
            ref_pic.in_use = true;
            dpb.slots[0] = Some(ref_pic.clone());
            dpb.ref_list[0][0] = Some(0);
            dpb.ref_list[1][0] = Some(0);

            let mvs4: Vec<[i32; 2]> = (0..16).map(|k| [k * 3 - 8, k * 2 + 5]).collect();
            let mut aff_y = vec![0 as Pel; 16 * 16];
            let mut aff_u = vec![0 as Pel; 8 * 8];
            mc_affine_block(
                &dpb,
                16,
                16,
                16,
                16,
                InterDir::L0,
                [0, -1],
                4,
                &mvs4,
                &[],
                bd,
                Some((&mut aff_y, 16)),
                Some((&mut aff_u, 8)),
                None,
                &mut scratch,
            );
            // Subblock (2,1) (offset x=8, y=4) must match direct mc_luma_16pel
            let mut direct_sb = vec![0 as Pel; 4 * 4];
            mc_luma_16pel(
                &ref_pic, 24, 20, 4, 4, mvs4[1 * 4 + 2], bd, &mut direct_sb, 4, &mut scratch.tmp_mc,
            );
            for sy in 0..4 {
                assert_eq!(&aff_y[(4 + sy) * 16 + 8..(4 + sy) * 16 + 12], &direct_sb[sy * 4..sy * 4 + 4]);
            }
            // Chroma 4x4 top-right group (ti=2, tj=0) uses averaged MVs [2,3,6,7]
            let avg_mv = [
                (mvs4[2][0] + mvs4[3][0] + mvs4[6][0] + mvs4[7][0] + 2) >> 2,
                (mvs4[2][1] + mvs4[3][1] + mvs4[6][1] + mvs4[7][1] + 2) >> 2,
            ];
            let mut direct_c = vec![0 as Pel; 4 * 4];
            mc_chroma_32pel(
                &ref_pic, COMP_U, 24, 16, 8, 8, avg_mv, bd, &mut direct_c, 4, &mut scratch.tmp_mc,
            );
            for cy in 0..4 {
                assert_eq!(&aff_u[cy * 8 + 4..cy * 8 + 8], &direct_c[cy * 4..cy * 4 + 4]);
            }

            // Bi-pred 8x8 subblock path
            let mvs8_0 = vec![[4, 8], [12, 4], [8, 12], [0, 0]];
            let mvs8_1 = vec![[-4, -8], [-8, 4], [4, -4], [0, 0]];
            let mut bi_y = vec![0 as Pel; 16 * 16];
            let mut bi_u = vec![0 as Pel; 8 * 8];
            mc_affine_block(
                &dpb,
                16,
                16,
                16,
                16,
                InterDir::Bi,
                [0, 0],
                4, // BI forces 8x8 per 9.8.2.1
                &mvs8_0,
                &mvs8_1,
                bd,
                Some((&mut bi_y, 16)),
                Some((&mut bi_u, 8)),
                None,
                &mut scratch,
            );
            assert_ne!(bi_y, aff_y);
        }
    }
}
