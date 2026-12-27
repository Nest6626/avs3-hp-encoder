//! Inter Motion Compensation (8-tap 1/4-pel luma, 4-tap 1/8-pel chroma, bi-pred
//! synthesis, and 4-subblock SbTMVP per T/AI 109.2-2021 Section 9.8) and Fast
//! Motion Estimation (multi-scale diamond + preset-driven subpel refinement).

use std::sync::OnceLock;

use crate::mvp::ObmcUniMotion;
use crate::preset::MeSubpel;
use crate::simd::{
    apply_bgc_block_strided as simd_apply_bgc_block_strided,
    apply_bio_block as simd_apply_bio_block, avg_pel_u16, awp_blend_plane, bi_pred_avg,
    bi_pred_avg_bgc as simd_bi_pred_avg_bgc, bi_pred_sad_u16, bi_pred_sad_u8, bio_grad_2d,
    dmvr_sad_21, mc_chroma_2d, mc_chroma_h, mc_chroma_v, mc_luma_2d, mc_luma_h, mc_luma_v,
    obmc_blend_left, obmc_blend_top, pack_u16_to_u8, sad_u16, sad_u8, sad_x4_u16, sad_x4_u8,
};
use crate::tables::{
    obmc_weight_table, AVS3_CHROMA_FILTER_32, AVS3_DMVR_SEARCH_POS, AVS3_LUMA_FILTER_16,
};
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
    pub grad_x0: Vec<i32>,
    pub grad_y0: Vec<i32>,
    pub grad_x1: Vec<i32>,
    pub grad_y1: Vec<i32>,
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
            grad_x0: vec![0; max_y],
            grad_y0: vec![0; max_y],
            grad_x1: vec![0; max_y],
            grad_y1: vec![0; max_y],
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
 * Frame-Level Half-Pel Plane Cache (Normative 8-Tap LUMA_FILTER[2])
 * ========================================================================= */

/// Precompute the 3 exact 8-tap half-pel luma planes (`H=(2,0)`, `V=(0,2)`, `HV=(2,2)`)
/// over `[-hpel_margin .. coded_w + hpel_margin) x [-hpel_margin .. coded_h + hpel_margin)`
/// for a reference picture whose border margins were just filled by `pic_pad_border`.
/// For 8-bit pictures, also packs 8-bit shadow planes into `pic.hpel_u8[0..3]`.
pub fn build_pic_hpel_planes(pic: &mut Avs3Pic) {
    let margin = pic.margin_y;
    if margin < 4 {
        pic.hpel_valid = false;
        return;
    }
    let hm = pic.hpel_margin.min(margin - 4);
    let start_x = margin - hm;
    let start_y = margin - hm;
    let comp_w = pic.coded_w + 2 * hm;
    let comp_h = pic.coded_h + 2 * hm;
    let stride = pic.stride_y;
    let y_elems = pic.y_buf.len();
    let max_pel = (1i32 << pic.bit_depth) - 1;
    let src_base = start_y * stride + start_x;

    for k in 0..3 {
        if pic.hpel_y[k].len() != y_elems {
            pic.hpel_y[k].resize(y_elems, 0);
        }
    }

    let fh = &LUMA_FILTER[2];
    /* Plane 0: H (2, 0) */
    mc_luma_h(
        &pic.y_buf,
        stride,
        src_base,
        &mut pic.hpel_y[0][src_base..],
        stride,
        comp_w,
        comp_h,
        fh,
        max_pel,
    );
    /* Plane 1: V (0, 2) */
    mc_luma_v(
        &pic.y_buf,
        stride,
        src_base,
        &mut pic.hpel_y[1][src_base..],
        stride,
        comp_w,
        comp_h,
        fh,
        max_pel,
    );
    /* Plane 2: HV (2, 2) in 64-row strips so intermediate i32 buffer stays L2-resident */
    const STRIP_H: usize = 64;
    let mut tmp_mc = vec![0i32; (STRIP_H + 7) * comp_w];
    let mut sy = 0usize;
    while sy < comp_h {
        let sh = (comp_h - sy).min(STRIP_H);
        let src_tl = (start_y + sy - 3) * stride + start_x;
        let dst_off = (start_y + sy) * stride + start_x;
        mc_luma_2d(
            &pic.y_buf,
            stride,
            src_tl,
            &mut pic.hpel_y[2][dst_off..],
            stride,
            comp_w,
            sh,
            fh,
            fh,
            pic.bit_depth,
            &mut tmp_mc[..(sh + 7) * comp_w],
        );
        sy += sh;
    }

    if pic.bit_depth == 8 {
        for k in 0..3 {
            if pic.hpel_u8[k].len() != y_elems {
                pic.hpel_u8[k].resize(y_elems, 0);
            }
            pack_u16_to_u8(&pic.hpel_y[k], &mut pic.hpel_u8[k]);
        }
    }
    pic.hpel_valid = true;
}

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

    /* Exact half-pel fast path: 0-LSB identical row copy from cached 8-tap Hpel planes */
    if ref_pic.has_hpel() && (x_frac & 1) == 0 && (y_frac & 1) == 0 {
        let hm = ref_pic.hpel_margin as i32;
        if ix >= -hm
            && ix + (w as i32) <= ref_w + hm
            && iy >= -hm
            && iy + (h as i32) <= ref_h + hm
        {
            let plane_idx = match (x_frac, y_frac) {
                (2, 0) => 0,
                (0, 2) => 1,
                _ => 2,
            };
            let plane = &ref_pic.hpel_y[plane_idx];
            let base_x = (ix + margin) as usize;
            let base_y = (iy + margin) as usize;
            for j in 0..h {
                let s0 = (base_y + j) * src_stride + base_x;
                let d0 = j * dst_stride;
                dst[d0..d0 + w].copy_from_slice(&plane[s0..s0 + w]);
            }
            return;
        }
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
    bgc_idx: Option<u8>,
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
                if let Some(bidx) = bgc_idx {
                    bi_pred_avg_bgc(py, *sy, buf1, w, w, h, bidx, bit_depth);
                } else {
                    bi_pred_avg(py, *sy, buf1, w, w, h);
                }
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
                if let Some(bidx) = bgc_idx {
                    bi_pred_avg_bgc(pu, *su, cbuf1, cw, cw, ch, bidx, bit_depth);
                } else {
                    bi_pred_avg(pu, *su, cbuf1, cw, cw, ch);
                }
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
                if let Some(bidx) = bgc_idx {
                    bi_pred_avg_bgc(pv, *sv, cbuf1, cw, cw, ch, bidx, bit_depth);
                } else {
                    bi_pred_avg(pv, *sv, cbuf1, cw, cw, ch);
                }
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
        let bgc_opt = if cu.inter_dir == InterDir::Bi && cu.bgc_flag != 0 {
            Some(cu.bgc_idx)
        } else {
            None
        };
        inter_pred_rect_scratch(
            dpb,
            cu.x,
            cu.y,
            cu.w,
            cu.h,
            cu.inter_dir,
            cu.ref_idx,
            cu.mv,
            bgc_opt,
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
            None,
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

const AWP_NUM_MODES: usize = 3; // 0: B(refine=0), 1: B(refine=1), 2: P
const AWP_NUM_IDX: usize = 56;
const AWP_SIZES: [usize; 4] = [8, 16, 32, 64];
const AWP_Y_STRIDE: usize = 14_400; // (8+16+32+64)^2
const AWP_UV_STRIDE: usize = 3_600; // (4+8+16+32)^2

#[inline]
const fn awp_size_idx(n: usize) -> Option<usize> {
    match n {
        8 => Some(0),
        16 => Some(1),
        32 => Some(2),
        64 => Some(3),
        _ => None,
    }
}

#[inline]
const fn awp_mode_idx(pic_type: PicType, refine_idx: u8) -> usize {
    if matches!(pic_type, PicType::P) {
        2
    } else if (refine_idx & 1) != 0 {
        1
    } else {
        0
    }
}

struct AwpWeightLut {
    w_y: Vec<u8>,
    w_uv: Vec<u8>,
    size_y_off: [usize; 16],
    size_uv_off: [usize; 16],
}

static AWP_WEIGHT_LUT: OnceLock<AwpWeightLut> = OnceLock::new();

fn compute_awp_weights_scalar(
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

fn get_awp_weight_lut() -> &'static AwpWeightLut {
    AWP_WEIGHT_LUT.get_or_init(|| {
        let mut size_y_off = [0usize; 16];
        let mut size_uv_off = [0usize; 16];
        let mut y_acc = 0usize;
        let mut uv_acc = 0usize;
        for (wi, &w) in AWP_SIZES.iter().enumerate() {
            for (hi, &h) in AWP_SIZES.iter().enumerate() {
                let sidx = wi * 4 + hi;
                size_y_off[sidx] = y_acc;
                size_uv_off[sidx] = uv_acc;
                y_acc += w * h;
                uv_acc += (w >> 1) * (h >> 1);
            }
        }
        debug_assert_eq!(y_acc, AWP_Y_STRIDE);
        debug_assert_eq!(uv_acc, AWP_UV_STRIDE);

        let total_slots = AWP_NUM_MODES * AWP_NUM_IDX;
        let mut w_y = vec![0u8; total_slots * AWP_Y_STRIDE];
        let mut w_uv = vec![0u8; total_slots * AWP_UV_STRIDE];

        for mode in 0..AWP_NUM_MODES {
            let (pt, refine_idx) = match mode {
                0 => (PicType::B, 0u8),
                1 => (PicType::B, 1u8),
                _ => (PicType::P, 0u8),
            };
            for awp_idx in 0..AWP_NUM_IDX {
                let slot = mode * AWP_NUM_IDX + awp_idx;
                let base_y = slot * AWP_Y_STRIDE;
                let base_uv = slot * AWP_UV_STRIDE;
                for (wi, &w) in AWP_SIZES.iter().enumerate() {
                    for (hi, &h) in AWP_SIZES.iter().enumerate() {
                        let sidx = wi * 4 + hi;
                        let yo = base_y + size_y_off[sidx];
                        let uvo = base_uv + size_uv_off[sidx];
                        compute_awp_weights_scalar(
                            awp_idx as u8,
                            w,
                            h,
                            pt,
                            refine_idx,
                            &mut w_y[yo..yo + w * h],
                            &mut w_uv[uvo..uvo + (w >> 1) * (h >> 1)],
                        );
                    }
                }
            }
        }

        AwpWeightLut {
            w_y,
            w_uv,
            size_y_off,
            size_uv_off,
        }
    })
}

/// Zero-copy O(1) lookup of precomputed static AWP `(w_y, w_uv)` blending weights (`0..=8`)
/// for normative AWP block sizes `w, h in {8, 16, 32, 64}` and `awp_idx < 56`.
#[inline]
pub fn awp_weights_lut(
    awp_idx: u8,
    w: usize,
    h: usize,
    pic_type: PicType,
    refine_idx: u8,
) -> (&'static [u8], &'static [u8]) {
    let wi = awp_size_idx(w).expect("AWP width must be in {8, 16, 32, 64}");
    let hi = awp_size_idx(h).expect("AWP height must be in {8, 16, 32, 64}");
    let idx = usize::from(awp_idx);
    debug_assert!(idx < AWP_NUM_IDX, "AWP effective index out of range: {idx}");
    let lut = get_awp_weight_lut();
    let slot = awp_mode_idx(pic_type, refine_idx) * AWP_NUM_IDX + idx;
    let sidx = wi * 4 + hi;
    let yo = slot * AWP_Y_STRIDE + lut.size_y_off[sidx];
    let uvo = slot * AWP_UV_STRIDE + lut.size_uv_off[sidx];
    (
        &lut.w_y[yo..yo + w * h],
        &lut.w_uv[uvo..uvo + (w >> 1) * (h >> 1)],
    )
}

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
    if usize::from(awp_idx) < AWP_NUM_IDX
        && awp_size_idx(w).is_some()
        && awp_size_idx(h).is_some()
    {
        let (ly, luv) = awp_weights_lut(awp_idx, w, h, pic_type, refine_idx);
        w_y[..w * h].copy_from_slice(ly);
        w_uv[..(w >> 1) * (h >> 1)].copy_from_slice(luv);
    } else {
        compute_awp_weights_scalar(awp_idx, w, h, pic_type, refine_idx, w_y, w_uv);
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
 * BGC — Bi-directional Gradient Correction (Section 9.8.4.2)
 * ========================================================================= */

/// Section 9.8.4.2: Apply BGC correction in-place to strided `pred_comb` using `pred_l0` & `pred_l1`.
#[allow(clippy::too_many_arguments)]
pub fn apply_bgc_block_strided(
    pred_l0: &[Pel],
    s0: usize,
    pred_l1: &[Pel],
    s1: usize,
    pred_comb: &mut [Pel],
    sc: usize,
    w: usize,
    h: usize,
    bgc_idx: u8,
    bit_depth: i32,
) {
    simd_apply_bgc_block_strided(
        pred_l0, s0, pred_l1, s1, pred_comb, sc, w, h, bgc_idx, bit_depth,
    );
}

/// Section 9.8.4.2: Apply BGC correction in-place to contiguous `w x h` `pred_comb`.
pub fn apply_bgc_block(
    pred_l0: &[Pel],
    pred_l1: &[Pel],
    pred_comb: &mut [Pel],
    w: usize,
    h: usize,
    bgc_idx: u8,
    bit_depth: i32,
) {
    simd_apply_bgc_block_strided(
        pred_l0, w, pred_l1, w, pred_comb, w, w, h, bgc_idx, bit_depth,
    );
}

/// Fused normative Bi-pred averaging (`(p0 + p1 + 1) >> 1`) + BGC correction (`Sec 9.8.4.2`)
/// writing in-place to `dst_p0` without needing a separate buffer.
#[allow(clippy::too_many_arguments)]
pub fn bi_pred_avg_bgc(
    dst_p0: &mut [Pel],
    s0: usize,
    p1_buf: &[Pel],
    s1: usize,
    w: usize,
    h: usize,
    bgc_idx: u8,
    bit_depth: i32,
) {
    simd_bi_pred_avg_bgc(dst_p0, s0, p1_buf, s1, w, h, bgc_idx, bit_depth);
}

/* =========================================================================
 * BIO — Bi-directional Optical Flow (Sections 9.8.2.5.3 & 9.8.3.2)
 * ========================================================================= */

/// Section 9.8.2.5.3: 8-tap luma spatial gradient filter coefficients for `frac in 0..4`.
const BIO_GRAD_FILTER: [[i32; 8]; 4] = [
    [-4, 11, -39, -1, 41, -14, 8, -2],
    [-2, 6, -19, -31, 53, -12, 7, -2],
    [0, -1, 0, -50, 50, 0, 1, 0],
    [2, -7, 12, -53, 31, 19, -6, 2],
];

/// Return `true` iff L0 and L1 reference POIs lie strictly on opposite sides of `cur_poi`.
#[inline]
pub fn refs_opposite_sides(poi0: i32, poi1: i32, cur_poi: i32) -> bool {
    let d0 = i64::from(poi0) - i64::from(cur_poi);
    let d1 = i64::from(poi1) - i64::from(cur_poi);
    (d0 < 0 && d1 > 0) || (d0 > 0 && d1 < 0)
}

/// Return `true` iff L0 and L1 reference POIs are on opposite sides and equidistant from `cur_poi`.
#[inline]
pub fn refs_dmvr_symmetric(poi0: i32, poi1: i32, cur_poi: i32) -> bool {
    let d0 = i64::from(poi0) - i64::from(cur_poi);
    let d1 = i64::from(poi1) - i64::from(cur_poi);
    d0 != 0 && d0 == -d1
}

/// Internal clamped 8-tap luma gradient filter (`Sec 9.8.2.5.3`) operating on any plane/window.
/// Dispatches to `simd::bio_grad_2d` whenever all 8-tap accesses lie within
/// `[-margin, src_w + margin) x [-margin, src_h + margin)`.
#[allow(clippy::too_many_arguments)]
fn bio_grad_from_plane(
    src: &[Pel],
    src_stride: usize,
    src_origin: usize,
    src_w: i32,
    src_h: i32,
    margin: i32,
    fx: i32,
    fy: i32,
    w: usize,
    h: usize,
    grad_x: &mut [i32],
    grad_y: &mut [i32],
    grad_stride: usize,
    tmp_mc: &mut [i32],
) {
    let ix = fx >> 2;
    let iy = fy >> 2;
    let xf = (fx & 3) as usize;
    let yf = (fy & 3) as usize;

    let safe_in_buf = (ix - 3 >= -margin)
        && (ix + (w as i32) + 3 < src_w + margin)
        && (iy - 3 >= -margin)
        && (iy + (h as i32) + 3 < src_h + margin);
    if safe_in_buf {
        let src_tl = (src_origin as isize
            + (iy as isize - 3) * (src_stride as isize)
            + (ix as isize)) as usize;
        bio_grad_2d(
            src,
            src_stride,
            src_tl,
            w,
            h,
            xf,
            yf,
            grad_x,
            grad_y,
            grad_stride,
            tmp_mc,
        );
        return;
    }

    let tmp_h = h + 7;
    let tmp = &mut tmp_mc[..tmp_h * w];

    // 1) Horizontal gradient `gradXL` (grad filter in X, luma filter in Y)
    let gx_f = &BIO_GRAD_FILTER[xf];
    for j in 0..tmp_h {
        let ry = clip3(0, src_h - 1, iy + j as i32 - 3) as usize;
        let row_off = src_origin + ry * src_stride;
        let trow = j * w;
        for i in 0..w {
            let mut sum = 0i32;
            for (k, &fk) in gx_f.iter().enumerate() {
                if fk != 0 {
                    let rx = clip3(0, src_w - 1, ix + i as i32 + k as i32 - 3) as usize;
                    sum += fk * i32::from(src[row_off + rx]);
                }
            }
            tmp[trow + i] = (sum + 2) >> 2;
        }
    }
    if yf == 0 {
        for j in 0..h {
            let drow = j * grad_stride;
            let trow = (j + 3) * w;
            for i in 0..w {
                grad_x[drow + i] = (64 * tmp[trow + i] + 8192) >> 14;
            }
        }
    } else {
        let fv = &LUMA_FILTER[yf];
        for j in 0..h {
            let drow = j * grad_stride;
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
                grad_x[drow + i] = (sum + 8192) >> 14;
            }
        }
    }

    // 2) Vertical gradient `gradYL` (luma filter in X, grad filter in Y)
    if xf == 0 {
        for j in 0..tmp_h {
            let ry = clip3(0, src_h - 1, iy + j as i32 - 3) as usize;
            let row_off = src_origin + ry * src_stride;
            let trow = j * w;
            for i in 0..w {
                let rx = clip3(0, src_w - 1, ix + i as i32) as usize;
                tmp[trow + i] = (64 * i32::from(src[row_off + rx]) + 2) >> 2;
            }
        }
    } else {
        let fh = &LUMA_FILTER[xf];
        for j in 0..tmp_h {
            let ry = clip3(0, src_h - 1, iy + j as i32 - 3) as usize;
            let row_off = src_origin + ry * src_stride;
            let trow = j * w;
            for i in 0..w {
                let mut sum = 0i32;
                for (k, &fk) in fh.iter().enumerate() {
                    let rx = clip3(0, src_w - 1, ix + i as i32 + k as i32 - 3) as usize;
                    sum += fk * i32::from(src[row_off + rx]);
                }
                tmp[trow + i] = (sum + 2) >> 2;
            }
        }
    }
    let gy_f = &BIO_GRAD_FILTER[yf];
    for j in 0..h {
        let drow = j * grad_stride;
        let tbase = j * w;
        for i in 0..w {
            let t = tbase + i;
            let sum = gy_f[0] * tmp[t]
                + gy_f[1] * tmp[t + w]
                + gy_f[2] * tmp[t + 2 * w]
                + gy_f[3] * tmp[t + 3 * w]
                + gy_f[4] * tmp[t + 4 * w]
                + gy_f[5] * tmp[t + 5 * w]
                + gy_f[6] * tmp[t + 6 * w]
                + gy_f[7] * tmp[t + 7 * w];
            grad_y[drow + i] = (sum + 8192) >> 14;
        }
    }
}

/// Section 9.8.2.5.3: Compute 1/4-pel luma spatial gradients `(grad_x, grad_y)` for BIO.
#[allow(clippy::too_many_arguments)]
pub fn mc_luma_bio_grad(
    ref_pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mv: Mv,
    grad_x: &mut [i32],
    grad_y: &mut [i32],
    grad_stride: usize,
    tmp_mc: &mut [i32],
) {
    let fx = ((x as i32) << 2) + i32::from(mv.x);
    let fy = ((y as i32) << 2) + i32::from(mv.y);
    bio_grad_from_plane(
        &ref_pic.y_buf,
        ref_pic.stride_y,
        ref_pic.y_origin,
        ref_pic.coded_w as i32,
        ref_pic.coded_h as i32,
        ref_pic.margin_y as i32,
        fx,
        fy,
        w,
        h,
        grad_x,
        grad_y,
        grad_stride,
        tmp_mc,
    );
}

/// Section 9.8.3.2: Bi-directional optical flow synthesis over 4x4 subblocks.
#[allow(clippy::too_many_arguments)]
pub fn apply_bio_block(
    pred_l0: &[Pel],
    s0: usize,
    pred_l1: &[Pel],
    s1: usize,
    grad_x_l0: &[i32],
    grad_y_l0: &[i32],
    grad_x_l1: &[i32],
    grad_y_l1: &[i32],
    grad_stride: usize,
    dst: &mut [Pel],
    dst_stride: usize,
    w: usize,
    h: usize,
    bit_depth: i32,
) {
    simd_apply_bio_block(
        pred_l0,
        s0,
        pred_l1,
        s1,
        grad_x_l0,
        grad_y_l0,
        grad_x_l1,
        grad_y_l1,
        grad_stride,
        dst,
        dst_stride,
        w,
        h,
        bit_depth,
    );
}

/* =========================================================================
 * DMVR — Decoder-side Motion Vector Refinement (Section 9.8.2.4, Table 110)
 * ========================================================================= */

/// Section 9.8.2.4.2 Step 1: Derive rounded integer-pel starting MV (`sMV0`/`sMV1`).
#[inline]
fn dmvr_start_mv_comp(v: i16) -> i32 {
    let mv = i32::from(v);
    let sign = if mv >= 0 { 1 } else { -1 };
    let abs_mv = mv.abs().clamp(0, 32763);
    let frac = abs_mv & 3;
    let s = (((abs_mv >> 2) << 2) + if frac > 2 { 4 } else { 0 }) * sign;
    clip3(-32760, 32756, s)
}

/// Section 9.8.2.4.5: Parabolic subpel offset refinement (`deltaMv >> 2`).
#[inline]
fn dmvr_subpel_refine(sad0: i32, sad1: i32, sad2: i32) -> i32 {
    let mut i_num = (sad0 - sad2) << 4;
    let mut i_denom = sad0 + sad2 - (sad1 << 1);
    if i_denom == 0 {
        return 0;
    }
    let delta_mv = if sad0 != sad1 && sad2 != sad1 {
        let sign = i_num < 0;
        if sign {
            i_num = -i_num;
        }
        let mut q = 0i32;
        i_denom <<= 3;
        if i_num >= i_denom {
            i_num -= i_denom;
            q += 1;
        }
        q <<= 1;
        i_denom >>= 1;
        if i_num >= i_denom {
            i_num -= i_denom;
            q += 1;
        }
        q <<= 1;
        if i_num >= (i_denom >> 1) {
            q += 1;
        }
        if sign { -q } else { q }
    } else if sad0 == sad1 {
        -8
    } else {
        8
    };
    delta_mv >> 2
}

#[inline]
fn dmvr_clip_axis(ssub_mv: i32, subn: i32, subq: i32, min_lim: i32, max_lim: i32) -> (i32, i32) {
    let tmp = (subn << 2) + subq + ssub_mv;
    if tmp < min_lim || tmp > max_lim {
        let clipped = clip3(min_lim, max_lim, tmp);
        let q = clipped & 3;
        let n = clip3(-2, 2, (clipped >> 2) - (ssub_mv >> 2));
        (n, q)
    } else {
        (subn, subq)
    }
}

/// Clamped 1/4-pel 8-tap luma MC from a compact `src_w x src_h` search window (Sec 9.8.2.5.2).
#[allow(clippy::too_many_arguments)]
fn mc_luma_from_window(
    win: &[Pel],
    win_w: usize,
    win_h: usize,
    fx: i32,
    fy: i32,
    w: usize,
    h: usize,
    bit_depth: i32,
    dst: &mut [Pel],
    dst_stride: usize,
    tmp_mc: &mut [i32],
) {
    let ix = fx >> 2;
    let iy = fy >> 2;
    let xf = (fx & 3) as usize;
    let yf = (fy & 3) as usize;
    let max_x = win_w as i32 - 1;
    let max_y = win_h as i32 - 1;
    let max_pel = (1i32 << bit_depth) - 1;

    if xf == 0 && yf == 0 {
        if ix >= 0
            && ix + (w as i32) <= win_w as i32
            && iy >= 0
            && iy + (h as i32) <= win_h as i32
        {
            let bx = ix as usize;
            let by = iy as usize;
            for j in 0..h {
                let srow = (by + j) * win_w + bx;
                let drow = j * dst_stride;
                dst[drow..drow + w].copy_from_slice(&win[srow..srow + w]);
            }
        } else {
            for j in 0..h {
                let ry = clip3(0, max_y, iy + j as i32) as usize;
                let srow = ry * win_w;
                let drow = j * dst_stride;
                for i in 0..w {
                    let rx = clip3(0, max_x, ix + i as i32) as usize;
                    dst[drow + i] = win[srow + rx];
                }
            }
        }
        return;
    }
    if yf == 0 {
        let f = &LUMA_FILTER[xf];
        if ix >= 3
            && ix + (w as i32) + 3 < win_w as i32
            && iy >= 0
            && iy + (h as i32) <= win_h as i32
        {
            let src_base = (iy as usize) * win_w + (ix as usize);
            mc_luma_h(win, win_w, src_base, dst, dst_stride, w, h, f, max_pel);
            return;
        }
        for j in 0..h {
            let ry = clip3(0, max_y, iy + j as i32) as usize;
            let srow = ry * win_w;
            let drow = j * dst_stride;
            for i in 0..w {
                let mut sum = 0i32;
                for (k, &fk) in f.iter().enumerate() {
                    let rx = clip3(0, max_x, ix + i as i32 + k as i32 - 3) as usize;
                    sum += fk * i32::from(win[srow + rx]);
                }
                dst[drow + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
            }
        }
        return;
    }
    if xf == 0 {
        let f = &LUMA_FILTER[yf];
        if ix >= 0
            && ix + (w as i32) <= win_w as i32
            && iy >= 3
            && iy + (h as i32) + 3 < win_h as i32
        {
            let src_base = (iy as usize) * win_w + (ix as usize);
            mc_luma_v(win, win_w, src_base, dst, dst_stride, w, h, f, max_pel);
            return;
        }
        for j in 0..h {
            let drow = j * dst_stride;
            let mut rys = [0usize; 8];
            for (k, slot) in rys.iter_mut().enumerate() {
                *slot = (clip3(0, max_y, iy + j as i32 + k as i32 - 3) as usize) * win_w;
            }
            for i in 0..w {
                let rx = clip3(0, max_x, ix + i as i32) as usize;
                let mut sum = 0i32;
                for k in 0..8 {
                    sum += f[k] * i32::from(win[rys[k] + rx]);
                }
                dst[drow + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
            }
        }
        return;
    }

    let fh = &LUMA_FILTER[xf];
    let fv = &LUMA_FILTER[yf];
    let tmp_h = h + 7;
    if ix >= 3
        && ix + (w as i32) + 3 < win_w as i32
        && iy >= 3
        && iy + (h as i32) + 3 < win_h as i32
    {
        let src_tl = ((iy - 3) as usize) * win_w + (ix as usize);
        mc_luma_2d(
            win,
            win_w,
            src_tl,
            dst,
            dst_stride,
            w,
            h,
            fh,
            fv,
            bit_depth,
            &mut tmp_mc[..tmp_h * w],
        );
        return;
    }
    let shift1 = bit_depth - 8;
    let offset1 = (1i32 << shift1) >> 1;
    let shift2 = 20 - bit_depth;
    let offset2 = 1i32 << (19 - bit_depth);
    let tmp = &mut tmp_mc[..tmp_h * w];

    for j in 0..tmp_h {
        let ry = clip3(0, max_y, iy + j as i32 - 3) as usize;
        let srow = ry * win_w;
        let trow = j * w;
        for i in 0..w {
            let mut sum = 0i32;
            for (k, &fk) in fh.iter().enumerate() {
                let rx = clip3(0, max_x, ix + i as i32 + k as i32 - 3) as usize;
                sum += fk * i32::from(win[srow + rx]);
            }
            tmp[trow + i] = (sum + offset1) >> shift1;
        }
    }
    for j in 0..h {
        let drow = j * dst_stride;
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
            dst[drow + i] = clip3(0, max_pel, (sum + offset2) >> shift2) as Pel;
        }
    }
}

/// Clamped 1/8-pel 4-tap chroma MC from a compact `win_w x win_h` search window (Sec 9.8.2.6.2).
#[allow(clippy::too_many_arguments)]
fn mc_chroma_from_window(
    win: &[Pel],
    win_w: usize,
    win_h: usize,
    fx: i32,
    fy: i32,
    cw: usize,
    ch: usize,
    bit_depth: i32,
    dst: &mut [Pel],
    dst_stride: usize,
    tmp_mc: &mut [i32],
) {
    let ix = fx >> 3;
    let iy = fy >> 3;
    let dx = (fx & 7) as usize;
    let dy = (fy & 7) as usize;
    let max_x = win_w as i32 - 1;
    let max_y = win_h as i32 - 1;
    let max_pel = (1i32 << bit_depth) - 1;

    if dx == 0 && dy == 0 {
        if ix >= 0
            && ix + (cw as i32) <= win_w as i32
            && iy >= 0
            && iy + (ch as i32) <= win_h as i32
        {
            let bx = ix as usize;
            let by = iy as usize;
            for j in 0..ch {
                let srow = (by + j) * win_w + bx;
                let drow = j * dst_stride;
                dst[drow..drow + cw].copy_from_slice(&win[srow..srow + cw]);
            }
        } else {
            for j in 0..ch {
                let ry = clip3(0, max_y, iy + j as i32) as usize;
                let srow = ry * win_w;
                let drow = j * dst_stride;
                for i in 0..cw {
                    let rx = clip3(0, max_x, ix + i as i32) as usize;
                    dst[drow + i] = win[srow + rx];
                }
            }
        }
        return;
    }
    if dy == 0 {
        let f = &CHROMA_FILTER[dx];
        if ix >= 1
            && ix + (cw as i32) + 1 < win_w as i32
            && iy >= 0
            && iy + (ch as i32) <= win_h as i32
        {
            let src_base = (iy as usize) * win_w + (ix as usize);
            mc_chroma_h(win, win_w, src_base, dst, dst_stride, cw, ch, f, max_pel);
            return;
        }
        for j in 0..ch {
            let ry = clip3(0, max_y, iy + j as i32) as usize;
            let srow = ry * win_w;
            let drow = j * dst_stride;
            for i in 0..cw {
                let x0 = clip3(0, max_x, ix + i as i32 - 1) as usize;
                let x1 = clip3(0, max_x, ix + i as i32) as usize;
                let x2 = clip3(0, max_x, ix + i as i32 + 1) as usize;
                let x3 = clip3(0, max_x, ix + i as i32 + 2) as usize;
                let sum = f[0] * i32::from(win[srow + x0])
                    + f[1] * i32::from(win[srow + x1])
                    + f[2] * i32::from(win[srow + x2])
                    + f[3] * i32::from(win[srow + x3]);
                dst[drow + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
            }
        }
        return;
    }
    if dx == 0 {
        let f = &CHROMA_FILTER[dy];
        if ix >= 0
            && ix + (cw as i32) <= win_w as i32
            && iy >= 1
            && iy + (ch as i32) + 1 < win_h as i32
        {
            let src_base = (iy as usize) * win_w + (ix as usize);
            mc_chroma_v(win, win_w, src_base, dst, dst_stride, cw, ch, f, max_pel);
            return;
        }
        for j in 0..ch {
            let drow = j * dst_stride;
            let r0 = (clip3(0, max_y, iy + j as i32 - 1) as usize) * win_w;
            let r1 = (clip3(0, max_y, iy + j as i32) as usize) * win_w;
            let r2 = (clip3(0, max_y, iy + j as i32 + 1) as usize) * win_w;
            let r3 = (clip3(0, max_y, iy + j as i32 + 2) as usize) * win_w;
            for i in 0..cw {
                let rx = clip3(0, max_x, ix + i as i32) as usize;
                let sum = f[0] * i32::from(win[r0 + rx])
                    + f[1] * i32::from(win[r1 + rx])
                    + f[2] * i32::from(win[r2 + rx])
                    + f[3] * i32::from(win[r3 + rx]);
                dst[drow + i] = clip3(0, max_pel, (sum + 32) >> 6) as Pel;
            }
        }
        return;
    }

    let fh = &CHROMA_FILTER[dx];
    let fv = &CHROMA_FILTER[dy];
    let tmp_h = ch + 3;
    if ix >= 1
        && ix + (cw as i32) + 1 < win_w as i32
        && iy >= 1
        && iy + (ch as i32) + 1 < win_h as i32
    {
        let src_tl = ((iy - 1) as usize) * win_w + (ix as usize);
        mc_chroma_2d(
            win,
            win_w,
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
    let shift1 = bit_depth - 8;
    let offset1 = (1i32 << shift1) >> 1;
    let shift2 = 20 - bit_depth;
    let offset2 = 1i32 << (19 - bit_depth);
    let tmp = &mut tmp_mc[..tmp_h * cw];

    for j in 0..tmp_h {
        let ry = clip3(0, max_y, iy + j as i32 - 1) as usize;
        let srow = ry * win_w;
        let trow = j * cw;
        for i in 0..cw {
            let x0 = clip3(0, max_x, ix + i as i32 - 1) as usize;
            let x1 = clip3(0, max_x, ix + i as i32) as usize;
            let x2 = clip3(0, max_x, ix + i as i32 + 1) as usize;
            let x3 = clip3(0, max_x, ix + i as i32 + 2) as usize;
            let sum = fh[0] * i32::from(win[srow + x0])
                + fh[1] * i32::from(win[srow + x1])
                + fh[2] * i32::from(win[srow + x2])
                + fh[3] * i32::from(win[srow + x3]);
            tmp[trow + i] = (sum + offset1) >> shift1;
        }
    }
    for j in 0..ch {
        let drow = j * dst_stride;
        let tbase = j * cw;
        for i in 0..cw {
            let t = tbase + i;
            let sum = fv[0] * tmp[t]
                + fv[1] * tmp[t + cw]
                + fv[2] * tmp[t + 2 * cw]
                + fv[3] * tmp[t + 3 * cw];
            dst[drow + i] = clip3(0, max_pel, (sum + offset2) >> shift2) as Pel;
        }
    }
}

fn fill_and_pad_window(
    src: &[Pel],
    src_stride: usize,
    src_origin: usize,
    src_w: i32,
    src_h: i32,
    base_x: i32,
    base_y: i32,
    inner_w: usize,
    inner_h: usize,
    iter_cnt: usize,
    win: &mut [Pel],
) {
    let win_w = inner_w + 2 * iter_cnt;
    let win_h = inner_h + 2 * iter_cnt;
    for y in 0..inner_h {
        let ry = clip3(0, src_h - 1, base_y + y as i32) as usize;
        let srow = src_origin + ry * src_stride;
        let drow = (y + iter_cnt) * win_w;
        for x in 0..inner_w {
            let rx = clip3(0, src_w - 1, base_x + x as i32) as usize;
            win[drow + x + iter_cnt] = src[srow + rx];
        }
        let left_v = win[drow + iter_cnt];
        for x1 in 0..iter_cnt {
            win[drow + x1] = left_v;
        }
        let right_v = win[drow + iter_cnt + inner_w - 1];
        for x2 in (iter_cnt + inner_w)..win_w {
            win[drow + x2] = right_v;
        }
    }
    let top_src_off = iter_cnt * win_w;
    for y3 in 0..iter_cnt {
        let dst_off = y3 * win_w;
        for x in 0..win_w {
            win[dst_off + x] = win[top_src_off + x];
        }
    }
    let bot_src_off = (iter_cnt + inner_h - 1) * win_w;
    for y4 in (iter_cnt + inner_h)..win_h {
        let dst_off = y4 * win_w;
        for x in 0..win_w {
            win[dst_off + x] = win[bot_src_off + x];
        }
    }
}

/// Section 9.8.2.4: Normative DMVR producing refined `L0` and `L1` luma/chroma predictions
/// (and optional BIO gradients) per `<= 16x16` subblock. Does NOT mutate stored picture MVs.
#[allow(clippy::too_many_arguments)]
pub fn mc_dmvr_block(
    ref0: &Avs3Pic,
    ref1: &Avs3Pic,
    x_cb: usize,
    y_cb: usize,
    w: usize,
    h: usize,
    mv0: Mv,
    mv1: Mv,
    bit_depth: i32,
    mut pred_y0: Option<(&mut [Pel], usize)>,
    mut pred_y1: Option<(&mut [Pel], usize)>,
    mut pred_u0: Option<(&mut [Pel], usize)>,
    mut pred_u1: Option<(&mut [Pel], usize)>,
    mut pred_v0: Option<(&mut [Pel], usize)>,
    mut pred_v1: Option<(&mut [Pel], usize)>,
    mut bio_grads: Option<(&mut [i32], &mut [i32], &mut [i32], &mut [i32], usize)>,
    tmp_mc: &mut [i32],
) {
    const ITER_CNT: usize = 2;
    const FILTER_L: usize = 8;
    const LEFT_L: i32 = 3;
    const FILTER_C: usize = 4;
    const LEFT_C: i32 = 1;

    let smv0_x = dmvr_start_mv_comp(mv0.x);
    let smv0_y = dmvr_start_mv_comp(mv0.y);
    let smv1_x = dmvr_start_mv_comp(mv1.x);
    let smv1_y = dmvr_start_mv_comp(mv1.y);

    let sub_w = w.min(16);
    let sub_h = h.min(16);
    let sub_w_num = w / sub_w;
    let sub_h_num = h / sub_h;

    let pic_w = ref0.coded_w as i32;
    let pic_h = ref0.coded_h as i32;
    let pic_cw = (ref0.coded_w >> 1) as i32;
    let pic_ch = (ref0.coded_h >> 1) as i32;

    let mut win_l0 = [0 as Pel; 28 * 28];
    let mut win_l1 = [0 as Pel; 28 * 28];
    let mut win_c0 = [0 as Pel; 16 * 16];
    let mut win_c1 = [0 as Pel; 16 * 16];

    let need_u = pred_u0.is_some() || pred_u1.is_some();
    let need_v = pred_v0.is_some() || pred_v1.is_some();

    for sy_idx in 0..sub_h_num {
        let y_sub = sy_idx * sub_h;
        for sx_idx in 0..sub_w_num {
            let x_sub = sx_idx * sub_w;

            // Step 3: MV range clipping per subblock
            let min_x = (-128 - (x_cb + x_sub) as i32) << 2;
            let max_x = (pic_w + 128 - sub_w as i32 - (x_cb + x_sub) as i32) << 2;
            let min_y = (-128 - (y_cb + y_sub) as i32) << 2;
            let max_y = (pic_h + 128 - sub_h as i32 - (y_cb + y_sub) as i32) << 2;

            let ssub0_x = clip3(min_x, max_x, smv0_x);
            let ssub0_y = clip3(min_y, max_y, smv0_y);
            let ssub1_x = clip3(min_x, max_x, smv1_x);
            let ssub1_y = clip3(min_y, max_y, smv1_y);

            // Step 4: Generate & pad luma search windows (Sec 9.8.2.4.3)
            let inner_lw = sub_w + FILTER_L;
            let inner_lh = sub_h + FILTER_L;
            let search_w = inner_lw + 2 * ITER_CNT;
            let search_h = inner_lh + 2 * ITER_CNT;
            fill_and_pad_window(
                &ref0.y_buf,
                ref0.stride_y,
                ref0.y_origin,
                pic_w,
                pic_h,
                (x_cb + x_sub) as i32 - LEFT_L + (ssub0_x >> 2),
                (y_cb + y_sub) as i32 - LEFT_L + (ssub0_y >> 2),
                inner_lw,
                inner_lh,
                ITER_CNT,
                &mut win_l0,
            );
            fill_and_pad_window(
                &ref1.y_buf,
                ref1.stride_y,
                ref1.y_origin,
                pic_w,
                pic_h,
                (x_cb + x_sub) as i32 - LEFT_L + (ssub1_x >> 2),
                (y_cb + y_sub) as i32 - LEFT_L + (ssub1_y >> 2),
                inner_lw,
                inner_lh,
                ITER_CNT,
                &mut win_l1,
            );

            // Step 5: Compute 21-point SAD matrix (Table 110)
            let search_start = (ITER_CNT as i32) + LEFT_L; // 5
            let sad_mat = dmvr_sad_21(
                &win_l0[..search_w * search_h],
                &win_l1[..search_w * search_h],
                search_w,
                sub_w,
                sub_h,
            );

            // Step 6: 3-iteration cross hill-climb
            let mut start_x = 2i32;
            let mut start_y = 2i32;
            let mut best_x = 2i32;
            let mut best_y = 2i32;
            for j in 0..3 {
                let mut sad_min = sad_mat[start_x as usize][start_y as usize];
                let mut best0 = 0usize;
                for idx in 1..5 {
                    let (dx, dy) = AVS3_DMVR_SEARCH_POS[idx];
                    let nx = start_x + dx;
                    let ny = start_y + dy;
                    if (0..5).contains(&nx) && (0..5).contains(&ny) {
                        let s = sad_mat[nx as usize][ny as usize];
                        if s < sad_min {
                            sad_min = s;
                            best0 = idx;
                        }
                    }
                }
                let (bdx, bdy) = AVS3_DMVR_SEARCH_POS[best0];
                best_x = start_x + bdx;
                best_y = start_y + bdy;
                if sad_min == 0 || best0 == 0 || j == 2 {
                    break;
                }
                start_x = best_x;
                start_y = best_y;
            }

            // Step 7 & 8: Integer offset + parabolic subpel offset
            let subn_x0 = best_x - 2;
            let subn_y0 = best_y - 2;
            let subn_x1 = -subn_x0;
            let subn_y1 = -subn_y0;
            let mut subq_x = 0i32;
            let mut subq_y = 0i32;
            if (-1..=1).contains(&subn_x0) && (-1..=1).contains(&subn_y0) {
                let bx = best_x as usize;
                let by = best_y as usize;
                let sad_c = sad_mat[bx][by];
                if sad_c != 0 {
                    subq_x = dmvr_subpel_refine(sad_mat[bx - 1][by], sad_c, sad_mat[bx + 1][by]);
                    subq_y = dmvr_subpel_refine(sad_mat[bx][by - 1], sad_c, sad_mat[bx][by + 1]);
                }
            }

            // Step 9 a): Clip refined MVs per list (L0 adds +subq, L1 subtracts subq)
            let (nx0, qx0) = dmvr_clip_axis(ssub0_x, subn_x0, subq_x, min_x, max_x);
            let (ny0, qy0) = dmvr_clip_axis(ssub0_y, subn_y0, subq_y, min_y, max_y);
            let (nx1, qx1) = dmvr_clip_axis(ssub1_x, subn_x1, -subq_x, min_x, max_x);
            let (ny1, qy1) = dmvr_clip_axis(ssub1_y, subn_y1, -subq_y, min_y, max_y);

            // Step 9 b): Refined Luma MC + optional BIO gradients from search windows
            let fx0 = ((search_start + nx0) << 2) + qx0;
            let fy0 = ((search_start + ny0) << 2) + qy0;
            let fx1 = ((search_start + nx1) << 2) + qx1;
            let fy1 = ((search_start + ny1) << 2) + qy1;

            if let Some((py0, s0)) = pred_y0.as_mut() {
                let off = y_sub * *s0 + x_sub;
                mc_luma_from_window(
                    &win_l0[..search_w * search_h],
                    search_w,
                    search_h,
                    fx0,
                    fy0,
                    sub_w,
                    sub_h,
                    bit_depth,
                    &mut py0[off..],
                    *s0,
                    tmp_mc,
                );
            }
            if let Some((py1, s1)) = pred_y1.as_mut() {
                let off = y_sub * *s1 + x_sub;
                mc_luma_from_window(
                    &win_l1[..search_w * search_h],
                    search_w,
                    search_h,
                    fx1,
                    fy1,
                    sub_w,
                    sub_h,
                    bit_depth,
                    &mut py1[off..],
                    *s1,
                    tmp_mc,
                );
            }
            if let Some((gx0, gy0, gx1, gy1, gs)) = bio_grads.as_mut() {
                let off = y_sub * *gs + x_sub;
                bio_grad_from_plane(
                    &win_l0[..search_w * search_h],
                    search_w,
                    0,
                    search_w as i32,
                    search_h as i32,
                    0,
                    fx0,
                    fy0,
                    sub_w,
                    sub_h,
                    &mut gx0[off..],
                    &mut gy0[off..],
                    *gs,
                    tmp_mc,
                );
                bio_grad_from_plane(
                    &win_l1[..search_w * search_h],
                    search_w,
                    0,
                    search_w as i32,
                    search_h as i32,
                    0,
                    fx1,
                    fy1,
                    sub_w,
                    sub_h,
                    &mut gx1[off..],
                    &mut gy1[off..],
                    *gs,
                    tmp_mc,
                );
            }

            // Step 9 c): Refined Chroma MC from search windows (Sec 9.8.2.4.4)
            if need_u || need_v {
                let sub_cw = sub_w >> 1;
                let sub_ch = sub_h >> 1;
                let inner_cw = sub_cw + FILTER_C;
                let inner_ch = sub_ch + FILTER_C;
                let search_cw = inner_cw + 2 * ITER_CNT;
                let search_ch = inner_ch + 2 * ITER_CNT;
                let c_origin_x = ((x_cb + x_sub) >> 1) as i32;
                let c_origin_y = ((y_cb + y_sub) >> 1) as i32;
                let c_start = (ITER_CNT as i32) + LEFT_C; // 3
                let cfx0 = (c_start << 3) + (ssub0_x & 7) + (nx0 << 2) + qx0;
                let cfy0 = (c_start << 3) + (ssub0_y & 7) + (ny0 << 2) + qy0;
                let cfx1 = (c_start << 3) + (ssub1_x & 7) + (nx1 << 2) + qx1;
                let cfy1 = (c_start << 3) + (ssub1_y & 7) + (ny1 << 2) + qy1;
                let cx_sub = x_sub >> 1;
                let cy_sub = y_sub >> 1;

                if need_u {
                    let (src0, o0, st0) = ref0.plane_buf(COMP_U);
                    let (src1, o1, st1) = ref1.plane_buf(COMP_U);
                    fill_and_pad_window(
                        src0,
                        st0,
                        o0,
                        pic_cw,
                        pic_ch,
                        c_origin_x - LEFT_C + (ssub0_x >> 3),
                        c_origin_y - LEFT_C + (ssub0_y >> 3),
                        inner_cw,
                        inner_ch,
                        ITER_CNT,
                        &mut win_c0,
                    );
                    fill_and_pad_window(
                        src1,
                        st1,
                        o1,
                        pic_cw,
                        pic_ch,
                        c_origin_x - LEFT_C + (ssub1_x >> 3),
                        c_origin_y - LEFT_C + (ssub1_y >> 3),
                        inner_cw,
                        inner_ch,
                        ITER_CNT,
                        &mut win_c1,
                    );
                    if let Some((pu0, su0)) = pred_u0.as_mut() {
                        let off = cy_sub * *su0 + cx_sub;
                        mc_chroma_from_window(
                            &win_c0[..search_cw * search_ch],
                            search_cw,
                            search_ch,
                            cfx0,
                            cfy0,
                            sub_cw,
                            sub_ch,
                            bit_depth,
                            &mut pu0[off..],
                            *su0,
                            tmp_mc,
                        );
                    }
                    if let Some((pu1, su1)) = pred_u1.as_mut() {
                        let off = cy_sub * *su1 + cx_sub;
                        mc_chroma_from_window(
                            &win_c1[..search_cw * search_ch],
                            search_cw,
                            search_ch,
                            cfx1,
                            cfy1,
                            sub_cw,
                            sub_ch,
                            bit_depth,
                            &mut pu1[off..],
                            *su1,
                            tmp_mc,
                        );
                    }
                }
                if need_v {
                    let (src0, o0, st0) = ref0.plane_buf(COMP_V);
                    let (src1, o1, st1) = ref1.plane_buf(COMP_V);
                    fill_and_pad_window(
                        src0,
                        st0,
                        o0,
                        pic_cw,
                        pic_ch,
                        c_origin_x - LEFT_C + (ssub0_x >> 3),
                        c_origin_y - LEFT_C + (ssub0_y >> 3),
                        inner_cw,
                        inner_ch,
                        ITER_CNT,
                        &mut win_c0,
                    );
                    fill_and_pad_window(
                        src1,
                        st1,
                        o1,
                        pic_cw,
                        pic_ch,
                        c_origin_x - LEFT_C + (ssub1_x >> 3),
                        c_origin_y - LEFT_C + (ssub1_y >> 3),
                        inner_cw,
                        inner_ch,
                        ITER_CNT,
                        &mut win_c1,
                    );
                    if let Some((pv0, sv0)) = pred_v0.as_mut() {
                        let off = cy_sub * *sv0 + cx_sub;
                        mc_chroma_from_window(
                            &win_c0[..search_cw * search_ch],
                            search_cw,
                            search_ch,
                            cfx0,
                            cfy0,
                            sub_cw,
                            sub_ch,
                            bit_depth,
                            &mut pv0[off..],
                            *sv0,
                            tmp_mc,
                        );
                    }
                    if let Some((pv1, sv1)) = pred_v1.as_mut() {
                        let off = cy_sub * *sv1 + cx_sub;
                        mc_chroma_from_window(
                            &win_c1[..search_cw * search_ch],
                            search_cw,
                            search_ch,
                            cfx1,
                            cfy1,
                            sub_cw,
                            sub_ch,
                            bit_depth,
                            &mut pv1[off..],
                            *sv1,
                            tmp_mc,
                        );
                    }
                }
            }
        }
    }
}

/* =========================================================================
 * OBMC — Overlapped Block Motion Compensation (Section 9.8.3.5, Tables 118–119)
 * ========================================================================= */

/// Section 9.8.3.5.2–3: Apply OBMC top-edge (`4 x H/2`) then left-edge (`W/2 x 4`) blending
/// in-place to uni-directional prediction buffers `pred_y`, `pred_u`, `pred_v`.
#[allow(clippy::too_many_arguments)]
pub fn apply_obmc_block(
    dpb: &Dpb,
    x_cb: usize,
    y_cb: usize,
    w: usize,
    h: usize,
    blending_set_idx: u8,
    top_motions: &[ObmcUniMotion],
    left_motions: &[ObmcUniMotion],
    bit_depth: i32,
    mut pred_y: Option<(&mut [Pel], usize)>,
    mut pred_u: Option<(&mut [Pel], usize)>,
    mut pred_v: Option<(&mut [Pel], usize)>,
    scratch: &mut MeScratch,
) {
    let max_pel = (1i32 << bit_depth) - 1;

    // Step 1: Top-edge blending (blendingDir = 0, subWidth = 4, subHeight = H/2)
    let top_h = h >> 1;
    if top_h >= 2 && top_motions.len() >= (w >> 2) {
        let chroma_blend = h >= 16;
        let w_l = obmc_weight_table(blending_set_idx, top_h);
        let eff_top_h = w_l.iter().rposition(|&wt| wt != 64).map_or(0, |i| i + 1);
        let w_c = if chroma_blend {
            obmc_weight_table(blending_set_idx, top_h >> 1)
        } else {
            &[]
        };
        let eff_top_ch = w_c.iter().rposition(|&wt| wt != 64).map_or(0, |i| i + 1);

        for (xsb, &m) in top_motions.iter().take(w >> 2).enumerate() {
            if !m.valid || m.ref_idx < 0 || m.dir == InterDir::Bi {
                continue;
            }
            let list = if m.dir == InterDir::L1 { 1usize } else { 0usize };
            let Some(ref_pic) = dpb.ref_pic(list, m.ref_idx as usize) else {
                continue;
            };
            let x_curr = x_cb + (xsb << 2);

            if eff_top_h > 0 {
                if let Some((py, sy)) = pred_y.as_mut() {
                    let obmc = &mut scratch.cand_buf[..4 * eff_top_h];
                    mc_luma_uni_with_tmp(
                        ref_pic,
                        x_curr,
                        y_cb,
                        4,
                        eff_top_h,
                        m.mv,
                        bit_depth,
                        obmc,
                        4,
                        &mut scratch.tmp_mc,
                    );
                    let x_off = xsb << 2;
                    obmc_blend_top(
                        &mut py[x_off..],
                        *sy,
                        obmc,
                        4,
                        w_l,
                        4,
                        eff_top_h,
                        max_pel,
                    );
                }
            }

            if chroma_blend && eff_top_ch > 0 {
                let cx_off = xsb << 1;
                if let Some((pu, su)) = pred_u.as_mut() {
                    let obmc = &mut scratch.cand_buf[..2 * eff_top_ch];
                    mc_chroma_uni_with_tmp(
                        ref_pic,
                        COMP_U,
                        x_curr,
                        y_cb,
                        4,
                        eff_top_ch << 1,
                        m.mv,
                        bit_depth,
                        obmc,
                        2,
                        &mut scratch.tmp_mc,
                    );
                    obmc_blend_top(
                        &mut pu[cx_off..],
                        *su,
                        obmc,
                        2,
                        w_c,
                        2,
                        eff_top_ch,
                        max_pel,
                    );
                }
                if let Some((pv, sv)) = pred_v.as_mut() {
                    let obmc = &mut scratch.cand_buf[..2 * eff_top_ch];
                    mc_chroma_uni_with_tmp(
                        ref_pic,
                        COMP_V,
                        x_curr,
                        y_cb,
                        4,
                        eff_top_ch << 1,
                        m.mv,
                        bit_depth,
                        obmc,
                        2,
                        &mut scratch.tmp_mc,
                    );
                    obmc_blend_top(
                        &mut pv[cx_off..],
                        *sv,
                        obmc,
                        2,
                        w_c,
                        2,
                        eff_top_ch,
                        max_pel,
                    );
                }
            }
        }
    }

    // Step 2: Left-edge blending (blendingDir = 1, subWidth = W/2, subHeight = 4, on Step 1 output)
    let left_w = w >> 1;
    if left_w >= 2 && left_motions.len() >= (h >> 2) {
        let chroma_blend = w >= 16;
        let w_l = obmc_weight_table(blending_set_idx, left_w);
        let w_c = if chroma_blend {
            obmc_weight_table(blending_set_idx, left_w >> 1)
        } else {
            &[]
        };
        let left_cw = left_w >> 1;

        for (ysb, &m) in left_motions.iter().take(h >> 2).enumerate() {
            if !m.valid || m.ref_idx < 0 || m.dir == InterDir::Bi {
                continue;
            }
            let list = if m.dir == InterDir::L1 { 1usize } else { 0usize };
            let Some(ref_pic) = dpb.ref_pic(list, m.ref_idx as usize) else {
                continue;
            };
            let y_curr = y_cb + (ysb << 2);

            if let Some((py, sy)) = pred_y.as_mut() {
                let obmc = &mut scratch.cand_buf[..left_w * 4];
                mc_luma_uni_with_tmp(
                    ref_pic,
                    x_cb,
                    y_curr,
                    left_w,
                    4,
                    m.mv,
                    bit_depth,
                    obmc,
                    left_w,
                    &mut scratch.tmp_mc,
                );
                let y_off = (ysb << 2) * *sy;
                obmc_blend_left(
                    &mut py[y_off..],
                    *sy,
                    obmc,
                    left_w,
                    w_l,
                    left_w,
                    4,
                    max_pel,
                );
            }

            if chroma_blend {
                let cy_off = ysb << 1;
                if let Some((pu, su)) = pred_u.as_mut() {
                    let obmc = &mut scratch.cand_buf[..left_cw * 2];
                    mc_chroma_uni_with_tmp(
                        ref_pic,
                        COMP_U,
                        x_cb,
                        y_curr,
                        left_w,
                        4,
                        m.mv,
                        bit_depth,
                        obmc,
                        left_cw,
                        &mut scratch.tmp_mc,
                    );
                    obmc_blend_left(
                        &mut pu[cy_off * *su..],
                        *su,
                        obmc,
                        left_cw,
                        w_c,
                        left_cw,
                        2,
                        max_pel,
                    );
                }
                if let Some((pv, sv)) = pred_v.as_mut() {
                    let obmc = &mut scratch.cand_buf[..left_cw * 2];
                    mc_chroma_uni_with_tmp(
                        ref_pic,
                        COMP_V,
                        x_cb,
                        y_curr,
                        left_w,
                        4,
                        m.mv,
                        bit_depth,
                        obmc,
                        left_cw,
                        &mut scratch.tmp_mc,
                    );
                    obmc_blend_left(
                        &mut pv[cy_off * *sv..],
                        *sv,
                        obmc,
                        left_cw,
                        w_c,
                        left_cw,
                        2,
                        max_pel,
                    );
                }
            }
        }
    }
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
            let src_base = ((iy + margin) as usize) * src_stride + ((ix + margin) as usize);
            mc_luma_h(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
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

    let fh = &AVS3_LUMA_FILTER_16[dx];
    let fv = &AVS3_LUMA_FILTER_16[dy];
    let tmp_h = h + 7;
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
            &mut tmp_mc[..tmp_h * w],
        );
        return;
    }

    let tmp = &mut tmp_mc[..tmp_h * w];
    let shift1 = bit_depth - 8;
    let offset1 = (1i32 << shift1) >> 1;
    let shift2 = 20 - bit_depth;
    let offset2 = 1i32 << (19 - bit_depth);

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
        let f = &AVS3_CHROMA_FILTER_32[dy];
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

    let fh = &AVS3_CHROMA_FILTER_32[dx];
    let fv = &AVS3_CHROMA_FILTER_32[dy];
    let tmp_h = ch + 3;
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
    pred_y: Option<(&mut [Pel], usize)>,
    pred_u: Option<(&mut [Pel], usize)>,
    pred_v: Option<(&mut [Pel], usize)>,
    scratch: &mut MeScratch,
) {
    mc_affine_block_bgc(
        dpb,
        x_e,
        y_e,
        w,
        h,
        inter_dir,
        ref_idx,
        subblock_size,
        mv_l0,
        mv_l1,
        None,
        bit_depth,
        pred_y,
        pred_u,
        pred_v,
        scratch,
    );
}

/// Affine subblock motion compensation with optional BGC (`Sec 9.8.4.2`) applied on Bi subblocks.
#[allow(clippy::too_many_arguments)]
pub fn mc_affine_block_bgc(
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
    bgc_idx: Option<u8>,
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
                        if let Some(bidx) = bgc_idx {
                            bi_pred_avg_bgc(
                                &mut py[dst_off..],
                                *sy_stride,
                                buf1,
                                sb,
                                sb,
                                sb,
                                bidx,
                                bit_depth,
                            );
                        } else {
                            bi_pred_avg(&mut py[dst_off..], *sy_stride, buf1, sb, sb, sb);
                        }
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
                        if let Some(bidx) = bgc_idx {
                            bi_pred_avg_bgc(
                                &mut pc[dst_off..],
                                sc_stride,
                                cbuf1,
                                cw_sub,
                                cw_sub,
                                ch_sub,
                                bidx,
                                bit_depth,
                            );
                        } else {
                            bi_pred_avg(
                                &mut pc[dst_off..],
                                sc_stride,
                                cbuf1,
                                cw_sub,
                                cw_sub,
                                ch_sub,
                            );
                        }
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
    let a = mvd.unsigned_abs();
    if a == 0 {
        return 1;
    }
    2 + 2 * (31 - (a + 1).leading_zeros()) as i32
}

/// 16-phase Qpel geometric midpoint mapping indexed by `(yf << 2) | xf`.
/// Entry: `(plane_a, dx_a, dy_a, plane_b, dx_b, dy_b)` where plane is:
/// `0 = Full (y_buf)`, `1 = H (2,0)`, `2 = V (0,2)`, `3 = HV (2,2)`.
const QPEL_MIDPOINT: [(u8, usize, usize, u8, usize, usize); 16] = [
    // yf = 0
    (0, 0, 0, 0, 0, 0), // (0, 0): F
    (0, 0, 0, 1, 0, 0), // (1, 0): (F, H)
    (1, 0, 0, 1, 0, 0), // (2, 0): H
    (1, 0, 0, 0, 1, 0), // (3, 0): (H, F+x1)
    // yf = 1
    (0, 0, 0, 2, 0, 0), // (0, 1): (F, V)
    (1, 0, 0, 2, 0, 0), // (1, 1): (H, V)
    (1, 0, 0, 3, 0, 0), // (2, 1): (H, HV)
    (1, 0, 0, 2, 1, 0), // (3, 1): (H, V+x1)
    // yf = 2
    (2, 0, 0, 2, 0, 0), // (0, 2): V
    (2, 0, 0, 3, 0, 0), // (1, 2): (V, HV)
    (3, 0, 0, 3, 0, 0), // (2, 2): HV
    (3, 0, 0, 2, 1, 0), // (3, 2): (HV, V+x1)
    // yf = 3
    (2, 0, 0, 0, 0, 1), // (0, 3): (V, F+y1)
    (2, 0, 0, 1, 0, 1), // (1, 3): (V, H+y1)
    (3, 0, 0, 1, 0, 1), // (2, 3): (HV, H+y1)
    (1, 0, 1, 2, 1, 0), // (3, 3): (H+y1, V+x1)
];

#[inline]
fn hpel_plane_u16(pic: &Avs3Pic, idx: u8) -> &[Pel] {
    match idx {
        0 => &pic.y_buf,
        1 => &pic.hpel_y[0],
        2 => &pic.hpel_y[1],
        _ => &pic.hpel_y[2],
    }
}

#[inline]
fn hpel_plane_u8(pic: &Avs3Pic, idx: u8) -> &[u8] {
    match idx {
        0 => &pic.y_buf_u8,
        1 => &pic.hpel_u8[0],
        2 => &pic.hpel_u8[1],
        _ => &pic.hpel_u8[2],
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sad_subpel_fast(
    orig_pic: &Avs3Pic,
    ref_pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mv: Mv,
    bit_depth: i32,
    scratch: &mut MeScratch,
) -> u64 {
    let fx = ((x as i32) << 2) + (mv.x as i32);
    let fy = ((y as i32) << 2) + (mv.y as i32);
    let ix = fx >> 2;
    let iy = fy >> 2;
    let xf = (fx & 3) as usize;
    let yf = (fy & 3) as usize;

    if ref_pic.has_hpel() {
        let hm = ref_pic.hpel_margin as i32;
        let margin = ref_pic.margin_y as i32;
        let ref_w = ref_pic.coded_w as i32;
        let ref_h = ref_pic.coded_h as i32;
        let o_stride = orig_pic.stride_y;
        let r_stride = ref_pic.stride_y;
        let o_base = orig_pic.y_origin + y * o_stride + x;
        let use_u8 = orig_pic.has_y_u8() && ref_pic.has_y_u8() && ref_pic.has_hpel_u8();

        if (xf & 1) == 0 && (yf & 1) == 0 {
            let lim = if xf == 0 && yf == 0 { margin } else { hm };
            if ix >= -lim
                && ix + (w as i32) <= ref_w + lim
                && iy >= -lim
                && iy + (h as i32) <= ref_h + lim
            {
                let pidx = (((yf >> 1) << 1) | (xf >> 1)) as u8;
                let r_base = ((iy + margin) as usize) * r_stride + ((ix + margin) as usize);
                return if use_u8 {
                    sad_u8(
                        &orig_pic.y_buf_u8[o_base..],
                        o_stride,
                        &hpel_plane_u8(ref_pic, pidx)[r_base..],
                        r_stride,
                        w,
                        h,
                    ) as u64
                } else {
                    sad_u16(
                        &orig_pic.y_buf[o_base..],
                        o_stride,
                        &hpel_plane_u16(ref_pic, pidx)[r_base..],
                        r_stride,
                        w,
                        h,
                    ) as u64
                };
            }
        } else if ix >= -hm
            && ix + (w as i32) + 1 <= ref_w + hm
            && iy >= -hm
            && iy + (h as i32) + 1 <= ref_h + hm
        {
            let (pa, dxa, dya, pb, dxb, dyb) = QPEL_MIDPOINT[(yf << 2) | xf];
            let bx = (ix + margin) as usize;
            let by = (iy + margin) as usize;
            let off_a = (by + dya) * r_stride + (bx + dxa);
            let off_b = (by + dyb) * r_stride + (bx + dxb);
            return if use_u8 {
                bi_pred_sad_u8(
                    &orig_pic.y_buf_u8[o_base..],
                    o_stride,
                    &hpel_plane_u8(ref_pic, pa)[off_a..],
                    r_stride,
                    &hpel_plane_u8(ref_pic, pb)[off_b..],
                    r_stride,
                    w,
                    h,
                ) as u64
            } else {
                bi_pred_sad_u16(
                    &orig_pic.y_buf[o_base..],
                    o_stride,
                    &hpel_plane_u16(ref_pic, pa)[off_a..],
                    r_stride,
                    &hpel_plane_u16(ref_pic, pb)[off_b..],
                    r_stride,
                    w,
                    h,
                ) as u64
            };
        }
    }

    let area = w * h;
    mc_luma_uni_with_tmp(
        ref_pic,
        x,
        y,
        w,
        h,
        mv,
        bit_depth,
        &mut scratch.pred_buf[..area],
        w,
        &mut scratch.tmp_mc,
    );
    sad_block_pic_buf(orig_pic, x, y, &scratch.pred_buf[..area], w, h)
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
        let mut pts = [(0i32, 0i32); 24];
        let mut n_pts = 0usize;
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
                pts[n_pts] = (cx, cy);
                n_pts += 1;
            }
        }

        let h4 = h >> 2;
        let o_stride = orig_pic.stride_y;
        let r_stride = ref_pic.stride_y;
        let o_base = orig_pic.y_origin + y * o_stride + x;
        let ref_w = ref_pic.coded_w as i32;
        let ref_h = ref_pic.coded_h as i32;
        let margin = ref_pic.margin_y as i32;
        let use_u8 = orig_pic.has_y_u8() && ref_pic.has_y_u8();
        let wi = w as i32;
        let hi = h as i32;

        let mut p_idx = 0usize;
        while p_idx < n_pts {
            if p_idx + 4 <= n_pts {
                let mut all_in = true;
                let mut r_offs = [0usize; 4];
                for k in 0..4 {
                    let (cx, cy) = pts[p_idx + k];
                    let rx0 = xi + cx;
                    let ry0 = yi + cy;
                    if rx0 < -margin
                        || rx0 + wi > ref_w + margin
                        || ry0 < -margin
                        || ry0 + hi > ref_h + margin
                    {
                        all_in = false;
                        break;
                    }
                    r_offs[k] = ((ry0 + margin) as usize) * r_stride + ((rx0 + margin) as usize);
                }
                if all_in {
                    let sads = if use_u8 {
                        let rb = &ref_pic.y_buf_u8;
                        sad_x4_u8(
                            &orig_pic.y_buf_u8[o_base..],
                            o_stride * 4,
                            [
                                &rb[r_offs[0]..],
                                &rb[r_offs[1]..],
                                &rb[r_offs[2]..],
                                &rb[r_offs[3]..],
                            ],
                            r_stride * 4,
                            w,
                            h4,
                        )
                    } else {
                        let rb = &ref_pic.y_buf;
                        sad_x4_u16(
                            &orig_pic.y_buf[o_base..],
                            o_stride * 4,
                            [
                                &rb[r_offs[0]..],
                                &rb[r_offs[1]..],
                                &rb[r_offs[2]..],
                                &rb[r_offs[3]..],
                            ],
                            r_stride * 4,
                            w,
                            h4,
                        )
                    };
                    for k in 0..4 {
                        let (cx, cy) = pts[p_idx + k];
                        let cmv = Mv::new((cx << 2) as i16, (cy << 2) as i16);
                        let c = ((sads[k] as u64) << 2) + mv_rate_cost(cmv, mvp, lambda_mv);
                        if c < coarse_best_cost {
                            coarse_best_cost = c;
                            coarse_best_x = cx;
                            coarse_best_y = cy;
                        }
                    }
                    p_idx += 4;
                    continue;
                }
            }
            let (cx, cy) = pts[p_idx];
            let cmv = Mv::new((cx << 2) as i16, (cy << 2) as i16);
            let c = sad_int_pel_coarse4(orig_pic, ref_pic, x, y, w, h, cx, cy)
                + mv_rate_cost(cmv, mvp, lambda_mv);
            if c < coarse_best_cost {
                coarse_best_cost = c;
                coarse_best_x = cx;
                coarse_best_y = cy;
            }
            p_idx += 1;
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

    let o_stride = orig_pic.stride_y;
    let r_stride = ref_pic.stride_y;
    let o_base = orig_pic.y_origin + y * o_stride + x;
    let ref_w = ref_pic.coded_w as i32;
    let ref_h = ref_pic.coded_h as i32;
    let margin = ref_pic.margin_y as i32;
    let use_u8 = orig_pic.has_y_u8() && ref_pic.has_y_u8();
    let wi = w as i32;
    let hi = h as i32;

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
            let all_legal = cur_x - step >= min_ix
                && cur_x + step <= max_ix
                && cur_y - step >= min_iy
                && cur_y + step <= max_iy;
            let all_in_margin = all_legal
                && xi + cur_x - step >= -margin
                && xi + cur_x + step + wi <= ref_w + margin
                && yi + cur_y - step >= -margin
                && yi + cur_y + step + hi <= ref_h + margin;
            if all_in_margin {
                let nxs = [cur_x - step, cur_x + step, cur_x, cur_x];
                let nys = [cur_y, cur_y, cur_y - step, cur_y + step];
                let r_offs = [
                    ((yi + nys[0] + margin) as usize) * r_stride + ((xi + nxs[0] + margin) as usize),
                    ((yi + nys[1] + margin) as usize) * r_stride + ((xi + nxs[1] + margin) as usize),
                    ((yi + nys[2] + margin) as usize) * r_stride + ((xi + nxs[2] + margin) as usize),
                    ((yi + nys[3] + margin) as usize) * r_stride + ((xi + nxs[3] + margin) as usize),
                ];
                let sads = if use_u8 {
                    let rb = &ref_pic.y_buf_u8;
                    sad_x4_u8(
                        &orig_pic.y_buf_u8[o_base..],
                        o_stride,
                        [
                            &rb[r_offs[0]..],
                            &rb[r_offs[1]..],
                            &rb[r_offs[2]..],
                            &rb[r_offs[3]..],
                        ],
                        r_stride,
                        w,
                        h,
                    )
                } else {
                    let rb = &ref_pic.y_buf;
                    sad_x4_u16(
                        &orig_pic.y_buf[o_base..],
                        o_stride,
                        [
                            &rb[r_offs[0]..],
                            &rb[r_offs[1]..],
                            &rb[r_offs[2]..],
                            &rb[r_offs[3]..],
                        ],
                        r_stride,
                        w,
                        h,
                    )
                };
                for d in 0..4 {
                    let nmv = Mv::new((nxs[d] << 2) as i16, (nys[d] << 2) as i16);
                    let c = (sads[d] as u64) + mv_rate_cost(nmv, mvp, lambda_mv);
                    if c < best_cost {
                        best_cost = c;
                        best_ix = nxs[d];
                        best_iy = nys[d];
                        improved = true;
                    }
                }
            } else {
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
    }

    best_mv = Mv::new((best_ix << 2) as i16, (best_iy << 2) as i16);
    if me_subpel == MeSubpel::None {
        return (best_mv, best_cost);
    }

    /* Subpel refinement (Hpel-cached 4-way SAD + fused Qpel midpoint SAD; zero-alloc fallback) */
    if ((mvp.x & 3) != 0 || (mvp.y & 3) != 0) && mv_respects_max_ref_x(x, w, mvp, max_ref_x) {
        let c = sad_subpel_fast(orig_pic, ref_pic, x, y, w, h, mvp, bit_depth, scratch)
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

    let has_hpel = ref_pic.has_hpel();
    let hm = ref_pic.hpel_margin as i32;
    let use_hpel_u8 = use_u8 && ref_pic.has_hpel_u8();

    for &scale in scales {
        let center = best_mv;
        if scale == 2 && has_hpel && (center.x & 1) == 0 && (center.y & 1) == 0 {
            for chunk in offsets.chunks_exact(4) {
                let mut cands = [Mv::ZERO; 4];
                let mut pidxs = [0u8; 4];
                let mut r_offs = [0usize; 4];
                let mut all_ok = true;
                for (k, &(ox, oy)) in chunk.iter().enumerate() {
                    let nx = center.x as i32 + ox * 2;
                    let ny = center.y as i32 + oy * 2;
                    if !(-32768..=32767).contains(&nx) || !(-32768..=32767).contains(&ny) {
                        all_ok = false;
                        break;
                    }
                    let cand = Mv::new(nx as i16, ny as i16);
                    if !mv_respects_max_ref_x(x, w, cand, max_ref_x) {
                        all_ok = false;
                        break;
                    }
                    let fx = (xi << 2) + nx;
                    let fy = (yi << 2) + ny;
                    let ix = fx >> 2;
                    let iy = fy >> 2;
                    if ix < -hm || ix + wi > ref_w + hm || iy < -hm || iy + hi > ref_h + hm {
                        all_ok = false;
                        break;
                    }
                    let xf = (fx & 3) as usize;
                    let yf = (fy & 3) as usize;
                    cands[k] = cand;
                    pidxs[k] = (((yf >> 1) << 1) | (xf >> 1)) as u8;
                    r_offs[k] = ((iy + margin) as usize) * r_stride + ((ix + margin) as usize);
                }
                if all_ok {
                    let sads = if use_hpel_u8 {
                        sad_x4_u8(
                            &orig_pic.y_buf_u8[o_base..],
                            o_stride,
                            [
                                &hpel_plane_u8(ref_pic, pidxs[0])[r_offs[0]..],
                                &hpel_plane_u8(ref_pic, pidxs[1])[r_offs[1]..],
                                &hpel_plane_u8(ref_pic, pidxs[2])[r_offs[2]..],
                                &hpel_plane_u8(ref_pic, pidxs[3])[r_offs[3]..],
                            ],
                            r_stride,
                            w,
                            h,
                        )
                    } else {
                        sad_x4_u16(
                            &orig_pic.y_buf[o_base..],
                            o_stride,
                            [
                                &hpel_plane_u16(ref_pic, pidxs[0])[r_offs[0]..],
                                &hpel_plane_u16(ref_pic, pidxs[1])[r_offs[1]..],
                                &hpel_plane_u16(ref_pic, pidxs[2])[r_offs[2]..],
                                &hpel_plane_u16(ref_pic, pidxs[3])[r_offs[3]..],
                            ],
                            r_stride,
                            w,
                            h,
                        )
                    };
                    for k in 0..4 {
                        let c = (sads[k] as u64) + mv_rate_cost(cands[k], mvp, lambda_mv);
                        if c < best_cost {
                            best_cost = c;
                            best_mv = cands[k];
                        }
                    }
                    continue;
                }
                for &(ox, oy) in chunk {
                    let nx = center.x as i32 + ox * 2;
                    let ny = center.y as i32 + oy * 2;
                    if !(-32768..=32767).contains(&nx) || !(-32768..=32767).contains(&ny) {
                        continue;
                    }
                    let cand = Mv::new(nx as i16, ny as i16);
                    if !mv_respects_max_ref_x(x, w, cand, max_ref_x) {
                        continue;
                    }
                    let c = sad_subpel_fast(orig_pic, ref_pic, x, y, w, h, cand, bit_depth, scratch)
                        + mv_rate_cost(cand, mvp, lambda_mv);
                    if c < best_cost {
                        best_cost = c;
                        best_mv = cand;
                    }
                }
            }
        } else {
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
                let c = sad_subpel_fast(orig_pic, ref_pic, x, y, w, h, cand, bit_depth, scratch)
                    + mv_rate_cost(cand, mvp, lambda_mv);
                if c < best_cost {
                    best_cost = c;
                    best_mv = cand;
                }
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

enum BiCand<'a> {
    Cached(&'a [Pel], usize),
    InBuf,
}

#[inline]
fn copy_strided_to_contig(src: &[Pel], src_stride: usize, dst: &mut [Pel], w: usize, h: usize) {
    for j in 0..h {
        let s0 = j * src_stride;
        let d0 = j * w;
        dst[d0..d0 + w].copy_from_slice(&src[s0..s0 + w]);
    }
}

/// Resolve a luma bi-pred candidate block with zero-copy cached integer/half-pel slices,
/// fast `avg_pel_u16` Qpel midpoint synthesis into `cand_buf`, or exact 8-tap fallback.
#[allow(clippy::too_many_arguments)]
#[inline]
fn resolve_bi_cand<'a>(
    ref_pic: &'a Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mv: Mv,
    bit_depth: i32,
    cand_buf: &mut [Pel],
    tmp_mc: &mut [i32],
) -> BiCand<'a> {
    let fx = ((x as i32) << 2) + (mv.x as i32);
    let fy = ((y as i32) << 2) + (mv.y as i32);
    let ix = fx >> 2;
    let iy = fy >> 2;
    let xf = (fx & 3) as usize;
    let yf = (fy & 3) as usize;
    let margin = ref_pic.margin_y as i32;
    let ref_w = ref_pic.coded_w as i32;
    let ref_h = ref_pic.coded_h as i32;
    let r_stride = ref_pic.stride_y;

    if xf == 0 && yf == 0 {
        if ix >= -margin
            && ix + (w as i32) <= ref_w + margin
            && iy >= -margin
            && iy + (h as i32) <= ref_h + margin
        {
            let base = ((iy + margin) as usize) * r_stride + ((ix + margin) as usize);
            return BiCand::Cached(&ref_pic.y_buf[base..], r_stride);
        }
    } else if ref_pic.has_hpel() {
        let hm = ref_pic.hpel_margin as i32;
        if (xf & 1) == 0 && (yf & 1) == 0 {
            if ix >= -hm
                && ix + (w as i32) <= ref_w + hm
                && iy >= -hm
                && iy + (h as i32) <= ref_h + hm
            {
                let pidx = (((yf >> 1) << 1) | (xf >> 1)) as u8;
                let base = ((iy + margin) as usize) * r_stride + ((ix + margin) as usize);
                return BiCand::Cached(&hpel_plane_u16(ref_pic, pidx)[base..], r_stride);
            }
        } else if ix >= -hm
            && ix + (w as i32) + 1 <= ref_w + hm
            && iy >= -hm
            && iy + (h as i32) + 1 <= ref_h + hm
        {
            let (pa, dxa, dya, pb, dxb, dyb) = QPEL_MIDPOINT[(yf << 2) | xf];
            let bx = (ix + margin) as usize;
            let by = (iy + margin) as usize;
            let off_a = (by + dya) * r_stride + (bx + dxa);
            let off_b = (by + dyb) * r_stride + (bx + dxb);
            let area = w * h;
            avg_pel_u16(
                &mut cand_buf[..area],
                w,
                &hpel_plane_u16(ref_pic, pa)[off_a..],
                r_stride,
                &hpel_plane_u16(ref_pic, pb)[off_b..],
                r_stride,
                w,
                h,
            );
            return BiCand::InBuf;
        }
    }

    let area = w * h;
    mc_luma_uni_with_tmp(
        ref_pic,
        x,
        y,
        w,
        h,
        mv,
        bit_depth,
        &mut cand_buf[..area],
        w,
        tmp_mc,
    );
    BiCand::InBuf
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn bi_pred_sad_strided(
    orig_pic: &Avs3Pic,
    x: usize,
    y: usize,
    p0: &[Pel],
    s0: usize,
    p1: &[Pel],
    s1: usize,
    w: usize,
    h: usize,
) -> u64 {
    let o_stride = orig_pic.stride_y;
    let o_base = orig_pic.y_origin + y * o_stride + x;
    bi_pred_sad_u16(&orig_pic.y_buf[o_base..], o_stride, p0, s0, p1, s1, w, h) as u64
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

    match resolve_bi_cand(
        ref0,
        x,
        y,
        w,
        h,
        mv0,
        bit_depth,
        &mut scratch.pred0[..area],
        &mut scratch.tmp_mc,
    ) {
        BiCand::Cached(src, ss) => copy_strided_to_contig(src, ss, &mut scratch.pred0[..area], w, h),
        BiCand::InBuf => {}
    }
    match resolve_bi_cand(
        ref1,
        x,
        y,
        w,
        h,
        mv1,
        bit_depth,
        &mut scratch.pred1[..area],
        &mut scratch.tmp_mc,
    ) {
        BiCand::Cached(src, ss) => copy_strided_to_contig(src, ss, &mut scratch.pred1[..area], w, h),
        BiCand::InBuf => {}
    }

    let mut best_cost = bi_pred_sad_strided(
        orig_pic,
        x,
        y,
        &scratch.pred0[..area],
        w,
        &scratch.pred1[..area],
        w,
        w,
        h,
    ) + mv_rate_cost(mv0, mvp0, lambda_mv)
        + mv_rate_cost(mv1, mvp1, lambda_mv);

    const OFFS: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

    for _ in 0..iters {
        let mut any_improved = false;
        for scale in [2i32, 1i32] {
            let c0 = mv0;
            let r1_cost = mv_rate_cost(mv1, mvp1, lambda_mv);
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
                let cand = resolve_bi_cand(
                    ref0,
                    x,
                    y,
                    w,
                    h,
                    nmv,
                    bit_depth,
                    &mut scratch.cand_buf[..area],
                    &mut scratch.tmp_mc,
                );
                let sad = match cand {
                    BiCand::Cached(src, ss) => bi_pred_sad_strided(
                        orig_pic,
                        x,
                        y,
                        src,
                        ss,
                        &scratch.pred1[..area],
                        w,
                        w,
                        h,
                    ),
                    BiCand::InBuf => bi_pred_sad_strided(
                        orig_pic,
                        x,
                        y,
                        &scratch.cand_buf[..area],
                        w,
                        &scratch.pred1[..area],
                        w,
                        w,
                        h,
                    ),
                };
                let cost = sad + mv_rate_cost(nmv, mvp0, lambda_mv) + r1_cost;
                if cost < best_cost {
                    best_cost = cost;
                    mv0 = nmv;
                    match cand {
                        BiCand::Cached(src, ss) => {
                            copy_strided_to_contig(src, ss, &mut scratch.pred0[..area], w, h);
                        }
                        BiCand::InBuf => {
                            std::mem::swap(&mut scratch.pred0, &mut scratch.cand_buf);
                        }
                    }
                    any_improved = true;
                }
            }

            let c1 = mv1;
            let r0_cost = mv_rate_cost(mv0, mvp0, lambda_mv);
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
                let cand = resolve_bi_cand(
                    ref1,
                    x,
                    y,
                    w,
                    h,
                    nmv,
                    bit_depth,
                    &mut scratch.cand_buf[..area],
                    &mut scratch.tmp_mc,
                );
                let sad = match cand {
                    BiCand::Cached(src, ss) => bi_pred_sad_strided(
                        orig_pic,
                        x,
                        y,
                        &scratch.pred0[..area],
                        w,
                        src,
                        ss,
                        w,
                        h,
                    ),
                    BiCand::InBuf => bi_pred_sad_strided(
                        orig_pic,
                        x,
                        y,
                        &scratch.pred0[..area],
                        w,
                        &scratch.cand_buf[..area],
                        w,
                        w,
                        h,
                    ),
                };
                let cost = sad + r0_cost + mv_rate_cost(nmv, mvp1, lambda_mv);
                if cost < best_cost {
                    best_cost = cost;
                    mv1 = nmv;
                    match cand {
                        BiCand::Cached(src, ss) => {
                            copy_strided_to_contig(src, ss, &mut scratch.pred1[..area], w, h);
                        }
                        BiCand::InBuf => {
                            std::mem::swap(&mut scratch.pred1, &mut scratch.cand_buf);
                        }
                    }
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
        let c0 = resolve_bi_cand(
            ref0,
            x,
            y,
            w,
            h,
            mv0,
            bit_depth,
            &mut sc.pred0[..area],
            &mut sc.tmp_mc,
        );
        let c1 = resolve_bi_cand(
            ref1,
            x,
            y,
            w,
            h,
            mv1,
            bit_depth,
            &mut sc.pred1[..area],
            &mut sc.tmp_mc,
        );
        let (p0, s0) = match c0 {
            BiCand::Cached(src, ss) => (src, ss),
            BiCand::InBuf => (&sc.pred0[..area], w),
        };
        let (p1, s1) = match c1 {
            BiCand::Cached(src, ss) => (src, ss),
            BiCand::InBuf => (&sc.pred1[..area], w),
        };
        let sad = bi_pred_sad_strided(orig_pic, x, y, p0, s0, p1, s1, w, h);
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

        // Exhaustive bit-exact check: static OnceLock LUT == scalar formula for all 56 indices x 16 sizes x B(0/1)/P(0/1)
        let mut sy = vec![0u8; 64 * 64];
        let mut suv = vec![0u8; 32 * 32];
        for &w in &AWP_SIZES {
            for &h in &AWP_SIZES {
                let area_y = w * h;
                let area_c = (w >> 1) * (h >> 1);
                for &pt in &[PicType::B, PicType::P] {
                    for &refine in &[0u8, 1u8] {
                        for idx in 0u8..56 {
                            compute_awp_weights_scalar(
                                idx,
                                w,
                                h,
                                pt,
                                refine,
                                &mut sy[..area_y],
                                &mut suv[..area_c],
                            );
                            let (ly, luv) = awp_weights_lut(idx, w, h, pt, refine);
                            assert_eq!(ly, &sy[..area_y], "AWP LUT Y mismatch {w}x{h} {pt:?} r={refine} idx={idx}");
                            assert_eq!(luv, &suv[..area_c], "AWP LUT UV mismatch {w}x{h} {pt:?} r={refine} idx={idx}");
                        }
                    }
                }
            }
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

    #[test]
    fn test_apply_bgc_block_and_fused_bi() {
        for &bd in &[8i32, 10i32] {
            let max_pel = (1i32 << bd) - 1;
            let p0: Vec<Pel> = (0..64)
                .map(|i| ((i * 19 + 7) % (max_pel + 1)) as Pel)
                .collect();
            let p1: Vec<Pel> = (0..64)
                .map(|i| (max_pel - (i * 13 % (max_pel + 1))) as Pel)
                .collect();
            for idx in 0u8..=1 {
                let mut comb: Vec<Pel> = p0
                    .iter()
                    .zip(p1.iter())
                    .map(|(&a, &b)| ((i32::from(a) + i32::from(b) + 1) >> 1) as Pel)
                    .collect();
                let mut fused = p0.clone();
                apply_bgc_block(&p0, &p1, &mut comb, 8, 8, idx, bd);
                bi_pred_avg_bgc(&mut fused, 8, &p1, 8, 8, 8, idx, bd);
                assert_eq!(comb, fused, "apply_bgc_block vs bi_pred_avg_bgc mismatch bd={bd} idx={idx}");
                for i in 0..64 {
                    let a = i32::from(p0[i]);
                    let b = i32::from(p1[i]);
                    let g = if idx == 1 { (a - b) >> 3 } else { (b - a) >> 3 };
                    let expected = clip3(0, max_pel, ((a + b + 1) >> 1) + g) as Pel;
                    assert_eq!(comb[i], expected);
                }
            }
        }
        // Explicitly test signed negative shift rounding: (-1) >> 3 == -1, (-9) >> 3 == -2
        let p0 = [100u16, 100u16];
        let p1 = [101u16, 109u16];
        let mut c1 = [101u16, 105u16];
        apply_bgc_block(&p0, &p1, &mut c1, 2, 1, 1, 8);
        assert_eq!(c1, [100u16, 103u16]);
    }

    #[test]
    fn test_bio_grad_and_apply_bio_block() {
        assert!(refs_opposite_sides(0, 8, 4));
        assert!(refs_dmvr_symmetric(0, 8, 4));
        assert!(!refs_dmvr_symmetric(0, 6, 4));
        assert!(!refs_opposite_sides(0, 2, 4));

        for &bd in &[8i32, 10i32] {
            let shift = bd - 8;
            let max_pel = (1i32 << bd) - 1;
            let mut ref0 = Avs3Pic::new(64, 64, 64, bd, false);
            let mut ref1 = Avs3Pic::new(64, 64, 64, bd, false);
            // Parabolic texture shifted +-1 pel between ref0 and ref1
            let tex = |x: i32, y: i32| -> Pel {
                let d = (x - 32) * (x - 32) + (y - 32) * (y - 32);
                clip3(0, max_pel, (200 - (d >> 2)) << shift) as Pel
            };
            for y in 0..64 {
                let r0 = ref0.y_row_mut(y as isize);
                let r1 = ref1.y_row_mut(y as isize);
                for x in 0..64 {
                    r0[x] = tex(x as i32 + 1, y as i32);
                    r1[x] = tex(x as i32 - 1, y as i32);
                }
            }
            pic_pad_border(&mut ref0);
            pic_pad_border(&mut ref1);

            let mut scratch = MeScratch::new();
            let mut p0 = vec![0 as Pel; 16 * 16];
            let mut p1 = vec![0 as Pel; 16 * 16];
            let mut dst = vec![0 as Pel; 16 * 16];
            mc_luma_uni_with_tmp(&ref0, 24, 24, 16, 16, Mv::new(1, 2), bd, &mut p0, 16, &mut scratch.tmp_mc);
            mc_luma_uni_with_tmp(&ref1, 24, 24, 16, 16, Mv::new(-1, -2), bd, &mut p1, 16, &mut scratch.tmp_mc);
            mc_luma_bio_grad(&ref0, 24, 24, 16, 16, Mv::new(1, 2), &mut scratch.grad_x0, &mut scratch.grad_y0, 16, &mut scratch.tmp_mc);
            mc_luma_bio_grad(&ref1, 24, 24, 16, 16, Mv::new(-1, -2), &mut scratch.grad_x1, &mut scratch.grad_y1, 16, &mut scratch.tmp_mc);

            apply_bio_block(
                &p0, 16, &p1, 16,
                &scratch.grad_x0, &scratch.grad_y0,
                &scratch.grad_x1, &scratch.grad_y1,
                16, &mut dst, 16, 16, 16, bd,
            );
            assert!(dst.iter().all(|&v| i32::from(v) <= max_pel));

            // Flat zero-gradient block must match exact standard bi-pred average
            let flat0 = vec![(120 << shift) as Pel; 16];
            let flat1 = vec![(140 << shift) as Pel; 16];
            let zeros = vec![0i32; 16];
            let mut flat_out = vec![0 as Pel; 16];
            apply_bio_block(&flat0, 4, &flat1, 4, &zeros, &zeros, &zeros, &zeros, 4, &mut flat_out, 4, 4, 4, bd);
            assert!(flat_out.iter().all(|&v| v == ((130 << shift) as Pel)));
        }
    }

    #[test]
    fn test_dmvr_refinement_and_subpel_8b_10b() {
        // Verify parabolic subpel refinement symmetry & zero-denom guard
        assert_eq!(dmvr_subpel_refine(100, 100, 100), 0);
        assert_eq!(dmvr_subpel_refine(100, 100, 150), -2);
        assert_eq!(dmvr_subpel_refine(150, 100, 100), 2);
        assert_eq!(dmvr_subpel_refine(120, 100, 120), 0);

        for &bd in &[8i32, 10i32] {
            let shift = bd - 8;
            let max_pel = (1i32 << bd) - 1;
            let mut ref0 = Avs3Pic::new(96, 96, 64, bd, false);
            let mut ref1 = Avs3Pic::new(96, 96, 64, bd, false);
            let pat = |x: i32, y: i32| -> Pel {
                let v = 128 + (((x * 11 + y * 7) & 31) - 16) * 4;
                clip3(0, max_pel, v << shift) as Pel
            };
            // Ground-truth symmetric shift of +1 pel in L0, -1 pel in L1
            for y in 0..96 {
                let r0 = ref0.y_row_mut(y as isize);
                let r1 = ref1.y_row_mut(y as isize);
                for x in 0..96 {
                    r0[x] = pat(x as i32 - 1, y as i32);
                    r1[x] = pat(x as i32 + 1, y as i32);
                }
            }
            for cy in 0..48 {
                let u0 = ref0.u_row_mut(cy as isize);
                let u1 = ref1.u_row_mut(cy as isize);
                for cx in 0..48 {
                    u0[cx] = ((110 + ((cx + cy) & 15)) << shift).min(max_pel as usize) as Pel;
                    u1[cx] = ((110 + ((cx + cy) & 15)) << shift).min(max_pel as usize) as Pel;
                }
            }
            pic_pad_border(&mut ref0);
            pic_pad_border(&mut ref1);

            let mut scratch = MeScratch::new();
            let mut py0 = vec![0 as Pel; 32 * 32];
            let mut py1 = vec![0 as Pel; 32 * 32];
            let mut pu0 = vec![0 as Pel; 16 * 16];
            let mut pu1 = vec![0 as Pel; 16 * 16];
            mc_dmvr_block(
                &ref0, &ref1, 16, 16, 32, 32, Mv::ZERO, Mv::ZERO, bd,
                Some((&mut py0, 32)), Some((&mut py1, 32)),
                Some((&mut pu0, 16)), Some((&mut pu1, 16)),
                None, None,
                Some((
                    &mut scratch.grad_x0,
                    &mut scratch.grad_y0,
                    &mut scratch.grad_x1,
                    &mut scratch.grad_y1,
                    32,
                )),
                &mut scratch.tmp_mc,
            );
            // DMVR should lock onto the exact +1 / -1 shift so py0 == py1 everywhere!
            assert_eq!(py0, py1, "DMVR failed to converge to exact +1/-1 shift bd={bd}");
            assert!(pu0.iter().all(|&v| i32::from(v) <= max_pel));
            assert!(pu1.iter().all(|&v| i32::from(v) <= max_pel));
        }
    }

    #[test]
    fn test_obmc_top_left_blending_and_chroma_flag() {
        let mut ref0 = Avs3Pic::new(64, 64, 64, 8, false);
        let mut ref1 = Avs3Pic::new(64, 64, 64, 8, false);
        for y in 0..64 {
            ref0.y_row_mut(y as isize)[..64].fill(100);
            ref1.y_row_mut(y as isize)[..64].fill(164);
        }
        for cy in 0..32 {
            ref0.u_row_mut(cy as isize)[..32].fill(100);
            ref1.u_row_mut(cy as isize)[..32].fill(164);
            ref0.v_row_mut(cy as isize)[..32].fill(100);
            ref1.v_row_mut(cy as isize)[..32].fill(164);
        }
        pic_pad_border(&mut ref0);
        pic_pad_border(&mut ref1);
        ref0.in_use = true;
        ref1.in_use = true;
        let mut dpb = Dpb::new(4);
        dpb.slots[0] = Some(ref0);
        dpb.slots[1] = Some(ref1);
        dpb.ref_list[0][0] = Some(0);
        dpb.ref_list[1][0] = Some(1);

        let mut scratch = MeScratch::new();
        // 16x8 block: h=8 (<16 -> no top chroma blend), w=16 (>=16 -> left chroma blend!)
        let mut py = vec![100 as Pel; 16 * 8];
        let mut pu = vec![100 as Pel; 8 * 4];
        let mut pv = vec![100 as Pel; 8 * 4];
        let top_m = vec![
            ObmcUniMotion { valid: true, dir: InterDir::L1, ref_idx: 0, mv: Mv::ZERO };
            4
        ];
        let left_m = vec![
            ObmcUniMotion { valid: true, dir: InterDir::L1, ref_idx: 0, mv: Mv::ZERO };
            2
        ];
        apply_obmc_block(
            &dpb, 16, 16, 16, 8, 0, &top_m, &left_m, 8,
            Some((&mut py, 16)), Some((&mut pu, 8)), Some((&mut pv, 8)), &mut scratch,
        );
        // Right half (x >= 8) of top half (y < 4): top-only blend with Table 118 W[4] = [58,60,63,64]
        // (58*100 + 6*164 + 32) >> 6 = (5800 + 984 + 32) >> 6 = 106
        assert_eq!(py[0 * 16 + 8], 106);
        assert_eq!(py[3 * 16 + 8], 100); // W[4][3] == 64 -> unchanged
        // Bottom-right quadrant (x >= 8, y >= 4): untouched by both top and left OBMC
        assert_eq!(py[4 * 16 + 8], 100);
        // Bottom-left quadrant (x < 8, y >= 4): left-only blend with Table 118 W[8][0] = 57
        // (57*100 + 7*164 + 32) >> 6 = 107
        assert_eq!(py[4 * 16 + 0], 107);
        // Chroma: top_blend disabled (h=8 < 16), left_blend enabled (w=16 >= 16, W[4][0]=58 -> 106)
        assert_eq!(pu[0 * 8 + 4], 100); // right half untouched
        assert_eq!(pu[0 * 8 + 0], 106); // left half blended!
        assert_eq!(pv[0 * 8 + 0], 106);
    }

    #[test]
    fn test_512_hpel_planes_bit_exact_and_me_simd_parity() {
        /* 0. Branchless estimate_mvd_bits_comp exact parity with reference loop */
        let ref_mvd_bits = |mvd: i32| -> i32 {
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
        };
        for &v in &[0i32, 1, -1, 2, -2, 3, 4, 6, 7, 8, 15, 16, 255, 256, -4096, 32767, -32768] {
            assert_eq!(estimate_mvd_bits_comp(v), ref_mvd_bits(v), "mvd_bits mismatch for {v}");
        }

        let mut scratch = MeScratch::new();

        for &bd in &[8i32, 10i32] {
            let max_pel = (1i32 << bd) - 1;
            let make_pic = |w: usize, h: usize, seed: usize| -> Avs3Pic {
                let mut pic = Avs3Pic::new(w, h, 128, bd, false);
                for y in 0..h {
                    let row = pic.y_row_mut(y as isize);
                    for x in 0..w {
                        let v = ((x * 17 + y * 31 + seed * 13) ^ ((x + seed) * (y + 3))) as i32;
                        row[x] = (v & max_pel) as Pel;
                    }
                }
                pic
            };

            let mut ref0 = make_pic(128, 96, 1);
            let mut ref1 = make_pic(128, 96, 5);
            let mut orig = make_pic(128, 96, 3);
            pic_pad_border(&mut ref0);
            pic_pad_border(&mut ref1);
            if bd == 8 {
                orig.sync_y_u8();
            }

            /* Clone ref0 BEFORE building Hpel so we have a clean reference with hpel_valid=false */
            let ref0_no_hpel = ref0.clone();
            assert!(!ref0_no_hpel.has_hpel());
            build_pic_hpel_planes(&mut ref0);
            build_pic_hpel_planes(&mut ref1);
            assert!(ref0.has_hpel());
            assert_eq!(ref0.has_hpel_u8(), bd == 8);

            /* 1. Verify hpel_y[0..3] & hpel_u8[0..3] 0-LSB exact against 8-tap mc_luma_uni_with_tmp
             *    at interior AND negative/beyond-frame border coordinates within hpel_margin. */
            let hm = ref0.hpel_margin as i32;
            let margin = ref0.margin_y as i32;
            let stride = ref0.stride_y;
            let check_positions = [
                (0usize, 0usize, Mv::new((-hm * 4) as i16, (-hm * 4) as i16)), // exact top-left -hm
                (0, 0, Mv::new(-28, -20)),                                     // negative border overlap
                (32, 24, Mv::new(12, -8)),                                     // interior
                (112, 80, Mv::new((hm * 4) as i16, (hm * 4) as i16)),          // exact bottom-right +hm
            ];
            let mut ref_blk = vec![0 as Pel; 16 * 16];
            for &(bx, by, base_mv) in &check_positions {
                for &(pidx, fx, fy) in &[(0usize, 2i16, 0i16), (1, 0, 2), (2, 2, 2)] {
                    let mv = Mv::new(base_mv.x + fx, base_mv.y + fy);
                    mc_luma_uni_with_tmp(
                        &ref0_no_hpel,
                        bx,
                        by,
                        16,
                        16,
                        mv,
                        bd,
                        &mut ref_blk,
                        16,
                        &mut scratch.tmp_mc,
                    );
                    let ix = (((bx as i32) << 2) + (mv.x as i32)) >> 2;
                    let iy = (((by as i32) << 2) + (mv.y as i32)) >> 2;
                    for j in 0..16 {
                        for i in 0..16 {
                            let off = ((iy + margin + j as i32) as usize) * stride
                                + ((ix + margin + i as i32) as usize);
                            assert_eq!(
                                ref0.hpel_y[pidx][off],
                                ref_blk[j * 16 + i],
                                "hpel_y[{pidx}] mismatch bd={bd} bx={bx} by={by} mv={mv:?} ({i},{j})"
                            );
                            if bd == 8 {
                                assert_eq!(
                                    ref0.hpel_u8[pidx][off] as Pel,
                                    ref_blk[j * 16 + i],
                                    "hpel_u8[{pidx}] mismatch bx={bx} by={by} mv={mv:?} ({i},{j})"
                                );
                            }
                        }
                    }
                }
            }

            /* 2. Verify mc_luma_uni_with_tmp hpel_valid=true vs false across ALL 16 phases */
            let mut out_hpel = vec![0 as Pel; 32 * 16];
            let mut out_raw = vec![0 as Pel; 32 * 16];
            for &(bx, by, base_mv) in &[(0usize, 0usize, Mv::new(-16, -12)), (24, 16, Mv::new(20, -16))] {
                for fy in 0..4i16 {
                    for fx in 0..4i16 {
                        let mv = Mv::new(base_mv.x + fx, base_mv.y + fy);
                        mc_luma_uni_with_tmp(
                            &ref0, bx, by, 32, 16, mv, bd, &mut out_hpel, 32, &mut scratch.tmp_mc,
                        );
                        mc_luma_uni_with_tmp(
                            &ref0_no_hpel, bx, by, 32, 16, mv, bd, &mut out_raw, 32, &mut scratch.tmp_mc,
                        );
                        assert_eq!(
                            out_hpel, out_raw,
                            "mc_luma_uni_with_tmp hpel vs raw mismatch bd={bd} fx={fx} fy={fy}"
                        );
                    }
                }
            }

            /* 3. Verify me_search_uni_fast, me_refine_bi_fast, me_search_smvd_fast SIMD == Scalar
             *    with Hpel enabled across Half4/Qpel4/Qpel8, hierarchical_me, and PIR max_ref_x. */
            let uni_cases = [
                (16usize, 16usize, 32usize, 32usize, Mv::new(5, -3), MeSubpel::Half4, false, None),
                (16, 16, 32, 32, Mv::new(7, 6), MeSubpel::Qpel4, true, None),
                (32, 16, 16, 16, Mv::new(-6, 9), MeSubpel::Qpel8, true, Some(64)),
                (0, 0, 8, 8, Mv::new(-40, -28), MeSubpel::Qpel8, false, None),
            ];
            for &(bx, by, bw, bh, mvp, subpel, hier, pir) in &uni_cases {
                set_simd_enabled(true);
                let r_simd = me_search_uni_fast(
                    &orig, &ref0, bx, by, bw, bh, mvp, &[Mv::new(16, -12)], bd, 2.5, 48,
                    subpel, hier, pir, &mut scratch,
                );
                set_simd_enabled(false);
                let r_scal = me_search_uni_fast(
                    &orig, &ref0, bx, by, bw, bh, mvp, &[Mv::new(16, -12)], bd, 2.5, 48,
                    subpel, hier, pir, &mut scratch,
                );
                set_simd_enabled(true);
                assert_eq!(r_simd, r_scal, "me_search_uni_fast SIMD!=scalar bd={bd} {subpel:?}");
                assert!(mv_respects_max_ref_x(bx, bw, r_simd.0, pir));
            }

            // me_refine_bi_fast SIMD == Scalar
            let mut m0_s1 = Mv::new(6, -5);
            let mut m1_s1 = Mv::new(-8, 7);
            set_simd_enabled(true);
            let c_bi_s1 = me_refine_bi_fast(
                &orig, &ref0, &ref1, 16, 16, 16, 16, Mv::new(4, -4), Mv::new(-4, 4),
                &mut m0_s1, &mut m1_s1, bd, 2.0, 2, Some(80), &mut scratch,
            );
            let mut m0_s0 = Mv::new(6, -5);
            let mut m1_s0 = Mv::new(-8, 7);
            set_simd_enabled(false);
            let c_bi_s0 = me_refine_bi_fast(
                &orig, &ref0, &ref1, 16, 16, 16, 16, Mv::new(4, -4), Mv::new(-4, 4),
                &mut m0_s0, &mut m1_s0, bd, 2.0, 2, Some(80), &mut scratch,
            );
            set_simd_enabled(true);
            assert_eq!((m0_s1, m1_s1, c_bi_s1), (m0_s0, m1_s0, c_bi_s0), "me_refine_bi_fast SIMD!=scalar bd={bd}");

            // me_search_smvd_fast SIMD == Scalar
            let seeds = [(2, -1), (-3, 2)];
            for amvr in [0u8, 1, 2] {
                set_simd_enabled(true);
                let s1 = me_search_smvd_fast(
                    &orig, &ref0, &ref1, 16, 16, 16, 16, Mv::new(4, -4), Mv::new(-4, 4),
                    amvr, &seeds, bd, 2.0, 2, Some(80), &mut scratch,
                );
                set_simd_enabled(false);
                let s0 = me_search_smvd_fast(
                    &orig, &ref0, &ref1, 16, 16, 16, 16, Mv::new(4, -4), Mv::new(-4, 4),
                    amvr, &seeds, bd, 2.0, 2, Some(80), &mut scratch,
                );
                set_simd_enabled(true);
                assert_eq!(s1, s0, "me_search_smvd_fast SIMD!=scalar bd={bd} amvr={amvr}");
            }
        }
    }
}
