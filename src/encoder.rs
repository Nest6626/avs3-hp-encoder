//! Top-level AVS3 High Profile Encoder Pipeline (T/AI 109.2-2021):
//! - All-Intra (`0x30` 8-bit & `0x32` 10-bit), Low-Delay P (LD-P), and Random-Access B (RA-B)
//! - Normative Coding Tree RDO Search (QT / BT / EQT / `CHROMA_NOT_SPLIT` / `CONS_PRED`)
//! - Two-phase deterministic LCU encoding (Phase 1 RDO plan -> Phase 2 exact replay commit)
//! - Multi-patch support, CUDQP support, In-Loop Deblocking Filter, and DPB/RPL management.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use crate::bitstream::Bitstream;
use crate::cabac_syntax::{
    awp_index_max_val, cabac_encode_cu_with_isc_full, cabac_encode_intra_chroma_mode,
    cabac_encode_lcu_end, cabac_encode_lcu_hdr, cabac_encode_lcu_loop_filter_flags,
    cabac_encode_split, child_size_occur4, cudqp_on_node, get_allowed_splits,
    need_cons_pred_mode, sbt_dir, sbt_info_pack, sbt_is_enabled, sbt_pos, sbt_quad,
    smvd_apply_flag, CudqpState, IntraLumaModeCostCache,
};
use crate::deblock::{
    dbf_hor_edge_ranges, dbf_ver_band_ranges, deblock_chroma_hor_band, deblock_chroma_ver_band,
    deblock_luma_hor_band, deblock_luma_ver_band, deblock_pic,
};
#[cfg(test)]
use crate::loop_filter::alf_encode_picture;
use crate::loop_filter::{
    alf_encode_picture_par_with_hist, alf_encode_picture_with_hist, ccsao_encode_picture,
    ccsao_encode_picture_par, esao_encode_picture, esao_encode_picture_par, AlfHistory,
};
use crate::dpb::{
    dpb_build_rpl_ldp, dpb_init, dpb_insert_pic, dpb_pop_output, dpb_take_free_slot,
    dpb_update_before_pic,
};
use crate::hls::{
    patch_hdr_init, pic_hdr_init, sqh_init, write_inter_pic_hdr, write_intra_pic_hdr,
    write_patch_end, write_patch_hdr, write_pic_md5_user_data, write_sqh,
};
use crate::ibc::{
    derive_cbvp_all, ibc_encode_decode_bv, ibc_pred_chroma, ibc_pred_luma, ibc_search_cu,
    is_ibc_bv_valid, IntraHmvpTable,
};
use crate::isc::{
    is_isc_cu_valid, isc_evs_on_lcu_start, isc_evs_ubvs_predict_cu, isc_evs_ubvs_search_cu,
    isc_evs_update_row_state, isc_evs_validate_cu, isc_fill_scu_sv_map, isc_os_predict_cu,
    isc_os_search_cu_into, isc_update_intra_hmvp, IscSearchScratch,
};
use crate::inter_mc::{
    apply_bgc_block, apply_bio_block, apply_obmc_block, awp_blend_chroma, awp_blend_luma,
    awp_weights_lut, bi_pred_avg_bgc, build_pic_hpel_planes, inter_pred_cu_scratch,
    mc_affine_block, mc_affine_block_bgc, mc_chroma_uni_with_tmp, mc_dmvr_block, mc_luma_bio_grad,
    mc_luma_uni_with_tmp, me_refine_bi_fast, me_search_smvd_fast, me_search_uni_fast,
    mv_respects_max_ref_x, refs_dmvr_symmetric, refs_opposite_sides, MeScratch,
};
use crate::intra_pred::{
    chroma_mode_to_syntax, derive_mpm, get_chroma_ref, get_luma_ref, pred_chroma_with_ref,
    pred_luma_with_ref, IntraRef,
};
use crate::maec::{MaecEncoder, MaecRdoState, MaecUndoMark};
use crate::md5::md5_pic_coded_u16;
use crate::mvp::{
    affine_amvr_shift, apply_umve_offset, awp_effective_index, check_affine_cand_memory_access,
    check_affine_memory_access, derive_affine_merge_cands, derive_affine_mvp,
    derive_affine_subblock_mvs, derive_awp_cand_list, derive_emvr_mvp, derive_mvp,
    derive_mvp_with_amvr, derive_obmc_neighbor_motions, derive_skip_direct_cand_at,
    derive_skip_direct_cands, derive_umve_bases, derive_umve_cand, resolve_awp_pair,
    store_cu_motion, store_cu_motion_affine, store_cu_motion_awp, AwpMotion, HmvpTable,
    MotionCand, ObmcUniMotion,
};
use crate::preset::{resolve_threads, MeSubpel, Preset, PresetParams, RdoqMode};
use crate::quant::{
    dequant_block_wq, quant_block_rdoq_wq, quant_block_rdoq_wq_psy, quant_block_wq, recon_block,
    satd, sse, sub_block, tq_block_with_scratch_wq,
};
use crate::rc::{
    read_pass1_stats_file, write_pass1_stats_file, Pass1FrameStat, RateControl, TwoPassPlan,
};
use crate::simd::{ac_energy_4x4_map, ac_energy_u16, awp_blended_sad, sad_u16, sad_u8, sad_x4_u8};
use crate::tables::derive_chroma_qp;
use crate::transform::{fwd_trans_2d, inv_trans_2d, TrType};
use crate::types::{
    clip3, clip_pel, is_inter_mode, is_intra_like, rounding_shift, AlfPicParam, Avs3Cfg,
    Avs3PatchHdr, Avs3Pic, Avs3PicHdr, Avs3Sqh, CcsaoPicParam, Coeff, ConsPred, CuInfo, Dpb,
    EncStat, EsaoPicParam, InterDir, IscEvsCu, IscEvsRowState, IscPart, Mv, Pel, PicType, PredMode,
    Res, Rpl, ScuHot, SplitMode, TreeComp, WeightQuantPicParam, AVS3_MAX_DPB_SIZE,
    AVS3_MAX_LCU_SIZE, AVS3_MAX_REFS, CHROMA_BI, CHROMA_DC, CHROMA_DM, CHROMA_HOR, CHROMA_TSCPM,
    CHROMA_TSCPM_L, CHROMA_TSCPM_LT, CHROMA_TSCPM_T, CHROMA_VER, COMP_U, COMP_V, INTRA_BI,
    INTRA_DC, INTRA_HOR, INTRA_PCM, INTRA_PLANE, INTRA_VER, NUM_INTRA_MODES,
};
use crate::yuv_io::{pic_pad_border, pic_pad_coded_area};

const MAX_GOP_BUF: usize = 16;
const MAX_READY_Q: usize = 32;
const MAX_PLAN_RECS: usize = 4096;
const MAX_PLAN_DEPTH: usize = 8;

/* =========================================================================
 * Internal Encoder Structures (Zero-Conflict Borrow Separation)
 * ========================================================================= */

#[derive(Clone, Copy, Default)]
struct PlanRec {
    is_split: bool,
    split: SplitMode,
    child_cons: ConsPred,
    cu: CuInfo,
}

struct GopSlot {
    pic: Arc<Avs3Pic>,
    poi: i32,
    temporal_id: u8,
    pic_type: PicType,
    qp_offset: i32,
    wave_id: u32,
    leaf_tid: u8,
    force_keyframe: bool,
    lookahead_cplx: Option<f64>,
    cutree_qp_off: Arc<Vec<i8>>,
}

impl GopSlot {
    fn new(width: usize, height: usize, lcu_size: usize, bit_depth: i32) -> Self {
        Self {
            pic: Arc::new(Avs3Pic::new(width, height, lcu_size, bit_depth, false)),
            poi: 0,
            temporal_id: 0,
            pic_type: PicType::I,
            qp_offset: 0,
            wave_id: 0,
            leaf_tid: 255,
            force_keyframe: false,
            lookahead_cplx: None,
            cutree_qp_off: Arc::new(Vec::new()),
        }
    }
}

/// Deterministic half-resolution scenecut statistics (0-LSB `SIMD == Scalar`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ScenecutStats {
    total_intra: u64,
    total_inter: u64,
    intra_win_cnt: usize,
    nb: usize,
    has_prev: bool,
}

/// Deterministic scenecut decision matching `eval_scenecut` specification.
#[inline]
fn eval_scenecut(st: ScenecutStats, dist: i32, ip: i32, sc_thresh: u32) -> bool {
    if sc_thresh == 0 || !st.has_prev || st.nb == 0 || st.total_intra < (st.nb as u64) * 64 {
        return false;
    }
    let min_keyint = if ip > 0 { (ip / 10).clamp(1, 8) } else { 4 };
    if dist < min_keyint {
        return false;
    }
    let p_ratio = (st.total_inter as f64) / (st.total_intra.max(1) as f64);
    let intra_frac = (st.intra_win_cnt as f64) / (st.nb as f64);
    let thresh = (sc_thresh.min(100) as f64) * 0.01;
    let dist_ratio = if ip > 0 {
        ((dist as f64) / (ip as f64)).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let cutoff = 1.0 - thresh * (0.25 + 0.75 * dist_ratio);
    p_ratio > cutoff && (intra_frac >= 0.45 || p_ratio > 0.90)
}

/// Reusable per-block-row output scratch for row-parallel `HalfResAnalyzer`.
#[derive(Default)]
struct HalfResRowOut {
    intra: Vec<u32>,
    inter: Vec<u32>,
    mvx: Vec<i16>,
    mvy: Vec<i16>,
    total_intra: u64,
    total_inter: u64,
    intra_win_cnt: usize,
}

/// Reusable zero-per-frame-allocation half-resolution luma analysis core shared by
/// `LookaheadQueue` and zero-lookahead scenecut detection (`eff_la_depth == 0`).
struct HalfResAnalyzer {
    hw: usize,
    hh: usize,
    bw: usize,
    bh: usize,
    cur_half_y: Arc<Vec<u8>>,
    prev_half_y: Arc<Vec<u8>>,
    has_prev_half: bool,
    row_out: Arc<Vec<Mutex<HalfResRowOut>>>,
    ds_chunks: Arc<Vec<Mutex<Vec<u8>>>>,
}

impl HalfResAnalyzer {
    fn new(coded_w: usize, coded_h: usize, allocate: bool) -> Self {
        let hw = (coded_w >> 1).max(16);
        let hh = (coded_h >> 1).max(16);
        let bw = (coded_w + 31) >> 5;
        let bh = (coded_h + 31) >> 5;
        let len = if allocate { hw * hh } else { 0 };
        Self {
            hw,
            hh,
            bw,
            bh,
            cur_half_y: Arc::new(vec![0u8; len]),
            prev_half_y: Arc::new(vec![0u8; len]),
            has_prev_half: false,
            row_out: Arc::new(Vec::new()),
            ds_chunks: Arc::new(Vec::new()),
        }
    }

    #[inline]
    fn downsample_half_y_rows(hw: usize, y0: usize, y1: usize, src: &Avs3Pic, dst: &mut [u8]) {
        let shift = (src.bit_depth - 8).max(0) as u32;
        let y_orig = src.y_origin;
        let stride = src.stride_y;
        let y_buf = &src.y_buf;
        for hy in y0..y1 {
            let r0 = y_orig + (hy << 1) * stride;
            let r1 = r0 + stride;
            let d0 = (hy - y0) * hw;
            for hx in 0..hw {
                let x2 = hx << 1;
                let s = (y_buf[r0 + x2] as u32)
                    + (y_buf[r0 + x2 + 1] as u32)
                    + (y_buf[r1 + x2] as u32)
                    + (y_buf[r1 + x2 + 1] as u32);
                dst[d0 + hx] = (((s + 2) >> 2) >> shift).min(255) as u8;
            }
        }
    }

    #[inline]
    fn half_sad_16x16(
        cur: &[u8],
        ref_y: &[u8],
        stride: usize,
        cx: usize,
        cy: usize,
        rx: usize,
        ry: usize,
        bw_px: usize,
        bh_px: usize,
    ) -> u32 {
        sad_u8(
            &cur[cy * stride + cx..],
            stride,
            &ref_y[ry * stride + rx..],
            stride,
            bw_px,
            bh_px,
        )
    }

    /// Analyze one half-resolution 16x16 block row `by` (Intra cost + 4-way batched diamond ME).
    /// Bit-exact between `1T` and `NT`, and between `SIMD` and `Scalar`.
    #[allow(clippy::too_many_arguments)]
    fn analyze_block_row(
        cur: &[u8],
        prev: &[u8],
        has_prev: bool,
        hw: usize,
        hh: usize,
        bw: usize,
        by: usize,
        want_arrays: bool,
        out: &mut HalfResRowOut,
    ) {
        if want_arrays {
            out.intra.resize(bw, 0);
            out.inter.resize(bw, 0);
            out.mvx.resize(bw, 0);
            out.mvy.resize(bw, 0);
        }
        let mut total_intra = 0u64;
        let mut total_inter = 0u64;
        let mut intra_win_cnt = 0usize;

        let cy = by * 16;
        let bh_px = (hh - cy).min(16);
        let max_ry = (hh - bh_px) as i32;

        for bx in 0..bw {
            let cx = bx * 16;
            let bw_px = (hw - cx).min(16);

            /* Fast half-res Intra cost: min(DC, Hor, Ver) SAD */
            let dc_val: i32 = if bx == 0 && by == 0 {
                128
            } else {
                let mut acc = 0u32;
                let mut cnt = 0u32;
                if by > 0 {
                    let r = (cy - 1) * hw + cx;
                    for i in 0..bw_px {
                        acc += cur[r + i] as u32;
                    }
                    cnt += bw_px as u32;
                }
                if bx > 0 {
                    for j in 0..bh_px {
                        acc += cur[(cy + j) * hw + (cx - 1)] as u32;
                    }
                    cnt += bh_px as u32;
                }
                ((acc + (cnt >> 1)) / cnt.max(1)) as i32
            };

            let mut sad_dc = 0u32;
            let mut sad_h = 0u32;
            let mut sad_v = 0u32;
            for j in 0..bh_px {
                let r = (cy + j) * hw + cx;
                let left_p = if bx > 0 {
                    cur[(cy + j) * hw + (cx - 1)] as i32
                } else {
                    dc_val
                };
                for i in 0..bw_px {
                    let p = cur[r + i] as i32;
                    let top_p = if by > 0 {
                        cur[(cy - 1) * hw + cx + i] as i32
                    } else {
                        dc_val
                    };
                    sad_dc += (p - dc_val).unsigned_abs();
                    sad_h += (p - left_p).unsigned_abs();
                    sad_v += (p - top_p).unsigned_abs();
                }
            }
            let ic = sad_dc.min(sad_h).min(sad_v).max(16);
            total_intra += ic as u64;
            if want_arrays {
                out.intra[bx] = ic;
            }

            if has_prev {
                /* Fast coarse diamond ME vs previous half-res frame (range +/-16 half-pel = +/-32 full) */
                let mut best_dx = 0i32;
                let mut best_dy = 0i32;
                let mut best_sad =
                    Self::half_sad_16x16(cur, prev, hw, cx, cy, cx, cy, bw_px, bh_px);
                let max_rx = (hw - bw_px) as i32;
                let cxi = cx as i32;
                let cyi = cy as i32;

                for &step in &[8i32, 4, 2, 1] {
                    let c_dx = best_dx;
                    let c_dy = best_dy;
                    if bw_px == 16
                        && bh_px == 16
                        && c_dx - step >= -16
                        && c_dx + step <= 16
                        && c_dy - step >= -16
                        && c_dy + step <= 16
                        && cxi + c_dx - step >= 0
                        && cxi + c_dx + step <= max_rx
                        && cyi + c_dy - step >= 0
                        && cyi + c_dy + step <= max_ry
                    {
                        let pts = [
                            (c_dx - step, c_dy),
                            (c_dx + step, c_dy),
                            (c_dx, c_dy - step),
                            (c_dx, c_dy + step),
                        ];
                        let refs = [
                            &prev[((cyi + pts[0].1) as usize) * hw + ((cxi + pts[0].0) as usize)..],
                            &prev[((cyi + pts[1].1) as usize) * hw + ((cxi + pts[1].0) as usize)..],
                            &prev[((cyi + pts[2].1) as usize) * hw + ((cxi + pts[2].0) as usize)..],
                            &prev[((cyi + pts[3].1) as usize) * hw + ((cxi + pts[3].0) as usize)..],
                        ];
                        let sads = sad_x4_u8(&cur[cy * hw + cx..], hw, refs, hw, 16, 16);
                        for i in 0..4 {
                            let (adx, ady) = pts[i];
                            let s = sads[i] + ((adx.unsigned_abs() + ady.unsigned_abs()) << 2);
                            if s < best_sad {
                                best_sad = s;
                                best_dx = adx;
                                best_dy = ady;
                            }
                        }
                    } else {
                        for &(ox, oy) in &[(-step, 0), (step, 0), (0, -step), (0, step)] {
                            let ndx = (c_dx + ox).clamp(-16, 16);
                            let ndy = (c_dy + oy).clamp(-16, 16);
                            let rx = (cxi + ndx).clamp(0, max_rx);
                            let ry = (cyi + ndy).clamp(0, max_ry);
                            let adx = rx - cxi;
                            let ady = ry - cyi;
                            let s = Self::half_sad_16x16(
                                cur,
                                prev,
                                hw,
                                cx,
                                cy,
                                rx as usize,
                                ry as usize,
                                bw_px,
                                bh_px,
                            ) + ((adx.unsigned_abs() + ady.unsigned_abs()) << 2);
                            if s < best_sad {
                                best_sad = s;
                                best_dx = adx;
                                best_dy = ady;
                            }
                        }
                    }
                }
                let capped_inter = best_sad.min(ic);
                total_inter += capped_inter as u64;
                if best_sad >= ic {
                    intra_win_cnt += 1;
                }
                if want_arrays {
                    out.inter[bx] = best_sad;
                    out.mvx[bx] = best_dx as i16;
                    out.mvy[bx] = best_dy as i16;
                }
            } else {
                total_inter += ic as u64;
                if want_arrays {
                    out.inter[bx] = ic;
                    out.mvx[bx] = 0;
                    out.mvy[bx] = 0;
                }
            }
        }

        out.total_intra = total_intra;
        out.total_inter = total_inter;
        out.intra_win_cnt = intra_win_cnt;
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_frame(
        &mut self,
        src: &Arc<Avs3Pic>,
        mut out_intra: Option<&mut [u32]>,
        mut out_inter: Option<&mut [u32]>,
        mut out_mvx: Option<&mut [i16]>,
        mut out_mvy: Option<&mut [i16]>,
        pool: Option<&Avs3ThreadPool>,
    ) -> (ScenecutStats, f64) {
        let hw = self.hw;
        let hh = self.hh;
        let bw = self.bw;
        let bh = self.bh;
        let nb = bw * bh;
        let has_prev = self.has_prev_half;
        let want_arrays = out_intra.is_some()
            || out_inter.is_some()
            || out_mvx.is_some()
            || out_mvy.is_some();

        /* Step 1: 2x2 half-resolution luma downsampling (parallelized by row chunks when hh >= 32) */
        if let Some(p) = pool.filter(|_| hh >= 32) {
            let n_chunks = (hh / 16).clamp(2, 16);
            {
                let chunks = Arc::get_mut(&mut self.ds_chunks).expect("unique ds_chunks");
                while chunks.len() < n_chunks {
                    chunks.push(Mutex::new(Vec::new()));
                }
            }
            let src_c = Arc::clone(src);
            let chunks_c = Arc::clone(&self.ds_chunks);
            p.parallel_for(
                n_chunks,
                Arc::new(move |c| {
                    let y0 = (c * hh) / n_chunks;
                    let y1 = ((c + 1) * hh) / n_chunks;
                    let mut buf = chunks_c[c].lock().unwrap();
                    buf.resize((y1 - y0) * hw, 0);
                    Self::downsample_half_y_rows(hw, y0, y1, &src_c, &mut buf);
                }),
            );
            let dst = Arc::get_mut(&mut self.cur_half_y).expect("unique cur_half_y");
            let chunks_m = Arc::get_mut(&mut self.ds_chunks).expect("unique ds_chunks");
            for c in 0..n_chunks {
                let y0 = (c * hh) / n_chunks;
                let y1 = ((c + 1) * hh) / n_chunks;
                let buf = chunks_m[c].get_mut().unwrap();
                dst[y0 * hw..y1 * hw].copy_from_slice(&buf[..(y1 - y0) * hw]);
            }
        } else {
            let dst = Arc::get_mut(&mut self.cur_half_y).expect("unique cur_half_y");
            Self::downsample_half_y_rows(hw, 0, hh, src, dst);
        }

        /* Step 2: Half-res Intra cost + 4-way batched diamond ME (row-parallel when bh >= 4) */
        let mut total_intra = 0u64;
        let mut total_inter = 0u64;
        let mut intra_win_cnt = 0usize;

        if let Some(p) = pool.filter(|_| bh >= 4) {
            {
                let ro = Arc::get_mut(&mut self.row_out).expect("unique row_out");
                while ro.len() < bh {
                    ro.push(Mutex::new(HalfResRowOut::default()));
                }
            }
            let cur_c = Arc::clone(&self.cur_half_y);
            let prev_c = Arc::clone(&self.prev_half_y);
            let ro_c = Arc::clone(&self.row_out);
            p.parallel_for(
                bh,
                Arc::new(move |by| {
                    let mut out = ro_c[by].lock().unwrap();
                    Self::analyze_block_row(
                        &cur_c,
                        &prev_c,
                        has_prev,
                        hw,
                        hh,
                        bw,
                        by,
                        want_arrays,
                        &mut out,
                    );
                }),
            );

            let ro_m = Arc::get_mut(&mut self.row_out).expect("unique row_out");
            for by in 0..bh {
                let out = ro_m[by].get_mut().unwrap();
                total_intra += out.total_intra;
                total_inter += out.total_inter;
                intra_win_cnt += out.intra_win_cnt;
                let base = by * bw;
                if let Some(ref mut v) = out_intra {
                    v[base..base + bw].copy_from_slice(&out.intra[..bw]);
                }
                if let Some(ref mut v) = out_inter {
                    v[base..base + bw].copy_from_slice(&out.inter[..bw]);
                }
                if let Some(ref mut v) = out_mvx {
                    v[base..base + bw].copy_from_slice(&out.mvx[..bw]);
                }
                if let Some(ref mut v) = out_mvy {
                    v[base..base + bw].copy_from_slice(&out.mvy[..bw]);
                }
            }
        } else {
            {
                let ro = Arc::get_mut(&mut self.row_out).expect("unique row_out");
                if ro.is_empty() {
                    ro.push(Mutex::new(HalfResRowOut::default()));
                }
            }
            let cur = &self.cur_half_y;
            let prev = &self.prev_half_y;
            let ro_m = Arc::get_mut(&mut self.row_out).expect("unique row_out");
            let out = ro_m[0].get_mut().unwrap();
            for by in 0..bh {
                Self::analyze_block_row(cur, prev, has_prev, hw, hh, bw, by, want_arrays, out);
                total_intra += out.total_intra;
                total_inter += out.total_inter;
                intra_win_cnt += out.intra_win_cnt;
                let base = by * bw;
                if let Some(ref mut v) = out_intra {
                    v[base..base + bw].copy_from_slice(&out.intra[..bw]);
                }
                if let Some(ref mut v) = out_inter {
                    v[base..base + bw].copy_from_slice(&out.inter[..bw]);
                }
                if let Some(ref mut v) = out_mvx {
                    v[base..base + bw].copy_from_slice(&out.mvx[..bw]);
                }
                if let Some(ref mut v) = out_mvy {
                    v[base..base + bw].copy_from_slice(&out.mvy[..bw]);
                }
            }
        }

        let stats = ScenecutStats {
            total_intra,
            total_inter,
            intra_win_cnt,
            nb,
            has_prev,
        };
        let frame_cplx = (total_inter as f64) / (nb.max(1) as f64);
        std::mem::swap(&mut self.prev_half_y, &mut self.cur_half_y);
        self.has_prev_half = true;
        (stats, frame_cplx)
    }

    #[inline]
    fn analyze_scenecut_only(
        &mut self,
        src: &Arc<Avs3Pic>,
        pool: Option<&Avs3ThreadPool>,
    ) -> ScenecutStats {
        self.analyze_frame(src, None, None, None, None, pool).0
    }
}

/// Half-resolution frame entry buffered in `LookaheadQueue` for CRF complexity
/// estimation, scenecut detection, and backward Cutree temporal propagation.
struct LookaheadFrame {
    pic: Arc<Avs3Pic>,
    poi: i32,
    intra_cost: Vec<u32>,
    inter_cost: Vec<u32>,
    mv_x: Vec<i16>,
    mv_y: Vec<i16>,
    frame_cplx: f64,
    sc_stats: ScenecutStats,
    raw_scenecut: bool,
    cutree_qp_off: Arc<Vec<i8>>,
}

struct LookaheadQueue {
    depth: usize,
    cutree_enable: bool,
    sc_thresh: u32,
    analyzer: HalfResAnalyzer,
    queue: VecDeque<LookaheadFrame>,
    pic_pool: Vec<Avs3Pic>,
    prop_scratch: Vec<Vec<f64>>,
}

impl LookaheadQueue {
    fn new(
        depth: usize,
        cutree_enable: bool,
        sc_thresh: u32,
        coded_w: usize,
        coded_h: usize,
    ) -> Self {
        Self {
            depth,
            cutree_enable,
            sc_thresh,
            analyzer: HalfResAnalyzer::new(coded_w, coded_h, depth > 0),
            queue: VecDeque::with_capacity(if depth > 0 { depth + 2 } else { 0 }),
            pic_pool: Vec::with_capacity(if depth > 0 { depth + 2 } else { 0 }),
            prop_scratch: Vec::new(),
        }
    }

    #[inline]
    fn bw(&self) -> usize {
        self.analyzer.bw
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.depth > 0
    }

    #[inline]
    fn len(&self) -> usize {
        self.queue.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Return a consumed `Arc<Avs3Pic>` to the zero-allocation reuse pool if unique.
    #[inline]
    fn recycle_pic(&mut self, pic: Arc<Avs3Pic>) {
        if let Ok(owned) = Arc::try_unwrap(pic) {
            if self.pic_pool.len() < self.depth + 4 {
                self.pic_pool.push(owned);
            }
        }
    }

    fn push_frame(&mut self, src: &Avs3Pic, lcu_size: usize, pool: Option<&Avs3ThreadPool>) {
        let mut pic = self
            .pic_pool
            .pop()
            .unwrap_or_else(|| Avs3Pic::new(src.width, src.height, lcu_size, src.bit_depth, false));
        copy_pic_pixels(&mut pic, src);
        pic.poi = src.poi;
        let pic_arc = Arc::new(pic);

        let nb = self.analyzer.bw * self.analyzer.bh;
        let mut intra_cost = vec![0u32; nb];
        let mut inter_cost = vec![0u32; nb];
        let mut mv_x = vec![0i16; nb];
        let mut mv_y = vec![0i16; nb];

        let (sc_stats, frame_cplx) = self.analyzer.analyze_frame(
            &pic_arc,
            Some(&mut intra_cost),
            Some(&mut inter_cost),
            Some(&mut mv_x),
            Some(&mut mv_y),
            pool,
        );

        let raw_scenecut = if self.sc_thresh > 0
            && sc_stats.has_prev
            && sc_stats.nb > 0
            && sc_stats.total_intra >= (sc_stats.nb as u64) * 64
        {
            let p_ratio = (sc_stats.total_inter as f64) / (sc_stats.total_intra.max(1) as f64);
            let intra_frac = (sc_stats.intra_win_cnt as f64) / (sc_stats.nb as f64);
            let thresh = (self.sc_thresh.min(100) as f64) * 0.01;
            p_ratio > 1.0 - thresh * 0.6 && (intra_frac >= 0.45 || p_ratio > 0.90)
        } else {
            false
        };

        self.queue.push_back(LookaheadFrame {
            pic: pic_arc,
            poi: src.poi,
            intra_cost,
            inter_cost,
            mv_x,
            mv_y,
            frame_cplx,
            sc_stats,
            raw_scenecut,
            cutree_qp_off: Arc::new(Vec::new()),
        });
    }

    /// Run backward Cutree temporal propagation across the current lookahead window
    /// and pop the front analyzed frame ready for encoding.
    fn pop_analyzed(&mut self) -> Option<LookaheadFrame> {
        let qlen = self.queue.len();
        if qlen == 0 {
            return None;
        }
        let bw = self.analyzer.bw;
        let bh = self.analyzer.bh;
        let nb = bw * bh;

        if self.cutree_enable && nb > 0 {
            while self.prop_scratch.len() < qlen {
                self.prop_scratch.push(vec![0.0; nb]);
            }
            for t in 0..qlen {
                if self.prop_scratch[t].len() != nb {
                    self.prop_scratch[t].resize(nb, 0.0);
                }
                self.prop_scratch[t].fill(0.0);
            }

            /* Backward propagation along coarse half-res MVs from tail to head
             * (blocked across scene cuts so propagation never crosses scenes). */
            for t in (1..qlen).rev() {
                let f = &self.queue[t];
                if f.raw_scenecut {
                    continue;
                }
                for by in 0..bh {
                    for bx in 0..bw {
                        let idx = by * bw + bx;
                        let intra = f.intra_cost[idx].max(16) as f64;
                        let inter = f.inter_cost[idx].min(f.intra_cost[idx]) as f64;
                        if inter >= intra * 0.98 {
                            continue;
                        }
                        let frac_saved = ((intra - inter) / intra).clamp(0.0, 0.95);
                        let amount = (intra + self.prop_scratch[t][idx]) * frac_saved;

                        /* Bilinear overlap onto up to 4 16x16 blocks in frame t-1 */
                        let rx = (bx as i32) * 16 + (f.mv_x[idx] as i32);
                        let ry = (by as i32) * 16 + (f.mv_y[idx] as i32);
                        let rx_c = rx.clamp(0, ((bw as i32) - 1) * 16);
                        let ry_c = ry.clamp(0, ((bh as i32) - 1) * 16);
                        let bx0 = (rx_c >> 4) as usize;
                        let by0 = (ry_c >> 4) as usize;
                        let ox = (rx_c & 15) as f64 / 16.0;
                        let oy = (ry_c & 15) as f64 / 16.0;
                        let bx1 = (bx0 + 1).min(bw - 1);
                        let by1 = (by0 + 1).min(bh - 1);

                        let w00 = (1.0 - ox) * (1.0 - oy);
                        let w10 = ox * (1.0 - oy);
                        let w01 = (1.0 - ox) * oy;
                        let w11 = ox * oy;

                        let dst = &mut self.prop_scratch[t - 1];
                        dst[by0 * bw + bx0] += amount * w00;
                        dst[by0 * bw + bx1] += amount * w10;
                        dst[by1 * bw + bx0] += amount * w01;
                        dst[by1 * bw + bx1] += amount * w11;
                    }
                }
            }

            /* Convert accumulated propagation on front frame 0 into zero-mean per-32x32 QP offsets */
            let f0 = &self.queue[0];
            let mut raw_offs = vec![0.0f64; nb];
            let mut sum_off = 0.0f64;
            for idx in 0..nb {
                let intra = f0.intra_cost[idx].max(16) as f64;
                let prop = self.prop_scratch[0][idx];
                let d = -2.0 * ((intra + prop) / intra).log2();
                raw_offs[idx] = d;
                sum_off += d;
            }
            let mean_off = sum_off / (nb as f64);
            let mut q_offs = vec![0i8; nb];
            for idx in 0..nb {
                let v = (raw_offs[idx] - mean_off).round().clamp(-6.0, 6.0) as i8;
                q_offs[idx] = v;
            }
            if let Some(front) = self.queue.front_mut() {
                front.cutree_qp_off = Arc::new(q_offs);
            }
        }

        self.queue.pop_front()
    }
}

#[derive(Clone)]
struct TreeState {
    hmvp: HmvpTable,
    intra_hmvp: IntraHmvpTable,
    isc_evs_row: IscEvsRowState,
    cudqp: CudqpState,
    next_cu_id: u32,
    last_luma_cu_qp: i32,
}

impl Default for TreeState {
    fn default() -> Self {
        Self {
            hmvp: HmvpTable::default(),
            intra_hmvp: IntraHmvpTable::default(),
            isc_evs_row: IscEvsRowState::default(),
            cudqp: CudqpState::default(),
            next_cu_id: 0,
            last_luma_cu_qp: 32,
        }
    }
}

struct PlanArena {
    cur_plan: Vec<PlanRec>,
    cur_plan_len: usize,
    best_plan: Vec<Vec<PlanRec>>,
    isc_pool: Vec<IscPart>,
}

impl PlanArena {
    fn new() -> Self {
        Self {
            cur_plan: vec![PlanRec::default(); MAX_PLAN_RECS],
            cur_plan_len: 0,
            best_plan: (0..MAX_PLAN_DEPTH)
                .map(|_| vec![PlanRec::default(); MAX_PLAN_RECS])
                .collect(),
            isc_pool: Vec::with_capacity(256),
        }
    }
}

const LCU_CACHE_BITS: usize = 11; // 2048 direct-mapped entries per LCU
const LCU_CACHE_SIZE: usize = 1 << LCU_CACHE_BITS;

/// Per-LCU `(x, y, w, h)` search cache (cleared in O(1) at every LCU start -> 0B MT==ST exact).
/// Caches ONLY expensive motion/mode search results (ME, Bi-refine, Affine CPMVs, hash-matched AWP,
/// hash-matched Intra RMD top-K) — NEVER stale reconstructed pixels or CABAC state.
#[derive(Clone, Copy, Default)]
struct LcuCacheEntry {
    gen: u32,
    key: u32,
    has_me_l0: bool,
    best_r0: u8,
    best_mv0: Mv,
    has_me_l1: bool,
    best_r1: u8,
    best_mv1: Mv,
    has_bi_mv: bool,
    bi_r0: u8,
    bi_r1: u8,
    bi_mv0: Mv,
    bi_mv1: Mv,
    has_aff_l0: bool,
    aff_r0: u8,
    aff_amvr0: u8,
    aff_cp0: [[i32; 2]; 2],
    has_aff_l1: bool,
    aff_r1: u8,
    aff_amvr1: u8,
    aff_cp1: [[i32; 2]; 2],
    awp_sig: u64,
    awp_cnt: u8,
    awp_top: [(u8, u8, u8); 2],
    intra_rmd_sig: u64,
    intra_rmd_cnt: u8,
    intra_rmd_top: [u8; 8],
}

struct LcuSubCuCache {
    gen: u32,
    entries: Vec<LcuCacheEntry>,
}

impl LcuSubCuCache {
    fn new() -> Self {
        Self {
            gen: 1,
            entries: vec![LcuCacheEntry::default(); LCU_CACHE_SIZE],
        }
    }

    #[inline]
    fn reset(&mut self) {
        if self.gen == u32::MAX {
            for e in &mut self.entries {
                e.gen = 0;
            }
            self.gen = 1;
        } else {
            self.gen += 1;
        }
    }

    #[inline]
    fn make_key(lcu_x0: usize, lcu_y0: usize, x: usize, y: usize, w: usize, h: usize) -> Option<(usize, u32)> {
        if x < lcu_x0 || y < lcu_y0 {
            return None;
        }
        let lx = (x - lcu_x0) >> 2;
        let ly = (y - lcu_y0) >> 2;
        if lx >= 32 || ly >= 32 {
            return None;
        }
        let lw = (w.trailing_zeros() as usize).saturating_sub(2).min(5);
        let lh = (h.trailing_zeros() as usize).saturating_sub(2).min(5);
        let key = (lx as u32) | ((ly as u32) << 5) | ((lw as u32) << 10) | ((lh as u32) << 13);
        let slot = ((key.wrapping_mul(2654435761)) >> (32 - LCU_CACHE_BITS)) as usize;
        Some((slot, key))
    }

    #[inline]
    fn get(&self, lcu_x0: usize, lcu_y0: usize, x: usize, y: usize, w: usize, h: usize) -> Option<&LcuCacheEntry> {
        let (slot, key) = Self::make_key(lcu_x0, lcu_y0, x, y, w, h)?;
        let e = &self.entries[slot];
        if e.gen == self.gen && e.key == key {
            Some(e)
        } else {
            None
        }
    }

    #[inline]
    fn entry_mut(&mut self, lcu_x0: usize, lcu_y0: usize, x: usize, y: usize, w: usize, h: usize) -> Option<&mut LcuCacheEntry> {
        let (slot, key) = Self::make_key(lcu_x0, lcu_y0, x, y, w, h)?;
        let e = &mut self.entries[slot];
        if e.gen != self.gen || e.key != key {
            *e = LcuCacheEntry {
                gen: self.gen,
                key,
                ..LcuCacheEntry::default()
            };
        }
        Some(e)
    }
}

/// Fast deterministic fingerprint for AWP 5-candidate motion list (guards LCU cache reuse).
#[inline]
fn hash_awp_cands(cands: &[AwpMotion; 5]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    for c in cands {
        let v = (c.dir as u64)
            | ((c.ref_idx[0] as u8 as u64) << 8)
            | ((c.ref_idx[1] as u8 as u64) << 16)
            | ((c.mv[0].x as u16 as u64) << 24)
            | ((c.mv[0].y as u16 as u64) << 40);
        let v2 = (c.mv[1].x as u16 as u64) | ((c.mv[1].y as u16 as u64) << 16);
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ v ^ (v2.rotate_left(17));
    }
    if h == 0 { 1 } else { h }
}

/// Fast deterministic fingerprint for Intra luma reference neighbors + MPM (guards RMD cache reuse).
#[inline]
fn hash_intra_ref_mpm(lref: &IntraRef, mpm: [u8; 2], w: usize, h: usize) -> u64 {
    let mut sig = 0x517C_C1B7_2722_0A95u64
        ^ ((u64::from(lref.avail_top) << 1)
            | (u64::from(lref.avail_left) << 2)
            | (u64::from(lref.avail_top_left) << 3)
            | (u64::from(mpm[0]) << 8)
            | (u64::from(mpm[1]) << 16)
            | ((lref.r_buf[2] as u64) << 24)
            | ((lref.c_buf[2] as u64) << 40));
    let step_x = (w >> 2).max(1);
    let mut i = 1usize;
    while i <= w {
        sig = sig.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (lref.r_buf[2 + i] as u64);
        i += step_x;
    }
    let tr_end = (2 + 2 * w).min(lref.r_buf.len() - 1);
    sig = sig.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (lref.r_buf[tr_end] as u64);
    let step_y = (h >> 2).max(1);
    let mut j = 1usize;
    while j <= h {
        sig = sig.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (lref.c_buf[2 + j] as u64);
        j += step_y;
    }
    let bl_end = (2 + 2 * h).min(lref.c_buf.len() - 1);
    sig = sig.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (lref.c_buf[bl_end] as u64);
    if sig == 0 { 1 } else { sig }
}

/// Compare two leaf `CuInfo` mode candidates for deduplication inside `Top2ResCands`.
#[inline]
fn cu_rdo_key_eq(a: &CuInfo, b: &CuInfo) -> bool {
    a.pred_mode == b.pred_mode
        && a.inter_dir == b.inter_dir
        && a.ref_idx == b.ref_idx
        && a.mv == b.mv
        && a.skip_idx == b.skip_idx
        && a.umve_flag == b.umve_flag
        && a.umve_mv_idx == b.umve_mv_idx
        && a.umve_step_idx == b.umve_step_idx
        && a.umve_dir_idx == b.umve_dir_idx
        && a.awp_flag == b.awp_flag
        && a.awp_index == b.awp_index
        && a.awp_cand_idx == b.awp_cand_idx
        && a.affine_flag == b.affine_flag
        && a.affine_cand_idx == b.affine_cand_idx
        && a.affine_amvr_idx == b.affine_amvr_idx
        && a.affine_cpmv == b.affine_cpmv
        && a.amvr_idx == b.amvr_idx
        && a.extend_mvr_flag == b.extend_mvr_flag
        && a.smvd_flag == b.smvd_flag
        && a.bgc_flag == b.bgc_flag
        && a.bgc_idx == b.bgc_idx
        && a.ist_tu_flag == b.ist_tu_flag
        && a.sbt_info == b.sbt_info
        && a.luma_mode == b.luma_mode
        && a.chroma_mode == b.chroma_mode
        && a.bv == b.bv
        && a.cbvp_idx == b.cbvp_idx
        && a.abvr_idx == b.abvr_idx
}

/// Small sorted top-2 container of distinct residual-capable CU candidates for `RdoqMode::Top2`.
#[derive(Default)]
struct Top2ResCands {
    cands: [(CuInfo, f64); 2],
    cnt: usize,
}

impl Top2ResCands {
    #[inline]
    fn push(&mut self, cu: CuInfo, cost: f64) {
        if matches!(cu.pred_mode, PredMode::Skip | PredMode::Isc)
            || cu.w > 64
            || cu.h > 64
            || cu.ctp_zero_flag != 0
        {
            return;
        }
        for i in 0..self.cnt {
            if cu_rdo_key_eq(&self.cands[i].0, &cu) {
                if cost < self.cands[i].1 {
                    self.cands[i] = (cu, cost);
                    if self.cnt == 2 && self.cands[1].1 < self.cands[0].1 {
                        self.cands.swap(0, 1);
                    }
                }
                return;
            }
        }
        if self.cnt < 2 {
            self.cands[self.cnt] = (cu, cost);
            self.cnt += 1;
            if self.cnt == 2 && self.cands[1].1 < self.cands[0].1 {
                self.cands.swap(0, 1);
            }
        } else if cost < self.cands[1].1 {
            self.cands[1] = (cu, cost);
            if self.cands[1].1 < self.cands[0].1 {
                self.cands.swap(0, 1);
            }
        }
    }
}

/// Fast deterministic horizontal (`|dx|`) vs vertical (`|dy|`) luma gradient sums for BT/EQT pruning.
/// `grad_h` measures vertical edges (favors `BtVer`/`EqtVer`); `grad_v` measures horizontal edges (`BtHor`/`EqtHor`).
#[inline]
fn block_hv_gradient(orig_pic: &Avs3Pic, x0: usize, y0: usize, w: usize, h: usize) -> (u64, u64) {
    let bw = w.min(orig_pic.coded_w.saturating_sub(x0));
    let bh = h.min(orig_pic.coded_h.saturating_sub(y0));
    if bw < 2 || bh < 2 {
        return (0, 0);
    }
    let step = if bw >= 16 && bh >= 16 { 2usize } else { 1usize };
    let stride = orig_pic.stride_y;
    let base = orig_pic.y_origin + y0 * stride + x0;
    let buf = &orig_pic.y_buf;
    let mut grad_h = 0u64;
    let mut grad_v = 0u64;
    let mut y = 0usize;
    while y + 1 < bh {
        let r0 = base + y * stride;
        let r1 = r0 + stride;
        let mut x = 0usize;
        while x + 1 < bw {
            let p = i32::from(buf[r0 + x]);
            let pr = i32::from(buf[r0 + x + 1]);
            let pd = i32::from(buf[r1 + x]);
            grad_h += (p - pr).unsigned_abs() as u64;
            grad_v += (p - pd).unsigned_abs() as u64;
            x += step;
        }
        y += step;
    }
    (grad_h, grad_v)
}

/// Reusable snapshot of the best residual-capable Inter CU (`best_res_inter`)
/// so Inter-IST and SBT trials only re-run luma TQ + SSE + CABAC without repeating
/// Inter MC (DMVR/BIO/OBMC/AWP/Affine) or Chroma MC/TQ+RDOQ.
struct SbtBaseCache {
    cu: CuInfo,
    awp_commit: Option<(u8, AwpMotion, AwpMotion)>,
    affine_commit: Option<(u8, usize)>,
    sse_uv: u64,
    pred_y: Vec<Pel>,
    rec_u: Vec<Pel>,
    rec_v: Vec<Pel>,
    coeff_u: Vec<Coeff>,
    coeff_v: Vec<Coeff>,
    affine_mv_l0: Vec<[i32; 2]>,
    affine_mv_l1: Vec<[i32; 2]>,
}

impl SbtBaseCache {
    fn new() -> Self {
        Self {
            cu: CuInfo::default(),
            awp_commit: None,
            affine_commit: None,
            sse_uv: 0,
            pred_y: vec![0; 64 * 64],
            rec_u: vec![0; 32 * 32],
            rec_v: vec![0; 32 * 32],
            coeff_u: vec![0; 32 * 32],
            coeff_v: vec![0; 32 * 32],
            affine_mv_l0: vec![[0; 2]; 16 * 16],
            affine_mv_l1: vec![[0; 2]; 16 * 16],
        }
    }
}

struct EncScratch {
    pred_y: Vec<Pel>,
    pred_u: Vec<Pel>,
    pred_v: Vec<Pel>,
    rec_y: Vec<Pel>,
    rec_u: Vec<Pel>,
    rec_v: Vec<Pel>,
    res_in: Vec<Res>,
    res_rec: Vec<Res>,
    coeff_y: Vec<Coeff>,
    coeff_u: Vec<Coeff>,
    coeff_v: Vec<Coeff>,
    fwd_coeff: Vec<i32>,
    dq_coeff: Vec<Coeff>,
    me: MeScratch,
    awp_p0_y: Vec<Pel>,
    awp_p1_y: Vec<Pel>,
    awp_p0_u: Vec<Pel>,
    awp_p1_u: Vec<Pel>,
    awp_p0_v: Vec<Pel>,
    awp_p1_v: Vec<Pel>,
    awp_cand_y: Vec<Pel>,
    affine_mv_l0: Vec<[i32; 2]>,
    affine_mv_l1: Vec<[i32; 2]>,
    bi_p0_y: Vec<Pel>,
    bi_p1_y: Vec<Pel>,
    bi_p0_u: Vec<Pel>,
    bi_p1_u: Vec<Pel>,
    bi_p0_v: Vec<Pel>,
    bi_p1_v: Vec<Pel>,
    isc_search: IscSearchScratch,
    evs_pool: Vec<IscEvsCu>,
    last_cu: CuInfo,
    last_awp_commit: Option<(u8, AwpMotion, AwpMotion)>,
    last_affine_commit: Option<(u8, usize)>,
    last_sse_uv: u64,
    sbt_base: SbtBaseCache,
    lcu_cache: LcuSubCuCache,
}

impl EncScratch {
    fn new() -> Self {
        let max_y = AVS3_MAX_LCU_SIZE * AVS3_MAX_LCU_SIZE;
        let max_c = max_y >> 2;
        Self {
            pred_y: vec![0; max_y],
            pred_u: vec![0; max_c],
            pred_v: vec![0; max_c],
            rec_y: vec![0; max_y],
            rec_u: vec![0; max_c],
            rec_v: vec![0; max_c],
            res_in: vec![0; max_y],
            res_rec: vec![0; max_y],
            coeff_y: vec![0; max_y],
            coeff_u: vec![0; max_c],
            coeff_v: vec![0; max_c],
            fwd_coeff: vec![0; 64 * 64],
            dq_coeff: vec![0; 64 * 64],
            me: MeScratch::new(),
            awp_p0_y: vec![0; 64 * 64],
            awp_p1_y: vec![0; 64 * 64],
            awp_p0_u: vec![0; 32 * 32],
            awp_p1_u: vec![0; 32 * 32],
            awp_p0_v: vec![0; 32 * 32],
            awp_p1_v: vec![0; 32 * 32],
            awp_cand_y: vec![0; 5 * 64 * 64],
            affine_mv_l0: vec![[0; 2]; 32 * 32],
            affine_mv_l1: vec![[0; 2]; 32 * 32],
            bi_p0_y: vec![0; max_y],
            bi_p1_y: vec![0; max_y],
            bi_p0_u: vec![0; max_c],
            bi_p1_u: vec![0; max_c],
            bi_p0_v: vec![0; max_c],
            bi_p1_v: vec![0; max_c],
            isc_search: IscSearchScratch::new(),
            evs_pool: Vec::new(),
            last_cu: CuInfo::default(),
            last_awp_commit: None,
            last_affine_commit: None,
            last_sse_uv: 0,
            sbt_base: SbtBaseCache::new(),
            lcu_cache: LcuSubCuCache::new(),
        }
    }
}

/// Finalized CU record logged during Phase-2 commit so two-stage LF Stage-3
/// can emit exact CABAC bitstreams without re-running MC/Intra/TQ/RDOQ.
#[derive(Clone, Copy, Default)]
struct CommittedCuLog {
    cu: CuInfo,
    hbvp_not_empty: bool,
    evs_prev_pv_buf_size: u8,
    coeff_y_off: u32,
    coeff_y_len: u16,
    coeff_u_off: u32,
    coeff_u_len: u16,
    coeff_v_off: u32,
    coeff_v_len: u16,
}

/// Saved per-LCU finalized coding-tree plan + compact quantized coeff log
/// for zero-recompute Stage-3 two-stage ESAO/CCSAO/ALF/EALF picture packaging.
#[derive(Default)]
struct PatchPlanBuf {
    recs: Vec<PlanRec>,
    lcu_ranges: Vec<(usize, usize)>,
    isc_parts: Vec<IscPart>,
    evs_cus: Vec<IscEvsCu>,
    cu_logs: Vec<CommittedCuLog>,
    coeffs: Vec<Coeff>,
}

/// Per-worker persistent reusable scratch state for zero-`unsafe` `Avs3ThreadPool` execution.
struct WorkerScratch {
    ae_real: MaecEncoder,
    ae_rdo: MaecEncoder,
    state: TreeState,
    arena: PlanArena,
    scratch: EncScratch,
    rec_pic: Option<Avs3Pic>,
    bs: Bitstream,
    plan_buf: PatchPlanBuf,
}

impl WorkerScratch {
    fn new(sqh: Option<&Avs3Sqh>) -> Self {
        let rec_pic = sqh.map(|s| {
            let mut p = Avs3Pic::new(
                s.horizontal_size as usize,
                s.vertical_size as usize,
                s.lcu_size,
                s.bit_depth,
                true,
            );
            p.clear_maps_uncoded();
            p
        });
        Self {
            ae_real: MaecEncoder::new(PicType::I, 32768),
            ae_rdo: MaecEncoder::new_rdo(PicType::I),
            state: TreeState::default(),
            arena: PlanArena::new(),
            scratch: EncScratch::new(),
            rec_pic,
            bs: Bitstream::with_capacity(16384),
            plan_buf: PatchPlanBuf::default(),
        }
    }

    #[inline]
    fn init_rec_pic(&mut self, sqh: &Avs3Sqh) {
        if self.rec_pic.is_none() {
            let mut p = Avs3Pic::new(
                sqh.horizontal_size as usize,
                sqh.vertical_size as usize,
                sqh.lcu_size,
                sqh.bit_depth,
                true,
            );
            p.clear_maps_uncoded();
            self.rec_pic = Some(p);
        }
    }
}

/// Compact per-patch output buffer (only `[px0..px1, py0..py1]` Y/U/V + Hot/Cold SCU slices +
/// bitstream bytes + optional Stage-3 plan) reused across frames to eliminate full-frame
/// copies during persistent-pool patch parallelization.
#[derive(Default)]
struct CompactPatchResult {
    pht: Avs3PatchHdr,
    pw: usize,
    ph: usize,
    y_buf: Vec<Pel>,
    u_buf: Vec<Pel>,
    v_buf: Vec<Pel>,
    scu_hot: Vec<ScuHot>,
    scu_cu_id: Vec<u32>,
    scu_bv: Vec<Mv>,
    scu_affine_pos: Vec<(u16, u16)>,
    bs_bytes: Vec<u8>,
    plan_buf: PatchPlanBuf,
}

enum PoolTask {
    Stateless(Arc<dyn Fn(usize) + Send + Sync + 'static>),
    WithScratch(Arc<dyn Fn(&mut WorkerScratch, usize) + Send + Sync + 'static>),
}

struct PoolJob {
    count: usize,
    next_idx: AtomicUsize,
    task: PoolTask,
}

struct PoolEpoch {
    generation: u64,
    shutdown: bool,
    active_workers: usize,
    job: Option<Arc<PoolJob>>,
}

/// Zero-`unsafe` persistent work-stealing OS thread pool created once per
/// `Avs3Encoder` instance and cleanly joined in `Drop`.
struct Avs3ThreadPool {
    num_bg: usize,
    shared: Arc<(Mutex<PoolEpoch>, Condvar, Condvar)>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl Avs3ThreadPool {
    fn new(eff_threads: usize) -> Option<Self> {
        if eff_threads <= 1 {
            return None;
        }
        let num_bg = eff_threads - 1;
        let shared = Arc::new((
            Mutex::new(PoolEpoch {
                generation: 0,
                shutdown: false,
                active_workers: 0,
                job: None,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let mut handles = Vec::with_capacity(num_bg);
        for _ in 0..num_bg {
            let shared_c = Arc::clone(&shared);
            let h = std::thread::spawn(move || {
                let (ref lock, ref wake_workers, ref wake_main) = *shared_c;
                let mut my_gen = 0u64;
                let mut ws = WorkerScratch::new(None);
                loop {
                    let job_arc = {
                        let mut st = lock.lock().unwrap();
                        while !st.shutdown && st.generation == my_gen {
                            st = wake_workers.wait(st).unwrap();
                        }
                        if st.shutdown {
                            break;
                        }
                        my_gen = st.generation;
                        st.job.as_ref().map(Arc::clone)
                    };
                    if let Some(job) = job_arc {
                        loop {
                            let idx = job.next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= job.count {
                                break;
                            }
                            match &job.task {
                                PoolTask::Stateless(f) => f(idx),
                                PoolTask::WithScratch(f) => f(&mut ws, idx),
                            }
                        }
                        /* Drop local Arc<PoolJob> BEFORE signaling main so all captured Arcs
                         * return to strong_count == 1 before parallel_for* returns. */
                        drop(job);
                    }
                    let mut st = lock.lock().unwrap();
                    st.active_workers -= 1;
                    if st.active_workers == 0 {
                        wake_main.notify_one();
                    }
                }
            });
            handles.push(h);
        }
        Some(Self {
            num_bg,
            shared,
            handles,
        })
    }

    fn run_job(&self, job: Arc<PoolJob>, mut main_ws: Option<&mut WorkerScratch>) {
        if job.count == 0 {
            return;
        }
        if job.count == 1 || self.num_bg == 0 {
            match &job.task {
                PoolTask::Stateless(f) => f(0),
                PoolTask::WithScratch(f) => {
                    f(main_ws.expect("main_ws required"), 0);
                }
            }
            return;
        }
        let (ref lock, ref wake_workers, ref wake_main) = *self.shared;
        {
            let mut st = lock.lock().unwrap();
            st.job = Some(Arc::clone(&job));
            st.active_workers = self.num_bg;
            st.generation = st.generation.wrapping_add(1);
            wake_workers.notify_all();
        }
        loop {
            let idx = job.next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= job.count {
                break;
            }
            match &job.task {
                PoolTask::Stateless(f) => f(idx),
                PoolTask::WithScratch(f) => {
                    f(main_ws.as_deref_mut().expect("main_ws required"), idx);
                }
            }
        }
        drop(job);
        let mut st = lock.lock().unwrap();
        while st.active_workers > 0 {
            st = wake_main.wait(st).unwrap();
        }
        st.job = None;
    }

    fn parallel_for(&self, count: usize, f: Arc<dyn Fn(usize) + Send + Sync + 'static>) {
        let job = Arc::new(PoolJob {
            count,
            next_idx: AtomicUsize::new(0),
            task: PoolTask::Stateless(f),
        });
        self.run_job(job, None);
    }

    fn parallel_for_with_scratch<F>(&self, main_ws: &mut WorkerScratch, count: usize, f: F)
    where
        F: Fn(&mut WorkerScratch, usize) + Send + Sync + 'static,
    {
        let job = Arc::new(PoolJob {
            count,
            next_idx: AtomicUsize::new(0),
            task: PoolTask::WithScratch(Arc::new(f)),
        });
        self.run_job(job, Some(main_ws));
    }
}

impl Drop for Avs3ThreadPool {
    fn drop(&mut self) {
        let (ref lock, ref wake_workers, _) = *self.shared;
        if let Ok(mut st) = lock.lock() {
            st.shutdown = true;
            st.job = None;
            wake_workers.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Input descriptor for one frame inside a lossless RA-B FPP parallel wave.
struct FppFrameInput {
    orig_pic: Arc<Avs3Pic>,
    doi: i32,
    poi: i32,
    temporal_id: u8,
    leaf_tid: u8,
    qp: i32,
    lookahead_cplx: Option<f64>,
    cutree_qp_off: Option<Arc<Vec<i8>>>,
}

/// Completed FPP wave frame (RA-B or AI) queued for strict DOI-order DPB/RC/bitstream commit.
struct FppReadyFrame {
    rec_pic: Avs3Pic,
    ph: Avs3PicHdr,
    pkt_bytes: Vec<u8>,
    patch_ranges: Vec<(usize, usize)>,
    sqh_prefix_bytes: usize,
    stat: EncStat,
}

/// Immutable per-patch context shared across tree search, replay, and CU coding.
#[derive(Clone, Copy)]
struct FrameWork<'a> {
    sqh: &'a Avs3Sqh,
    dpb: &'a Dpb,
    ph: &'a Avs3PicHdr,
    pht: &'a Avs3PatchHdr,
    orig_pic: &'a Avs3Pic,
    patch_id: u16,
    lambda_sse: f64,
    lambda_sad: f64,
    params: PresetParams,
    rdoq_enable: bool,
    rdoq_mode: RdoqMode,
    is_placebo: bool,
    pir_force_intra: bool,
    pir_max_ref_x: Option<i32>,
    rc_lcu_qp_off: i32,
    cutree_qp_map: Option<&'a [i8]>,
    cutree_bw: usize,
    vaq_qp_map: Option<&'a [i8]>,
    vaq_bw: usize,
    orig_ac_prefix: Option<&'a [u64]>,
    orig_ac_pw: usize,
    psy_rd_scale: f64,
    psy_rdoq: f64,
    chroma_wt_cb: f64,
    chroma_wt_cr: f64,
    lcu_x0: usize,
    lcu_y0: usize,
}

/// Core frame encoder state kept separate from GOP reordering queues so that
/// `&self.gop_buf[i].pic` / `&self.ready_q[i].pic` and `&mut self.core` can
/// be borrowed simultaneously with zero extra frame copies.
struct EncCore {
    cfg: Avs3Cfg,
    sqh: Arc<Avs3Sqh>,
    params: PresetParams,
    is_placebo: bool,
    eff_threads: usize,
    rc: Arc<RateControl>,
    dpb: Arc<Dpb>,
    bs: Bitstream,
    main_ws: WorkerScratch,
    pool: Option<Avs3ThreadPool>,
    patch_out: Arc<Vec<Mutex<CompactPatchResult>>>,
    lcu_exports: Arc<Vec<RwLock<CompactLcuExport>>>,
    row_plans: Arc<Vec<Mutex<PatchPlanBuf>>>,
    row_ae_snaps: Arc<Vec<Mutex<MaecRdoState>>>,
    dbf_bands: Arc<Vec<Mutex<Vec<Pel>>>>,
    fpp_rec_pool: Vec<Avs3Pic>,
    last_coded_doi: i32,
    has_coded_pic: bool,
    seq_hdr_emitted: bool,
    replay_pic: Option<Avs3Pic>,
    ccsao_dbf_pic: Option<Avs3Pic>,
    alf_history: AlfHistory,
    st_patch_plans: Vec<PatchPlanBuf>,
}

pub struct Avs3Encoder {
    core: EncCore,
    next_doi: i32,
    next_wave_id: u32,
    has_ingested_first: bool,
    last_keyframe_poi: i32,
    gop_buf: Vec<GopSlot>,
    gop_cnt: usize,
    ready_q: Vec<GopSlot>,
    ready_head: usize,
    ready_cnt: usize,
    fpp_cache: VecDeque<FppReadyFrame>,
    ai_pending: VecDeque<Arc<Avs3Pic>>,
    ai_in_pool: Vec<Arc<Avs3Pic>>,
    la_queue: LookaheadQueue,
    sc_analyzer: Option<HalfResAnalyzer>,
}

/* =========================================================================
 * Helper Utilities
 * ========================================================================= */

#[inline]
fn calc_lambda_sse(qp: i32, pic_type: PicType) -> f64 {
    let base = 0.68 * 2.0_f64.powf((qp - 12) as f64 / 4.0);
    match pic_type {
        PicType::I => base * 0.85,
        PicType::B => base * 1.15,
        PicType::P => base,
    }
}

fn copy_pic_pixels(dst: &mut Avs3Pic, src: &Avs3Pic) {
    for y in 0..dst.height {
        let s0 = src.y_offset(0, y as isize);
        let d0 = dst.y_offset(0, y as isize);
        dst.y_buf[d0..d0 + dst.width].copy_from_slice(&src.y_buf[s0..s0 + dst.width]);
    }
    let cw = dst.width >> 1;
    let ch = dst.height >> 1;
    for y in 0..ch {
        let s0 = src.c_offset(0, y as isize);
        let d0 = dst.c_offset(0, y as isize);
        dst.u_buf[d0..d0 + cw].copy_from_slice(&src.u_buf[s0..s0 + cw]);
        dst.v_buf[d0..d0 + cw].copy_from_slice(&src.v_buf[s0..s0 + cw]);
    }
    pic_pad_coded_area(dst);
    if dst.bit_depth == 8 {
        dst.sync_y_u8();
    }
}

fn clear_scu_region(pic: &mut Avs3Pic, x0: usize, y0: usize, w: usize, h: usize) {
    let x_end = (x0 + w).min(pic.coded_w);
    let y_end = (y0 + h).min(pic.coded_h);
    let sx0 = x0 >> 2;
    let sy0 = y0 >> 2;
    let sx1 = x_end >> 2;
    let sy1 = y_end >> 2;
    let scu_w = pic.scu_w;
    for sy in sy0..sy1 {
        let row = sy * scu_w;
        pic.scu_hot[row + sx0..row + sx1].fill(ScuHot::UNCODED_PATCH);
        pic.scu_cu_id[row + sx0..row + sx1].fill(0);
    }
    if !pic.scu_bv.is_empty() {
        for sy in sy0..sy1 {
            let row = sy * scu_w;
            pic.scu_bv[row + sx0..row + sx1].fill(Mv::ZERO);
        }
    }
    if !pic.scu_affine_pos.is_empty() {
        for sy in sy0..sy1 {
            let row = sy * scu_w;
            pic.scu_affine_pos[row + sx0..row + sx1].fill((0, 0));
        }
    }
}

#[inline]
fn write_y_block(
    pic: &mut Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    src: &[Pel],
    src_stride: usize,
) {
    let sync_u8 = pic.y_u8_valid;
    for j in 0..h {
        let d0 = pic.y_offset(x as isize, (y + j) as isize);
        let s0 = j * src_stride;
        let srow = &src[s0..s0 + w];
        pic.y_buf[d0..d0 + w].copy_from_slice(srow);
        if sync_u8 {
            let dst_u8 = &mut pic.y_buf_u8[d0..d0 + w];
            for i in 0..w {
                dst_u8[i] = srow[i] as u8;
            }
        }
    }
}

#[inline]
fn write_u_block(
    pic: &mut Avs3Pic,
    cx: usize,
    cy: usize,
    cw: usize,
    ch: usize,
    src: &[Pel],
    src_stride: usize,
) {
    for j in 0..ch {
        let d0 = pic.c_offset(cx as isize, (cy + j) as isize);
        let s0 = j * src_stride;
        pic.u_buf[d0..d0 + cw].copy_from_slice(&src[s0..s0 + cw]);
    }
}

#[inline]
fn write_v_block(
    pic: &mut Avs3Pic,
    cx: usize,
    cy: usize,
    cw: usize,
    ch: usize,
    src: &[Pel],
    src_stride: usize,
) {
    for j in 0..ch {
        let d0 = pic.c_offset(cx as isize, (cy + j) as isize);
        let s0 = j * src_stride;
        pic.v_buf[d0..d0 + cw].copy_from_slice(&src[s0..s0 + cw]);
    }
}

/// Section 9.5.2: Derive PreviousCuQp for CUDQP.
fn get_prev_cu_qp(
    state: &TreeState,
    pic: &Avs3Pic,
    pht: &Avs3PatchHdr,
    x: usize,
    y: usize,
    patch_id: u16,
) -> i32 {
    if x == state.cudqp.group_x && y == state.cudqp.group_y {
        if x > 0 {
            let l_scu = (y >> 2) * pic.scu_w + ((x - 1) >> 2);
            let h = pic.scu_hot[l_scu];
            if h.is_avail(patch_id) {
                return h.qp as i32;
            }
        }
        return pht.patch_qp as i32;
    }
    state.last_luma_cu_qp
}

fn derive_cu_qps(
    fw: &FrameWork<'_>,
    state: &TreeState,
    pic: &Avs3Pic,
    cu: &mut CuInfo,
) {
    let bd = fw.sqh.bit_depth;
    let max_qp = 63 + 8 * (bd - 8);
    let fixed_qp = fw.ph.fixed_picture_qp_flag != 0 || fw.pht.fixed_patch_qp_flag != 0;

    if cu.tree_comp == TreeComp::Chroma {
        if !fixed_qp && fw.ph.cu_delta_qp_flag != 0 {
            let br_x = (cu.x + cu.w - 4) >> 2;
            let br_y = (cu.y + cu.h - 4) >> 2;
            cu.qp_y = pic.scu_hot[br_y * pic.scu_w + br_x].qp as i32;
        } else {
            cu.qp_y = fw.pht.patch_qp as i32;
        }
        cu.qp_delta = 0;
    } else if !fixed_qp && fw.ph.cu_delta_qp_flag != 0 {
        let prev_qp = get_prev_cu_qp(state, pic, fw.pht, cu.x, cu.y, fw.patch_id);
        let target = clip3(0, max_qp, prev_qp + cu.qp_delta);
        cu.qp_delta = target - prev_qp;
        cu.qp_y = target;
    } else {
        cu.qp_y = fw.pht.patch_qp as i32;
        cu.qp_delta = 0;
    }

    cu.qp_cb = derive_chroma_qp(cu.qp_y, fw.ph.chroma_quant_param_delta_cb as i32, bd);
    cu.qp_cr = derive_chroma_qp(cu.qp_y, fw.ph.chroma_quant_param_delta_cr as i32, bd);
}

#[inline]
fn avg_bi_strided(
    p0: &[Pel],
    s0: usize,
    p1: &[Pel],
    s1: usize,
    dst: &mut [Pel],
    dst_stride: usize,
    w: usize,
    h: usize,
) {
    for j in 0..h {
        let r0 = j * s0;
        let r1 = j * s1;
        let rd = j * dst_stride;
        for i in 0..w {
            dst[rd + i] = ((u32::from(p0[r0 + i]) + u32::from(p1[r1 + i]) + 1) >> 1) as Pel;
        }
    }
}

/// Normative Inter prediction (T/AI 109.2-2021 Sections 9.8.1–9.8.4) for non-Affine,
/// non-AWP, non-Chroma-only CUs:
///   1. Sample & gradient generation: DMVR (`9.8.2.4`, incl. per-subblock `SbTMVP`) or regular MC (`9.8.2.2`) + BIO gradients (`9.8.2.5.3`)
///   2. Synthesis: BIO (`9.8.3.2`, incl. per-subblock `SbTMVP`), OBMC (`9.8.3.5` + `9.5.7.11`), or standard average (`9.8.3.3`)
///   3. Refinement: BGC (`9.8.4.2`) on Bi-pred CUs.
fn inter_pred_cu_normative(
    fw: &FrameWork<'_>,
    rec_pic: &Avs3Pic,
    cu: &CuInfo,
    has_chroma: bool,
    scratch: &mut EncScratch,
) {
    let sqh = fw.sqh;
    let bd = sqh.bit_depth;
    let x = cu.x;
    let y = cu.y;
    let w = cu.w;
    let h = cu.h;
    let cw = w >> 1;
    let ch = h >> 1;
    let area_y = w * h;
    let area_c = cw * ch;

    /* Zero-overhead fast path when BIO, DMVR, and OBMC are all disabled */
    if sqh.bio_enable_flag == 0 && sqh.dmvr_enable_flag == 0 && sqh.obmc_enable_flag == 0 {
        inter_pred_cu_scratch(
            fw.dpb,
            cu,
            bd,
            Some((&mut scratch.pred_y[..area_y], w)),
            if has_chroma {
                Some((&mut scratch.pred_u[..area_c], cw))
            } else {
                None
            },
            if has_chroma {
                Some((&mut scratch.pred_v[..area_c], cw))
            } else {
                None
            },
            &mut scratch.me,
        );
        return;
    }

    /* Case A: SbTMVP (Sec 9.8.2.1 p.324 per-subblock DMVR + Sec 9.8.3.1 Case 4 per-subblock BIO) */
    if cu.sbtmvp_flag != 0 {
        let sw = w >> 1;
        let sh = h >> 1;
        let scw = cw >> 1;
        let sch = ch >> 1;
        let s_area_y = sw * sh;
        let s_area_c = scw * sch;

        for s in 0..4usize {
            let sx = x + (s & 1) * sw;
            let sy = y + (s >> 1) * sh;
            let dst_y_off = (s >> 1) * sh * w + (s & 1) * sw;
            let dst_c_off = (s >> 1) * sch * cw + (s & 1) * scw;
            let r0 = cu.sub_ref_idx[s][0];
            let r1 = cu.sub_ref_idx[s][1];
            let mv0 = cu.sub_mv[s][0];
            let mv1 = cu.sub_mv[s][1];

            if r0 >= 0 && r1 >= 0 {
                let ref0 = fw.dpb.ref_pic(0, r0 as usize).expect("sbtmvp ref0");
                let ref1 = fw.dpb.ref_pic(1, r1 as usize).expect("sbtmvp ref1");
                let dmvr_on = sqh.dmvr_enable_flag != 0
                    && refs_dmvr_symmetric(ref0.poi, ref1.poi, rec_pic.poi)
                    && !(ref0.poi == ref1.poi && mv0 == mv1);
                let bio_on = sqh.bio_enable_flag != 0
                    && refs_opposite_sides(ref0.poi, ref1.poi, rec_pic.poi);

                if dmvr_on {
                    let grads = if bio_on {
                        Some((
                            &mut scratch.me.grad_x0[..s_area_y],
                            &mut scratch.me.grad_y0[..s_area_y],
                            &mut scratch.me.grad_x1[..s_area_y],
                            &mut scratch.me.grad_y1[..s_area_y],
                            sw,
                        ))
                    } else {
                        None
                    };
                    mc_dmvr_block(
                        ref0,
                        ref1,
                        sx,
                        sy,
                        sw,
                        sh,
                        mv0,
                        mv1,
                        bd,
                        Some((&mut scratch.bi_p0_y[..s_area_y], sw)),
                        Some((&mut scratch.bi_p1_y[..s_area_y], sw)),
                        if has_chroma {
                            Some((&mut scratch.bi_p0_u[..s_area_c], scw))
                        } else {
                            None
                        },
                        if has_chroma {
                            Some((&mut scratch.bi_p1_u[..s_area_c], scw))
                        } else {
                            None
                        },
                        if has_chroma {
                            Some((&mut scratch.bi_p0_v[..s_area_c], scw))
                        } else {
                            None
                        },
                        if has_chroma {
                            Some((&mut scratch.bi_p1_v[..s_area_c], scw))
                        } else {
                            None
                        },
                        grads,
                        &mut scratch.me.tmp_mc,
                    );
                } else {
                    mc_luma_uni_with_tmp(
                        ref0,
                        sx,
                        sy,
                        sw,
                        sh,
                        mv0,
                        bd,
                        &mut scratch.bi_p0_y[..s_area_y],
                        sw,
                        &mut scratch.me.tmp_mc,
                    );
                    mc_luma_uni_with_tmp(
                        ref1,
                        sx,
                        sy,
                        sw,
                        sh,
                        mv1,
                        bd,
                        &mut scratch.bi_p1_y[..s_area_y],
                        sw,
                        &mut scratch.me.tmp_mc,
                    );
                    if bio_on {
                        mc_luma_bio_grad(
                            ref0,
                            sx,
                            sy,
                            sw,
                            sh,
                            mv0,
                            &mut scratch.me.grad_x0[..s_area_y],
                            &mut scratch.me.grad_y0[..s_area_y],
                            sw,
                            &mut scratch.me.tmp_mc,
                        );
                        mc_luma_bio_grad(
                            ref1,
                            sx,
                            sy,
                            sw,
                            sh,
                            mv1,
                            &mut scratch.me.grad_x1[..s_area_y],
                            &mut scratch.me.grad_y1[..s_area_y],
                            sw,
                            &mut scratch.me.tmp_mc,
                        );
                    }
                    if has_chroma {
                        mc_chroma_uni_with_tmp(
                            ref0,
                            COMP_U,
                            sx,
                            sy,
                            sw,
                            sh,
                            mv0,
                            bd,
                            &mut scratch.bi_p0_u[..s_area_c],
                            scw,
                            &mut scratch.me.tmp_mc,
                        );
                        mc_chroma_uni_with_tmp(
                            ref1,
                            COMP_U,
                            sx,
                            sy,
                            sw,
                            sh,
                            mv1,
                            bd,
                            &mut scratch.bi_p1_u[..s_area_c],
                            scw,
                            &mut scratch.me.tmp_mc,
                        );
                        mc_chroma_uni_with_tmp(
                            ref0,
                            COMP_V,
                            sx,
                            sy,
                            sw,
                            sh,
                            mv0,
                            bd,
                            &mut scratch.bi_p0_v[..s_area_c],
                            scw,
                            &mut scratch.me.tmp_mc,
                        );
                        mc_chroma_uni_with_tmp(
                            ref1,
                            COMP_V,
                            sx,
                            sy,
                            sw,
                            sh,
                            mv1,
                            bd,
                            &mut scratch.bi_p1_v[..s_area_c],
                            scw,
                            &mut scratch.me.tmp_mc,
                        );
                    }
                }

                if bio_on {
                    apply_bio_block(
                        &scratch.bi_p0_y[..s_area_y],
                        sw,
                        &scratch.bi_p1_y[..s_area_y],
                        sw,
                        &scratch.me.grad_x0[..s_area_y],
                        &scratch.me.grad_y0[..s_area_y],
                        &scratch.me.grad_x1[..s_area_y],
                        &scratch.me.grad_y1[..s_area_y],
                        sw,
                        &mut scratch.pred_y[dst_y_off..],
                        w,
                        sw,
                        sh,
                        bd,
                    );
                } else {
                    avg_bi_strided(
                        &scratch.bi_p0_y[..s_area_y],
                        sw,
                        &scratch.bi_p1_y[..s_area_y],
                        sw,
                        &mut scratch.pred_y[dst_y_off..],
                        w,
                        sw,
                        sh,
                    );
                }
                if has_chroma {
                    avg_bi_strided(
                        &scratch.bi_p0_u[..s_area_c],
                        scw,
                        &scratch.bi_p1_u[..s_area_c],
                        scw,
                        &mut scratch.pred_u[dst_c_off..],
                        cw,
                        scw,
                        sch,
                    );
                    avg_bi_strided(
                        &scratch.bi_p0_v[..s_area_c],
                        scw,
                        &scratch.bi_p1_v[..s_area_c],
                        scw,
                        &mut scratch.pred_v[dst_c_off..],
                        cw,
                        scw,
                        sch,
                    );
                }
            } else {
                let (list, ridx, mv) = if r1 >= 0 {
                    (1usize, r1 as usize, mv1)
                } else {
                    (0usize, r0.max(0) as usize, mv0)
                };
                let ref_pic = fw.dpb.ref_pic(list, ridx).expect("sbtmvp uni ref");
                mc_luma_uni_with_tmp(
                    ref_pic,
                    sx,
                    sy,
                    sw,
                    sh,
                    mv,
                    bd,
                    &mut scratch.pred_y[dst_y_off..],
                    w,
                    &mut scratch.me.tmp_mc,
                );
                if has_chroma {
                    mc_chroma_uni_with_tmp(
                        ref_pic,
                        COMP_U,
                        sx,
                        sy,
                        sw,
                        sh,
                        mv,
                        bd,
                        &mut scratch.pred_u[dst_c_off..],
                        cw,
                        &mut scratch.me.tmp_mc,
                    );
                    mc_chroma_uni_with_tmp(
                        ref_pic,
                        COMP_V,
                        sx,
                        sy,
                        sw,
                        sh,
                        mv,
                        bd,
                        &mut scratch.pred_v[dst_c_off..],
                        cw,
                        &mut scratch.me.tmp_mc,
                    );
                }
            }
        }
        return;
    }

    /* Case B: Regular Non-SbTMVP CU (Skip / Direct / UMVE / Inter / SMVD) */
    if cu.inter_dir == InterDir::Bi {
        let ref0 = fw.dpb.ref_pic(0, cu.ref_idx[0] as usize).expect("bi ref0");
        let ref1 = fw.dpb.ref_pic(1, cu.ref_idx[1] as usize).expect("bi ref1");

        /* Sec 9.8.2.1 p.325: DMVR gating */
        let dmvr_on = sqh.dmvr_enable_flag != 0
            && (cu.pred_mode == PredMode::Skip || cu.pred_mode == PredMode::Direct)
            && cu.umve_flag == 0
            && w >= 8
            && h >= 8
            && refs_dmvr_symmetric(ref0.poi, ref1.poi, rec_pic.poi)
            && !(ref0.poi == ref1.poi && cu.mv[0] == cu.mv[1]);

        /* Sec 9.8.3.1 p.349: BIO gating (amvr_idx == 0 and opposite-side refs) */
        let bio_on = sqh.bio_enable_flag != 0
            && cu.amvr_idx == 0
            && refs_opposite_sides(ref0.poi, ref1.poi, rec_pic.poi);

        if !dmvr_on && !bio_on {
            inter_pred_cu_scratch(
                fw.dpb,
                cu,
                bd,
                Some((&mut scratch.pred_y[..area_y], w)),
                if has_chroma {
                    Some((&mut scratch.pred_u[..area_c], cw))
                } else {
                    None
                },
                if has_chroma {
                    Some((&mut scratch.pred_v[..area_c], cw))
                } else {
                    None
                },
                &mut scratch.me,
            );
            return;
        }

        /* Step 1: Sample & gradient generation */
        if dmvr_on {
            let grads = if bio_on {
                Some((
                    &mut scratch.me.grad_x0[..area_y],
                    &mut scratch.me.grad_y0[..area_y],
                    &mut scratch.me.grad_x1[..area_y],
                    &mut scratch.me.grad_y1[..area_y],
                    w,
                ))
            } else {
                None
            };
            mc_dmvr_block(
                ref0,
                ref1,
                x,
                y,
                w,
                h,
                cu.mv[0],
                cu.mv[1],
                bd,
                Some((&mut scratch.bi_p0_y[..area_y], w)),
                Some((&mut scratch.bi_p1_y[..area_y], w)),
                if has_chroma {
                    Some((&mut scratch.bi_p0_u[..area_c], cw))
                } else {
                    None
                },
                if has_chroma {
                    Some((&mut scratch.bi_p1_u[..area_c], cw))
                } else {
                    None
                },
                if has_chroma {
                    Some((&mut scratch.bi_p0_v[..area_c], cw))
                } else {
                    None
                },
                if has_chroma {
                    Some((&mut scratch.bi_p1_v[..area_c], cw))
                } else {
                    None
                },
                grads,
                &mut scratch.me.tmp_mc,
            );
        } else {
            mc_luma_uni_with_tmp(
                ref0,
                x,
                y,
                w,
                h,
                cu.mv[0],
                bd,
                &mut scratch.bi_p0_y[..area_y],
                w,
                &mut scratch.me.tmp_mc,
            );
            mc_luma_uni_with_tmp(
                ref1,
                x,
                y,
                w,
                h,
                cu.mv[1],
                bd,
                &mut scratch.bi_p1_y[..area_y],
                w,
                &mut scratch.me.tmp_mc,
            );
            if bio_on {
                mc_luma_bio_grad(
                    ref0,
                    x,
                    y,
                    w,
                    h,
                    cu.mv[0],
                    &mut scratch.me.grad_x0[..area_y],
                    &mut scratch.me.grad_y0[..area_y],
                    w,
                    &mut scratch.me.tmp_mc,
                );
                mc_luma_bio_grad(
                    ref1,
                    x,
                    y,
                    w,
                    h,
                    cu.mv[1],
                    &mut scratch.me.grad_x1[..area_y],
                    &mut scratch.me.grad_y1[..area_y],
                    w,
                    &mut scratch.me.tmp_mc,
                );
            }
            if has_chroma {
                mc_chroma_uni_with_tmp(
                    ref0,
                    COMP_U,
                    x,
                    y,
                    w,
                    h,
                    cu.mv[0],
                    bd,
                    &mut scratch.bi_p0_u[..area_c],
                    cw,
                    &mut scratch.me.tmp_mc,
                );
                mc_chroma_uni_with_tmp(
                    ref1,
                    COMP_U,
                    x,
                    y,
                    w,
                    h,
                    cu.mv[1],
                    bd,
                    &mut scratch.bi_p1_u[..area_c],
                    cw,
                    &mut scratch.me.tmp_mc,
                );
                mc_chroma_uni_with_tmp(
                    ref0,
                    COMP_V,
                    x,
                    y,
                    w,
                    h,
                    cu.mv[0],
                    bd,
                    &mut scratch.bi_p0_v[..area_c],
                    cw,
                    &mut scratch.me.tmp_mc,
                );
                mc_chroma_uni_with_tmp(
                    ref1,
                    COMP_V,
                    x,
                    y,
                    w,
                    h,
                    cu.mv[1],
                    bd,
                    &mut scratch.bi_p1_v[..area_c],
                    cw,
                    &mut scratch.me.tmp_mc,
                );
            }
        }

        /* Step 2: Synthesis (BIO on luma if bio_on, standard avg otherwise; chroma always avg) */
        if bio_on {
            apply_bio_block(
                &scratch.bi_p0_y[..area_y],
                w,
                &scratch.bi_p1_y[..area_y],
                w,
                &scratch.me.grad_x0[..area_y],
                &scratch.me.grad_y0[..area_y],
                &scratch.me.grad_x1[..area_y],
                &scratch.me.grad_y1[..area_y],
                w,
                &mut scratch.pred_y[..area_y],
                w,
                w,
                h,
                bd,
            );
        } else {
            avg_bi_strided(
                &scratch.bi_p0_y[..area_y],
                w,
                &scratch.bi_p1_y[..area_y],
                w,
                &mut scratch.pred_y[..area_y],
                w,
                w,
                h,
            );
        }
        if has_chroma {
            avg_bi_strided(
                &scratch.bi_p0_u[..area_c],
                cw,
                &scratch.bi_p1_u[..area_c],
                cw,
                &mut scratch.pred_u[..area_c],
                cw,
                cw,
                ch,
            );
            avg_bi_strided(
                &scratch.bi_p0_v[..area_c],
                cw,
                &scratch.bi_p1_v[..area_c],
                cw,
                &mut scratch.pred_v[..area_c],
                cw,
                cw,
                ch,
            );
        }

        /* Step 3: BGC refinement on top of PredMatrixComb (Sec 9.8.4.1–2) */
        if cu.bgc_flag != 0 {
            let bidx = cu.bgc_idx & 1;
            apply_bgc_block(
                &scratch.bi_p0_y[..area_y],
                &scratch.bi_p1_y[..area_y],
                &mut scratch.pred_y[..area_y],
                w,
                h,
                bidx,
                bd,
            );
            if has_chroma {
                apply_bgc_block(
                    &scratch.bi_p0_u[..area_c],
                    &scratch.bi_p1_u[..area_c],
                    &mut scratch.pred_u[..area_c],
                    cw,
                    ch,
                    bidx,
                    bd,
                );
                apply_bgc_block(
                    &scratch.bi_p0_v[..area_c],
                    &scratch.bi_p1_v[..area_c],
                    &mut scratch.pred_v[..area_c],
                    cw,
                    ch,
                    bidx,
                    bd,
                );
            }
        }
        return;
    }

    /* Uni-directional L0 / L1: Regular MC + optional OBMC (Sec 9.8.3.1 p.349 + 9.5.7.11 + 9.8.3.5) */
    inter_pred_cu_scratch(
        fw.dpb,
        cu,
        bd,
        Some((&mut scratch.pred_y[..area_y], w)),
        if has_chroma {
            Some((&mut scratch.pred_u[..area_c], cw))
        } else {
            None
        },
        if has_chroma {
            Some((&mut scratch.pred_v[..area_c], cw))
        } else {
            None
        },
        &mut scratch.me,
    );

    if sqh.obmc_enable_flag != 0 && fw.ph.pic_type == PicType::B && area_y >= 64 {
        let mut top_m = [ObmcUniMotion::INVALID; 32];
        let mut left_m = [ObmcUniMotion::INVALID; 32];
        let nw = w >> 2;
        let nh = h >> 2;
        derive_obmc_neighbor_motions(
            rec_pic,
            fw.dpb,
            x,
            y,
            w,
            h,
            fw.patch_id,
            &mut top_m[..nw],
            &mut left_m[..nh],
        );
        apply_obmc_block(
            fw.dpb,
            x,
            y,
            w,
            h,
            fw.ph.picture_obmc_blending_set_index,
            &top_m[..nw],
            &left_m[..nh],
            bd,
            Some((&mut scratch.pred_y[..area_y], w)),
            if has_chroma {
                Some((&mut scratch.pred_u[..area_c], cw))
            } else {
                None
            },
            if has_chroma {
                Some((&mut scratch.pred_v[..area_c], cw))
            } else {
                None
            },
            &mut scratch.me,
        );
    }
}

/* =========================================================================
 * M3 Helpers: IST / SBT Parity-Enforced TQ, SBT Geometry & Adaptive CUDQP
 * ========================================================================= */

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParityReq {
    Any,
    /// Table 36 (p.73): IST active with PictureTsEnableFlag=0, target IstTuFlag=0 (DCT-II).
    IstDct2,
    /// Table 36 (p.73): IST active with PictureTsEnableFlag=0, target IstTuFlag=1 (DST-VII, <16x16).
    IstDst7,
    /// Table 36 (p.73): SBT active, target SbtPosFlag=0 (NumEvenCoeff odd).
    SbtPos0,
    /// Table 36 (p.73): SBT active, target SbtPosFlag=1 (NumEvenCoeff even).
    SbtPos1,
}

/// Forward Transform -> Quant -> Normative IST/SBT Parity Enforcement -> Dequant -> Inv Transform.
/// Uses caller-owned reusable `fwd_coeff` and `dq_coeff` scratch slices (zero stack zeroing).
#[allow(clippy::too_many_arguments)]
fn tq_block_parity(
    res_in: &[Res],
    res_in_stride: usize,
    qcoeff: &mut [Coeff],
    res_rec: &mut [Res],
    res_rec_stride: usize,
    fwd_coeff: &mut [i32],
    dq_coeff: &mut [Coeff],
    w: usize,
    h: usize,
    qp: i32,
    bit_depth: i32,
    is_intra: bool,
    tr_h: TrType,
    tr_v: TrType,
    parity: ParityReq,
    rdoq_ctx: Option<(&MaecEncoder, f64, bool)>,
    wq: &WeightQuantPicParam,
    psy_rdoq: f64,
) -> usize {
    let n = w * h;
    let fwd = &mut fwd_coeff[..n];
    let dq = &mut dq_coeff[..n];

    fwd_trans_2d(res_in, res_in_stride, fwd, w, h, tr_h, tr_v);
    let mut nnz = if let Some((ae_ro, lambda_sse, srcc_is_intra)) = rdoq_ctx {
        quant_block_rdoq_wq_psy(
            fwd,
            qcoeff,
            w,
            h,
            qp,
            is_intra,
            false,
            srcc_is_intra,
            lambda_sse,
            ae_ro,
            wq,
            psy_rdoq,
        )
    } else {
        quant_block_wq(fwd, qcoeff, w, h, qp, is_intra, wq)
    };

    /* For IST DST-VII (PictureTsEnableFlag == 0), decoder forces IstTuFlag = 0 if
     * ScanRegionX >= 16 || ScanRegionY >= 16, so zero coeffs at x >= 16 || y >= 16. */
    if parity == ParityReq::IstDst7 && (w > 16 || h > 16) {
        let w_lim = w.min(32);
        let h_lim = h.min(32);
        for y in 0..h_lim {
            for x in 0..w_lim {
                if (x >= 16 || y >= 16) && qcoeff[y * w + x] != 0 {
                    qcoeff[y * w + x] = 0;
                    nnz -= 1;
                }
            }
        }
    }

    if nnz == 0 {
        for y in 0..h {
            res_rec[y * res_rec_stride..y * res_rec_stride + w].fill(0);
        }
        return 0;
    }

    if parity != ParityReq::Any {
        let w_lim = w.min(32);
        let h_lim = h.min(32);
        let mut has_ge16 = false;
        let mut odd_cnt = 0usize;
        let mut last_x = 0usize;
        let mut last_y = 0usize;
        let mut best_diag = 0usize;
        let mut found = false;

        for y in 0..h_lim {
            for x in 0..w_lim {
                let c = qcoeff[y * w + x];
                if c != 0 {
                    if x >= 16 || y >= 16 {
                        has_ge16 = true;
                    }
                    if (c & 1) != 0 {
                        odd_cnt += 1;
                    }
                    let diag = x + y;
                    if !found
                        || diag > best_diag
                        || (diag == best_diag && (y > last_y || (y == last_y && x > last_x)))
                    {
                        found = true;
                        best_diag = diag;
                        last_x = x;
                        last_y = y;
                    }
                }
            }
        }

        let need_enforce = match parity {
            ParityReq::IstDct2 => !has_ge16,
            ParityReq::IstDst7 | ParityReq::SbtPos0 | ParityReq::SbtPos1 => true,
            ParityReq::Any => false,
        };

        if need_enforce && found {
            /* Table 36: w*h is always even, so NumEvenCoeff % 2 == odd_cnt % 2.
             *   NumEvenCoeff % 2 == 1 (odd_cnt odd)  -> IstTuFlag = 0 / SbtPosFlag = 0
             *   NumEvenCoeff % 2 == 0 (odd_cnt even) -> IstTuFlag = 1 / SbtPosFlag = 1 */
            let want_even_odd = matches!(parity, ParityReq::IstDst7 | ParityReq::SbtPos1);
            if (odd_cnt % 2 == 0) != want_even_odd {
                let idx = last_y * w + last_x;
                let q = qcoeff[idx];
                if nnz > 1 || q.abs() > 1 {
                    qcoeff[idx] = if q > 0 { q - 1 } else { q + 1 };
                    if qcoeff[idx] == 0 {
                        nnz -= 1;
                    }
                } else {
                    qcoeff[idx] = if q > 0 { 2 } else { -2 };
                }
            }
        }

        #[cfg(debug_assertions)]
        {
            let mut even_cnt = 0usize;
            let mut sr_x = 0usize;
            let mut sr_y = 0usize;
            for y in 0..h {
                for x in 0..w {
                    let c = qcoeff[y * w + x];
                    if c % 2 == 0 {
                        even_cnt += 1;
                    }
                    if c != 0 {
                        sr_x = sr_x.max(x);
                        sr_y = sr_y.max(y);
                    }
                }
            }
            match parity {
                ParityReq::IstDct2 => {
                    let ist_flag = if sr_x >= 16 || sr_y >= 16 {
                        0
                    } else if even_cnt % 2 != 0 {
                        0
                    } else {
                        1
                    };
                    debug_assert_eq!(ist_flag, 0);
                }
                ParityReq::IstDst7 => {
                    debug_assert!(sr_x < 16 && sr_y < 16);
                    debug_assert_eq!(even_cnt % 2, 0);
                }
                ParityReq::SbtPos0 => debug_assert_eq!(even_cnt % 2, 1),
                ParityReq::SbtPos1 => debug_assert_eq!(even_cnt % 2, 0),
                ParityReq::Any => {}
            }
        }
    }

    dequant_block_wq(qcoeff, dq, w, h, qp, bit_depth, wq);
    inv_trans_2d(dq, res_rec, res_rec_stride, w, h, bit_depth, tr_h, tr_v);
    nnz
}

/// Chroma DCT-II TQ helper using SRCC-coupled RDOQ when `rdoq_ctx` is `Some`,
/// or dead-zone `tq_block_with_scratch_wq` otherwise (zero overhead on fast presets).
#[allow(clippy::too_many_arguments)]
fn tq_chroma_block(
    res_in: &[Res],
    qcoeff: &mut [Coeff],
    res_rec: &mut [Res],
    fwd_coeff: &mut [i32],
    dq_coeff: &mut [Coeff],
    cw: usize,
    ch: usize,
    qp: i32,
    bit_depth: i32,
    is_intra: bool,
    rdoq_ctx: Option<(&MaecEncoder, f64, bool)>,
    wq: &WeightQuantPicParam,
) -> usize {
    if let Some((ae_ro, lambda_sse, srcc_is_intra)) = rdoq_ctx {
        let n = cw * ch;
        let fwd = &mut fwd_coeff[..n];
        let dq = &mut dq_coeff[..n];
        fwd_trans_2d(res_in, cw, fwd, cw, ch, TrType::Dct2, TrType::Dct2);
        let nnz = quant_block_rdoq_wq(
            fwd,
            qcoeff,
            cw,
            ch,
            qp,
            is_intra,
            true,
            srcc_is_intra,
            lambda_sse,
            ae_ro,
            wq,
        );
        if nnz == 0 {
            res_rec[..n].fill(0);
            return 0;
        }
        dequant_block_wq(qcoeff, dq, cw, ch, qp, bit_depth, wq);
        inv_trans_2d(dq, res_rec, cw, cw, ch, bit_depth, TrType::Dct2, TrType::Dct2);
        nnz
    } else {
        tq_block_with_scratch_wq(
            res_in,
            cw,
            qcoeff,
            Some((res_rec, cw)),
            fwd_coeff,
            dq_coeff,
            cw,
            ch,
            qp,
            bit_depth,
            is_intra,
            TrType::Dct2,
            TrType::Dct2,
            wq,
        )
    }
}

/// Derive normative SBT subblock geometry and transform kernels (Table 35 & Section 9.6.3.2).
/// Returns `(off_x, off_y, tb_w, tb_h, tr_h, tr_v)`.
#[inline]
fn sbt_geometry(w: usize, h: usize, sbt_info: u8) -> (usize, usize, usize, usize, TrType, TrType) {
    let quad = sbt_quad(sbt_info) != 0;
    let dir = sbt_dir(sbt_info) != 0;
    let pos = sbt_pos(sbt_info) != 0;

    let (tb_w, tb_h, off_x, off_y) = if !dir {
        let tw = if quad { w >> 2 } else { w >> 1 };
        (tw, h, if pos { w - tw } else { 0 }, 0)
    } else {
        let th = if quad { h >> 2 } else { h >> 1 };
        (w, th, 0, if pos { h - th } else { 0 })
    };

    /* Section 9.6.3.2 Step 2 (Vertical) & Step 3 (Horizontal) */
    let tr_v = if tb_w < 64 && tb_h < 32 {
        if dir && !pos {
            TrType::Dct8
        } else {
            TrType::Dst7
        }
    } else {
        TrType::Dct2
    };
    let tr_h = if tb_w < 32 && tb_h < 64 {
        if !dir && !pos {
            TrType::Dct8
        } else {
            TrType::Dst7
        }
    } else {
        TrType::Dct2
    };

    (off_x, off_y, tb_w, tb_h, tr_h, tr_v)
}

/// Exact lookup table for `2^(-off / 4)` where `off = (idx as i32) - 8` in `-8..=8`
/// (AVS3 uses 8 QP steps per Qstep doubling => 4 QP steps per `lambda_sse` doubling).
const AQ_WT_LUT: [f64; 17] = [
    4.0,                 // -8
    3.363585661014858,   // -7
    2.8284271247461903,  // -6
    2.378414230005442,   // -5
    2.0,                 // -4
    1.681792830507429,   // -3
    1.4142135623730951,  // -2
    1.189207115002721,   // -1
    1.0,                 //  0
    0.8408964152537145,  // +1
    0.7071067811865476,  // +2
    0.5946035575013605,  // +3
    0.5,                 // +4
    0.42044820762685725, // +5
    0.3535533905932738,  // +6
    0.29730177875068026, // +7
    0.25,                // +8
];

#[inline]
fn block_var_sum_8x8(
    buf: &[Pel],
    origin: usize,
    stride: usize,
    x0: usize,
    y0: usize,
) -> (u64, u64) {
    let mut sum = 0u64;
    let mut sum_sq = 0u64;
    for j in 0..8 {
        let base = origin + (y0 + j) * stride + x0;
        let row = &buf[base..base + 8];
        for &p in row {
            let v = p as u64;
            sum += v;
            sum_sq += v * v;
        }
    }
    let var = sum_sq.saturating_sub((sum * sum) >> 6);
    (var, sum)
}

/// Deterministic frame-level 16×16 Spatial Variance Adaptive Quantization (VAQ) QP offset map:
/// - Mode 1: VAQ (fixed sensitivity)
/// - Mode 2: Auto-VAQ (variance-spread adaptive sensitivity)
/// - Mode 3: Auto-VAQ + Dark-region bias (`luma_mean8 < 96`)
/// Pure `u64` integer variance accumulation guarantees 0B `SIMD == Scalar` & `ST == MT`.
fn compute_vaq_qp_map(
    orig_pic: &Avs3Pic,
    aq_mode: u8,
    aq_strength: f32,
    bit_depth: i32,
) -> Option<(Arc<Vec<i8>>, usize)> {
    if aq_mode == 0 || aq_strength <= 0.0 {
        return None;
    }
    let aq_bw = (orig_pic.coded_w + 15) >> 4;
    let aq_bh = (orig_pic.coded_h + 15) >> 4;
    if aq_bw == 0 || aq_bh == 0 {
        return None;
    }
    let valid_bw = ((orig_pic.width + 15) >> 4).min(aq_bw).max(1);
    let valid_bh = ((orig_pic.height + 15) >> 4).min(aq_bh).max(1);
    let n_valid_usize = valid_bw * valid_bh;
    let n_valid = n_valid_usize as f64;

    let bd_delta = (bit_depth - 8).max(0) as u32;
    let bd_shift = 2 * bd_delta;
    let mean_shift = 8 + bd_delta;

    let mut log_es = vec![0.0f64; n_valid_usize];
    let mut luma_means = vec![0.0f64; n_valid_usize];
    let mut sum_log = 0.0f64;

    for by in 0..valid_bh {
        let y0 = by << 4;
        let cy0 = by << 3;
        for bx in 0..valid_bw {
            let x0 = bx << 4;
            let cx0 = bx << 3;
            let (vy00, sy00) =
                block_var_sum_8x8(&orig_pic.y_buf, orig_pic.y_origin, orig_pic.stride_y, x0, y0);
            let (vy01, sy01) = block_var_sum_8x8(
                &orig_pic.y_buf,
                orig_pic.y_origin,
                orig_pic.stride_y,
                x0 + 8,
                y0,
            );
            let (vy10, sy10) = block_var_sum_8x8(
                &orig_pic.y_buf,
                orig_pic.y_origin,
                orig_pic.stride_y,
                x0,
                y0 + 8,
            );
            let (vy11, sy11) = block_var_sum_8x8(
                &orig_pic.y_buf,
                orig_pic.y_origin,
                orig_pic.stride_y,
                x0 + 8,
                y0 + 8,
            );
            let (vu, _) =
                block_var_sum_8x8(&orig_pic.u_buf, orig_pic.c_origin, orig_pic.stride_c, cx0, cy0);
            let (vv, _) =
                block_var_sum_8x8(&orig_pic.v_buf, orig_pic.c_origin, orig_pic.stride_c, cx0, cy0);

            let energy = ((vy00 + vy01 + vy10 + vy11 + vu + vv) >> bd_shift).max(1);
            let log_e = (energy as f64).log2();
            let luma_mean8 = ((sy00 + sy01 + sy10 + sy11) >> mean_shift) as f64;

            let vidx = by * valid_bw + bx;
            log_es[vidx] = log_e;
            luma_means[vidx] = luma_mean8;
            sum_log += log_e;
        }
    }

    let mean_log = sum_log / n_valid;
    let mut sum_sq_dev = 0.0f64;
    for &le in &log_es {
        let d = le - mean_log;
        sum_sq_dev += d * d;
    }
    let sigma_log = (sum_sq_dev / n_valid).max(0.0).sqrt();

    let strength = (aq_strength as f64).clamp(0.0, 3.0);
    let adapt = 1.35 * (2.5 / sigma_log.max(1.25)).clamp(0.70, 1.45);

    let mut map = vec![0i8; aq_bw * aq_bh];
    for by in 0..valid_bh {
        for bx in 0..valid_bw {
            let vidx = by * valid_bw + bx;
            let diff = log_es[vidx] - mean_log;
            let qoff = match aq_mode {
                1 => (strength * 1.25 * diff).round().clamp(-6.0, 6.0) as i8,
                2 => (strength * adapt * diff).round().clamp(-6.0, 6.0) as i8,
                3 => {
                    let luma_mean8 = luma_means[vidx];
                    let dark_bias = if luma_mean8 < 96.0 {
                        let d = (96.0 - luma_mean8) / 96.0;
                        -strength * 2.5 * d * d
                    } else {
                        0.0
                    };
                    (strength * adapt * diff + dark_bias).round().clamp(-8.0, 6.0) as i8
                }
                _ => 0,
            };
            map[by * aq_bw + bx] = qoff;
        }
    }
    /* Clamp padding blocks beyond display extent to nearest valid boundary block */
    if aq_bw > valid_bw || aq_bh > valid_bh {
        for by in 0..aq_bh {
            let sy = by.min(valid_bh - 1);
            for bx in 0..aq_bw {
                if bx >= valid_bw || by >= valid_bh {
                    let sx = bx.min(valid_bw - 1);
                    map[by * aq_bw + bx] = map[sy * aq_bw + sx];
                }
            }
        }
    }
    Some((Arc::new(map), aq_bw))
}

/// Precompute frame-level 2D prefix sum of original 4×4 Hadamard AC energies for O(1) Psy-RD lookup.
fn compute_orig_ac_prefix(orig_pic: &Avs3Pic) -> (Arc<Vec<u64>>, usize) {
    let w4 = orig_pic.coded_w >> 2;
    let h4 = orig_pic.coded_h >> 2;
    let pw = w4 + 1;
    let mut ac_grid = vec![0u32; w4 * h4];
    ac_energy_4x4_map(
        &orig_pic.y_buf[orig_pic.y_origin..],
        orig_pic.stride_y,
        w4,
        h4,
        &mut ac_grid,
    );
    let mut prefix = vec![0u64; (h4 + 1) * pw];
    for by in 0..h4 {
        let mut row_acc = 0u64;
        let g_row = by * w4;
        let prev_row = by * pw;
        let cur_row = (by + 1) * pw;
        for bx in 0..w4 {
            row_acc += ac_grid[g_row + bx] as u64;
            prefix[cur_row + bx + 1] = prefix[prev_row + bx + 1] + row_acc;
        }
    }
    (Arc::new(prefix), pw)
}

#[inline]
fn orig_ac_energy_rect(
    prefix: &[u64],
    pw: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> u64 {
    let x0 = x >> 2;
    let y0 = y >> 2;
    let x1 = (x + (w & !3)) >> 2;
    let y1 = (y + (h & !3)) >> 2;
    if x1 <= x0 || y1 <= y0 || pw == 0 {
        return 0;
    }
    prefix[y1 * pw + x1] + prefix[y0 * pw + x0] - prefix[y1 * pw + x0] - prefix[y0 * pw + x1]
}

/// Combined CU-level AQ QP offset (VAQ + Cutree + CBR LCU nudge) clamped to `[-8, 8]`.
#[inline]
fn calc_cu_aq_offset(fw: &FrameWork<'_>, x: usize, y: usize, w: usize, h: usize) -> i32 {
    if fw.ph.fixed_picture_qp_flag != 0
        || fw.pht.fixed_patch_qp_flag != 0
        || fw.ph.cu_delta_qp_flag == 0
    {
        return 0;
    }
    let vaq_off = if let Some(vmap) = fw.vaq_qp_map {
        if fw.vaq_bw > 0 {
            let bx0 = x >> 4;
            let by0 = y >> 4;
            let bx1 = ((x + w.max(1) - 1) >> 4).min(fw.vaq_bw - 1);
            let aq_bh = vmap.len() / fw.vaq_bw;
            let by1 = ((y + h.max(1) - 1) >> 4).min(aq_bh.saturating_sub(1));
            if bx0 == bx1 && by0 == by1 {
                vmap[by0 * fw.vaq_bw + bx0] as i32
            } else {
                let mut sum = 0i32;
                let mut cnt = 0i32;
                for by in by0..=by1 {
                    let row = by * fw.vaq_bw;
                    for bx in bx0..=bx1 {
                        sum += vmap[row + bx] as i32;
                        cnt += 1;
                    }
                }
                if sum >= 0 {
                    (sum + (cnt >> 1)) / cnt
                } else {
                    -(((-sum) + (cnt >> 1)) / cnt)
                }
            }
        } else {
            0
        }
    } else {
        0
    };

    let cutree_off = fw.cutree_qp_map.map_or(0, |m| {
        if fw.cutree_bw == 0 {
            return 0;
        }
        let bx = (x + (w >> 1)) >> 5;
        let by = (y + (h >> 1)) >> 5;
        m.get(by * fw.cutree_bw + bx).copied().unwrap_or(0) as i32
    });

    clip3(-8, 8, vaq_off + cutree_off + fw.rc_lcu_qp_off)
}

/// Spatial-variance & Cutree adaptive CU delta QP for CUDQP (`cu_delta_qp_flag == 1`, Section 9.5.2).
#[inline]
fn calc_cudqp_delta(
    fw: &FrameWork<'_>,
    state: &TreeState,
    rec_pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> i32 {
    if fw.ph.fixed_picture_qp_flag != 0
        || fw.pht.fixed_patch_qp_flag != 0
        || fw.ph.cu_delta_qp_flag == 0
    {
        return 0;
    }
    let off = calc_cu_aq_offset(fw, x, y, w, h);
    let max_qp = 63 + 8 * (fw.sqh.bit_depth - 8);
    let target_qp = clip3(0, max_qp, fw.pht.patch_qp as i32 + off);
    let prev_qp = get_prev_cu_qp(state, rec_pic, fw.pht, x, y, fw.patch_id);
    clip3(-8, 8, target_qp - prev_qp)
}

/// Per-CU AQ distortion weight `2^(-off / 4)` from `AQ_WT_LUT` (zero `powf`, `1.0` when AQ/Cutree inactive).
#[inline]
fn calc_cu_aq_dist_weight(fw: &FrameWork<'_>, x: usize, y: usize, w: usize, h: usize) -> f64 {
    if fw.ph.cu_delta_qp_flag == 0
        || (fw.vaq_qp_map.is_none() && fw.cutree_qp_map.is_none())
    {
        return 1.0;
    }
    let off = calc_cu_aq_offset(fw, x, y, w, h);
    AQ_WT_LUT[(off + 8) as usize]
}

/// Energy-preserving Hadamard AC-energy Psy-RD penalty (`0.0` when disabled or chroma-only).
#[inline]
fn calc_cu_psy_penalty(
    fw: &FrameWork<'_>,
    rec_pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    tree_comp: TreeComp,
) -> f64 {
    if fw.psy_rd_scale <= 0.0 || tree_comp == TreeComp::Chroma || w < 4 || h < 4 {
        return 0.0;
    }
    let Some(prefix) = fw.orig_ac_prefix else {
        return 0.0;
    };
    let e_orig = orig_ac_energy_rect(prefix, fw.orig_ac_pw, x, y, w, h);
    let e_rec = ac_energy_u16(
        &rec_pic.y_buf[rec_pic.y_offset(x as isize, y as isize)..],
        rec_pic.stride_y,
        w,
        h,
    ) as u64;
    fw.psy_rd_scale * (e_orig.abs_diff(e_rec) as f64)
}

/// Unified AQ-weighted + Psy-RD distortion metric for CU mode & partition RDO.
#[inline]
fn calc_cu_rd_dist(
    fw: &FrameWork<'_>,
    rec_pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    tree_comp: TreeComp,
    sse_total: u64,
) -> f64 {
    let wt = calc_cu_aq_dist_weight(fw, x, y, w, h);
    let psy = calc_cu_psy_penalty(fw, rec_pic, x, y, w, h, tree_comp);
    (sse_total as f64) * wt + psy
}

/// Scale chroma SSE by `lambda_Y / lambda_C = 2^((QP_Y - QP_C) / 4)` so CU RDO
/// matches `tq_chroma_block`'s per-plane chroma Lagrangian multiplier.
#[inline]
fn weight_chroma_sse(sse_c: u64, wt: f64) -> u64 {
    if wt == 1.0 {
        sse_c
    } else {
        ((sse_c as f64) * wt).round() as u64
    }
}

#[inline]
fn calc_chroma_rdo_weights(ph: &Avs3PicHdr, bit_depth: i32) -> (f64, f64) {
    let qp_y_pic = ph.picture_qp as i32;
    let qp_cb_pic = derive_chroma_qp(qp_y_pic, ph.chroma_quant_param_delta_cb as i32, bit_depth);
    let qp_cr_pic = derive_chroma_qp(qp_y_pic, ph.chroma_quant_param_delta_cr as i32, bit_depth);
    let chroma_wt_cb = if qp_cb_pic == qp_y_pic {
        1.0
    } else {
        2.0_f64.powf((qp_y_pic - qp_cb_pic) as f64 / 4.0)
    };
    let chroma_wt_cr = if qp_cr_pic == qp_y_pic {
        1.0
    } else {
        2.0_f64.powf((qp_y_pic - qp_cr_pic) as f64 / 4.0)
    };
    (chroma_wt_cb, chroma_wt_cr)
}

/* =========================================================================
 * Deterministic CU Reconstruction, SCU Commit & Entropy Encoding
 * Used identically for both RDO replay and final bitstream commit!
 * ========================================================================= */

struct PrecomputedIntraLuma<'a> {
    nnz_y: usize,
    luma_ref: &'a IntraRef,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn encode_and_commit_cu(
    fw: &FrameWork<'_>,
    ae: &mut MaecEncoder,
    state: &mut TreeState,
    scratch: &mut EncScratch,
    rec_pic: &mut Avs3Pic,
    cu_in: &CuInfo,
    isc_pool: &[IscPart],
) -> u64 {
    encode_and_commit_cu_ext(fw, ae, state, scratch, rec_pic, cu_in, isc_pool, None, None)
}

#[allow(clippy::too_many_arguments)]
fn encode_and_commit_cu_ext(
    fw: &FrameWork<'_>,
    ae: &mut MaecEncoder,
    state: &mut TreeState,
    scratch: &mut EncScratch,
    rec_pic: &mut Avs3Pic,
    cu_in: &CuInfo,
    isc_pool: &[IscPart],
    precomp_intra_luma: Option<PrecomputedIntraLuma<'_>>,
    commit_log: Option<&mut PatchPlanBuf>,
) -> u64 {
    let sqh = fw.sqh;
    let bd = sqh.bit_depth;
    let mut cu = *cu_in;

    derive_cu_qps(fw, state, rec_pic, &mut cu);
    cu.cbf = [0, 0, 0];

    let x = cu.x;
    let y = cu.y;
    let w = cu.w;
    let h = cu.h;
    let cx = x >> 1;
    let cy = y >> 1;
    let cw = w >> 1;
    let ch = h >> 1;
    let area_y = w * h;
    let area_c = cw * ch;
    let mipf = sqh.mipf_enable_flag != 0;

    let mut sse_total: u64 = 0;

    /* -----------------------------------------------------------------
     * Case A: TreeComp::Chroma (CHROMA_NOT_SPLIT parent chroma block)
     * ----------------------------------------------------------------- */
    if cu.tree_comp == TreeComp::Chroma {
        let br_scu = ((y + h - 4) >> 2) * rec_pic.scu_w + ((x + w - 4) >> 2);
        let br_h = rec_pic.scu_hot[br_scu];
        let br_pm = br_h.pred_mode();
        let is_intra = is_intra_like(br_pm);
        cu.ctp_zero_flag = 0;
        cu.sbtmvp_flag = 0;
        cu.smvd_flag = false;
        cu.extend_mvr_flag = 0;
        cu.awp_flag = false;
        cu.affine_flag = false;
        cu.bgc_flag = 0;
        cu.bgc_idx = 0;

        if is_intra {
            cu.pred_mode = PredMode::Intra;
            /* Section 7.2.4 p.144: PriorCuMode == 2 (IBC / ISC) -> DM luma mode is Intra_Luma_DC */
            let dm_luma = if br_pm == PredMode::Ibc as u8 || br_pm == PredMode::Isc as u8 {
                INTRA_DC
            } else {
                br_h.intra_mode
            };
            let ref_u = get_chroma_ref(rec_pic, COMP_U, cx, cy, cw, ch, fw.patch_id);
            let ref_v = get_chroma_ref(rec_pic, COMP_V, cx, cy, cw, ch, fw.patch_id);
            let luma_ref_opt = if cu.chroma_mode >= CHROMA_TSCPM {
                Some(get_luma_ref(rec_pic, x, y, w, h, fw.patch_id))
            } else {
                None
            };
            pred_chroma_with_ref(
                &ref_u,
                luma_ref_opt.as_ref(),
                Some(rec_pic),
                cx,
                cy,
                cu.chroma_mode,
                dm_luma,
                mipf,
                &mut scratch.pred_u[..area_c],
                cw,
            );
            pred_chroma_with_ref(
                &ref_v,
                luma_ref_opt.as_ref(),
                Some(rec_pic),
                cx,
                cy,
                cu.chroma_mode,
                dm_luma,
                mipf,
                &mut scratch.pred_v[..area_c],
                cw,
            );
        } else {
            cu.pred_mode = PredMode::Inter;
            cu.mv = br_h.mv;
            cu.ref_idx = br_h.ref_idx;
            cu.inter_dir = if cu.ref_idx[0] >= 0 && cu.ref_idx[1] >= 0 {
                InterDir::Bi
            } else if cu.ref_idx[1] >= 0 {
                InterDir::L1
            } else {
                InterDir::L0
            };
            inter_pred_cu_scratch(
                fw.dpb,
                &cu,
                bd,
                None,
                Some((&mut scratch.pred_u[..area_c], cw)),
                Some((&mut scratch.pred_v[..area_c], cw)),
                &mut scratch.me,
            );
        }

        /* TQ Cb */
        let orig_u = &fw.orig_pic.u_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
        sub_block(
            orig_u,
            fw.orig_pic.stride_c,
            &scratch.pred_u[..area_c],
            cw,
            &mut scratch.res_in[..area_c],
            cw,
            cw,
            ch,
        );
        let nnz_u = tq_chroma_block(
            &scratch.res_in[..area_c],
            &mut scratch.coeff_u[..area_c],
            &mut scratch.res_rec[..area_c],
            &mut scratch.fwd_coeff,
            &mut scratch.dq_coeff,
            cw,
            ch,
            cu.qp_cb,
            bd,
            is_intra,
            if fw.rdoq_enable {
                Some((ae, calc_lambda_sse(cu.qp_cb, fw.ph.pic_type), is_intra))
            } else {
                None
            },
            &fw.ph.wq,
        );
        cu.cbf[1] = u8::from(nnz_u > 0);
        if nnz_u > 0 {
            recon_block(
                &scratch.pred_u[..area_c],
                cw,
                &scratch.res_rec[..area_c],
                cw,
                &mut scratch.rec_u[..area_c],
                cw,
                cw,
                ch,
                bd,
            );
        } else {
            scratch.rec_u[..area_c].copy_from_slice(&scratch.pred_u[..area_c]);
        }

        /* TQ Cr */
        let orig_v = &fw.orig_pic.v_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
        sub_block(
            orig_v,
            fw.orig_pic.stride_c,
            &scratch.pred_v[..area_c],
            cw,
            &mut scratch.res_in[..area_c],
            cw,
            cw,
            ch,
        );
        let nnz_v = tq_chroma_block(
            &scratch.res_in[..area_c],
            &mut scratch.coeff_v[..area_c],
            &mut scratch.res_rec[..area_c],
            &mut scratch.fwd_coeff,
            &mut scratch.dq_coeff,
            cw,
            ch,
            cu.qp_cr,
            bd,
            is_intra,
            if fw.rdoq_enable {
                Some((ae, calc_lambda_sse(cu.qp_cr, fw.ph.pic_type), is_intra))
            } else {
                None
            },
            &fw.ph.wq,
        );
        cu.cbf[2] = u8::from(nnz_v > 0);
        if nnz_v > 0 {
            recon_block(
                &scratch.pred_v[..area_c],
                cw,
                &scratch.res_rec[..area_c],
                cw,
                &mut scratch.rec_v[..area_c],
                cw,
                cw,
                ch,
                bd,
            );
        } else {
            scratch.rec_v[..area_c].copy_from_slice(&scratch.pred_v[..area_c]);
        }

        write_u_block(rec_pic, cx, cy, cw, ch, &scratch.rec_u[..area_c], cw);
        write_v_block(rec_pic, cx, cy, cw, ch, &scratch.rec_v[..area_c], cw);

        sse_total += weight_chroma_sse(
            sse(orig_u, fw.orig_pic.stride_c, &scratch.rec_u[..area_c], cw, cw, ch),
            fw.chroma_wt_cb,
        );
        sse_total += weight_chroma_sse(
            sse(orig_v, fw.orig_pic.stride_c, &scratch.rec_v[..area_c], cw, cw, ch),
            fw.chroma_wt_cr,
        );

        cabac_encode_cu_with_isc_full(
            ae,
            sqh,
            fw.ph,
            Some(fw.pht),
            Some(rec_pic),
            fw.patch_id,
            &cu,
            None,
            if cu.cbf[1] != 0 {
                Some(&scratch.coeff_u[..area_c])
            } else {
                None
            },
            if cu.cbf[2] != 0 {
                Some(&scratch.coeff_v[..area_c])
            } else {
                None
            },
            Some(&mut state.cudqp),
            false,
            None,
            None,
            0,
        );
        if let Some(pb) = commit_log {
            let (u_off, u_len) = if cu.cbf[1] != 0 {
                let off = pb.coeffs.len() as u32;
                pb.coeffs.extend_from_slice(&scratch.coeff_u[..area_c]);
                (off, area_c as u16)
            } else {
                (0, 0)
            };
            let (v_off, v_len) = if cu.cbf[2] != 0 {
                let off = pb.coeffs.len() as u32;
                pb.coeffs.extend_from_slice(&scratch.coeff_v[..area_c]);
                (off, area_c as u16)
            } else {
                (0, 0)
            };
            pb.cu_logs.push(CommittedCuLog {
                cu,
                hbvp_not_empty: false,
                evs_prev_pv_buf_size: 0,
                coeff_y_off: 0,
                coeff_y_len: 0,
                coeff_u_off: u_off,
                coeff_u_len: u_len,
                coeff_v_off: v_off,
                coeff_v_len: v_len,
            });
        }
        return sse_total;
    }

    /* -----------------------------------------------------------------
     * Case B: TreeComp::LumaChroma or TreeComp::Luma
     * ----------------------------------------------------------------- */
    let has_chroma = cu.tree_comp == TreeComp::LumaChroma;
    let orig_y = &fw.orig_pic.y_buf[fw.orig_pic.y_offset(x as isize, y as isize)..];
    let mut coeff_y_len = area_y;
    let hbvp_not_empty_before = state.intra_hmvp.hbvp_not_empty;
    let mut awp_commit: Option<(u8, AwpMotion, AwpMotion)> = None;
    let mut affine_commit: Option<(u8, usize)> = None;
    let mut sse_uv_cur: u64 = 0;

    if cu.pred_mode == PredMode::Intra {
        cu.ctp_zero_flag = 0;
        cu.awp_flag = false;
        cu.affine_flag = false;
        cu.sbtmvp_flag = 0;
        cu.smvd_flag = false;
        cu.sbt_info = 0;
        cu.umve_flag = 0;
        cu.amvr_idx = 0;
        cu.extend_mvr_flag = 0;
        cu.bgc_flag = 0;
        cu.bgc_idx = 0;

        let local_luma_ref;
        let luma_ref: &IntraRef = if let Some(pre) = precomp_intra_luma {
            /* P0-2: Reuse exact luma pred/TQ/RDOQ/rec already computed for TSCPM chroma search */
            cu.cbf[0] = u8::from(pre.nnz_y > 0);
            if pre.nnz_y == 0 {
                cu.ist_tu_flag = 0;
            }
            sse_total += sse(orig_y, fw.orig_pic.stride_y, &scratch.rec_y[..area_y], w, w, h);
            pre.luma_ref
        } else {
            cu.mpm = derive_mpm(rec_pic, x, y, fw.patch_id);
            local_luma_ref = get_luma_ref(rec_pic, x, y, w, h, fw.patch_id);
            pred_luma_with_ref(&local_luma_ref, cu.luma_mode, mipf, &mut scratch.pred_y[..area_y], w);

            sub_block(
                orig_y,
                fw.orig_pic.stride_y,
                &scratch.pred_y[..area_y],
                w,
                &mut scratch.res_in[..area_y],
                w,
                w,
                h,
            );
            let ist_elig = sqh.ist_enable_flag != 0 && w < 64 && h < 64;
            let want_dst7 = ist_elig && cu.ist_tu_flag != 0;
            let tr_type = if want_dst7 {
                TrType::Dst7
            } else {
                TrType::Dct2
            };
            let parity = if want_dst7 {
                ParityReq::IstDst7
            } else if ist_elig {
                ParityReq::IstDct2
            } else {
                ParityReq::Any
            };
            let nnz_y = tq_block_parity(
                &scratch.res_in[..area_y],
                w,
                &mut scratch.coeff_y[..area_y],
                &mut scratch.res_rec[..area_y],
                w,
                &mut scratch.fwd_coeff,
                &mut scratch.dq_coeff,
                w,
                h,
                cu.qp_y,
                bd,
                true,
                tr_type,
                tr_type,
                parity,
                if fw.rdoq_enable {
                    Some((ae, calc_lambda_sse(cu.qp_y, fw.ph.pic_type), true))
                } else {
                    None
                },
                &fw.ph.wq,
                fw.psy_rdoq,
            );
            cu.cbf[0] = u8::from(nnz_y > 0);
            if nnz_y == 0 {
                cu.ist_tu_flag = 0;
            }
            if nnz_y > 0 {
                recon_block(
                    &scratch.pred_y[..area_y],
                    w,
                    &scratch.res_rec[..area_y],
                    w,
                    &mut scratch.rec_y[..area_y],
                    w,
                    w,
                    h,
                    bd,
                );
            } else {
                scratch.rec_y[..area_y].copy_from_slice(&scratch.pred_y[..area_y]);
            }

            /* Write reconstructed Y before chroma pred (required for TSCPM!) */
            write_y_block(rec_pic, x, y, w, h, &scratch.rec_y[..area_y], w);
            sse_total += sse(orig_y, fw.orig_pic.stride_y, &scratch.rec_y[..area_y], w, w, h);
            &local_luma_ref
        };

        if has_chroma {
            let ref_u = get_chroma_ref(rec_pic, COMP_U, cx, cy, cw, ch, fw.patch_id);
            let ref_v = get_chroma_ref(rec_pic, COMP_V, cx, cy, cw, ch, fw.patch_id);
            pred_chroma_with_ref(
                &ref_u,
                Some(luma_ref),
                Some(rec_pic),
                cx,
                cy,
                cu.chroma_mode,
                cu.luma_mode,
                mipf,
                &mut scratch.pred_u[..area_c],
                cw,
            );
            pred_chroma_with_ref(
                &ref_v,
                Some(luma_ref),
                Some(rec_pic),
                cx,
                cy,
                cu.chroma_mode,
                cu.luma_mode,
                mipf,
                &mut scratch.pred_v[..area_c],
                cw,
            );

            let orig_u = &fw.orig_pic.u_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
            sub_block(
                orig_u,
                fw.orig_pic.stride_c,
                &scratch.pred_u[..area_c],
                cw,
                &mut scratch.res_in[..area_c],
                cw,
                cw,
                ch,
            );
            let nnz_u = tq_chroma_block(
                &scratch.res_in[..area_c],
                &mut scratch.coeff_u[..area_c],
                &mut scratch.res_rec[..area_c],
                &mut scratch.fwd_coeff,
                &mut scratch.dq_coeff,
                cw,
                ch,
                cu.qp_cb,
                bd,
                true,
                if fw.rdoq_enable {
                    Some((ae, calc_lambda_sse(cu.qp_cb, fw.ph.pic_type), true))
                } else {
                    None
                },
                &fw.ph.wq,
            );
            cu.cbf[1] = u8::from(nnz_u > 0);
            if nnz_u > 0 {
                recon_block(
                    &scratch.pred_u[..area_c],
                    cw,
                    &scratch.res_rec[..area_c],
                    cw,
                    &mut scratch.rec_u[..area_c],
                    cw,
                    cw,
                    ch,
                    bd,
                );
            } else {
                scratch.rec_u[..area_c].copy_from_slice(&scratch.pred_u[..area_c]);
            }

            let orig_v = &fw.orig_pic.v_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
            sub_block(
                orig_v,
                fw.orig_pic.stride_c,
                &scratch.pred_v[..area_c],
                cw,
                &mut scratch.res_in[..area_c],
                cw,
                cw,
                ch,
            );
            let nnz_v = tq_chroma_block(
                &scratch.res_in[..area_c],
                &mut scratch.coeff_v[..area_c],
                &mut scratch.res_rec[..area_c],
                &mut scratch.fwd_coeff,
                &mut scratch.dq_coeff,
                cw,
                ch,
                cu.qp_cr,
                bd,
                true,
                if fw.rdoq_enable {
                    Some((ae, calc_lambda_sse(cu.qp_cr, fw.ph.pic_type), true))
                } else {
                    None
                },
                &fw.ph.wq,
            );
            cu.cbf[2] = u8::from(nnz_v > 0);
            if nnz_v > 0 {
                recon_block(
                    &scratch.pred_v[..area_c],
                    cw,
                    &scratch.res_rec[..area_c],
                    cw,
                    &mut scratch.rec_v[..area_c],
                    cw,
                    cw,
                    ch,
                    bd,
                );
            } else {
                scratch.rec_v[..area_c].copy_from_slice(&scratch.pred_v[..area_c]);
            }

            write_u_block(rec_pic, cx, cy, cw, ch, &scratch.rec_u[..area_c], cw);
            write_v_block(rec_pic, cx, cy, cw, ch, &scratch.rec_v[..area_c], cw);
            sse_total += weight_chroma_sse(
                sse(orig_u, fw.orig_pic.stride_c, &scratch.rec_u[..area_c], cw, cw, ch),
                fw.chroma_wt_cb,
            );
            sse_total += weight_chroma_sse(
                sse(orig_v, fw.orig_pic.stride_c, &scratch.rec_v[..area_c], cw, cw, ch),
                fw.chroma_wt_cr,
            );
        }
    } else if cu.pred_mode == PredMode::Ibc {
        /* Section 9.5.6.4 & 9.7.2: Intra Block Copy (IBC) */
        cu.ctp_zero_flag = 0;
        cu.sbtmvp_flag = 0;
        cu.smvd_flag = false;
        cu.awp_flag = false;
        cu.affine_flag = false;
        cu.sbt_info = 0;
        cu.ist_tu_flag = 0;
        cu.umve_flag = 0;
        cu.amvr_idx = 0;
        cu.extend_mvr_flag = 0;
        cu.bgc_flag = 0;
        cu.bgc_idx = 0;

        let (cbvps, use_pred) = derive_cbvp_all(
            &state.intra_hmvp,
            rec_pic,
            sqh,
            fw.ph.pic_type,
            x,
            y,
            w,
            h,
            fw.patch_id,
        );
        let cidx = if hbvp_not_empty_before && sqh.num_of_intra_hmvp_cand > 0 && use_pred {
            (cu.cbvp_idx as usize).min(6)
        } else {
            0
        };
        cu.cbvp_idx = cidx as u8;
        let (rec_bv, bvd, bvp) = ibc_encode_decode_bv(cu.bv, cbvps[cidx], use_pred, cu.abvr_idx);
        cu.bv = rec_bv;
        cu.bvd = bvd;
        cu.bvp = bvp;
        debug_assert!(is_ibc_bv_valid(
            sqh,
            rec_pic,
            fw.pht,
            x,
            y,
            w,
            h,
            cu.bv,
            fw.patch_id
        ));

        ibc_pred_luma(rec_pic, x, y, w, h, cu.bv, &mut scratch.pred_y[..area_y], w);
        sub_block(
            orig_y,
            fw.orig_pic.stride_y,
            &scratch.pred_y[..area_y],
            w,
            &mut scratch.res_in[..area_y],
            w,
            w,
            h,
        );
        let nnz_y = tq_block_parity(
            &scratch.res_in[..area_y],
            w,
            &mut scratch.coeff_y[..area_y],
            &mut scratch.res_rec[..area_y],
            w,
            &mut scratch.fwd_coeff,
            &mut scratch.dq_coeff,
            w,
            h,
            cu.qp_y,
            bd,
            false,
            TrType::Dct2,
            TrType::Dct2,
            ParityReq::Any,
            if fw.rdoq_enable {
                Some((ae, calc_lambda_sse(cu.qp_y, fw.ph.pic_type), false))
            } else {
                None
            },
            &fw.ph.wq,
            fw.psy_rdoq,
        );
        cu.cbf[0] = u8::from(nnz_y > 0);
        if nnz_y > 0 {
            recon_block(
                &scratch.pred_y[..area_y],
                w,
                &scratch.res_rec[..area_y],
                w,
                &mut scratch.rec_y[..area_y],
                w,
                w,
                h,
                bd,
            );
        } else {
            scratch.rec_y[..area_y].copy_from_slice(&scratch.pred_y[..area_y]);
        }
        write_y_block(rec_pic, x, y, w, h, &scratch.rec_y[..area_y], w);
        sse_total += sse(orig_y, fw.orig_pic.stride_y, &scratch.rec_y[..area_y], w, w, h);

        if has_chroma {
            ibc_pred_chroma(
                rec_pic,
                COMP_U,
                x,
                y,
                w,
                h,
                cu.bv,
                bd,
                &mut scratch.pred_u[..area_c],
                cw,
            );
            ibc_pred_chroma(
                rec_pic,
                COMP_V,
                x,
                y,
                w,
                h,
                cu.bv,
                bd,
                &mut scratch.pred_v[..area_c],
                cw,
            );

            let orig_u = &fw.orig_pic.u_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
            sub_block(
                orig_u,
                fw.orig_pic.stride_c,
                &scratch.pred_u[..area_c],
                cw,
                &mut scratch.res_in[..area_c],
                cw,
                cw,
                ch,
            );
            let nnz_u = tq_chroma_block(
                &scratch.res_in[..area_c],
                &mut scratch.coeff_u[..area_c],
                &mut scratch.res_rec[..area_c],
                &mut scratch.fwd_coeff,
                &mut scratch.dq_coeff,
                cw,
                ch,
                cu.qp_cb,
                bd,
                false,
                if fw.rdoq_enable {
                    Some((ae, calc_lambda_sse(cu.qp_cb, fw.ph.pic_type), false))
                } else {
                    None
                },
                &fw.ph.wq,
            );
            cu.cbf[1] = u8::from(nnz_u > 0);
            if nnz_u > 0 {
                recon_block(
                    &scratch.pred_u[..area_c],
                    cw,
                    &scratch.res_rec[..area_c],
                    cw,
                    &mut scratch.rec_u[..area_c],
                    cw,
                    cw,
                    ch,
                    bd,
                );
            } else {
                scratch.rec_u[..area_c].copy_from_slice(&scratch.pred_u[..area_c]);
            }

            let orig_v = &fw.orig_pic.v_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
            sub_block(
                orig_v,
                fw.orig_pic.stride_c,
                &scratch.pred_v[..area_c],
                cw,
                &mut scratch.res_in[..area_c],
                cw,
                cw,
                ch,
            );
            let nnz_v = tq_chroma_block(
                &scratch.res_in[..area_c],
                &mut scratch.coeff_v[..area_c],
                &mut scratch.res_rec[..area_c],
                &mut scratch.fwd_coeff,
                &mut scratch.dq_coeff,
                cw,
                ch,
                cu.qp_cr,
                bd,
                false,
                if fw.rdoq_enable {
                    Some((ae, calc_lambda_sse(cu.qp_cr, fw.ph.pic_type), false))
                } else {
                    None
                },
                &fw.ph.wq,
            );
            cu.cbf[2] = u8::from(nnz_v > 0);
            if nnz_v > 0 {
                recon_block(
                    &scratch.pred_v[..area_c],
                    cw,
                    &scratch.res_rec[..area_c],
                    cw,
                    &mut scratch.rec_v[..area_c],
                    cw,
                    cw,
                    ch,
                    bd,
                );
            } else {
                scratch.rec_v[..area_c].copy_from_slice(&scratch.pred_v[..area_c]);
            }

            write_u_block(rec_pic, cx, cy, cw, ch, &scratch.rec_u[..area_c], cw);
            write_v_block(rec_pic, cx, cy, cw, ch, &scratch.rec_v[..area_c], cw);
            sse_total += weight_chroma_sse(
                sse(orig_u, fw.orig_pic.stride_c, &scratch.rec_u[..area_c], cw, cw, ch),
                fw.chroma_wt_cb,
            );
            sse_total += weight_chroma_sse(
                sse(orig_v, fw.orig_pic.stride_c, &scratch.rec_v[..area_c], cw, cw, ch),
                fw.chroma_wt_cr,
            );
        }

        /* Table 35 p.74: IBC with LumaChroma and all-zero CBF signals ctp_zero_flag = 1 */
        if has_chroma && cu.cbf == [0, 0, 0] {
            cu.ctp_zero_flag = 1;
        }
    } else if cu.pred_mode == PredMode::Isc {
        /* Section 7.1.11 / 9.5.6.5 / 9.7.3: Intra String Copy (OS or EVS/UBVS, no residual) */
        cu.ctp_zero_flag = 0;
        cu.cbf = [0, 0, 0];
        cu.sbtmvp_flag = 0;
        cu.smvd_flag = false;
        cu.awp_flag = false;
        cu.affine_flag = false;
        cu.sbt_info = 0;
        cu.ist_tu_flag = 0;
        cu.umve_flag = 0;
        cu.amvr_idx = 0;
        cu.extend_mvr_flag = 0;
        cu.bgc_flag = 0;
        cu.bgc_idx = 0;

        if cu.isc_subtype_flag == 1 {
            let evs = &scratch.evs_pool[cu.isc_parts_start as usize];
            debug_assert!(isc_evs_validate_cu(
                &cu,
                evs,
                &state.isc_evs_row,
                sqh.lcu_size,
                fw.pht.lcu_x * sqh.lcu_size,
                fw.pht.lcu_y * sqh.lcu_size,
            )
            .is_ok());

            isc_evs_ubvs_predict_cu(
                rec_pic,
                &state.isc_evs_row,
                &cu,
                evs,
                &mut scratch.rec_y[..area_y],
                if has_chroma {
                    &mut scratch.rec_u[..area_c]
                } else {
                    &mut []
                },
                if has_chroma {
                    &mut scratch.rec_v[..area_c]
                } else {
                    &mut []
                },
            );
        } else {
            let p0 = cu.isc_parts_start as usize;
            let plen = cu.isc_parts_len as usize;
            let parts = &isc_pool[p0..p0 + plen];
            debug_assert!(is_isc_cu_valid(
                sqh,
                rec_pic,
                fw.pht,
                &state.intra_hmvp,
                x,
                y,
                w,
                h,
                fw.patch_id,
                parts
            ));

            isc_os_predict_cu(
                rec_pic,
                x,
                y,
                w,
                h,
                parts,
                &mut scratch.rec_y[..area_y],
                w,
                if has_chroma {
                    Some((&mut scratch.rec_u[..area_c], cw))
                } else {
                    None
                },
                if has_chroma {
                    Some((&mut scratch.rec_v[..area_c], cw))
                } else {
                    None
                },
            );
        }

        write_y_block(rec_pic, x, y, w, h, &scratch.rec_y[..area_y], w);
        sse_total += sse(orig_y, fw.orig_pic.stride_y, &scratch.rec_y[..area_y], w, w, h);

        if has_chroma {
            let orig_u = &fw.orig_pic.u_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
            let orig_v = &fw.orig_pic.v_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
            write_u_block(rec_pic, cx, cy, cw, ch, &scratch.rec_u[..area_c], cw);
            write_v_block(rec_pic, cx, cy, cw, ch, &scratch.rec_v[..area_c], cw);
            sse_total += weight_chroma_sse(
                sse(orig_u, fw.orig_pic.stride_c, &scratch.rec_u[..area_c], cw, cw, ch),
                fw.chroma_wt_cb,
            );
            sse_total += weight_chroma_sse(
                sse(orig_v, fw.orig_pic.stride_c, &scratch.rec_v[..area_c], cw, cw, ch),
                fw.chroma_wt_cr,
            );
        }
    } else {
        /* Inter / Skip / Direct (including Enhanced UMVE, AMVR, SMVD, AWP & Affine) */
        if cu.pred_mode == PredMode::Skip || cu.pred_mode == PredMode::Direct {
            cu.amvr_idx = 0;
            cu.extend_mvr_flag = 0;
            cu.smvd_flag = false;
            if cu.awp_flag {
                cu.umve_flag = 0;
                cu.affine_flag = false;
                cu.sbtmvp_flag = 0;
                cu.bgc_flag = 0;
                cu.bgc_idx = 0;
                let awp_cands = derive_awp_cand_list(
                    sqh,
                    fw.ph,
                    fw.pht,
                    rec_pic,
                    fw.dpb,
                    x,
                    y,
                    w,
                    h,
                    fw.patch_id,
                );
                let (m0, m1) = resolve_awp_pair(&awp_cands, cu.awp_cand_idx);
                let awp_eff = awp_effective_index(fw.ph.pic_type, w, h, cu.awp_index);

                let mut tmp0 = CuInfo::default();
                tmp0.x = x;
                tmp0.y = y;
                tmp0.w = w;
                tmp0.h = h;
                tmp0.tree_comp = cu.tree_comp;
                tmp0.inter_dir = m0.dir;
                tmp0.ref_idx = m0.ref_idx;
                tmp0.mv = m0.mv;
                inter_pred_cu_scratch(
                    fw.dpb,
                    &tmp0,
                    bd,
                    Some((&mut scratch.awp_p0_y[..area_y], w)),
                    if has_chroma {
                        Some((&mut scratch.awp_p0_u[..area_c], cw))
                    } else {
                        None
                    },
                    if has_chroma {
                        Some((&mut scratch.awp_p0_v[..area_c], cw))
                    } else {
                        None
                    },
                    &mut scratch.me,
                );

                let mut tmp1 = tmp0;
                tmp1.inter_dir = m1.dir;
                tmp1.ref_idx = m1.ref_idx;
                tmp1.mv = m1.mv;
                inter_pred_cu_scratch(
                    fw.dpb,
                    &tmp1,
                    bd,
                    Some((&mut scratch.awp_p1_y[..area_y], w)),
                    if has_chroma {
                        Some((&mut scratch.awp_p1_u[..area_c], cw))
                    } else {
                        None
                    },
                    if has_chroma {
                        Some((&mut scratch.awp_p1_v[..area_c], cw))
                    } else {
                        None
                    },
                    &mut scratch.me,
                );

                let (awp_w_y, awp_w_uv) = awp_weights_lut(
                    awp_eff,
                    w,
                    h,
                    fw.ph.pic_type,
                    fw.ph.picture_awp_refine_index,
                );
                awp_blend_luma(
                    &scratch.awp_p0_y[..area_y],
                    w,
                    &scratch.awp_p1_y[..area_y],
                    w,
                    &mut scratch.pred_y[..area_y],
                    w,
                    awp_w_y,
                    w,
                    h,
                );
                if has_chroma {
                    awp_blend_chroma(
                        &scratch.awp_p0_u[..area_c],
                        cw,
                        &scratch.awp_p1_u[..area_c],
                        cw,
                        &mut scratch.pred_u[..area_c],
                        cw,
                        awp_w_uv,
                        cw,
                        ch,
                    );
                    awp_blend_chroma(
                        &scratch.awp_p0_v[..area_c],
                        cw,
                        &scratch.awp_p1_v[..area_c],
                        cw,
                        &mut scratch.pred_v[..area_c],
                        cw,
                        awp_w_uv,
                        cw,
                        ch,
                    );
                }
                awp_commit = Some((awp_eff, m0, m1));
            } else if cu.affine_flag {
                cu.umve_flag = 0;
                cu.awp_flag = false;
                cu.sbtmvp_flag = 0;
                let aff_cands = derive_affine_merge_cands(
                    sqh,
                    fw.ph,
                    rec_pic,
                    fw.dpb,
                    x,
                    y,
                    w,
                    h,
                    fw.patch_id,
                );
                let cand = aff_cands[(cu.affine_cand_idx as usize).min(4)];
                cu.inter_dir = cand.inter_dir;
                cu.ref_idx = cand.ref_idx;
                cu.bgc_flag = if sqh.bgc_enable_flag != 0 && cand.inter_dir == InterDir::Bi {
                    cand.bgc_flag
                } else {
                    0
                };
                cu.bgc_idx = if cu.bgc_flag != 0 {
                    cand.bgc_idx & 1
                } else {
                    0
                };
                let sub_size =
                    if cand.inter_dir == InterDir::Bi || fw.ph.affine_subblock_size_flag != 0 {
                        8usize
                    } else {
                        4usize
                    };
                let n_sb = (w / sub_size) * (h / sub_size);
                if cand.inter_dir != InterDir::L1 {
                    derive_affine_subblock_mvs(
                        w,
                        h,
                        sub_size,
                        cand.num_cp,
                        &cand.cpmv[0],
                        &mut scratch.affine_mv_l0[..n_sb],
                    );
                }
                if cand.inter_dir != InterDir::L0 {
                    derive_affine_subblock_mvs(
                        w,
                        h,
                        sub_size,
                        cand.num_cp,
                        &cand.cpmv[1],
                        &mut scratch.affine_mv_l1[..n_sb],
                    );
                }
                mc_affine_block_bgc(
                    fw.dpb,
                    x,
                    y,
                    w,
                    h,
                    cand.inter_dir,
                    cand.ref_idx,
                    sub_size,
                    &scratch.affine_mv_l0[..n_sb],
                    &scratch.affine_mv_l1[..n_sb],
                    if cu.bgc_flag != 0 {
                        Some(cu.bgc_idx)
                    } else {
                        None
                    },
                    bd,
                    Some((&mut scratch.pred_y[..area_y], w)),
                    if has_chroma {
                        Some((&mut scratch.pred_u[..area_c], cw))
                    } else {
                        None
                    },
                    if has_chroma {
                        Some((&mut scratch.pred_v[..area_c], cw))
                    } else {
                        None
                    },
                    &mut scratch.me,
                );
                affine_commit = Some((cand.num_cp, sub_size));
            } else {
                cu.awp_flag = false;
                cu.affine_flag = false;
                let cand = if cu.umve_flag != 0 {
                    derive_umve_cand(
                        sqh,
                        fw.ph,
                        rec_pic,
                        fw.dpb,
                        x,
                        y,
                        w,
                        h,
                        fw.patch_id,
                        cu.umve_mv_idx as usize,
                        cu.umve_step_idx as usize,
                        cu.umve_dir_idx as usize,
                    )
                } else {
                    derive_skip_direct_cand_at(
                        sqh,
                        fw.ph,
                        rec_pic,
                        fw.dpb,
                        &state.hmvp,
                        x,
                        y,
                        w,
                        h,
                        fw.patch_id,
                        cu.skip_idx as usize,
                    )
                };
                cu.sbtmvp_flag = u8::from(cand.is_sbtmvp);
                cu.inter_dir = cand.inter_dir;
                cu.ref_idx = cand.ref_idx;
                cu.mv = cand.mv;
                cu.bgc_flag = if sqh.bgc_enable_flag != 0
                    && !cand.is_sbtmvp
                    && cand.inter_dir == InterDir::Bi
                {
                    cand.bgc_flag
                } else {
                    0
                };
                cu.bgc_idx = if cu.bgc_flag != 0 {
                    cand.bgc_idx & 1
                } else {
                    0
                };
                if cand.is_sbtmvp {
                    cu.sub_ref_idx = cand.sub_ref_idx;
                    cu.sub_mv = cand.sub_mv;
                }
                inter_pred_cu_normative(fw, rec_pic, &cu, has_chroma, scratch);
            }
        } else if cu.affine_flag {
            /* PredMode::Inter + Affine 4-parameter AMVP (Sec 9.5.7.6.3 & 9.5.7.7.3) */
            cu.sbtmvp_flag = 0;
            cu.umve_flag = 0;
            cu.awp_flag = false;
            cu.smvd_flag = false;
            cu.amvr_idx = 0;
            cu.extend_mvr_flag = 0;
            let aff_amvr = if sqh.amvr_enable_flag != 0 {
                cu.affine_amvr_idx.min(2)
            } else {
                0
            };
            cu.affine_amvr_idx = aff_amvr;
            let mvr = affine_amvr_shift(aff_amvr);

            let sub_size =
                if cu.inter_dir == InterDir::Bi || fw.ph.affine_subblock_size_flag != 0 {
                    8usize
                } else {
                    4usize
                };
            let n_sb = (w / sub_size) * (h / sub_size);

            if cu.inter_dir == InterDir::L0 || cu.inter_dir == InterDir::Bi {
                let mvp0 = derive_affine_mvp(
                    rec_pic,
                    fw.dpb,
                    x,
                    y,
                    w,
                    h,
                    0,
                    cu.ref_idx[0],
                    fw.patch_id,
                    aff_amvr,
                );
                for cp in 0..2 {
                    for axis in 0..2 {
                        let dq = rounding_shift(cu.affine_cpmv[0][cp][axis] - mvp0[cp][axis], mvr);
                        cu.affine_mvd[0][cp][axis] = dq;
                        cu.affine_cpmv[0][cp][axis] =
                            clip3(-131072, 131071, mvp0[cp][axis] + (dq << mvr));
                    }
                }
                let cpmv0 = [cu.affine_cpmv[0][0], cu.affine_cpmv[0][1], [0, 0]];
                debug_assert!(
                    check_affine_memory_access(w, h, 2, &cpmv0),
                    "Affine Inter L0 violated MemoryAccess!"
                );
                derive_affine_subblock_mvs(
                    w,
                    h,
                    sub_size,
                    2,
                    &cpmv0,
                    &mut scratch.affine_mv_l0[..n_sb],
                );
            } else {
                cu.ref_idx[0] = -1;
                cu.affine_cpmv[0] = [[0; 2]; 2];
                cu.affine_mvd[0] = [[0; 2]; 2];
            }

            if cu.inter_dir == InterDir::L1 || cu.inter_dir == InterDir::Bi {
                let mvp1 = derive_affine_mvp(
                    rec_pic,
                    fw.dpb,
                    x,
                    y,
                    w,
                    h,
                    1,
                    cu.ref_idx[1],
                    fw.patch_id,
                    aff_amvr,
                );
                for cp in 0..2 {
                    for axis in 0..2 {
                        let dq = rounding_shift(cu.affine_cpmv[1][cp][axis] - mvp1[cp][axis], mvr);
                        cu.affine_mvd[1][cp][axis] = dq;
                        cu.affine_cpmv[1][cp][axis] =
                            clip3(-131072, 131071, mvp1[cp][axis] + (dq << mvr));
                    }
                }
                let cpmv1 = [cu.affine_cpmv[1][0], cu.affine_cpmv[1][1], [0, 0]];
                debug_assert!(
                    check_affine_memory_access(w, h, 2, &cpmv1),
                    "Affine Inter L1 violated MemoryAccess!"
                );
                derive_affine_subblock_mvs(
                    w,
                    h,
                    sub_size,
                    2,
                    &cpmv1,
                    &mut scratch.affine_mv_l1[..n_sb],
                );
            } else {
                cu.ref_idx[1] = -1;
                cu.affine_cpmv[1] = [[0; 2]; 2];
                cu.affine_mvd[1] = [[0; 2]; 2];
            }

            if sqh.bgc_enable_flag == 0 || cu.inter_dir != InterDir::Bi || area_y < 256 {
                cu.bgc_flag = 0;
                cu.bgc_idx = 0;
            } else if cu.bgc_flag == 0 {
                cu.bgc_idx = 0;
            } else {
                cu.bgc_idx &= 1;
            }

            mc_affine_block_bgc(
                fw.dpb,
                x,
                y,
                w,
                h,
                cu.inter_dir,
                cu.ref_idx,
                sub_size,
                &scratch.affine_mv_l0[..n_sb],
                &scratch.affine_mv_l1[..n_sb],
                if cu.bgc_flag != 0 {
                    Some(cu.bgc_idx)
                } else {
                    None
                },
                bd,
                Some((&mut scratch.pred_y[..area_y], w)),
                if has_chroma {
                    Some((&mut scratch.pred_u[..area_c], cw))
                } else {
                    None
                },
                if has_chroma {
                    Some((&mut scratch.pred_v[..area_c], cw))
                } else {
                    None
                },
                &mut scratch.me,
            );
            affine_commit = Some((2, sub_size));
        } else {
            /* PredMode::Inter: derive exact AMVR/EMVR-rounded MVP & shifted MVD (incl. SMVD) */
            cu.sbtmvp_flag = 0;
            cu.umve_flag = 0;
            cu.awp_flag = false;
            cu.affine_flag = false;
            let amvr = if sqh.amvr_enable_flag != 0 {
                cu.amvr_idx.min(4)
            } else {
                0
            };
            cu.amvr_idx = amvr;

            let use_emvr = cu.extend_mvr_flag != 0
                && sqh.emvr_enable_flag != 0
                && sqh.amvr_enable_flag != 0;
            cu.extend_mvr_flag = u8::from(use_emvr);

            let use_smvd = cu.smvd_flag
                && !use_emvr
                && sqh.smvd_enable_flag != 0
                && smvd_apply_flag(fw.ph)
                && cu.inter_dir == InterDir::Bi;
            cu.smvd_flag = use_smvd;
            if sqh.bgc_enable_flag == 0 || cu.inter_dir != InterDir::Bi || area_y < 256 {
                cu.bgc_flag = 0;
                cu.bgc_idx = 0;
            } else if cu.bgc_flag == 0 {
                cu.bgc_idx = 0;
            } else {
                cu.bgc_idx &= 1;
            }

            if use_smvd {
                cu.ref_idx = [0, 0];
                cu.mvp[0] = derive_mvp_with_amvr(
                    rec_pic,
                    fw.dpb,
                    x,
                    y,
                    w,
                    h,
                    0,
                    0,
                    fw.patch_id,
                    amvr,
                );
                cu.mvp[1] = derive_mvp_with_amvr(
                    rec_pic,
                    fw.dpb,
                    x,
                    y,
                    w,
                    h,
                    1,
                    0,
                    fw.patch_id,
                    amvr,
                );
                let dx0 = clip3(
                    -32768,
                    32767,
                    rounding_shift(cu.mv[0].x as i32 - cu.mvp[0].x as i32, amvr),
                );
                let dy0 = clip3(
                    -32768,
                    32767,
                    rounding_shift(cu.mv[0].y as i32 - cu.mvp[0].y as i32, amvr),
                );
                cu.mvd[0] = Mv::new(dx0 as i16, dy0 as i16);
                cu.mv[0] = Mv::new(
                    clip3(-32768, 32767, cu.mvp[0].x as i32 + (dx0 << amvr)) as i16,
                    clip3(-32768, 32767, cu.mvp[0].y as i32 + (dy0 << amvr)) as i16,
                );
                let dx1 = clip3(-32768, 32767, -dx0);
                let dy1 = clip3(-32768, 32767, -dy0);
                cu.mvd[1] = Mv::new(dx1 as i16, dy1 as i16);
                cu.mv[1] = Mv::new(
                    clip3(-32768, 32767, cu.mvp[1].x as i32 + (dx1 << amvr)) as i16,
                    clip3(-32768, 32767, cu.mvp[1].y as i32 + (dy1 << amvr)) as i16,
                );
            } else {
                let emvr_mvp = if use_emvr {
                    derive_emvr_mvp(fw.ph, fw.dpb, &state.hmvp, cu.inter_dir, cu.ref_idx, amvr)
                } else {
                    [Mv::ZERO; 2]
                };
                if cu.inter_dir == InterDir::L0 || cu.inter_dir == InterDir::Bi {
                    cu.mvp[0] = if use_emvr {
                        emvr_mvp[0]
                    } else {
                        derive_mvp_with_amvr(
                            rec_pic,
                            fw.dpb,
                            x,
                            y,
                            w,
                            h,
                            0,
                            cu.ref_idx[0],
                            fw.patch_id,
                            amvr,
                        )
                    };
                    let dx_q = clip3(
                        -32768,
                        32767,
                        rounding_shift(cu.mv[0].x as i32 - cu.mvp[0].x as i32, amvr),
                    );
                    let dy_q = clip3(
                        -32768,
                        32767,
                        rounding_shift(cu.mv[0].y as i32 - cu.mvp[0].y as i32, amvr),
                    );
                    cu.mvd[0] = Mv::new(dx_q as i16, dy_q as i16);
                    cu.mv[0] = Mv::new(
                        clip3(-32768, 32767, cu.mvp[0].x as i32 + (dx_q << amvr)) as i16,
                        clip3(-32768, 32767, cu.mvp[0].y as i32 + (dy_q << amvr)) as i16,
                    );
                } else {
                    cu.ref_idx[0] = -1;
                    cu.mv[0] = Mv::ZERO;
                    cu.mvd[0] = Mv::ZERO;
                    cu.mvp[0] = Mv::ZERO;
                }
                if cu.inter_dir == InterDir::L1 || cu.inter_dir == InterDir::Bi {
                    cu.mvp[1] = if use_emvr {
                        emvr_mvp[1]
                    } else {
                        derive_mvp_with_amvr(
                            rec_pic,
                            fw.dpb,
                            x,
                            y,
                            w,
                            h,
                            1,
                            cu.ref_idx[1],
                            fw.patch_id,
                            amvr,
                        )
                    };
                    let dx_q = clip3(
                        -32768,
                        32767,
                        rounding_shift(cu.mv[1].x as i32 - cu.mvp[1].x as i32, amvr),
                    );
                    let dy_q = clip3(
                        -32768,
                        32767,
                        rounding_shift(cu.mv[1].y as i32 - cu.mvp[1].y as i32, amvr),
                    );
                    cu.mvd[1] = Mv::new(dx_q as i16, dy_q as i16);
                    cu.mv[1] = Mv::new(
                        clip3(-32768, 32767, cu.mvp[1].x as i32 + (dx_q << amvr)) as i16,
                        clip3(-32768, 32767, cu.mvp[1].y as i32 + (dy_q << amvr)) as i16,
                    );
                } else {
                    cu.ref_idx[1] = -1;
                    cu.mv[1] = Mv::ZERO;
                    cu.mvd[1] = Mv::ZERO;
                    cu.mvp[1] = Mv::ZERO;
                }
            }
            inter_pred_cu_normative(fw, rec_pic, &cu, has_chroma, scratch);
        }

        let force_zero_res =
            cu.pred_mode == PredMode::Skip || cu.ctp_zero_flag != 0 || w > 64 || h > 64;

        if force_zero_res {
            cu.ctp_zero_flag = u8::from(cu.pred_mode == PredMode::Inter && has_chroma);
            cu.sbt_info = 0;
            cu.ist_tu_flag = 0;
            scratch.rec_y[..area_y].copy_from_slice(&scratch.pred_y[..area_y]);
            write_y_block(rec_pic, x, y, w, h, &scratch.rec_y[..area_y], w);
            sse_total += sse(orig_y, fw.orig_pic.stride_y, &scratch.rec_y[..area_y], w, w, h);
            if has_chroma {
                let orig_u = &fw.orig_pic.u_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
                let orig_v = &fw.orig_pic.v_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
                scratch.rec_u[..area_c].copy_from_slice(&scratch.pred_u[..area_c]);
                scratch.rec_v[..area_c].copy_from_slice(&scratch.pred_v[..area_c]);
                write_u_block(rec_pic, cx, cy, cw, ch, &scratch.rec_u[..area_c], cw);
                write_v_block(rec_pic, cx, cy, cw, ch, &scratch.rec_v[..area_c], cw);
                sse_total += weight_chroma_sse(
                    sse(orig_u, fw.orig_pic.stride_c, &scratch.rec_u[..area_c], cw, cw, ch),
                    fw.chroma_wt_cb,
                );
                sse_total += weight_chroma_sse(
                    sse(orig_v, fw.orig_pic.stride_c, &scratch.rec_v[..area_c], cw, cw, ch),
                    fw.chroma_wt_cr,
                );
            }
        } else {
            /* Compute residual + TQ for Y and (if has_chroma) U, V */
            sub_block(
                orig_y,
                fw.orig_pic.stride_y,
                &scratch.pred_y[..area_y],
                w,
                &mut scratch.res_in[..area_y],
                w,
                w,
                h,
            );
            let sbt_req = sqh.sbt_enable_flag != 0
                && sbt_is_enabled(cu.sbt_info)
                && w <= 64
                && h <= 64
                && (w > 4 || h > 4);
            if sbt_req {
                cu.ist_tu_flag = 0;
                let (off_x, off_y, tb_w, tb_h, tr_h, tr_v) = sbt_geometry(w, h, cu.sbt_info);
                let tb_area = tb_w * tb_h;
                let parity = if sbt_pos(cu.sbt_info) != 0 {
                    ParityReq::SbtPos1
                } else {
                    ParityReq::SbtPos0
                };
                let nnz_y = tq_block_parity(
                    &scratch.res_in[off_y * w + off_x..area_y],
                    w,
                    &mut scratch.coeff_y[..tb_area],
                    &mut scratch.res_rec[..tb_area],
                    tb_w,
                    &mut scratch.fwd_coeff,
                    &mut scratch.dq_coeff,
                    tb_w,
                    tb_h,
                    cu.qp_y,
                    bd,
                    false,
                    tr_h,
                    tr_v,
                    parity,
                    if fw.rdoq_enable {
                        Some((ae, calc_lambda_sse(cu.qp_y, fw.ph.pic_type), false))
                    } else {
                        None
                    },
                    &fw.ph.wq,
                    fw.psy_rdoq,
                );
                cu.cbf[0] = u8::from(nnz_y > 0);
                scratch.rec_y[..area_y].copy_from_slice(&scratch.pred_y[..area_y]);
                if nnz_y > 0 {
                    coeff_y_len = tb_area;
                    for j in 0..tb_h {
                        let dst_row = (off_y + j) * w + off_x;
                        let res_row = j * tb_w;
                        for i in 0..tb_w {
                            let idx = dst_row + i;
                            scratch.rec_y[idx] = clip_pel(
                                scratch.pred_y[idx] as i32 + scratch.res_rec[res_row + i] as i32,
                                bd,
                            );
                        }
                    }
                } else {
                    cu.sbt_info = 0;
                }
            } else {
                cu.sbt_info = 0;
                let ist_elig = sqh.ist_enable_flag != 0 && w < 32 && h < 32;
                let want_dst7 = ist_elig && cu.ist_tu_flag != 0;
                let tr_type = if want_dst7 {
                    TrType::Dst7
                } else {
                    TrType::Dct2
                };
                let parity = if want_dst7 {
                    ParityReq::IstDst7
                } else if ist_elig {
                    ParityReq::IstDct2
                } else {
                    ParityReq::Any
                };
                let nnz_y = tq_block_parity(
                    &scratch.res_in[..area_y],
                    w,
                    &mut scratch.coeff_y[..area_y],
                    &mut scratch.res_rec[..area_y],
                    w,
                    &mut scratch.fwd_coeff,
                    &mut scratch.dq_coeff,
                    w,
                    h,
                    cu.qp_y,
                    bd,
                    false,
                    tr_type,
                    tr_type,
                    parity,
                    if fw.rdoq_enable {
                        Some((ae, calc_lambda_sse(cu.qp_y, fw.ph.pic_type), false))
                    } else {
                        None
                    },
                    &fw.ph.wq,
                    fw.psy_rdoq,
                );
                cu.cbf[0] = u8::from(nnz_y > 0);
                if nnz_y == 0 {
                    cu.ist_tu_flag = 0;
                }
                if nnz_y > 0 {
                    recon_block(
                        &scratch.pred_y[..area_y],
                        w,
                        &scratch.res_rec[..area_y],
                        w,
                        &mut scratch.rec_y[..area_y],
                        w,
                        w,
                        h,
                        bd,
                    );
                } else {
                    scratch.rec_y[..area_y].copy_from_slice(&scratch.pred_y[..area_y]);
                }
            }
            write_y_block(rec_pic, x, y, w, h, &scratch.rec_y[..area_y], w);
            sse_total += sse(orig_y, fw.orig_pic.stride_y, &scratch.rec_y[..area_y], w, w, h);

            if has_chroma {
                let orig_u = &fw.orig_pic.u_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
                sub_block(
                    orig_u,
                    fw.orig_pic.stride_c,
                    &scratch.pred_u[..area_c],
                    cw,
                    &mut scratch.res_in[..area_c],
                    cw,
                    cw,
                    ch,
                );
                let nnz_u = tq_chroma_block(
                    &scratch.res_in[..area_c],
                    &mut scratch.coeff_u[..area_c],
                    &mut scratch.res_rec[..area_c],
                    &mut scratch.fwd_coeff,
                    &mut scratch.dq_coeff,
                    cw,
                    ch,
                    cu.qp_cb,
                    bd,
                    false,
                    if fw.rdoq_enable {
                        Some((ae, calc_lambda_sse(cu.qp_cb, fw.ph.pic_type), false))
                    } else {
                        None
                    },
                    &fw.ph.wq,
                );
                cu.cbf[1] = u8::from(nnz_u > 0);
                if nnz_u > 0 {
                    recon_block(
                        &scratch.pred_u[..area_c],
                        cw,
                        &scratch.res_rec[..area_c],
                        cw,
                        &mut scratch.rec_u[..area_c],
                        cw,
                        cw,
                        ch,
                        bd,
                    );
                } else {
                    scratch.rec_u[..area_c].copy_from_slice(&scratch.pred_u[..area_c]);
                }

                let orig_v = &fw.orig_pic.v_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
                sub_block(
                    orig_v,
                    fw.orig_pic.stride_c,
                    &scratch.pred_v[..area_c],
                    cw,
                    &mut scratch.res_in[..area_c],
                    cw,
                    cw,
                    ch,
                );
                let nnz_v = tq_chroma_block(
                    &scratch.res_in[..area_c],
                    &mut scratch.coeff_v[..area_c],
                    &mut scratch.res_rec[..area_c],
                    &mut scratch.fwd_coeff,
                    &mut scratch.dq_coeff,
                    cw,
                    ch,
                    cu.qp_cr,
                    bd,
                    false,
                    if fw.rdoq_enable {
                        Some((ae, calc_lambda_sse(cu.qp_cr, fw.ph.pic_type), false))
                    } else {
                        None
                    },
                    &fw.ph.wq,
                );
                cu.cbf[2] = u8::from(nnz_v > 0);
                if nnz_v > 0 {
                    recon_block(
                        &scratch.pred_v[..area_c],
                        cw,
                        &scratch.res_rec[..area_c],
                        cw,
                        &mut scratch.rec_v[..area_c],
                        cw,
                        cw,
                        ch,
                        bd,
                    );
                } else {
                    scratch.rec_v[..area_c].copy_from_slice(&scratch.pred_v[..area_c]);
                }

                write_u_block(rec_pic, cx, cy, cw, ch, &scratch.rec_u[..area_c], cw);
                write_v_block(rec_pic, cx, cy, cw, ch, &scratch.rec_v[..area_c], cw);
                sse_uv_cur = weight_chroma_sse(
                    sse(orig_u, fw.orig_pic.stride_c, &scratch.rec_u[..area_c], cw, cw, ch),
                    fw.chroma_wt_cb,
                ) + weight_chroma_sse(
                    sse(orig_v, fw.orig_pic.stride_c, &scratch.rec_v[..area_c], cw, cw, ch),
                    fw.chroma_wt_cr,
                );
                sse_total += sse_uv_cur;
            }

            /* Normative Table 35 lines 730-754:
             * If LUMA_CHROMA has all-zero CBF:
             *   - INTER must signal ctp_zero_flag = 1
             *   - DIRECT must convert to SKIP (since ctp_y[0] is inferred 1 if u=v=0!) */
            if cu.cbf == [0, 0, 0] {
                if cu.pred_mode == PredMode::Inter && has_chroma {
                    cu.ctp_zero_flag = 1;
                } else if cu.pred_mode == PredMode::Direct {
                    cu.pred_mode = PredMode::Skip;
                }
            }
        }
    }

    /* Section 9.5.2: With CUDQP, if CuCtp == 0 then cu_qp_delta is NOT coded
     * and CurrentQp equals PreviousCuQp */
    if fw.ph.cu_delta_qp_flag != 0
        && fw.ph.fixed_picture_qp_flag == 0
        && fw.pht.fixed_patch_qp_flag == 0
        && cu.cbf == [0, 0, 0]
    {
        cu.qp_y = get_prev_cu_qp(state, rec_pic, fw.pht, x, y, fw.patch_id);
        cu.qp_delta = 0;
    }

    /* Encode CU syntax + SRCC before marking current CU's own SCUs coded */
    let is_isc_evs = cu.pred_mode == PredMode::Isc && cu.isc_subtype_flag == 1;
    let isc_parts_opt = if cu.pred_mode == PredMode::Isc && !is_isc_evs {
        let p0 = cu.isc_parts_start as usize;
        let plen = cu.isc_parts_len as usize;
        Some(&isc_pool[p0..p0 + plen])
    } else {
        None
    };
    let evs_prev_pv_buf_size = if is_isc_evs {
        state.isc_evs_row.prev_pv_buf_size
    } else {
        0
    };
    let isc_evs_opt = if is_isc_evs {
        Some(&scratch.evs_pool[cu.isc_parts_start as usize])
    } else {
        None
    };
    cabac_encode_cu_with_isc_full(
        ae,
        sqh,
        fw.ph,
        Some(fw.pht),
        Some(rec_pic),
        fw.patch_id,
        &cu,
        if cu.cbf[0] != 0 {
            Some(&scratch.coeff_y[..coeff_y_len])
        } else {
            None
        },
        if has_chroma && cu.cbf[1] != 0 {
            Some(&scratch.coeff_u[..area_c])
        } else {
            None
        },
        if has_chroma && cu.cbf[2] != 0 {
            Some(&scratch.coeff_v[..area_c])
        } else {
            None
        },
        Some(&mut state.cudqp),
        hbvp_not_empty_before,
        isc_parts_opt,
        isc_evs_opt,
        evs_prev_pv_buf_size,
    );

    if let Some(pb) = commit_log {
        let mut logged_cu = cu;
        if let Some(parts) = isc_parts_opt {
            let d0 = pb.isc_parts.len();
            pb.isc_parts.extend_from_slice(parts);
            logged_cu.isc_parts_start = d0 as u32;
            logged_cu.isc_parts_len = parts.len() as u16;
        } else if let Some(evs) = isc_evs_opt {
            let d0 = pb.evs_cus.len();
            pb.evs_cus.push(evs.clone());
            logged_cu.isc_parts_start = d0 as u32;
            logged_cu.isc_parts_len = 1;
        }
        let (y_off, y_len) = if logged_cu.cbf[0] != 0 {
            let off = pb.coeffs.len() as u32;
            pb.coeffs.extend_from_slice(&scratch.coeff_y[..coeff_y_len]);
            (off, coeff_y_len as u16)
        } else {
            (0, 0)
        };
        let (u_off, u_len) = if has_chroma && logged_cu.cbf[1] != 0 {
            let off = pb.coeffs.len() as u32;
            pb.coeffs.extend_from_slice(&scratch.coeff_u[..area_c]);
            (off, area_c as u16)
        } else {
            (0, 0)
        };
        let (v_off, v_len) = if has_chroma && logged_cu.cbf[2] != 0 {
            let off = pb.coeffs.len() as u32;
            pb.coeffs.extend_from_slice(&scratch.coeff_v[..area_c]);
            (off, area_c as u16)
        } else {
            (0, 0)
        };
        pb.cu_logs.push(CommittedCuLog {
            cu: logged_cu,
            hbvp_not_empty: hbvp_not_empty_before,
            evs_prev_pv_buf_size: evs_prev_pv_buf_size as u8,
            coeff_y_off: y_off,
            coeff_y_len: y_len,
            coeff_u_off: u_off,
            coeff_u_len: u_len,
            coeff_v_off: v_off,
            coeff_v_len: v_len,
        });
    }

    scratch.last_cu = cu;
    scratch.last_awp_commit = awp_commit;
    scratch.last_affine_commit = affine_commit;
    scratch.last_sse_uv = sse_uv_cur;

    /* Commit SCU metadata maps across all 4x4 SCUs of this CU (single-pass ScuHot fill for 95%+ CUs) */
    state.next_cu_id += 1;
    let cid = state.next_cu_id;
    let cbf_any = u8::from(cu.cbf[0] != 0 || cu.cbf[1] != 0 || cu.cbf[2] != 0);
    let sx0 = x >> 2;
    let sy0 = y >> 2;
    let sw = w >> 2;
    let sh = h >> 2;
    let scu_w = rec_pic.scu_w;
    let pm = cu.pred_mode as u8;

    if awp_commit.is_none() && affine_commit.is_none() && cu.sbtmvp_flag == 0 {
        let (mv0, mv1, r0, r1, bf, bi) = if is_intra_like(pm) {
            (Mv::ZERO, Mv::ZERO, -1i8, -1i8, 0u8, 0u8)
        } else {
            let m0 = if cu.inter_dir == InterDir::L1 { Mv::ZERO } else { cu.mv[0] };
            let m1 = if cu.inter_dir == InterDir::L0 { Mv::ZERO } else { cu.mv[1] };
            let rf0 = if cu.inter_dir == InterDir::L1 { -1 } else { cu.ref_idx[0] };
            let rf1 = if cu.inter_dir == InterDir::L0 { -1 } else { cu.ref_idx[1] };
            let (f, i) = if cu.inter_dir == InterDir::Bi && cu.bgc_flag != 0 {
                (1u8, cu.bgc_idx & 1)
            } else {
                (0u8, 0u8)
            };
            (m0, m1, rf0, rf1, f, i)
        };
        let hot_val = ScuHot {
            mv: [mv0, mv1],
            ref_idx: [r0, r1],
            patch_id: fw.patch_id,
            flags: ScuHot::pack_flags(true, pm, cbf_any, bf, bi, 0),
            intra_mode: if cu.pred_mode == PredMode::Intra {
                cu.luma_mode
            } else {
                INTRA_DC
            },
            qp: cu.qp_y as u8,
            size_aff: ScuHot::pack_size_aff(w, h, 0),
        };
        for dy in 0..sh {
            let row = (sy0 + dy) * scu_w + sx0;
            rec_pic.scu_hot[row..row + sw].fill(hot_val);
            rec_pic.scu_cu_id[row..row + sw].fill(cid);
        }
        if cu.pred_mode == PredMode::Ibc {
            let bv_buf = rec_pic.ensure_scu_bv();
            for dy in 0..sh {
                let row = (sy0 + dy) * scu_w + sx0;
                bv_buf[row..row + sw].fill(cu.bv);
            }
        } else if !rec_pic.scu_bv.is_empty() {
            for dy in 0..sh {
                let row = (sy0 + dy) * scu_w + sx0;
                rec_pic.scu_bv[row..row + sw].fill(Mv::ZERO);
            }
        }
    } else {
        let base_hot = ScuHot {
            mv: [Mv::ZERO; 2],
            ref_idx: [-1, -1],
            patch_id: fw.patch_id,
            flags: ScuHot::pack_flags(true, pm, cbf_any, 0, 0, 0),
            intra_mode: INTRA_DC,
            qp: cu.qp_y as u8,
            size_aff: ScuHot::pack_size_aff(w, h, 0),
        };
        for dy in 0..sh {
            let row = (sy0 + dy) * scu_w + sx0;
            rec_pic.scu_hot[row..row + sw].fill(base_hot);
            rec_pic.scu_cu_id[row..row + sw].fill(cid);
        }
        if let Some((awp_eff, m0, m1)) = awp_commit {
            store_cu_motion_awp(rec_pic, &cu, awp_eff, m0, m1);
        } else if let Some((num_cp, sub_size)) = affine_commit {
            store_cu_motion_affine(
                rec_pic,
                &cu,
                num_cp,
                sub_size,
                &scratch.affine_mv_l0,
                &scratch.affine_mv_l1,
            );
        } else {
            store_cu_motion(rec_pic, &cu);
        }
    }
    state.last_luma_cu_qp = cu.qp_y;

    /* Section 9.5.6.4.4 / 9.5.6.5.3 / 9.5.7.9: Update Intra-HMVP for IBC/ISC-OS, EVS row state for EVS/UBVS, Inter-HMVP for regular Inter */
    if cu.pred_mode == PredMode::Isc {
        if cu.isc_subtype_flag == 1 {
            let evs = &scratch.evs_pool[cu.isc_parts_start as usize];
            isc_evs_update_row_state(&mut state.isc_evs_row, rec_pic, &cu, evs, sqh.lcu_size);
        } else {
            let parts = isc_parts_opt.expect("isc_parts required for PredMode::Isc OS");
            isc_fill_scu_sv_map(rec_pic, x, y, w, h, parts);
            isc_update_intra_hmvp(&mut state.intra_hmvp, x, y, w, parts);
        }
    } else if cu.pred_mode == PredMode::Ibc {
        state.intra_hmvp.update(cu.bv, x, y, w, h);
    } else if is_inter_mode(cu.pred_mode as u8)
        && cu.sbtmvp_flag == 0
        && !cu.awp_flag
        && !cu.affine_flag
    {
        state.hmvp.update_with_bgc(
            cu.inter_dir,
            cu.mv,
            cu.ref_idx,
            cu.bgc_flag,
            cu.bgc_idx,
        );
    }

    sse_total
}

/* =========================================================================
 * Deterministic Tree Replay (Used for RDO State Restore AND Final Commit)
 * ========================================================================= */

#[allow(clippy::too_many_arguments)]
fn replay_tree_node(
    fw: &FrameWork<'_>,
    ae: &mut MaecEncoder,
    state: &mut TreeState,
    scratch: &mut EncScratch,
    rec_pic: &mut Avs3Pic,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    depth: i32,
    qt_allowed: bool,
    tree_comp: TreeComp,
    cons_pred: ConsPred,
    plan: &[PlanRec],
    isc_pool: &[IscPart],
    cursor: &mut usize,
    mut commit_log: Option<&mut PatchPlanBuf>,
) {
    let rec = plan[*cursor];
    *cursor += 1;
    debug_assert!(rec.is_split);

    cudqp_on_node(&mut state.cudqp, fw.ph, Some(fw.pht), x0, y0, w, h);
    cabac_encode_split(
        ae,
        fw.sqh,
        Some(rec_pic),
        fw.ph.pic_type,
        fw.patch_id,
        x0,
        y0,
        w,
        h,
        depth,
        qt_allowed,
        rec.split,
        cons_pred,
        rec.child_cons,
    );

    if rec.split == SplitMode::None {
        let cu_rec = plan[*cursor];
        *cursor += 1;
        debug_assert!(!cu_rec.is_split);
        encode_and_commit_cu_ext(
            fw,
            ae,
            state,
            scratch,
            rec_pic,
            &cu_rec.cu,
            isc_pool,
            None,
            commit_log,
        );
        return;
    }

    let occur4 = child_size_occur4(w, h, rec.split);
    let emit_chroma = occur4 && tree_comp == TreeComp::LumaChroma;
    let child_comp = if emit_chroma {
        TreeComp::Luma
    } else {
        tree_comp
    };
    let child_cons = rec.child_cons;

    let pic_w = fw.sqh.pic_width_in_luma;
    let pic_h = fw.sqh.pic_height_in_luma;

    match rec.split {
        SplitMode::Qt => {
            let hw = w >> 1;
            let hh = h >> 1;
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0, y0, hw, hh, depth + 1, true, child_comp,
                child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
            );
            if x0 + hw < pic_w {
                replay_tree_node(
                    fw, ae, state, scratch, rec_pic, x0 + hw, y0, hw, hh, depth + 1, true,
                    child_comp, child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
                );
            }
            if y0 + hh < pic_h {
                replay_tree_node(
                    fw, ae, state, scratch, rec_pic, x0, y0 + hh, hw, hh, depth + 1, true,
                    child_comp, child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
                );
            }
            if x0 + hw < pic_w && y0 + hh < pic_h {
                replay_tree_node(
                    fw, ae, state, scratch, rec_pic, x0 + hw, y0 + hh, hw, hh, depth + 1, true,
                    child_comp, child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
                );
            }
        }
        SplitMode::BtVer => {
            let hw = w >> 1;
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0, y0, hw, h, depth + 1, false, child_comp,
                child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
            );
            if x0 + hw < pic_w {
                replay_tree_node(
                    fw, ae, state, scratch, rec_pic, x0 + hw, y0, hw, h, depth + 1, false,
                    child_comp, child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
                );
            }
        }
        SplitMode::BtHor => {
            let hh = h >> 1;
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0, y0, w, hh, depth + 1, false, child_comp,
                child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
            );
            if y0 + hh < pic_h {
                replay_tree_node(
                    fw, ae, state, scratch, rec_pic, x0, y0 + hh, w, hh, depth + 1, false,
                    child_comp, child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
                );
            }
        }
        SplitMode::EqtVer => {
            let qw = w >> 2;
            let hw = w >> 1;
            let hh = h >> 1;
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0, y0, qw, h, depth + 1, false, child_comp,
                child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
            );
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0 + qw, y0, hw, hh, depth + 1, false, child_comp,
                child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
            );
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0 + qw, y0 + hh, hw, hh, depth + 1, false,
                child_comp, child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
            );
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0 + 3 * qw, y0, qw, h, depth + 1, false,
                child_comp, child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
            );
        }
        SplitMode::EqtHor => {
            let qh = h >> 2;
            let hw = w >> 1;
            let hh = h >> 1;
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0, y0, w, qh, depth + 1, false, child_comp,
                child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
            );
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0, y0 + qh, hw, hh, depth + 1, false, child_comp,
                child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
            );
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0 + hw, y0 + qh, hw, hh, depth + 1, false,
                child_comp, child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
            );
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0, y0 + 3 * qh, w, qh, depth + 1, false,
                child_comp, child_cons, plan, isc_pool, cursor, commit_log.as_deref_mut(),
            );
        }
        SplitMode::None => unreachable!(),
    }

    if emit_chroma {
        let ch_rec = plan[*cursor];
        *cursor += 1;
        debug_assert!(!ch_rec.is_split);
        encode_and_commit_cu_ext(
            fw,
            ae,
            state,
            scratch,
            rec_pic,
            &ch_rec.cu,
            isc_pool,
            None,
            commit_log,
        );
    }
}

/// P0-4: Zero-recompute Stage-3 CABAC-only CU commit using the finalized `CommittedCuLog`
/// recorded during Stage-1 Phase-2. Emits exact CABAC syntax + SRCC + ISC bins and updates
/// only the minimal SCU metadata (`coded_flag`, `cu_id`, `patch_id`, `pred_mode`, `intra_mode`)
/// consulted by neighbor context derivation (`cabac_encode_split` & `cabac_encode_cu_with_isc`).
#[allow(clippy::too_many_arguments)]
fn commit_logged_cu_cabac_only(
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pht: &Avs3PatchHdr,
    patch_id: u16,
    ae: &mut MaecEncoder,
    state: &mut TreeState,
    replay_pic: &mut Avs3Pic,
    plan_buf: &PatchPlanBuf,
    log: &CommittedCuLog,
) {
    let cu = &log.cu;
    let coeff_y = if log.coeff_y_len > 0 {
        let s = log.coeff_y_off as usize;
        Some(&plan_buf.coeffs[s..s + log.coeff_y_len as usize])
    } else {
        None
    };
    let coeff_u = if log.coeff_u_len > 0 {
        let s = log.coeff_u_off as usize;
        Some(&plan_buf.coeffs[s..s + log.coeff_u_len as usize])
    } else {
        None
    };
    let coeff_v = if log.coeff_v_len > 0 {
        let s = log.coeff_v_off as usize;
        Some(&plan_buf.coeffs[s..s + log.coeff_v_len as usize])
    } else {
        None
    };
    let is_isc_evs = cu.pred_mode == PredMode::Isc && cu.isc_subtype_flag == 1;
    let isc_parts = if cu.pred_mode == PredMode::Isc && !is_isc_evs {
        let p0 = cu.isc_parts_start as usize;
        let plen = cu.isc_parts_len as usize;
        Some(&plan_buf.isc_parts[p0..p0 + plen])
    } else {
        None
    };
    let isc_evs = if is_isc_evs {
        Some(&plan_buf.evs_cus[cu.isc_parts_start as usize])
    } else {
        None
    };

    cabac_encode_cu_with_isc_full(
        ae,
        sqh,
        ph,
        Some(pht),
        Some(replay_pic),
        patch_id,
        cu,
        coeff_y,
        coeff_u,
        coeff_v,
        Some(&mut state.cudqp),
        log.hbvp_not_empty,
        isc_parts,
        isc_evs,
        log.evs_prev_pv_buf_size as usize,
    );

    if cu.tree_comp == TreeComp::Chroma {
        return;
    }

    state.next_cu_id += 1;
    let cid = state.next_cu_id;
    let sx0 = cu.x >> 2;
    let sy0 = cu.y >> 2;
    let sw = cu.w >> 2;
    let sh = cu.h >> 2;
    let scu_w = replay_pic.scu_w;
    let pm = cu.pred_mode as u8;
    let imode_opt = if cu.pred_mode == PredMode::Intra {
        Some(cu.luma_mode)
    } else if matches!(cu.pred_mode, PredMode::Ibc | PredMode::Isc) {
        Some(INTRA_DC)
    } else {
        None
    };
    for dy in 0..sh {
        let row = (sy0 + dy) * scu_w + sx0;
        replay_pic.scu_cu_id[row..row + sw].fill(cid);
        for h in &mut replay_pic.scu_hot[row..row + sw] {
            h.set_coded(true);
            h.patch_id = patch_id;
            h.set_pred_mode(pm);
            h.set_cu_size(cu.w, cu.h);
            if let Some(im) = imode_opt {
                h.intra_mode = im;
            }
        }
    }
}

/// P0-4: Zero-recompute Stage-3 CABAC-only coding-tree replay for two-stage LF packaging.
#[allow(clippy::too_many_arguments)]
fn replay_tree_node_cabac_only(
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pht: &Avs3PatchHdr,
    patch_id: u16,
    ae: &mut MaecEncoder,
    state: &mut TreeState,
    replay_pic: &mut Avs3Pic,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    depth: i32,
    qt_allowed: bool,
    tree_comp: TreeComp,
    cons_pred: ConsPred,
    plan_buf: &PatchPlanBuf,
    rec_cursor: &mut usize,
    cu_cursor: &mut usize,
) {
    let rec = plan_buf.recs[*rec_cursor];
    *rec_cursor += 1;
    debug_assert!(rec.is_split);

    cudqp_on_node(&mut state.cudqp, ph, Some(pht), x0, y0, w, h);
    cabac_encode_split(
        ae,
        sqh,
        Some(replay_pic),
        ph.pic_type,
        patch_id,
        x0,
        y0,
        w,
        h,
        depth,
        qt_allowed,
        rec.split,
        cons_pred,
        rec.child_cons,
    );

    if rec.split == SplitMode::None {
        debug_assert!(!plan_buf.recs[*rec_cursor].is_split);
        *rec_cursor += 1;
        let log = &plan_buf.cu_logs[*cu_cursor];
        *cu_cursor += 1;
        commit_logged_cu_cabac_only(sqh, ph, pht, patch_id, ae, state, replay_pic, plan_buf, log);
        return;
    }

    let occur4 = child_size_occur4(w, h, rec.split);
    let emit_chroma = occur4 && tree_comp == TreeComp::LumaChroma;
    let child_comp = if emit_chroma {
        TreeComp::Luma
    } else {
        tree_comp
    };
    let child_cons = rec.child_cons;

    let pic_w = sqh.pic_width_in_luma;
    let pic_h = sqh.pic_height_in_luma;

    match rec.split {
        SplitMode::Qt => {
            let hw = w >> 1;
            let hh = h >> 1;
            replay_tree_node_cabac_only(
                sqh, ph, pht, patch_id, ae, state, replay_pic, x0, y0, hw, hh, depth + 1, true,
                child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
            );
            if x0 + hw < pic_w {
                replay_tree_node_cabac_only(
                    sqh, ph, pht, patch_id, ae, state, replay_pic, x0 + hw, y0, hw, hh, depth + 1,
                    true, child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
                );
            }
            if y0 + hh < pic_h {
                replay_tree_node_cabac_only(
                    sqh, ph, pht, patch_id, ae, state, replay_pic, x0, y0 + hh, hw, hh, depth + 1,
                    true, child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
                );
            }
            if x0 + hw < pic_w && y0 + hh < pic_h {
                replay_tree_node_cabac_only(
                    sqh, ph, pht, patch_id, ae, state, replay_pic, x0 + hw, y0 + hh, hw, hh,
                    depth + 1, true, child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
                );
            }
        }
        SplitMode::BtVer => {
            let hw = w >> 1;
            replay_tree_node_cabac_only(
                sqh, ph, pht, patch_id, ae, state, replay_pic, x0, y0, hw, h, depth + 1, false,
                child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
            );
            if x0 + hw < pic_w {
                replay_tree_node_cabac_only(
                    sqh, ph, pht, patch_id, ae, state, replay_pic, x0 + hw, y0, hw, h, depth + 1,
                    false, child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
                );
            }
        }
        SplitMode::BtHor => {
            let hh = h >> 1;
            replay_tree_node_cabac_only(
                sqh, ph, pht, patch_id, ae, state, replay_pic, x0, y0, w, hh, depth + 1, false,
                child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
            );
            if y0 + hh < pic_h {
                replay_tree_node_cabac_only(
                    sqh, ph, pht, patch_id, ae, state, replay_pic, x0, y0 + hh, w, hh, depth + 1,
                    false, child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
                );
            }
        }
        SplitMode::EqtVer => {
            let qw = w >> 2;
            let hw = w >> 1;
            let hh = h >> 1;
            replay_tree_node_cabac_only(
                sqh, ph, pht, patch_id, ae, state, replay_pic, x0, y0, qw, h, depth + 1, false,
                child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
            );
            replay_tree_node_cabac_only(
                sqh, ph, pht, patch_id, ae, state, replay_pic, x0 + qw, y0, hw, hh, depth + 1,
                false, child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
            );
            replay_tree_node_cabac_only(
                sqh, ph, pht, patch_id, ae, state, replay_pic, x0 + qw, y0 + hh, hw, hh, depth + 1,
                false, child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
            );
            replay_tree_node_cabac_only(
                sqh, ph, pht, patch_id, ae, state, replay_pic, x0 + 3 * qw, y0, qw, h, depth + 1,
                false, child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
            );
        }
        SplitMode::EqtHor => {
            let qh = h >> 2;
            let hw = w >> 1;
            let hh = h >> 1;
            replay_tree_node_cabac_only(
                sqh, ph, pht, patch_id, ae, state, replay_pic, x0, y0, w, qh, depth + 1, false,
                child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
            );
            replay_tree_node_cabac_only(
                sqh, ph, pht, patch_id, ae, state, replay_pic, x0, y0 + qh, hw, hh, depth + 1,
                false, child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
            );
            replay_tree_node_cabac_only(
                sqh, ph, pht, patch_id, ae, state, replay_pic, x0 + hw, y0 + qh, hw, hh, depth + 1,
                false, child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
            );
            replay_tree_node_cabac_only(
                sqh, ph, pht, patch_id, ae, state, replay_pic, x0, y0 + 3 * qh, w, qh, depth + 1,
                false, child_comp, child_cons, plan_buf, rec_cursor, cu_cursor,
            );
        }
        SplitMode::None => unreachable!(),
    }

    if emit_chroma {
        debug_assert!(!plan_buf.recs[*rec_cursor].is_split);
        *rec_cursor += 1;
        let log = &plan_buf.cu_logs[*cu_cursor];
        *cu_cursor += 1;
        commit_logged_cu_cabac_only(sqh, ph, pht, patch_id, ae, state, replay_pic, plan_buf, log);
    }
}

/* =========================================================================
 * Intra & Inter Leaf CU Mode Selection (RDO)
 * ========================================================================= */

#[allow(clippy::too_many_arguments)]
fn select_chroma_intra_mode(
    fw: &FrameWork<'_>,
    ae_rdo: &mut MaecEncoder,
    scratch: &mut EncScratch,
    rec_pic: &Avs3Pic,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    dm_luma_mode: u8,
    luma_ref_opt: Option<&IntraRef>,
) -> u8 {
    let sqh = fw.sqh;
    let cx = x >> 1;
    let cy = y >> 1;
    let cw = w >> 1;
    let ch = h >> 1;
    let area_c = cw * ch;
    let mipf = sqh.mipf_enable_flag != 0;
    let tscpm = sqh.tscpm_enable_flag != 0;

    let ref_u = get_chroma_ref(rec_pic, COMP_U, cx, cy, cw, ch, fw.patch_id);
    let ref_v = get_chroma_ref(rec_pic, COMP_V, cx, cy, cw, ch, fw.patch_id);

    let local_luma_ref = if tscpm && luma_ref_opt.is_none() {
        Some(get_luma_ref(rec_pic, x, y, w, h, fw.patch_id))
    } else {
        None
    };
    let lref = luma_ref_opt.or(local_luma_ref.as_ref());

    let mut cand_modes = [0u8; 9];
    let mut num_cands = 0usize;
    cand_modes[num_cands] = CHROMA_DM;
    num_cands += 1;

    const BASE_MODES_FULL: [u8; 4] = [CHROMA_DC, CHROMA_HOR, CHROMA_VER, CHROMA_BI];
    const BASE_MODES_FAST: [u8; 3] = [CHROMA_DC, CHROMA_HOR, CHROMA_VER];
    let base_modes: &[u8] = if fw.params.intra_rdo_top_k <= 1 && !tscpm {
        &BASE_MODES_FAST
    } else {
        &BASE_MODES_FULL
    };
    for &bm in base_modes {
        if chroma_mode_to_syntax(bm, dm_luma_mode, tscpm).is_some() {
            cand_modes[num_cands] = bm;
            num_cands += 1;
        }
    }
    if tscpm {
        cand_modes[num_cands] = CHROMA_TSCPM;
        cand_modes[num_cands + 1] = CHROMA_TSCPM_LT;
        cand_modes[num_cands + 2] = CHROMA_TSCPM_L;
        cand_modes[num_cands + 3] = CHROMA_TSCPM_T;
        num_cands += 4;
    }

    let orig_u = &fw.orig_pic.u_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
    let orig_v = &fw.orig_pic.v_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];

    let fast_bits = fw.params.fast_rmd_bits;
    let chroma_mark = if !fast_bits {
        Some(ae_rdo.rdo_checkpoint())
    } else {
        None
    };

    let wt_cb_sqrt = if fw.chroma_wt_cb == 1.0 {
        1.0
    } else {
        fw.chroma_wt_cb.sqrt()
    };
    let wt_cr_sqrt = if fw.chroma_wt_cr == 1.0 {
        1.0
    } else {
        fw.chroma_wt_cr.sqrt()
    };

    let mut best_mode = CHROMA_DM;
    let mut best_cost = 1e30_f64;

    for &m in &cand_modes[..num_cands] {
        pred_chroma_with_ref(
            &ref_u,
            lref,
            Some(rec_pic),
            cx,
            cy,
            m,
            dm_luma_mode,
            mipf,
            &mut scratch.pred_u[..area_c],
            cw,
        );
        pred_chroma_with_ref(
            &ref_v,
            lref,
            Some(rec_pic),
            cx,
            cy,
            m,
            dm_luma_mode,
            mipf,
            &mut scratch.pred_v[..area_c],
            cw,
        );

        let satd_u =
            satd(orig_u, fw.orig_pic.stride_c, &scratch.pred_u[..area_c], cw, cw, ch) as f64;
        let satd_v =
            satd(orig_v, fw.orig_pic.stride_c, &scratch.pred_v[..area_c], cw, cw, ch) as f64;
        let dist = if wt_cb_sqrt == 1.0 && wt_cr_sqrt == 1.0 {
            satd_u + satd_v
        } else {
            satd_u * wt_cb_sqrt + satd_v * wt_cr_sqrt
        };

        let bits = if fast_bits {
            if m == CHROMA_DM {
                1.0
            } else if m >= CHROMA_TSCPM {
                2.5
            } else {
                3.0
            }
        } else {
            ae_rdo.rdo_restore(chroma_mark.as_ref().unwrap());
            let b0 = ae_rdo.bits_q8();
            cabac_encode_intra_chroma_mode(ae_rdo, sqh, m, dm_luma_mode);
            (ae_rdo.bits_q8() - b0) as f64 * (1.0 / 256.0)
        };
        let cost = dist + fw.lambda_sad * bits;

        if cost < best_cost {
            best_cost = cost;
            best_mode = m;
        }
    }

    if let Some(m) = chroma_mark {
        ae_rdo.rdo_rollback(m);
    }
    best_mode
}

/// All 62 EIPM angular modes ordered monotonically by true geometric prediction angle
/// (from steep top-right through `VER=12`, diagonal `18`, `HOR=24`, to steep bottom-left `32`).
const EIPM_ANG_ORDER: [u8; 62] = [
    3, 34, 4, 35, 5, 36, 6, 37, 7, 38, 8, 39, 9, 40, 10, 41, 11, 42, 43, 12,
    44, 45, 13, 46, 14, 47, 15, 48, 16, 49, 17, 50, 18, 51, 19, 52, 20, 53,
    21, 54, 22, 55, 23, 56, 57, 24, 58, 59, 25, 60, 26, 61, 27, 62, 28, 63,
    29, 64, 30, 65, 31, 32,
];

/// Compile-time inverse map from EIPM mode id (`0..66`) to index in [`EIPM_ANG_ORDER`] (`0..62`),
/// or `-1` for non-angular modes (`INTRA_DC`, `INTRA_PLANE`, `INTRA_BI`, `INTRA_PCM`).
const EIPM_ANG_POS: [i8; NUM_INTRA_MODES] = {
    let mut pos = [-1i8; NUM_INTRA_MODES];
    let mut i = 0usize;
    while i < EIPM_ANG_ORDER.len() {
        pos[EIPM_ANG_ORDER[i] as usize] = i as i8;
        i += 1;
    }
    pos
};

#[inline(always)]
fn rmd_insert_top<const N: usize>(
    modes: &mut [u8; N],
    costs: &mut [f64; N],
    cnt: &mut usize,
    cap: usize,
    mode: u8,
    cost: f64,
) {
    if *cnt < cap || cost < costs[*cnt - 1] {
        let mut pos = if *cnt < cap {
            let p = *cnt;
            *cnt += 1;
            p
        } else {
            cap - 1
        };
        modes[pos] = mode;
        costs[pos] = cost;
        while pos > 0 && costs[pos] < costs[pos - 1] {
            costs.swap(pos, pos - 1);
            modes.swap(pos, pos - 1);
            pos -= 1;
        }
    }
}

/// Build deduplicated list of EIPM luma modes to test in Stage-1 RMD per preset.
fn build_rmd_mode_list(
    max_rmd_modes: usize,
    area_y: usize,
    mpm: [u8; 2],
    out: &mut [u8; NUM_INTRA_MODES],
) -> usize {
    let mut seen = [false; NUM_INTRA_MODES];
    let mut cnt = 0usize;

    let mut push = |m: u8| {
        let idx = m as usize;
        if idx < NUM_INTRA_MODES && m != INTRA_PCM && !seen[idx] {
            seen[idx] = true;
            out[cnt] = m;
            cnt += 1;
        }
    };

    if max_rmd_modes <= 5 {
        for m in [INTRA_DC, INTRA_PLANE, INTRA_BI, INTRA_VER, INTRA_HOR, mpm[0], mpm[1]] {
            push(m);
        }
        return cnt;
    }
    if max_rmd_modes <= 9 {
        for m in [
            INTRA_DC,
            INTRA_PLANE,
            INTRA_BI,
            6,
            INTRA_VER,
            18,
            INTRA_HOR,
            30,
            32,
            mpm[0],
            mpm[1],
        ] {
            push(m);
        }
        return cnt;
    }

    /* Always include non-angular + cardinal + MPMs */
    for m in [INTRA_DC, INTRA_PLANE, INTRA_BI, INTRA_VER, INTRA_HOR, mpm[0], mpm[1]] {
        push(m);
    }

    let step = if max_rmd_modes >= 65 {
        1usize
    } else if max_rmd_modes >= 33 {
        if area_y > 1024 {
            2
        } else if max_rmd_modes > 33 {
            1
        } else {
            2
        }
    } else if max_rmd_modes >= 17 {
        4
    } else {
        5
    };

    let mut m = 3usize;
    while m < NUM_INTRA_MODES {
        push(m as u8);
        m += step;
    }
    cnt
}

#[allow(clippy::too_many_arguments)]
fn search_intra_cu(
    fw: &FrameWork<'_>,
    ae_rdo: &mut MaecEncoder,
    state: &mut TreeState,
    scratch: &mut EncScratch,
    rec_pic: &mut Avs3Pic,
    isc_pool: &mut Vec<IscPart>,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    depth: i32,
    tree_comp: TreeComp,
    cons_pred: ConsPred,
    allow_rdoq_refine: bool,
    mut ext_top2: Option<&mut Top2ResCands>,
) -> (CuInfo, f64, u64, u32, bool) {
    let sqh = fw.sqh;
    let area_y = w * h;
    let mipf = sqh.mipf_enable_flag != 0;
    let orig_y = &fw.orig_pic.y_buf[fw.orig_pic.y_offset(x as isize, y as isize)..];

    let luma_ref = get_luma_ref(rec_pic, x, y, w, h, fw.patch_id);
    let mpm = derive_mpm(rec_pic, x, y, fw.patch_id);

    /* Stage 1: Rough Mode Decision (RMD) via SATD + mode bits across preset EIPM modes
     * P1: Per-LCU hash-verified RMD cache avoids repeating 13..65 SATDs on identical sub-CUs */
    const MAX_RMD_CAP: usize = 8;
    let max_rmd = fw.params.intra_rdo_top_k.clamp(1, MAX_RMD_CAP);
    let mut top_modes = [0u8; MAX_RMD_CAP];
    let mut top_costs = [1e30_f64; MAX_RMD_CAP];
    let mut top_cnt = 0usize;

    let rdo_mark = ae_rdo.rdo_checkpoint();

    let rmd_sig = if fw.params.cu_cache_enable {
        hash_intra_ref_mpm(&luma_ref, mpm, w, h)
    } else {
        0
    };
    let mut rmd_cache_hit = false;
    if rmd_sig != 0 {
        if let Some(ce) = scratch.lcu_cache.get(fw.lcu_x0, fw.lcu_y0, x, y, w, h) {
            if ce.intra_rmd_sig == rmd_sig && ce.intra_rmd_cnt > 0 {
                top_cnt = (ce.intra_rmd_cnt as usize).min(max_rmd);
                top_modes[..top_cnt].copy_from_slice(&ce.intra_rmd_top[..top_cnt]);
                rmd_cache_hit = true;
            }
        }
    }

    if !rmd_cache_hit {
        let max_rmd_modes = fw.params.intra_rmd_modes;
        let fast_bits = fw.params.fast_rmd_bits;
        let mode_cost_cache = if !fast_bits {
            Some(IntraLumaModeCostCache::new(ae_rdo, sqh, mpm))
        } else {
            None
        };

        let mut score_mode = |mode: u8| -> f64 {
            pred_luma_with_ref(&luma_ref, mode, mipf, &mut scratch.pred_y[..area_y], w);
            let d = satd(orig_y, fw.orig_pic.stride_y, &scratch.pred_y[..area_y], w, w, h);
            let bits = match mode_cost_cache {
                Some(ref cache) => cache.bits_q8(mode) as f64 * (1.0 / 256.0),
                None => {
                    if mode == mpm[0] {
                        1.5
                    } else if mode == mpm[1] {
                        2.5
                    } else {
                        6.0
                    }
                }
            };
            d as f64 + fw.lambda_sad * bits
        };

        if (20..65).contains(&max_rmd_modes) {
            /* 5.1.3 Two-stage coarse-to-fine true-angle RMD (medium=25 / slow=33 / veryslow=49).
             * Track top-3 angular candidates independently of DC/Plane/Bi so strong directional
             * edges are always refined even when a planar/DC mode leads overall. */
            const MAX_ANG_TOP: usize = 3;
            let mut seen = [false; NUM_INTRA_MODES];
            let mut best_ang_modes = [0u8; MAX_ANG_TOP];
            let mut best_ang_costs = [1e30_f64; MAX_ANG_TOP];
            let mut best_ang_cnt = 0usize;

            let mut eval_cand = |mode: u8,
                                 seen: &mut [bool; NUM_INTRA_MODES],
                                 top_modes: &mut [u8; MAX_RMD_CAP],
                                 top_costs: &mut [f64; MAX_RMD_CAP],
                                 top_cnt: &mut usize,
                                 best_ang_modes: &mut [u8; MAX_ANG_TOP],
                                 best_ang_costs: &mut [f64; MAX_ANG_TOP],
                                 best_ang_cnt: &mut usize| {
                let idx = mode as usize;
                if idx >= NUM_INTRA_MODES || mode == INTRA_PCM || seen[idx] {
                    return;
                }
                seen[idx] = true;
                let cost = score_mode(mode);
                rmd_insert_top(top_modes, top_costs, top_cnt, max_rmd, mode, cost);
                if EIPM_ANG_POS[idx] >= 0 {
                    rmd_insert_top(
                        best_ang_modes,
                        best_ang_costs,
                        best_ang_cnt,
                        MAX_ANG_TOP,
                        mode,
                        cost,
                    );
                }
            };

            /* Stage 1A: non-angular + cardinal + MPMs + coarse true-angle grid */
            for m in [INTRA_DC, INTRA_PLANE, INTRA_BI, INTRA_VER, INTRA_HOR, mpm[0], mpm[1]] {
                eval_cand(
                    m,
                    &mut seen,
                    &mut top_modes,
                    &mut top_costs,
                    &mut top_cnt,
                    &mut best_ang_modes,
                    &mut best_ang_costs,
                    &mut best_ang_cnt,
                );
            }
            let coarse_step = if max_rmd_modes >= 40 {
                3usize
            } else if max_rmd_modes >= 30 {
                4usize
            } else {
                5usize
            };
            let mut ang_idx = 0usize;
            while ang_idx < EIPM_ANG_ORDER.len() {
                eval_cand(
                    EIPM_ANG_ORDER[ang_idx],
                    &mut seen,
                    &mut top_modes,
                    &mut top_costs,
                    &mut top_cnt,
                    &mut best_ang_modes,
                    &mut best_ang_costs,
                    &mut best_ang_cnt,
                );
                ang_idx += coarse_step;
            }

            /* Stage 1B: fine true-angle refinement around top angular seeds */
            let mut refine_pass = |seed_cnt: usize,
                                   seeds: [u8; MAX_ANG_TOP],
                                   delta: isize,
                                   seen: &mut [bool; NUM_INTRA_MODES],
                                   top_modes: &mut [u8; MAX_RMD_CAP],
                                   top_costs: &mut [f64; MAX_RMD_CAP],
                                   top_cnt: &mut usize,
                                   best_ang_modes: &mut [u8; MAX_ANG_TOP],
                                   best_ang_costs: &mut [f64; MAX_ANG_TOP],
                                   best_ang_cnt: &mut usize| {
                for &seed in &seeds[..seed_cnt] {
                    let p = EIPM_ANG_POS[seed as usize] as isize;
                    if p < 0 {
                        continue;
                    }
                    for d in [-delta, delta] {
                        let np = p + d;
                        if np >= 0 && (np as usize) < EIPM_ANG_ORDER.len() {
                            eval_cand(
                                EIPM_ANG_ORDER[np as usize],
                                seen,
                                top_modes,
                                top_costs,
                                top_cnt,
                                best_ang_modes,
                                best_ang_costs,
                                best_ang_cnt,
                            );
                        }
                    }
                }
            };

            if max_rmd_modes >= 40 {
                /* veryslow: ±1 around top 3 angular modes */
                refine_pass(
                    best_ang_cnt.min(3),
                    best_ang_modes,
                    1,
                    &mut seen,
                    &mut top_modes,
                    &mut top_costs,
                    &mut top_cnt,
                    &mut best_ang_modes,
                    &mut best_ang_costs,
                    &mut best_ang_cnt,
                );
            } else if max_rmd_modes >= 30 {
                /* slow: ±2 around top 2 angular modes, then ±1 around updated top 2 */
                refine_pass(
                    best_ang_cnt.min(2),
                    best_ang_modes,
                    2,
                    &mut seen,
                    &mut top_modes,
                    &mut top_costs,
                    &mut top_cnt,
                    &mut best_ang_modes,
                    &mut best_ang_costs,
                    &mut best_ang_cnt,
                );
                refine_pass(
                    best_ang_cnt.min(2),
                    best_ang_modes,
                    1,
                    &mut seen,
                    &mut top_modes,
                    &mut top_costs,
                    &mut top_cnt,
                    &mut best_ang_modes,
                    &mut best_ang_costs,
                    &mut best_ang_cnt,
                );
            } else {
                /* medium: ±2 around top 2 angular modes, then ±1 around updated top 1 */
                refine_pass(
                    best_ang_cnt.min(2),
                    best_ang_modes,
                    2,
                    &mut seen,
                    &mut top_modes,
                    &mut top_costs,
                    &mut top_cnt,
                    &mut best_ang_modes,
                    &mut best_ang_costs,
                    &mut best_ang_cnt,
                );
                refine_pass(
                    best_ang_cnt.min(1),
                    best_ang_modes,
                    1,
                    &mut seen,
                    &mut top_modes,
                    &mut top_costs,
                    &mut top_cnt,
                    &mut best_ang_modes,
                    &mut best_ang_costs,
                    &mut best_ang_cnt,
                );
            }
        } else {
            /* Single-pass RMD for ultrafast..fast (<=17) and exhaustive placebo (>=65) */
            let mut rmd_modes = [0u8; NUM_INTRA_MODES];
            let n_rmd = build_rmd_mode_list(max_rmd_modes, area_y, mpm, &mut rmd_modes);
            for &mode in &rmd_modes[..n_rmd] {
                let cost = score_mode(mode);
                rmd_insert_top(&mut top_modes, &mut top_costs, &mut top_cnt, max_rmd, mode, cost);
            }
        }

        /* Ensure MPM[0] is always checked in Stage 2 when K >= 2 */
        if max_rmd >= 2 && top_cnt == max_rmd && !top_modes[..top_cnt].contains(&mpm[0]) {
            top_modes[max_rmd - 1] = mpm[0];
        }

        if rmd_sig != 0 {
            if let Some(ce) = scratch.lcu_cache.entry_mut(fw.lcu_x0, fw.lcu_y0, x, y, w, h) {
                ce.intra_rmd_sig = rmd_sig;
                ce.intra_rmd_cnt = top_cnt as u8;
                ce.intra_rmd_top[..top_cnt].copy_from_slice(&top_modes[..top_cnt]);
            }
        }
    }

    /* Stage 2: Full RDO (TQ + exact SRCC + chroma mode + IST + CUDQP) on top K candidates
     * P1 Two-stage RDOQ: screen candidates with deadzone quant under WinnerOnly / Top2 */
    let two_stage_rdoq = allow_rdoq_refine
        && fw.rdoq_enable
        && matches!(fw.rdoq_mode, RdoqMode::WinnerOnly | RdoqMode::Top2);
    let screen_no_rdoq = two_stage_rdoq
        || (!allow_rdoq_refine && matches!(fw.rdoq_mode, RdoqMode::WinnerOnly | RdoqMode::Top2));
    let fw_s = if screen_no_rdoq {
        FrameWork {
            rdoq_enable: false,
            ..*fw
        }
    } else {
        *fw
    };
    let track_local_top2 = two_stage_rdoq && fw.rdoq_mode == RdoqMode::Top2;
    let mut local_top2 = Top2ResCands::default();

    let state_saved = state.clone();
    let cu_qp_delta = calc_cudqp_delta(&fw_s, &state_saved, rec_pic, x, y, w, h);
    let ist_elig = sqh.ist_enable_flag != 0 && w < 64 && h < 64;
    let eff_top_cnt = if fw.ph.pic_type != PicType::I && fw.params.tree_prune_level >= 2 {
        top_cnt.min(2)
    } else {
        top_cnt
    };
    let defer_chroma =
        tree_comp == TreeComp::LumaChroma && fw.params.tree_prune_level >= 2 && eff_top_cnt > 1;

    let mut best_cost = 1e30_f64;
    let mut best_cu = CuInfo::default();
    let mut best_is_last = false;
    let mut best_dist = 0u64;
    let mut best_bits_q8 = 0u32;

    for (ci, &luma_mode) in top_modes[..eff_top_cnt].iter().enumerate() {
        let try_ist_cnt = if ist_elig && ci < fw_s.params.try_ist_top_k {
            2
        } else {
            1
        };
        for ist_flag in 0..try_ist_cnt {
            let mut cand = CuInfo::default();
            cand.x = x;
            cand.y = y;
            cand.w = w;
            cand.h = h;
            cand.depth = depth;
            cand.tree_comp = tree_comp;
            cand.cons_pred = cons_pred;
            cand.pred_mode = PredMode::Intra;
            cand.luma_mode = luma_mode;
            cand.chroma_mode = CHROMA_DM;
            cand.mpm = mpm;
            cand.ist_tu_flag = ist_flag as u8;
            cand.qp_delta = cu_qp_delta;

            /* Restore state before testing candidate */
            if ci > 0 || ist_flag > 0 {
                ae_rdo.rdo_restore(&rdo_mark);
                *state = state_saved.clone();
                clear_scu_region(rec_pic, x, y, w, h);
            }

            let mut precomp_nnz_y: Option<usize> = None;
            if tree_comp == TreeComp::LumaChroma && !defer_chroma {
                /* If TSCPM enabled, reconstruct Y once first so TSCPM sees exact Y,
                 * then pass precomputed luma directly to encode_and_commit_cu_ext (P0-2: zero duplicate TQ/RDOQ). */
                if sqh.tscpm_enable_flag != 0 {
                    derive_cu_qps(&fw_s, state, rec_pic, &mut cand);
                    pred_luma_with_ref(
                        &luma_ref,
                        cand.luma_mode,
                        mipf,
                        &mut scratch.pred_y[..area_y],
                        w,
                    );
                    sub_block(
                        orig_y,
                        fw_s.orig_pic.stride_y,
                        &scratch.pred_y[..area_y],
                        w,
                        &mut scratch.res_in[..area_y],
                        w,
                        w,
                        h,
                    );
                    let want_dst7 = ist_elig && cand.ist_tu_flag != 0;
                    let tr_type = if want_dst7 {
                        TrType::Dst7
                    } else {
                        TrType::Dct2
                    };
                    let parity = if want_dst7 {
                        ParityReq::IstDst7
                    } else if ist_elig {
                        ParityReq::IstDct2
                    } else {
                        ParityReq::Any
                    };
                    let nnz_tmp = tq_block_parity(
                        &scratch.res_in[..area_y],
                        w,
                        &mut scratch.coeff_y[..area_y],
                        &mut scratch.res_rec[..area_y],
                        w,
                        &mut scratch.fwd_coeff,
                        &mut scratch.dq_coeff,
                        w,
                        h,
                        cand.qp_y,
                        sqh.bit_depth,
                        true,
                        tr_type,
                        tr_type,
                        parity,
                        if fw_s.rdoq_enable {
                            Some((ae_rdo, calc_lambda_sse(cand.qp_y, fw_s.ph.pic_type), true))
                        } else {
                            None
                        },
                        &fw_s.ph.wq,
                        fw_s.psy_rdoq,
                    );
                    if nnz_tmp > 0 {
                        recon_block(
                            &scratch.pred_y[..area_y],
                            w,
                            &scratch.res_rec[..area_y],
                            w,
                            &mut scratch.rec_y[..area_y],
                            w,
                            w,
                            h,
                            sqh.bit_depth,
                        );
                    } else {
                        scratch.rec_y[..area_y].copy_from_slice(&scratch.pred_y[..area_y]);
                    }
                    write_y_block(rec_pic, x, y, w, h, &scratch.rec_y[..area_y], w);
                    precomp_nnz_y = Some(nnz_tmp);
                }
                cand.chroma_mode = select_chroma_intra_mode(
                    &fw_s,
                    ae_rdo,
                    scratch,
                    rec_pic,
                    x,
                    y,
                    w,
                    h,
                    cand.luma_mode,
                    Some(&luma_ref),
                );
            }

            let b0 = ae_rdo.bits_q8();
            let dist = encode_and_commit_cu_ext(
                &fw_s,
                ae_rdo,
                state,
                scratch,
                rec_pic,
                &cand,
                isc_pool,
                precomp_nnz_y.map(|nnz_y| PrecomputedIntraLuma {
                    nnz_y,
                    luma_ref: &luma_ref,
                }),
                None,
            );
            let dbits = ae_rdo.bits_q8() - b0;
            let bits = dbits as f64 * (1.0 / 256.0);
            let cost =
                calc_cu_rd_dist(&fw_s, rec_pic, x, y, w, h, tree_comp, dist) + fw_s.lambda_sse * bits;

            if track_local_top2 {
                local_top2.push(cand, cost);
            }
            if let Some(et) = ext_top2.as_deref_mut() {
                et.push(cand, cost);
            }
            if cost < best_cost {
                best_cost = cost;
                best_cu = cand;
                best_is_last = true;
                best_dist = dist;
                best_bits_q8 = dbits;
            } else {
                best_is_last = false;
            }
        }
    }

    /* P1 Deferred Chroma Mode (incl. TSCPM) refinement ONCE on the winning luma mode */
    if defer_chroma && best_cost < 1e29 {
        let mut precomp_nnz_y: Option<usize> = None;
        let best_cm = if best_is_last {
            select_chroma_intra_mode(
                &fw_s,
                ae_rdo,
                scratch,
                rec_pic,
                x,
                y,
                w,
                h,
                best_cu.luma_mode,
                Some(&luma_ref),
            )
        } else {
            ae_rdo.rdo_restore(&rdo_mark);
            *state = state_saved.clone();
            clear_scu_region(rec_pic, x, y, w, h);
            if sqh.tscpm_enable_flag != 0 {
                let mut tmp_c = best_cu;
                derive_cu_qps(&fw_s, state, rec_pic, &mut tmp_c);
                pred_luma_with_ref(
                    &luma_ref,
                    tmp_c.luma_mode,
                    mipf,
                    &mut scratch.pred_y[..area_y],
                    w,
                );
                sub_block(
                    orig_y,
                    fw_s.orig_pic.stride_y,
                    &scratch.pred_y[..area_y],
                    w,
                    &mut scratch.res_in[..area_y],
                    w,
                    w,
                    h,
                );
                let want_dst7 = ist_elig && tmp_c.ist_tu_flag != 0;
                let tr_type = if want_dst7 {
                    TrType::Dst7
                } else {
                    TrType::Dct2
                };
                let parity = if want_dst7 {
                    ParityReq::IstDst7
                } else if ist_elig {
                    ParityReq::IstDct2
                } else {
                    ParityReq::Any
                };
                let nnz_tmp = tq_block_parity(
                    &scratch.res_in[..area_y],
                    w,
                    &mut scratch.coeff_y[..area_y],
                    &mut scratch.res_rec[..area_y],
                    w,
                    &mut scratch.fwd_coeff,
                    &mut scratch.dq_coeff,
                    w,
                    h,
                    tmp_c.qp_y,
                    sqh.bit_depth,
                    true,
                    tr_type,
                    tr_type,
                    parity,
                    if fw_s.rdoq_enable {
                        Some((ae_rdo, calc_lambda_sse(tmp_c.qp_y, fw_s.ph.pic_type), true))
                    } else {
                        None
                    },
                    &fw_s.ph.wq,
                    fw_s.psy_rdoq,
                );
                if nnz_tmp > 0 {
                    recon_block(
                        &scratch.pred_y[..area_y],
                        w,
                        &scratch.res_rec[..area_y],
                        w,
                        &mut scratch.rec_y[..area_y],
                        w,
                        w,
                        h,
                        sqh.bit_depth,
                    );
                } else {
                    scratch.rec_y[..area_y].copy_from_slice(&scratch.pred_y[..area_y]);
                }
                write_y_block(rec_pic, x, y, w, h, &scratch.rec_y[..area_y], w);
                precomp_nnz_y = Some(nnz_tmp);
            }
            select_chroma_intra_mode(
                &fw_s,
                ae_rdo,
                scratch,
                rec_pic,
                x,
                y,
                w,
                h,
                best_cu.luma_mode,
                Some(&luma_ref),
            )
        };

        if best_cm != CHROMA_DM {
            if best_is_last {
                ae_rdo.rdo_restore(&rdo_mark);
                *state = state_saved.clone();
                clear_scu_region(rec_pic, x, y, w, h);
            }
            let mut cand = best_cu;
            cand.chroma_mode = best_cm;
            let b0 = ae_rdo.bits_q8();
            let dist = encode_and_commit_cu_ext(
                &fw_s,
                ae_rdo,
                state,
                scratch,
                rec_pic,
                &cand,
                isc_pool,
                precomp_nnz_y.map(|nnz_y| PrecomputedIntraLuma {
                    nnz_y,
                    luma_ref: &luma_ref,
                }),
                None,
            );
            let dbits = ae_rdo.bits_q8() - b0;
            let cost = calc_cu_rd_dist(&fw_s, rec_pic, x, y, w, h, tree_comp, dist)
                + fw_s.lambda_sse * (dbits as f64 * (1.0 / 256.0));
            if track_local_top2 {
                local_top2.push(cand, cost);
            }
            if let Some(et) = ext_top2.as_deref_mut() {
                et.push(cand, cost);
            }
            if cost < best_cost {
                best_cost = cost;
                best_cu = cand;
                best_dist = dist;
                best_bits_q8 = dbits;
                best_is_last = true;
            } else {
                best_is_last = false;
            }
        }
    }

    /* Stage 2b: Intra Block Copy (IBC) RDO when enabled & CU <= 64x64 */
    if fw_s.ph.picture_ibc_enable_flag != 0
        && w <= 64
        && h <= 64
        && matches!(cons_pred, ConsPred::None | ConsPred::Intra)
    {
        /* Restore pre-CU baseline so current CU SCUs are uncoded during IBC search */
        ae_rdo.rdo_restore(&rdo_mark);
        *state = state_saved.clone();
        clear_scu_region(rec_pic, x, y, w, h);
        best_is_last = false;

        let (n_ibc, ibc_cands) = ibc_search_cu(
            sqh,
            fw_s.pht,
            fw_s.orig_pic,
            rec_pic,
            &state_saved.intra_hmvp,
            fw_s.ph.pic_type,
            x,
            y,
            w,
            h,
            fw_s.patch_id,
            fw_s.lambda_sad,
            fw_s.params.ibc_search_range,
            fw_s.params.ibc_rdo_top_k,
        );

        for (ii, ic) in ibc_cands[..n_ibc].iter().enumerate() {
            if ii > 0 {
                ae_rdo.rdo_restore(&rdo_mark);
                *state = state_saved.clone();
                clear_scu_region(rec_pic, x, y, w, h);
            }

            let mut cand = CuInfo::default();
            cand.x = x;
            cand.y = y;
            cand.w = w;
            cand.h = h;
            cand.depth = depth;
            cand.tree_comp = tree_comp;
            cand.cons_pred = cons_pred;
            cand.pred_mode = PredMode::Ibc;
            cand.bv = ic.bv;
            cand.cbvp_idx = ic.cbvp_idx;
            cand.abvr_idx = ic.abvr_idx;
            cand.qp_delta = cu_qp_delta;

            let b0 = ae_rdo.bits_q8();
            let dist = encode_and_commit_cu(&fw_s, ae_rdo, state, scratch, rec_pic, &cand, isc_pool);
            let dbits = ae_rdo.bits_q8() - b0;
            let bits = dbits as f64 * (1.0 / 256.0);
            let cost =
                calc_cu_rd_dist(&fw_s, rec_pic, x, y, w, h, tree_comp, dist) + fw_s.lambda_sse * bits;

            if track_local_top2 {
                local_top2.push(cand, cost);
            }
            if let Some(et) = ext_top2.as_deref_mut() {
                et.push(cand, cost);
            }
            if cost < best_cost {
                best_cost = cost;
                best_cu = cand;
                best_is_last = true;
                best_dist = dist;
                best_bits_q8 = dbits;
            } else {
                best_is_last = false;
            }
        }
    }

    /* Stage 2c: Intra String Copy (ISC) Ordinary String RDO when enabled & CU <= 32x32 */
    let isc_entry_len = isc_pool.len();
    let mut best_isc: Option<(CuInfo, f64, u64, u32)> = None;
    let bd_shift_2 = 2 * (sqh.bit_depth - 8).max(0);
    let isc_skip_near_lossless =
        fw_s.params.isc_rdo_level <= 1 && best_dist <= (((area_y as u64) >> 2) << bd_shift_2);
    if fw_s.ph.picture_isc_os_enable_flag != 0
        && w <= 32
        && h <= 32
        && matches!(cons_pred, ConsPred::None | ConsPred::Intra)
        && !isc_skip_near_lossless
    {
        /* Restore pre-CU baseline so current CU SCUs are uncoded during ISC search */
        ae_rdo.rdo_restore(&rdo_mark);
        *state = state_saved.clone();
        clear_scu_region(rec_pic, x, y, w, h);
        best_is_last = false;

        let has_chroma = tree_comp == TreeComp::LumaChroma;
        let cw = w >> 1;
        let ch = h >> 1;
        let area_c = cw * ch;
        let isc_budget = if fw_s.params.isc_rdo_level <= 1 {
            best_cost * 1.02
        } else {
            best_cost * 1.15
        };
        let isc_opt = isc_os_search_cu_into(
            fw_s.orig_pic,
            rec_pic,
            sqh,
            fw_s.pht,
            &state_saved.intra_hmvp,
            &mut scratch.isc_search,
            x,
            y,
            w,
            h,
            has_chroma,
            fw_s.patch_id,
            fw_s.lambda_sse,
            isc_budget,
            isc_pool,
            &mut scratch.pred_y[..area_y],
            w,
            if has_chroma {
                Some((&mut scratch.pred_u[..area_c], cw))
            } else {
                None
            },
            if has_chroma {
                Some((&mut scratch.pred_v[..area_c], cw))
            } else {
                None
            },
        );
        if let Some(stats) = isc_opt {
            let mut cand = CuInfo::default();
            cand.x = x;
            cand.y = y;
            cand.w = w;
            cand.h = h;
            cand.depth = depth;
            cand.tree_comp = tree_comp;
            cand.cons_pred = cons_pred;
            cand.pred_mode = PredMode::Isc;
            cand.isc_subtype_flag = 0;
            cand.isc_parts_start = stats.parts_start;
            cand.isc_parts_len = stats.parts_len;
            cand.qp_delta = cu_qp_delta;

            let b0 = ae_rdo.bits_q8();
            let dist = encode_and_commit_cu(&fw_s, ae_rdo, state, scratch, rec_pic, &cand, isc_pool);
            let dbits = ae_rdo.bits_q8() - b0;
            let bits = dbits as f64 * (1.0 / 256.0);
            let cost =
                calc_cu_rd_dist(&fw_s, rec_pic, x, y, w, h, tree_comp, dist) + fw_s.lambda_sse * bits;

            if cost < best_cost {
                best_cost = cost;
                best_cu = cand;
                best_is_last = true;
                best_dist = dist;
                best_bits_q8 = dbits;
                best_isc = Some((cand, cost, dist, dbits));
            } else if track_local_top2 {
                // Keep ISC in case Top2 RDOQ refinement is worse? No: RDOQ only improves Intra/IBC cost!
                isc_pool.truncate(stats.parts_start as usize);
                best_is_last = false;
            } else {
                isc_pool.truncate(stats.parts_start as usize);
                best_is_last = false;
            }
        }
    }

    /* Stage 2d: Intra String Copy (ISC) EVS/UBVS RDO when enabled & CU <= 32x32 */
    if fw_s.ph.picture_isc_evs_ubvs_enable_flag != 0
        && w <= 32
        && h <= 32
        && matches!(cons_pred, ConsPred::None | ConsPred::Intra)
        && matches!(tree_comp, TreeComp::Luma | TreeComp::LumaChroma)
    {
        /* Restore pre-CU baseline so current CU SCUs are uncoded during EVS/UBVS search */
        ae_rdo.rdo_restore(&rdo_mark);
        *state = state_saved.clone();
        clear_scu_region(rec_pic, x, y, w, h);
        best_is_last = false;

        let evs_opt = isc_evs_ubvs_search_cu(
            fw_s.orig_pic,
            rec_pic,
            &state_saved.isc_evs_row,
            x,
            y,
            w,
            h,
            tree_comp,
            sqh.bit_depth,
            sqh.lcu_size,
            fw_s.pht.lcu_x * sqh.lcu_size,
            fw_s.pht.lcu_y * sqh.lcu_size,
        );
        if let Some(evs) = evs_opt {
            let evs_idx = scratch.evs_pool.len();
            scratch.evs_pool.push(evs);

            let mut cand = CuInfo::default();
            cand.x = x;
            cand.y = y;
            cand.w = w;
            cand.h = h;
            cand.depth = depth;
            cand.tree_comp = tree_comp;
            cand.cons_pred = cons_pred;
            cand.pred_mode = PredMode::Isc;
            cand.isc_subtype_flag = 1;
            cand.isc_parts_start = evs_idx as u32;
            cand.isc_parts_len = 1;
            cand.qp_delta = cu_qp_delta;

            let b0 = ae_rdo.bits_q8();
            let dist = encode_and_commit_cu(&fw_s, ae_rdo, state, scratch, rec_pic, &cand, isc_pool);
            let dbits = ae_rdo.bits_q8() - b0;
            let bits = dbits as f64 * (1.0 / 256.0);
            let cost =
                calc_cu_rd_dist(&fw_s, rec_pic, x, y, w, h, tree_comp, dist) + fw_s.lambda_sse * bits;

            if cost < best_cost {
                best_cost = cost;
                best_cu = cand;
                best_is_last = true;
                best_dist = dist;
                best_bits_q8 = dbits;
                best_isc = Some((cand, cost, dist, dbits));
            } else {
                best_is_last = false;
            }
        }
    }

    /* P1 Two-Stage RDOQ Refinement Pass for direct Intra/IBC calls */
    if two_stage_rdoq {
        if fw.rdoq_mode == RdoqMode::WinnerOnly {
            if best_cu.pred_mode != PredMode::Isc {
                ae_rdo.rdo_restore(&rdo_mark);
                *state = state_saved.clone();
                clear_scu_region(rec_pic, x, y, w, h);
                let b0 = ae_rdo.bits_q8();
                let dist = encode_and_commit_cu(fw, ae_rdo, state, scratch, rec_pic, &best_cu, isc_pool);
                let dbits = ae_rdo.bits_q8() - b0;
                let cost = calc_cu_rd_dist(fw, rec_pic, x, y, w, h, tree_comp, dist)
                    + fw.lambda_sse * (dbits as f64 * (1.0 / 256.0));
                best_cost = cost;
                best_dist = dist;
                best_bits_q8 = dbits;
                best_is_last = true;
            }
        } else if fw.rdoq_mode == RdoqMode::Top2 && local_top2.cnt > 0 {
            if let Some((ic, ico, idi, ib)) = best_isc {
                best_cu = ic;
                best_cost = ico;
                best_dist = idi;
                best_bits_q8 = ib;
                best_is_last = false;
            } else {
                best_cost = 1e30_f64;
                best_is_last = false;
            }
            for i in 0..local_top2.cnt {
                let cand = local_top2.cands[i].0;
                ae_rdo.rdo_restore(&rdo_mark);
                *state = state_saved.clone();
                clear_scu_region(rec_pic, x, y, w, h);
                let b0 = ae_rdo.bits_q8();
                let dist = encode_and_commit_cu(fw, ae_rdo, state, scratch, rec_pic, &cand, isc_pool);
                let dbits = ae_rdo.bits_q8() - b0;
                let cost = calc_cu_rd_dist(fw, rec_pic, x, y, w, h, tree_comp, dist)
                    + fw.lambda_sse * (dbits as f64 * (1.0 / 256.0));
                if cost < best_cost {
                    best_cost = cost;
                    best_cu = cand;
                    best_dist = dist;
                    best_bits_q8 = dbits;
                    best_is_last = true;
                } else {
                    best_is_last = false;
                }
            }
            if best_cu.pred_mode != PredMode::Isc {
                isc_pool.truncate(isc_entry_len);
            }
        }
    }

    if !best_is_last {
        /* Restore state to pre-CU baseline; caller will commit winning CU */
        ae_rdo.rdo_rollback(rdo_mark);
        *state = state_saved;
        clear_scu_region(rec_pic, x, y, w, h);
    } else {
        ae_rdo.rdo_commit(rdo_mark);
    }

    (best_cu, best_cost, best_dist, best_bits_q8, best_is_last)
}

#[inline]
fn cand_respects_pir(x: usize, w: usize, cand: &MotionCand, max_ref_x: Option<i32>) -> bool {
    if max_ref_x.is_none() {
        return true;
    }
    if cand.is_sbtmvp {
        let hw = w >> 1;
        for sb in 0..4 {
            let sx = x + if (sb & 1) != 0 { hw } else { 0 };
            if cand.sub_ref_idx[sb][0] >= 0
                && !mv_respects_max_ref_x(sx, hw, cand.sub_mv[sb][0], max_ref_x)
            {
                return false;
            }
            if cand.sub_ref_idx[sb][1] >= 0
                && !mv_respects_max_ref_x(sx, hw, cand.sub_mv[sb][1], max_ref_x)
            {
                return false;
            }
        }
        return true;
    }
    if cand.ref_idx[0] >= 0 && !mv_respects_max_ref_x(x, w, cand.mv[0], max_ref_x) {
        return false;
    }
    if cand.ref_idx[1] >= 0 && !mv_respects_max_ref_x(x, w, cand.mv[1], max_ref_x) {
        return false;
    }
    true
}

#[inline]
fn awp_motion_respects_pir(x: usize, w: usize, m: &AwpMotion, max_ref_x: Option<i32>) -> bool {
    if max_ref_x.is_none() {
        return true;
    }
    let mv = if m.dir == InterDir::L1 { m.mv[1] } else { m.mv[0] };
    mv_respects_max_ref_x(x, w, mv, max_ref_x)
}

#[inline]
fn affine_subblocks_respect_pir(
    x: usize,
    w: usize,
    h: usize,
    sub_size: usize,
    mvs: &[[i32; 2]],
    max_ref_x: Option<i32>,
) -> bool {
    let Some(max_x) = max_ref_x else {
        return true;
    };
    let sb_cols = w / sub_size;
    let sb_rows = h / sub_size;
    for sy in 0..sb_rows {
        for sx in 0..sb_cols {
            let mx16 = mvs[sy * sb_cols + sx][0];
            let mx_pel = (mx16 + 15) >> 4;
            if (x + sx * sub_size + sub_size) as i32 + mx_pel + 4 > max_x {
                return false;
            }
        }
    }
    true
}

#[inline]
fn est_mvd_bits_i32(v: i32) -> f64 {
    let a = v.unsigned_abs();
    if a == 0 {
        1.0
    } else {
        let bits = 32 - (a + 1).leading_zeros();
        (2 * bits) as f64
    }
}

/// Fast 4-parameter Affine Inter AMVP uni-directional CPMV search (L0 or L1).
/// Returns `Some((best_cpmv, best_screen_cost))` strictly satisfying `check_affine_memory_access`
/// and PIR `max_ref_x`.
#[allow(clippy::too_many_arguments)]
fn search_affine_inter_uni(
    fw: &FrameWork<'_>,
    rec_pic: &Avs3Pic,
    scratch: &mut EncScratch,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    list: usize,
    ref_idx: i8,
    seed_mv_qpel: Mv,
    extra_seed: Option<[[i32; 2]; 2]>,
    affine_amvr_idx: u8,
) -> Option<([[i32; 2]; 2], f64)> {
    let mvp = derive_affine_mvp(
        rec_pic,
        fw.dpb,
        x,
        y,
        w,
        h,
        list,
        ref_idx,
        fw.patch_id,
        affine_amvr_idx,
    );
    let mvr = affine_amvr_shift(affine_amvr_idx);
    let step = 1i32 << mvr;
    let sub_size = if fw.ph.affine_subblock_size_flag != 0 {
        8usize
    } else {
        4usize
    };
    let n_sb = (w / sub_size) * (h / sub_size);
    let area = w * h;
    let o_base = fw.orig_pic.y_origin + y * fw.orig_pic.stride_y + x;
    let o_stride = fw.orig_pic.stride_y;
    let dir = if list == 0 {
        InterDir::L0
    } else {
        InterDir::L1
    };
    let refs = if list == 0 {
        [ref_idx, -1]
    } else {
        [-1, ref_idx]
    };

    let eval_cp = |raw_cp: [[i32; 2]; 2], scratch: &mut EncScratch| -> Option<([[i32; 2]; 2], f64)> {
        let mut snapped = [[0i32; 2]; 2];
        let mut mvd_bits = 0.0_f64;
        for cp in 0..2 {
            for axis in 0..2 {
                let dq = rounding_shift(raw_cp[cp][axis] - mvp[cp][axis], mvr);
                snapped[cp][axis] = clip3(-131072, 131071, mvp[cp][axis] + (dq << mvr));
                mvd_bits += est_mvd_bits_i32(dq);
            }
        }
        let cp3 = [snapped[0], snapped[1], [0, 0]];
        if !check_affine_memory_access(w, h, 2, &cp3) {
            return None;
        }
        let sb_buf = if list == 0 {
            &mut scratch.affine_mv_l0[..n_sb]
        } else {
            &mut scratch.affine_mv_l1[..n_sb]
        };
        derive_affine_subblock_mvs(w, h, sub_size, 2, &cp3, sb_buf);
        if !affine_subblocks_respect_pir(x, w, h, sub_size, sb_buf, fw.pir_max_ref_x) {
            return None;
        }
        mc_affine_block(
            fw.dpb,
            x,
            y,
            w,
            h,
            dir,
            refs,
            sub_size,
            &scratch.affine_mv_l0[..n_sb],
            &scratch.affine_mv_l1[..n_sb],
            fw.sqh.bit_depth,
            Some((&mut scratch.pred_y[..area], w)),
            None,
            None,
            &mut scratch.me,
        );
        let dist = sad_u16(
            &fw.orig_pic.y_buf[o_base..],
            o_stride,
            &scratch.pred_y[..area],
            w,
            w,
            h,
        ) as f64;
        Some((snapped, dist + fw.lambda_sad * mvd_bits))
    };

    let seed16 = [(seed_mv_qpel.x as i32) << 2, (seed_mv_qpel.y as i32) << 2];
    let mut best_cp = [[0i32; 2]; 2];
    let mut best_cost = 1e30_f64;
    let mut found = false;

    let seeds: [Option<[[i32; 2]; 2]>; 3] = [Some([seed16, seed16]), Some(mvp), extra_seed];
    for s in seeds.into_iter().flatten() {
        if let Some((cp, c)) = eval_cp(s, scratch) {
            if c < best_cost {
                best_cost = c;
                best_cp = cp;
                found = true;
            }
        }
    }
    if !found {
        return None;
    }

    /* Fast multi-scale coordinate descent on cp1 (discovers rotation/zoom/shear) and cp0 */
    let fast_descent = fw.params.affine_search_level <= 1;
    let scales: &[i32] = if fast_descent || mvr >= 4 {
        &[2 * step, step]
    } else {
        &[4 * step, 2 * step, step]
    };
    const OFFSETS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

    for &d in scales {
        let mut improved = false;
        /* Refine CP1 first (gradient/rotation/scale relative to CP0) */
        let base_cp = best_cp;
        for &(ox, oy) in &OFFSETS {
            let mut trial = base_cp;
            trial[1][0] += ox * d;
            trial[1][1] += oy * d;
            if let Some((cp, c)) = eval_cp(trial, scratch) {
                if c < best_cost {
                    best_cost = c;
                    best_cp = cp;
                    improved = true;
                }
            }
        }
        /* Refine CP0 jointly */
        let base_cp0 = best_cp;
        for &(ox, oy) in &OFFSETS {
            let mut trial = base_cp0;
            trial[0][0] += ox * d;
            trial[0][1] += oy * d;
            if let Some((cp, c)) = eval_cp(trial, scratch) {
                if c < best_cost {
                    best_cost = c;
                    best_cp = cp;
                    improved = true;
                }
            }
        }
        if fast_descent && !improved {
            break;
        }
    }

    Some((best_cp, best_cost))
}

#[inline]
fn est_mvd_bits_fast(mvd: Mv) -> f64 {
    let comp = |v: i16| -> f64 {
        let a = (v as i32).unsigned_abs();
        if a == 0 {
            1.0
        } else {
            let bits = 32 - (a + 1).leading_zeros();
            (2 * bits) as f64
        }
    };
    comp(mvd.x) + comp(mvd.y)
}

#[inline]
fn amvr_mode_list(max_modes: usize) -> &'static [u8] {
    if max_modes <= 2 {
        &[0, 2]
    } else if max_modes <= 3 {
        &[0, 2, 4]
    } else {
        &[0, 1, 2, 3, 4]
    }
}

/// Fast luma-only screening of preset AMVR resolutions for an Inter candidate (`L0`, `L1`, or `Bi`).
/// Returns `(count, [(amvr_idx, mv0, mv1); 2])` sorted best-first for full RDO.
#[allow(clippy::too_many_arguments)]
fn screen_amvr_cands(
    fw: &FrameWork<'_>,
    rec_pic: &Avs3Pic,
    scratch: &mut EncScratch,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    dir: InterDir,
    ref_idx: [i8; 2],
    base_mv: [Mv; 2],
) -> (usize, [(u8, [Mv; 2]); 2]) {
    if fw.sqh.amvr_enable_flag == 0 {
        return (1, [(0, base_mv), (0, base_mv)]);
    }

    let modes = amvr_mode_list(fw.params.amvr_max_modes);
    let rdo_k = if fw.params.amvr_max_modes >= 5 { 2usize } else { 1usize };
    let area = w * h;
    let o_base = fw.orig_pic.y_origin + y * fw.orig_pic.stride_y + x;
    let o_stride = fw.orig_pic.stride_y;

    let mut top = [(0u8, base_mv); 2];
    let mut top_cost = [1e30_f64; 2];
    let mut top_cnt = 0usize;

    for &amvr in modes {
        let mut mv = [Mv::ZERO; 2];
        let mut mvd_bits = (amvr as f64) + if amvr < 4 { 1.0 } else { 0.0 };

        let mut valid = true;
        if dir == InterDir::L0 || dir == InterDir::Bi {
            let mvp0 = derive_mvp_with_amvr(
                rec_pic,
                fw.dpb,
                x,
                y,
                w,
                h,
                0,
                ref_idx[0],
                fw.patch_id,
                amvr,
            );
            let qx = clip3(-32768, 32767, rounding_shift(base_mv[0].x as i32 - mvp0.x as i32, amvr));
            let qy = clip3(-32768, 32767, rounding_shift(base_mv[0].y as i32 - mvp0.y as i32, amvr));
            let mut best_l0 = Mv::new(
                clip3(-32768, 32767, mvp0.x as i32 + (qx << amvr)) as i16,
                clip3(-32768, 32767, mvp0.y as i32 + (qy << amvr)) as i16,
            );
            let mut best_qx = qx;
            let best_qy = qy;
            if !mv_respects_max_ref_x(x, w, best_l0, fw.pir_max_ref_x) {
                /* Try stepping 1 grid unit left if PIR rejected right-rounded MV */
                let qx_l = qx - 1;
                let alt = Mv::new(
                    clip3(-32768, 32767, mvp0.x as i32 + (qx_l << amvr)) as i16,
                    best_l0.y,
                );
                if mv_respects_max_ref_x(x, w, alt, fw.pir_max_ref_x) {
                    best_l0 = alt;
                    best_qx = qx_l;
                } else {
                    valid = false;
                }
            }
            mv[0] = best_l0;
            mvd_bits += est_mvd_bits_fast(Mv::new(best_qx as i16, best_qy as i16));
        }

        if valid && (dir == InterDir::L1 || dir == InterDir::Bi) {
            let mvp1 = derive_mvp_with_amvr(
                rec_pic,
                fw.dpb,
                x,
                y,
                w,
                h,
                1,
                ref_idx[1],
                fw.patch_id,
                amvr,
            );
            let qx = clip3(-32768, 32767, rounding_shift(base_mv[1].x as i32 - mvp1.x as i32, amvr));
            let qy = clip3(-32768, 32767, rounding_shift(base_mv[1].y as i32 - mvp1.y as i32, amvr));
            let mut best_l1 = Mv::new(
                clip3(-32768, 32767, mvp1.x as i32 + (qx << amvr)) as i16,
                clip3(-32768, 32767, mvp1.y as i32 + (qy << amvr)) as i16,
            );
            let mut best_qx = qx;
            let best_qy = qy;
            if !mv_respects_max_ref_x(x, w, best_l1, fw.pir_max_ref_x) {
                let qx_l = qx - 1;
                let alt = Mv::new(
                    clip3(-32768, 32767, mvp1.x as i32 + (qx_l << amvr)) as i16,
                    best_l1.y,
                );
                if mv_respects_max_ref_x(x, w, alt, fw.pir_max_ref_x) {
                    best_l1 = alt;
                    best_qx = qx_l;
                } else {
                    valid = false;
                }
            }
            mv[1] = best_l1;
            mvd_bits += est_mvd_bits_fast(Mv::new(best_qx as i16, best_qy as i16));
        }

        if !valid {
            continue;
        }

        let mut tmp_cu = CuInfo::default();
        tmp_cu.x = x;
        tmp_cu.y = y;
        tmp_cu.w = w;
        tmp_cu.h = h;
        tmp_cu.tree_comp = TreeComp::Luma;
        tmp_cu.inter_dir = dir;
        tmp_cu.ref_idx = ref_idx;
        tmp_cu.mv = mv;

        inter_pred_cu_scratch(
            fw.dpb,
            &tmp_cu,
            fw.sqh.bit_depth,
            Some((&mut scratch.pred_y[..area], w)),
            None,
            None,
            &mut scratch.me,
        );
        let dist = sad_u16(
            &fw.orig_pic.y_buf[o_base..],
            o_stride,
            &scratch.pred_y[..area],
            w,
            w,
            h,
        ) as f64;
        let cost = dist + fw.lambda_sad * mvd_bits;

        if top_cnt < rdo_k || cost < top_cost[top_cnt - 1] {
            let pos = if top_cnt < rdo_k {
                let p = top_cnt;
                top_cnt += 1;
                p
            } else {
                rdo_k - 1
            };
            top[pos] = (amvr, mv);
            top_cost[pos] = cost;
            if pos == 1 && top_cost[1] < top_cost[0] {
                top.swap(0, 1);
                top_cost.swap(0, 1);
            }
        }
    }

    if top_cnt == 0 {
        (1, [(0, base_mv), (0, base_mv)])
    } else {
        if top_cnt == 2 && fw.params.tree_prune_level >= 2 && top_cost[1] >= top_cost[0] * 1.035 {
            top_cnt = 1;
        }
        (top_cnt, top)
    }
}

/// Fast luma-only screening of EMVR (`extend_mvr_flag = 1`) candidates for an Inter direction
/// (`L0`, `L1`, or `Bi`). For each `amvr_idx in 0..max_modes`, evaluates both:
///   (a) the HMVP zero-MVD seed (`mv = emvr_mvp`, `mvd = 0`), and
///   (b) `base_mv` snapped to the `1 << amvr_idx` grid around `emvr_mvp` (with PIR guard).
/// Returns `(count, [(amvr_idx, mv_pair); 2])` sorted best-first for full RDO.
#[allow(clippy::too_many_arguments)]
fn screen_emvr_cands(
    fw: &FrameWork<'_>,
    hmvp: &HmvpTable,
    scratch: &mut EncScratch,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    dir: InterDir,
    ref_idx: [i8; 2],
    base_mv: [Mv; 2],
) -> (usize, [(u8, [Mv; 2]); 2]) {
    if fw.sqh.emvr_enable_flag == 0 || fw.sqh.amvr_enable_flag == 0 || hmvp.cnt == 0 {
        return (0, [(0, base_mv); 2]);
    }

    let max_modes = fw.params.amvr_max_modes.clamp(1, 5);
    let rdo_k = if fw.params.amvr_max_modes >= 5 { 2usize } else { 1usize };
    let area = w * h;
    let o_base = fw.orig_pic.y_origin + y * fw.orig_pic.stride_y + x;
    let o_stride = fw.orig_pic.stride_y;

    let mut top = [(0u8, base_mv); 2];
    let mut top_cost = [1e30_f64; 2];
    let mut top_cnt = 0usize;

    {
        let mut consider = |amvr: u8, mv: [Mv; 2], mvd_bits: f64, scratch: &mut EncScratch| {
            for i in 0..top_cnt {
                if top[i].0 == amvr && top[i].1 == mv {
                    return;
                }
            }
            let mut tmp_cu = CuInfo::default();
            tmp_cu.x = x;
            tmp_cu.y = y;
            tmp_cu.w = w;
            tmp_cu.h = h;
            tmp_cu.tree_comp = TreeComp::Luma;
            tmp_cu.inter_dir = dir;
            tmp_cu.ref_idx = ref_idx;
            tmp_cu.mv = mv;

            inter_pred_cu_scratch(
                fw.dpb,
                &tmp_cu,
                fw.sqh.bit_depth,
                Some((&mut scratch.pred_y[..area], w)),
                None,
                None,
                &mut scratch.me,
            );
            let dist = sad_u16(
                &fw.orig_pic.y_buf[o_base..],
                o_stride,
                &scratch.pred_y[..area],
                w,
                w,
                h,
            ) as f64;
            let cost = dist + fw.lambda_sad * mvd_bits;

            if top_cnt < rdo_k || cost < top_cost[top_cnt - 1] {
                let pos = if top_cnt < rdo_k {
                    let p = top_cnt;
                    top_cnt += 1;
                    p
                } else {
                    rdo_k - 1
                };
                top[pos] = (amvr, mv);
                top_cost[pos] = cost;
                if pos == 1 && top_cost[1] < top_cost[0] {
                    top.swap(0, 1);
                    top_cost.swap(0, 1);
                }
            }
        };

        for amvr_u in 0..max_modes {
            let amvr = amvr_u as u8;
            let emvr_mvp = derive_emvr_mvp(fw.ph, fw.dpb, hmvp, dir, ref_idx, amvr);
            let amvr_pen = (amvr as f64) + if amvr < 4 { 1.0 } else { 0.0 };

            /* (a) HMVP zero-MVD seed (`mv = emvr_mvp`, `mvd = 0`) */
            let seed_ok = (dir == InterDir::L1
                || mv_respects_max_ref_x(x, w, emvr_mvp[0], fw.pir_max_ref_x))
                && (dir == InterDir::L0
                    || mv_respects_max_ref_x(x, w, emvr_mvp[1], fw.pir_max_ref_x));
            if seed_ok {
                let seed_mv = [
                    if dir == InterDir::L1 { Mv::ZERO } else { emvr_mvp[0] },
                    if dir == InterDir::L0 { Mv::ZERO } else { emvr_mvp[1] },
                ];
                let seed_mvd_bits = amvr_pen + if dir == InterDir::Bi { 4.0 } else { 2.0 };
                consider(amvr, seed_mv, seed_mvd_bits, scratch);
            }

            /* (b) Existing best MV snapped onto the `1 << amvr` grid around `emvr_mvp` */
            let mut snap_mv = [Mv::ZERO; 2];
            let mut snap_bits = amvr_pen;
            let mut snap_ok = true;

            if dir == InterDir::L0 || dir == InterDir::Bi {
                let qx = clip3(
                    -32768,
                    32767,
                    rounding_shift(base_mv[0].x as i32 - emvr_mvp[0].x as i32, amvr),
                );
                let qy = clip3(
                    -32768,
                    32767,
                    rounding_shift(base_mv[0].y as i32 - emvr_mvp[0].y as i32, amvr),
                );
                let mut best_l0 = Mv::new(
                    clip3(-32768, 32767, emvr_mvp[0].x as i32 + (qx << amvr)) as i16,
                    clip3(-32768, 32767, emvr_mvp[0].y as i32 + (qy << amvr)) as i16,
                );
                let mut best_qx = qx;
                if !mv_respects_max_ref_x(x, w, best_l0, fw.pir_max_ref_x) {
                    let qx_l = qx - 1;
                    let alt = Mv::new(
                        clip3(-32768, 32767, emvr_mvp[0].x as i32 + (qx_l << amvr)) as i16,
                        best_l0.y,
                    );
                    if mv_respects_max_ref_x(x, w, alt, fw.pir_max_ref_x) {
                        best_l0 = alt;
                        best_qx = qx_l;
                    } else {
                        snap_ok = false;
                    }
                }
                snap_mv[0] = best_l0;
                snap_bits += est_mvd_bits_fast(Mv::new(best_qx as i16, qy as i16));
            }

            if snap_ok && (dir == InterDir::L1 || dir == InterDir::Bi) {
                let qx = clip3(
                    -32768,
                    32767,
                    rounding_shift(base_mv[1].x as i32 - emvr_mvp[1].x as i32, amvr),
                );
                let qy = clip3(
                    -32768,
                    32767,
                    rounding_shift(base_mv[1].y as i32 - emvr_mvp[1].y as i32, amvr),
                );
                let mut best_l1 = Mv::new(
                    clip3(-32768, 32767, emvr_mvp[1].x as i32 + (qx << amvr)) as i16,
                    clip3(-32768, 32767, emvr_mvp[1].y as i32 + (qy << amvr)) as i16,
                );
                let mut best_qx = qx;
                if !mv_respects_max_ref_x(x, w, best_l1, fw.pir_max_ref_x) {
                    let qx_l = qx - 1;
                    let alt = Mv::new(
                        clip3(-32768, 32767, emvr_mvp[1].x as i32 + (qx_l << amvr)) as i16,
                        best_l1.y,
                    );
                    if mv_respects_max_ref_x(x, w, alt, fw.pir_max_ref_x) {
                        best_l1 = alt;
                        best_qx = qx_l;
                    } else {
                        snap_ok = false;
                    }
                }
                snap_mv[1] = best_l1;
                snap_bits += est_mvd_bits_fast(Mv::new(best_qx as i16, qy as i16));
            }

            if snap_ok {
                consider(amvr, snap_mv, snap_bits, scratch);
            }
        }
    }

    if top_cnt == 2 && fw.params.tree_prune_level >= 2 && top_cost[1] >= top_cost[0] * 1.035 {
        top_cnt = 1;
    }
    (top_cnt, top)
}

#[allow(clippy::too_many_arguments)]
fn eval_inter_cand(
    fw: &FrameWork<'_>,
    ae_rdo: &mut MaecEncoder,
    rdo_mark: &MaecUndoMark,
    state: &mut TreeState,
    state_saved: &TreeState,
    scratch: &mut EncScratch,
    rec_pic: &mut Avs3Pic,
    cand: &CuInfo,
) -> (f64, u64) {
    ae_rdo.rdo_restore(rdo_mark);
    *state = state_saved.clone();
    clear_scu_region(rec_pic, cand.x, cand.y, cand.w, cand.h);
    let b0 = ae_rdo.bits_q8();
    let dist = encode_and_commit_cu(fw, ae_rdo, state, scratch, rec_pic, cand, &[]);
    let bits = (ae_rdo.bits_q8() - b0) as f64 * (1.0 / 256.0);
    let rd_d = calc_cu_rd_dist(
        fw,
        rec_pic,
        cand.x,
        cand.y,
        cand.w,
        cand.h,
        cand.tree_comp,
        dist,
    );
    (rd_d + fw.lambda_sse * bits, dist)
}

/// P0-3: Capture the winning residual-capable Inter CU (`best_res_inter`) right after
/// `eval_inter_cand` committed it so Inter-IST and SBT trials can reuse its exact luma
/// prediction, chroma recon/coeffs/SSE, and motion commit metadata with zero re-MC or chroma re-TQ.
#[inline]
fn snapshot_sbt_base(scratch: &mut EncScratch, w: usize, h: usize, has_chroma: bool) {
    let area_y = w * h;
    let cu = scratch.last_cu;
    scratch.sbt_base.cu = cu;
    scratch.sbt_base.awp_commit = scratch.last_awp_commit;
    scratch.sbt_base.affine_commit = scratch.last_affine_commit;
    scratch.sbt_base.sse_uv = scratch.last_sse_uv;
    scratch.sbt_base.pred_y[..area_y].copy_from_slice(&scratch.pred_y[..area_y]);
    if has_chroma {
        let area_c = (w >> 1) * (h >> 1);
        scratch.sbt_base.rec_u[..area_c].copy_from_slice(&scratch.rec_u[..area_c]);
        scratch.sbt_base.rec_v[..area_c].copy_from_slice(&scratch.rec_v[..area_c]);
        if cu.cbf[1] != 0 {
            scratch.sbt_base.coeff_u[..area_c].copy_from_slice(&scratch.coeff_u[..area_c]);
        }
        if cu.cbf[2] != 0 {
            scratch.sbt_base.coeff_v[..area_c].copy_from_slice(&scratch.coeff_v[..area_c]);
        }
    }
    if let Some((_, sub_size)) = scratch.last_affine_commit {
        let n_sb = (w / sub_size) * (h / sub_size);
        if cu.inter_dir != InterDir::L1 {
            scratch.sbt_base.affine_mv_l0[..n_sb].copy_from_slice(&scratch.affine_mv_l0[..n_sb]);
        }
        if cu.inter_dir != InterDir::L0 {
            scratch.sbt_base.affine_mv_l1[..n_sb].copy_from_slice(&scratch.affine_mv_l1[..n_sb]);
        }
    }
}

/// P0-3: Bit-exact luma-TQ-only evaluator for Inter-IST and SBT trials over `scratch.sbt_base`.
/// Assumes `scratch.res_in[..w*h]` was computed once from `orig_y - scratch.sbt_base.pred_y`.
#[allow(clippy::too_many_arguments)]
fn eval_inter_luma_tq_only(
    fw: &FrameWork<'_>,
    ae_rdo: &mut MaecEncoder,
    rdo_mark: &MaecUndoMark,
    state: &mut TreeState,
    state_saved: &TreeState,
    scratch: &mut EncScratch,
    rec_pic: &mut Avs3Pic,
    ist_tu_flag: u8,
    sbt_info: u8,
) -> (f64, u64) {
    let sqh = fw.sqh;
    let bd = sqh.bit_depth;
    let mut cu = scratch.sbt_base.cu;
    cu.ist_tu_flag = ist_tu_flag;
    cu.sbt_info = sbt_info;
    cu.cbf[0] = 0;

    let x = cu.x;
    let y = cu.y;
    let w = cu.w;
    let h = cu.h;
    let cx = x >> 1;
    let cy = y >> 1;
    let cw = w >> 1;
    let ch = h >> 1;
    let area_y = w * h;
    let area_c = cw * ch;
    let has_chroma = cu.tree_comp == TreeComp::LumaChroma;
    let orig_y = &fw.orig_pic.y_buf[fw.orig_pic.y_offset(x as isize, y as isize)..];

    ae_rdo.rdo_restore(rdo_mark);
    *state = state_saved.clone();
    clear_scu_region(rec_pic, x, y, w, h);
    let hbvp_not_empty_before = state.intra_hmvp.hbvp_not_empty;
    let b0 = ae_rdo.bits_q8();

    let mut coeff_y_len = area_y;
    let sbt_req = sqh.sbt_enable_flag != 0
        && sbt_is_enabled(cu.sbt_info)
        && w <= 64
        && h <= 64
        && (w > 4 || h > 4);
    if sbt_req {
        cu.ist_tu_flag = 0;
        let (off_x, off_y, tb_w, tb_h, tr_h, tr_v) = sbt_geometry(w, h, cu.sbt_info);
        let tb_area = tb_w * tb_h;
        let parity = if sbt_pos(cu.sbt_info) != 0 {
            ParityReq::SbtPos1
        } else {
            ParityReq::SbtPos0
        };
        let nnz_y = tq_block_parity(
            &scratch.res_in[off_y * w + off_x..area_y],
            w,
            &mut scratch.coeff_y[..tb_area],
            &mut scratch.res_rec[..tb_area],
            tb_w,
            &mut scratch.fwd_coeff,
            &mut scratch.dq_coeff,
            tb_w,
            tb_h,
            cu.qp_y,
            bd,
            false,
            tr_h,
            tr_v,
            parity,
            if fw.rdoq_enable {
                Some((ae_rdo, calc_lambda_sse(cu.qp_y, fw.ph.pic_type), false))
            } else {
                None
            },
            &fw.ph.wq,
            fw.psy_rdoq,
        );
        cu.cbf[0] = u8::from(nnz_y > 0);
        scratch.rec_y[..area_y].copy_from_slice(&scratch.sbt_base.pred_y[..area_y]);
        if nnz_y > 0 {
            coeff_y_len = tb_area;
            for j in 0..tb_h {
                let dst_row = (off_y + j) * w + off_x;
                let res_row = j * tb_w;
                for i in 0..tb_w {
                    let idx = dst_row + i;
                    scratch.rec_y[idx] = clip_pel(
                        scratch.sbt_base.pred_y[idx] as i32 + scratch.res_rec[res_row + i] as i32,
                        bd,
                    );
                }
            }
        } else {
            cu.sbt_info = 0;
        }
    } else {
        cu.sbt_info = 0;
        let ist_elig = sqh.ist_enable_flag != 0 && w < 32 && h < 32;
        let want_dst7 = ist_elig && cu.ist_tu_flag != 0;
        let tr_type = if want_dst7 {
            TrType::Dst7
        } else {
            TrType::Dct2
        };
        let parity = if want_dst7 {
            ParityReq::IstDst7
        } else if ist_elig {
            ParityReq::IstDct2
        } else {
            ParityReq::Any
        };
        let nnz_y = tq_block_parity(
            &scratch.res_in[..area_y],
            w,
            &mut scratch.coeff_y[..area_y],
            &mut scratch.res_rec[..area_y],
            w,
            &mut scratch.fwd_coeff,
            &mut scratch.dq_coeff,
            w,
            h,
            cu.qp_y,
            bd,
            false,
            tr_type,
            tr_type,
            parity,
            if fw.rdoq_enable {
                Some((ae_rdo, calc_lambda_sse(cu.qp_y, fw.ph.pic_type), false))
            } else {
                None
            },
            &fw.ph.wq,
            fw.psy_rdoq,
        );
        cu.cbf[0] = u8::from(nnz_y > 0);
        if nnz_y == 0 {
            cu.ist_tu_flag = 0;
        }
        if nnz_y > 0 {
            recon_block(
                &scratch.sbt_base.pred_y[..area_y],
                w,
                &scratch.res_rec[..area_y],
                w,
                &mut scratch.rec_y[..area_y],
                w,
                w,
                h,
                bd,
            );
        } else {
            scratch.rec_y[..area_y].copy_from_slice(&scratch.sbt_base.pred_y[..area_y]);
        }
    }

    write_y_block(rec_pic, x, y, w, h, &scratch.rec_y[..area_y], w);
    let mut sse_total = sse(orig_y, fw.orig_pic.stride_y, &scratch.rec_y[..area_y], w, w, h);

    if has_chroma {
        write_u_block(rec_pic, cx, cy, cw, ch, &scratch.sbt_base.rec_u[..area_c], cw);
        write_v_block(rec_pic, cx, cy, cw, ch, &scratch.sbt_base.rec_v[..area_c], cw);
        sse_total += scratch.sbt_base.sse_uv;
    }

    if cu.cbf == [0, 0, 0] {
        if cu.pred_mode == PredMode::Inter && has_chroma {
            cu.ctp_zero_flag = 1;
        } else if cu.pred_mode == PredMode::Direct {
            cu.pred_mode = PredMode::Skip;
        }
    }
    if fw.ph.cu_delta_qp_flag != 0
        && fw.ph.fixed_picture_qp_flag == 0
        && fw.pht.fixed_patch_qp_flag == 0
        && cu.cbf == [0, 0, 0]
    {
        cu.qp_y = get_prev_cu_qp(state, rec_pic, fw.pht, x, y, fw.patch_id);
        cu.qp_delta = 0;
    }

    cabac_encode_cu_with_isc_full(
        ae_rdo,
        sqh,
        fw.ph,
        Some(fw.pht),
        Some(rec_pic),
        fw.patch_id,
        &cu,
        if cu.cbf[0] != 0 {
            Some(&scratch.coeff_y[..coeff_y_len])
        } else {
            None
        },
        if has_chroma && cu.cbf[1] != 0 {
            Some(&scratch.sbt_base.coeff_u[..area_c])
        } else {
            None
        },
        if has_chroma && cu.cbf[2] != 0 {
            Some(&scratch.sbt_base.coeff_v[..area_c])
        } else {
            None
        },
        Some(&mut state.cudqp),
        hbvp_not_empty_before,
        None,
        None,
        0,
    );

    state.next_cu_id += 1;
    let cid = state.next_cu_id;
    let cbf_any = u8::from(cu.cbf[0] != 0 || cu.cbf[1] != 0 || cu.cbf[2] != 0);
    let sx0 = x >> 2;
    let sy0 = y >> 2;
    let sw = w >> 2;
    let sh = h >> 2;
    let scu_w = rec_pic.scu_w;
    let pm = cu.pred_mode as u8;
    if scratch.sbt_base.awp_commit.is_none()
        && scratch.sbt_base.affine_commit.is_none()
        && cu.sbtmvp_flag == 0
    {
        let mv0 = if cu.inter_dir == InterDir::L1 { Mv::ZERO } else { cu.mv[0] };
        let mv1 = if cu.inter_dir == InterDir::L0 { Mv::ZERO } else { cu.mv[1] };
        let r0 = if cu.inter_dir == InterDir::L1 { -1 } else { cu.ref_idx[0] };
        let r1 = if cu.inter_dir == InterDir::L0 { -1 } else { cu.ref_idx[1] };
        let (bf, bi) = if cu.inter_dir == InterDir::Bi && cu.bgc_flag != 0 {
            (1u8, cu.bgc_idx & 1)
        } else {
            (0u8, 0u8)
        };
        let hot_val = ScuHot {
            mv: [mv0, mv1],
            ref_idx: [r0, r1],
            patch_id: fw.patch_id,
            flags: ScuHot::pack_flags(true, pm, cbf_any, bf, bi, 0),
            intra_mode: INTRA_DC,
            qp: cu.qp_y as u8,
            size_aff: ScuHot::pack_size_aff(w, h, 0),
        };
        for dy in 0..sh {
            let row = (sy0 + dy) * scu_w + sx0;
            rec_pic.scu_hot[row..row + sw].fill(hot_val);
            rec_pic.scu_cu_id[row..row + sw].fill(cid);
        }
        if !rec_pic.scu_bv.is_empty() {
            for dy in 0..sh {
                let row = (sy0 + dy) * scu_w + sx0;
                rec_pic.scu_bv[row..row + sw].fill(Mv::ZERO);
            }
        }
    } else {
        let base_hot = ScuHot {
            mv: [Mv::ZERO; 2],
            ref_idx: [-1, -1],
            patch_id: fw.patch_id,
            flags: ScuHot::pack_flags(true, pm, cbf_any, 0, 0, 0),
            intra_mode: INTRA_DC,
            qp: cu.qp_y as u8,
            size_aff: ScuHot::pack_size_aff(w, h, 0),
        };
        for dy in 0..sh {
            let row = (sy0 + dy) * scu_w + sx0;
            rec_pic.scu_hot[row..row + sw].fill(base_hot);
            rec_pic.scu_cu_id[row..row + sw].fill(cid);
        }
        if let Some((awp_eff, m0, m1)) = scratch.sbt_base.awp_commit {
            store_cu_motion_awp(rec_pic, &cu, awp_eff, m0, m1);
        } else if let Some((num_cp, sub_size)) = scratch.sbt_base.affine_commit {
            store_cu_motion_affine(
                rec_pic,
                &cu,
                num_cp,
                sub_size,
                &scratch.sbt_base.affine_mv_l0,
                &scratch.sbt_base.affine_mv_l1,
            );
        } else {
            store_cu_motion(rec_pic, &cu);
        }
    }
    state.last_luma_cu_qp = cu.qp_y;
    if is_inter_mode(cu.pred_mode as u8)
        && cu.sbtmvp_flag == 0
        && !cu.awp_flag
        && !cu.affine_flag
    {
        state.hmvp.update_with_bgc(
            cu.inter_dir,
            cu.mv,
            cu.ref_idx,
            cu.bgc_flag,
            cu.bgc_idx,
        );
    }

    let bits = (ae_rdo.bits_q8() - b0) as f64 * (1.0 / 256.0);
    let rd_d = calc_cu_rd_dist(fw, rec_pic, x, y, w, h, cu.tree_comp, sse_total);
    (rd_d + fw.lambda_sse * bits, sse_total)
}

/// P0-5: Fast 1-pass luma `bi_pred_avg_bgc` + `sad_u16` pre-screen for regular Bi / SMVD BGC.
/// Returns `[try_bgc0, try_bgc1]` (true iff BGC SAD <= 102% of base Bi SAD; exhaustive on placebo).
fn screen_bgc_regular(
    fw: &FrameWork<'_>,
    scratch: &mut EncScratch,
    base_bi: &CuInfo,
) -> [bool; 2] {
    if !fw.params.bgc_screen_only {
        return [true, true];
    }
    let (Some(ref0), Some(ref1)) = (
        fw.dpb.ref_pic(0, base_bi.ref_idx[0] as usize),
        fw.dpb.ref_pic(1, base_bi.ref_idx[1] as usize),
    ) else {
        return [false, false];
    };
    let x = base_bi.x;
    let y = base_bi.y;
    let w = base_bi.w;
    let h = base_bi.h;
    let area = w * h;
    let bd = fw.sqh.bit_depth;
    let o_base = fw.orig_pic.y_origin + y * fw.orig_pic.stride_y + x;
    let o_stride = fw.orig_pic.stride_y;
    let orig_y = &fw.orig_pic.y_buf[o_base..];

    mc_luma_uni_with_tmp(
        ref0,
        x,
        y,
        w,
        h,
        base_bi.mv[0],
        bd,
        &mut scratch.bi_p0_y[..area],
        w,
        &mut scratch.me.tmp_mc,
    );
    mc_luma_uni_with_tmp(
        ref1,
        x,
        y,
        w,
        h,
        base_bi.mv[1],
        bd,
        &mut scratch.bi_p1_y[..area],
        w,
        &mut scratch.me.tmp_mc,
    );
    avg_bi_strided(
        &scratch.bi_p0_y[..area],
        w,
        &scratch.bi_p1_y[..area],
        w,
        &mut scratch.pred_y[..area],
        w,
        w,
        h,
    );
    let base_sad = sad_u16(orig_y, o_stride, &scratch.pred_y[..area], w, w, h) as u64;
    let thresh = base_sad.saturating_mul(102);

    let mut keep = [false; 2];
    for bgc_idx in 0u8..2u8 {
        scratch.pred_y[..area].copy_from_slice(&scratch.bi_p0_y[..area]);
        bi_pred_avg_bgc(
            &mut scratch.pred_y[..area],
            w,
            &scratch.bi_p1_y[..area],
            w,
            w,
            h,
            bgc_idx,
            bd,
        );
        let bsad = sad_u16(orig_y, o_stride, &scratch.pred_y[..area], w, w, h) as u64;
        keep[bgc_idx as usize] = bsad.saturating_mul(100) <= thresh;
    }
    keep
}

/// P0-5: Fast 1-pass luma `bi_pred_avg_bgc` + `sad_u16` pre-screen for Affine Bi BGC
/// using already-derived `scratch.affine_mv_l0/l1[..n_sb]`.
fn screen_bgc_affine(
    fw: &FrameWork<'_>,
    scratch: &mut EncScratch,
    base_aff: &CuInfo,
    sub_size: usize,
) -> [bool; 2] {
    if !fw.params.bgc_screen_only {
        return [true, true];
    }
    let x = base_aff.x;
    let y = base_aff.y;
    let w = base_aff.w;
    let h = base_aff.h;
    let area = w * h;
    let bd = fw.sqh.bit_depth;
    let n_sb = (w / sub_size) * (h / sub_size);
    let o_base = fw.orig_pic.y_origin + y * fw.orig_pic.stride_y + x;
    let o_stride = fw.orig_pic.stride_y;
    let orig_y = &fw.orig_pic.y_buf[o_base..];

    mc_affine_block(
        fw.dpb,
        x,
        y,
        w,
        h,
        InterDir::L0,
        [base_aff.ref_idx[0], -1],
        sub_size,
        &scratch.affine_mv_l0[..n_sb],
        &[],
        bd,
        Some((&mut scratch.bi_p0_y[..area], w)),
        None,
        None,
        &mut scratch.me,
    );
    mc_affine_block(
        fw.dpb,
        x,
        y,
        w,
        h,
        InterDir::L1,
        [-1, base_aff.ref_idx[1]],
        sub_size,
        &[],
        &scratch.affine_mv_l1[..n_sb],
        bd,
        Some((&mut scratch.bi_p1_y[..area], w)),
        None,
        None,
        &mut scratch.me,
    );
    avg_bi_strided(
        &scratch.bi_p0_y[..area],
        w,
        &scratch.bi_p1_y[..area],
        w,
        &mut scratch.pred_y[..area],
        w,
        w,
        h,
    );
    let base_sad = sad_u16(orig_y, o_stride, &scratch.pred_y[..area], w, w, h) as u64;
    let thresh = base_sad.saturating_mul(102);

    let mut keep = [false; 2];
    for bgc_idx in 0u8..2u8 {
        scratch.pred_y[..area].copy_from_slice(&scratch.bi_p0_y[..area]);
        bi_pred_avg_bgc(
            &mut scratch.pred_y[..area],
            w,
            &scratch.bi_p1_y[..area],
            w,
            w,
            h,
            bgc_idx,
            bd,
        );
        let bsad = sad_u16(orig_y, o_stride, &scratch.pred_y[..area], w, w, h) as u64;
        keep[bgc_idx as usize] = bsad.saturating_mul(100) <= thresh;
    }
    keep
}

#[allow(clippy::too_many_arguments)]
fn search_inter_and_intra_cu(
    fw: &FrameWork<'_>,
    ae_rdo: &mut MaecEncoder,
    state: &mut TreeState,
    scratch: &mut EncScratch,
    rec_pic: &mut Avs3Pic,
    isc_pool: &mut Vec<IscPart>,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    depth: i32,
    tree_comp: TreeComp,
    cons_pred: ConsPred,
) -> (CuInfo, f64, u64, u32, bool) {
    let sqh = fw.sqh;
    let is_b = fw.ph.pic_type == PicType::B;
    let area = w * h;
    let side_gt_64 = w > 64 || h > 64;

    /* Appendix B.2 constraints + PIR rolling refresh column:
     *   - I-frame, PRED_Intra_Only, or PIR refresh column: Intra only
     *   - side > 64: Skip or Inter(ctp_zero=1) only (NO Direct, NO Intra)
     *   - area < 64: NO Skip, NO Direct, NO Bi-pred */
    if fw.ph.pic_type == PicType::I || cons_pred == ConsPred::Intra || fw.pir_force_intra {
        return search_intra_cu(
            fw, ae_rdo, state, scratch, rec_pic, isc_pool, x, y, w, h, depth, tree_comp, cons_pred,
            true, None,
        );
    }

    /* P1 Two-Stage RDOQ: screen all Inter/Intra candidates with deadzone quant under WinnerOnly / Top2,
     * then run exact RDOQ only on the winning CU (WinnerOnly) or top-2 distinct residual CUs (Top2). */
    let two_stage_rdoq =
        fw.rdoq_enable && matches!(fw.rdoq_mode, RdoqMode::WinnerOnly | RdoqMode::Top2);
    let fw_s = if two_stage_rdoq {
        FrameWork {
            rdoq_enable: false,
            ..*fw
        }
    } else {
        *fw
    };
    let track_top2 = two_stage_rdoq && fw.rdoq_mode == RdoqMode::Top2;
    let mut top2 = Top2ResCands::default();
    let mut best_nores: Option<(CuInfo, f64, u64, u32)> = None;

    let rdo_mark = ae_rdo.rdo_checkpoint();
    let base_bits_q8 = ae_rdo.bits_q8();
    let state_saved = state.clone();
    let cu_qp_delta = calc_cudqp_delta(&fw_s, &state_saved, rec_pic, x, y, w, h);

    let mut best_cost = 1e30_f64;
    let mut best_inter_sse = u64::MAX;
    let mut best_bits_q8 = 0u32;
    let mut best_is_last = false;
    let mut has_valid_inter = false;
    let mut best_cu = CuInfo::default();
    let mut best_res_inter: Option<(CuInfo, f64, u8)> = None;
    let has_chroma = tree_comp == TreeComp::LumaChroma;
    let need_sbt_cache = !side_gt_64
        && ((sqh.ist_enable_flag != 0 && fw.params.try_ist_top_k > 0 && w < 32 && h < 32)
            || (sqh.sbt_enable_flag != 0
                && fw.params.try_sbt
                && w <= 64
                && h <= 64
                && (w > 4 || h > 4)));

    /* 1. Skip & Direct Candidates (only when area >= 64) */
    let mut best_skip_idx = 0usize;
    let mut best_skip_cost = 1e30_f64;
    let mut best_skip_sse = u64::MAX;
    let mut has_valid_skip = false;
    let mut skip_cands = [MotionCand::default(); 16];
    let mut num_skip = 0usize;

    if area >= 64 {
        num_skip = derive_skip_direct_cands(
            sqh,
            fw.ph,
            rec_pic,
            fw.dpb,
            &state_saved.hmvp,
            x,
            y,
            w,
            h,
            fw.patch_id,
            &mut skip_cands,
        );
        let skip_cap = fw.params.skip_top_k.max(1);
        let mut valid_skip = [0usize; 16];
        let mut n_valid_skip = 0usize;
        for s in 0..num_skip {
            if n_valid_skip >= skip_cap {
                break;
            }
            if !cand_respects_pir(x, w, &skip_cands[s], fw.pir_max_ref_x) {
                continue;
            }
            valid_skip[n_valid_skip] = s;
            n_valid_skip += 1;
        }

        /* P0-5 / P1: Preset-controlled ordinary-MC SAD pre-screen under DMVR/BIO/OBMC */
        let use_skip_screen = fw.params.skip_screen_k > 0
            && (sqh.dmvr_enable_flag != 0
                || sqh.bio_enable_flag != 0
                || sqh.obmc_enable_flag != 0);
        let keep_k = fw.params.skip_screen_k.min(skip_cap);
        let mut eval_skip = [0usize; 16];
        let mut n_eval_skip = 0usize;
        if use_skip_screen && n_valid_skip > keep_k {
            let o_base = fw.orig_pic.y_origin + y * fw.orig_pic.stride_y + x;
            let o_stride = fw.orig_pic.stride_y;
            let orig_y = &fw.orig_pic.y_buf[o_base..];
            let mut scored = [(0usize, 1e30_f64); 16];
            for i in 0..n_valid_skip {
                let s = valid_skip[i];
                let mc = &skip_cands[s];
                let mut tmp_cu = CuInfo::default();
                tmp_cu.x = x;
                tmp_cu.y = y;
                tmp_cu.w = w;
                tmp_cu.h = h;
                tmp_cu.tree_comp = TreeComp::Luma;
                tmp_cu.sbtmvp_flag = u8::from(mc.is_sbtmvp);
                tmp_cu.inter_dir = mc.inter_dir;
                tmp_cu.ref_idx = mc.ref_idx;
                tmp_cu.mv = mc.mv;
                if mc.is_sbtmvp {
                    tmp_cu.sub_ref_idx = mc.sub_ref_idx;
                    tmp_cu.sub_mv = mc.sub_mv;
                }
                tmp_cu.bgc_flag = if sqh.bgc_enable_flag != 0
                    && !mc.is_sbtmvp
                    && mc.inter_dir == InterDir::Bi
                {
                    mc.bgc_flag
                } else {
                    0
                };
                tmp_cu.bgc_idx = if tmp_cu.bgc_flag != 0 {
                    mc.bgc_idx & 1
                } else {
                    0
                };
                inter_pred_cu_scratch(
                    fw.dpb,
                    &tmp_cu,
                    sqh.bit_depth,
                    Some((&mut scratch.pred_y[..area], w)),
                    None,
                    None,
                    &mut scratch.me,
                );
                let sad = sad_u16(orig_y, o_stride, &scratch.pred_y[..area], w, w, h) as f64;
                scored[i] = (s, sad + fw.lambda_sad * ((s as f64) + 1.0));
            }
            scored[..n_valid_skip].sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

            let mut picked = [false; 16];
            let best_sc = scored[0].1;
            for (rank, &(s, sc)) in scored[..keep_k].iter().enumerate() {
                if rank < 2 || fw.params.tree_prune_level < 2 || sc <= best_sc * 1.12 {
                    picked[s] = true;
                }
            }
            // Always retain primary candidate (idx 0 / first PIR-valid) and any SbTMVP candidate
            picked[valid_skip[0]] = true;
            for &s in &valid_skip[..n_valid_skip] {
                if skip_cands[s].is_sbtmvp {
                    picked[s] = true;
                }
            }
            for &s in &valid_skip[..n_valid_skip] {
                if picked[s] {
                    eval_skip[n_eval_skip] = s;
                    n_eval_skip += 1;
                }
            }
        } else {
            eval_skip[..n_valid_skip].copy_from_slice(&valid_skip[..n_valid_skip]);
            n_eval_skip = n_valid_skip;
        }

        for &s in &eval_skip[..n_eval_skip] {
            let mut cand = CuInfo::default();
            cand.x = x;
            cand.y = y;
            cand.w = w;
            cand.h = h;
            cand.depth = depth;
            cand.tree_comp = tree_comp;
            cand.cons_pred = cons_pred;
            cand.pred_mode = PredMode::Skip;
            cand.skip_idx = s as u8;

            let b0 = base_bits_q8;
            let (cost, dist) = eval_inter_cand(
                &fw_s,
                ae_rdo,
                &rdo_mark,
                state,
                &state_saved,
                scratch,
                rec_pic,
                &cand,
            );
            let dbits = ae_rdo.bits_q8() - b0;
            has_valid_skip = true;
            has_valid_inter = true;
            if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                best_nores = Some((cand, cost, dist, dbits));
            }
            if cost < best_skip_cost {
                best_skip_cost = cost;
                best_skip_sse = dist;
                best_skip_idx = s;
            }
            if cost < best_cost {
                best_cost = cost;
                best_inter_sse = dist;
                best_bits_q8 = dbits;
                best_cu = cand;
                best_is_last = true;
            } else {
                best_is_last = false;
            }
        }

        /* Fast Skip Early Exit for ultrafast..fast presets (disabled on medium..placebo) */
        if !fw.is_placebo
            && fw.params.skip_early_exit_scale > 0.0
            && has_valid_skip
            && (best_skip_sse as f64)
                <= fw.params.skip_early_exit_scale * fw.lambda_sse * ((area as f64) * 0.25)
        {
            if !best_is_last {
                ae_rdo.rdo_rollback(rdo_mark);
                *state = state_saved;
                clear_scu_region(rec_pic, x, y, w, h);
            } else {
                ae_rdo.rdo_commit(rdo_mark);
            }
            return (best_cu, best_cost, best_inter_sse, best_bits_q8, best_is_last);
        }

        /* 1b. Enhanced UMVE screening & RDO (Section 9.5.7.8.5) */
        let skip_umve_clean = fw.params.tree_prune_level >= 2
            && has_valid_skip
            && (best_skip_sse as f64) <= 0.12 * (area as f64) * fw.lambda_sse;
        if sqh.umve_enable_flag != 0 && !skip_umve_clean {
            let umve_bases = derive_umve_bases(sqh, fw.ph, rec_pic, fw.dpb, x, y, w, h, fw.patch_id);
            let max_steps_norm = if fw.ph.picture_umve_step_set_index != 0 {
                8usize
            } else {
                5usize
            };
            let step_cap = max_steps_norm.min(fw.params.umve_max_steps.max(1));
            let umve_rdo_k = if fw.params.tree_prune_level >= 2 {
                1usize
            } else if fw.params.umve_max_steps >= 5 {
                2usize
            } else {
                1usize
            };

            let o_base = fw.orig_pic.y_origin + y * fw.orig_pic.stride_y + x;
            let o_stride = fw.orig_pic.stride_y;

            let mut top_umve = [(0u8, 0u8, 0u8); 2];
            let mut top_umve_cost = [1e30_f64; 2];
            let mut top_umve_cnt = 0usize;

            let n_umve_bases = if fw.params.tree_prune_level >= 2
                && umve_bases[1].inter_dir == umve_bases[0].inter_dir
                && umve_bases[1].ref_idx == umve_bases[0].ref_idx
                && umve_bases[1].mv == umve_bases[0].mv
            {
                1usize
            } else {
                2usize
            };

            for mv_idx in 0..n_umve_bases {
                for step_idx in 0..step_cap {
                    let step_bits = if fw.ph.picture_umve_step_set_index != 0 {
                        match step_idx {
                            0..=3 => 3.0,
                            4 => 2.0,
                            5 => 3.0,
                            _ => 4.0,
                        }
                    } else {
                        (step_idx + 1).min(4) as f64
                    };
                    let hdr_bits = 1.0 + 1.0 + step_bits + 2.0; // adv_pred + mv_idx + step + dir
                    for dir_idx in 0..4 {
                        let mc = apply_umve_offset(
                            &umve_bases[mv_idx],
                            rec_pic,
                            fw.dpb,
                            step_idx,
                            dir_idx,
                        );
                        if !cand_respects_pir(x, w, &mc, fw.pir_max_ref_x) {
                            continue;
                        }
                        let mut tmp_cu = CuInfo::default();
                        tmp_cu.x = x;
                        tmp_cu.y = y;
                        tmp_cu.w = w;
                        tmp_cu.h = h;
                        tmp_cu.tree_comp = TreeComp::Luma;
                        tmp_cu.inter_dir = mc.inter_dir;
                        tmp_cu.ref_idx = mc.ref_idx;
                        tmp_cu.mv = mc.mv;
                        tmp_cu.bgc_flag = if sqh.bgc_enable_flag != 0 && mc.inter_dir == InterDir::Bi
                        {
                            mc.bgc_flag
                        } else {
                            0
                        };
                        tmp_cu.bgc_idx = if tmp_cu.bgc_flag != 0 {
                            mc.bgc_idx & 1
                        } else {
                            0
                        };
                        inter_pred_cu_scratch(
                            fw.dpb,
                            &tmp_cu,
                            sqh.bit_depth,
                            Some((&mut scratch.pred_y[..area], w)),
                            None,
                            None,
                            &mut scratch.me,
                        );
                        let dist = sad_u16(
                            &fw.orig_pic.y_buf[o_base..],
                            o_stride,
                            &scratch.pred_y[..area],
                            w,
                            w,
                            h,
                        ) as f64;
                        let cost = dist + fw.lambda_sad * hdr_bits;
                        if top_umve_cnt < umve_rdo_k || cost < top_umve_cost[top_umve_cnt - 1] {
                            let pos = if top_umve_cnt < umve_rdo_k {
                                let p = top_umve_cnt;
                                top_umve_cnt += 1;
                                p
                            } else {
                                umve_rdo_k - 1
                            };
                            top_umve[pos] = (mv_idx as u8, step_idx as u8, dir_idx as u8);
                            top_umve_cost[pos] = cost;
                            if pos == 1 && top_umve_cost[1] < top_umve_cost[0] {
                                top_umve.swap(0, 1);
                                top_umve_cost.swap(0, 1);
                            }
                        }
                    }
                }
            }

            let mut best_umve_skip: Option<(u8, u8, u8)> = None;
            let mut best_umve_skip_cost = 1e30_f64;

            for &(mv_i, st_i, dr_i) in &top_umve[..top_umve_cnt] {
                let mut cand = CuInfo::default();
                cand.x = x;
                cand.y = y;
                cand.w = w;
                cand.h = h;
                cand.depth = depth;
                cand.tree_comp = tree_comp;
                cand.cons_pred = cons_pred;
                cand.pred_mode = PredMode::Skip;
                cand.umve_flag = 1;
                cand.umve_mv_idx = mv_i;
                cand.umve_step_idx = st_i;
                cand.umve_dir_idx = dr_i;

                let b0 = base_bits_q8;
                let (cost, dist) = eval_inter_cand(
                    &fw_s,
                    ae_rdo,
                    &rdo_mark,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    &cand,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                has_valid_inter = true;
                if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                    best_nores = Some((cand, cost, dist, dbits));
                }
                if cost < best_umve_skip_cost {
                    best_umve_skip_cost = cost;
                    best_umve_skip = Some((mv_i, st_i, dr_i));
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_inter_sse = dist;
                    best_bits_q8 = dbits;
                    best_cu = cand;
                    best_is_last = true;
                } else {
                    best_is_last = false;
                }
            }

            if !side_gt_64 {
                if let Some((mv_i, st_i, dr_i)) = best_umve_skip {
                    let mut cand = CuInfo::default();
                    cand.x = x;
                    cand.y = y;
                    cand.w = w;
                    cand.h = h;
                    cand.depth = depth;
                    cand.tree_comp = tree_comp;
                    cand.cons_pred = cons_pred;
                    cand.pred_mode = PredMode::Direct;
                    cand.umve_flag = 1;
                    cand.umve_mv_idx = mv_i;
                    cand.umve_step_idx = st_i;
                    cand.umve_dir_idx = dr_i;
                    cand.qp_delta = cu_qp_delta;

                    let b0 = base_bits_q8;
                    let (cost, dist) = eval_inter_cand(
                        &fw_s,
                        ae_rdo,
                        &rdo_mark,
                        state,
                        &state_saved,
                        scratch,
                        rec_pic,
                        &cand,
                    );
                    let dbits = ae_rdo.bits_q8() - b0;
                    if track_top2 {
                        top2.push(cand, cost);
                    }
                    if best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                        let cbf_y = scratch.last_cu.cbf[0];
                        best_res_inter = Some((cand, cost, cbf_y));
                        if need_sbt_cache && cbf_y != 0 {
                            snapshot_sbt_base(scratch, w, h, has_chroma);
                        }
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        best_inter_sse = dist;
                        best_bits_q8 = dbits;
                        best_cu = cand;
                        best_is_last = true;
                    } else {
                        best_is_last = false;
                    }
                }
            }
        }

        /* Try Direct mode on best Skip candidate (if side <= 64) */
        if !side_gt_64 && has_valid_skip {
            let mut cand = CuInfo::default();
            cand.x = x;
            cand.y = y;
            cand.w = w;
            cand.h = h;
            cand.depth = depth;
            cand.tree_comp = tree_comp;
            cand.cons_pred = cons_pred;
            cand.pred_mode = PredMode::Direct;
            cand.skip_idx = best_skip_idx as u8;
            cand.qp_delta = cu_qp_delta;

            let b0 = base_bits_q8;
            let (cost, dist) = eval_inter_cand(
                &fw_s,
                ae_rdo,
                &rdo_mark,
                state,
                &state_saved,
                scratch,
                rec_pic,
                &cand,
            );
            let dbits = ae_rdo.bits_q8() - b0;
            if track_top2 {
                top2.push(cand, cost);
            }
            if best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                let cbf_y = scratch.last_cu.cbf[0];
                best_res_inter = Some((cand, cost, cbf_y));
                if need_sbt_cache && cbf_y != 0 {
                    snapshot_sbt_base(scratch, w, h, has_chroma);
                }
            }
            if cost < best_cost {
                best_cost = cost;
                best_inter_sse = dist;
                best_bits_q8 = dbits;
                best_cu = cand;
                best_is_last = true;
            } else {
                best_is_last = false;
            }
        }

        /* 1c. AWP (Angular Weighted Prediction) Skip/Direct RDO (Sec 9.5.7.8.9 & 9.8.3.4) */
        if sqh.awp_enable_flag != 0 && (8..=64).contains(&w) && (8..=64).contains(&h) {
            let awp_cands = derive_awp_cand_list(
                sqh,
                fw.ph,
                fw.pht,
                rec_pic,
                fw.dpb,
                x,
                y,
                w,
                h,
                fw.patch_id,
            );
            let awp_rdo_k = fw.params.awp_rdo_k.clamp(1, 2);
            let mut top_awp = [(0u8, 0u8, 1u8); 2];
            let mut top_awp_cnt = 0usize;

            let awp_sig = if fw.params.cu_cache_enable {
                hash_awp_cands(&awp_cands)
            } else {
                0
            };
            let mut awp_cache_hit = false;
            if awp_sig != 0 {
                if let Some(ce) = scratch.lcu_cache.get(fw.lcu_x0, fw.lcu_y0, x, y, w, h) {
                    if ce.awp_sig == awp_sig && ce.awp_cnt > 0 {
                        top_awp_cnt = (ce.awp_cnt as usize).min(awp_rdo_k);
                        top_awp[..top_awp_cnt].copy_from_slice(&ce.awp_top[..top_awp_cnt]);
                        awp_cache_hit = true;
                    }
                }
            }

            if !awp_cache_hit {
                let o_base = fw.orig_pic.y_origin + y * fw.orig_pic.stride_y + x;
                let o_stride = fw.orig_pic.stride_y;
                let orig_y = &fw.orig_pic.y_buf[o_base..];

                let mut valid_cands = [(0u8, u64::MAX); 5];
                let mut n_valid = 0usize;
                for (ci, m) in awp_cands.iter().enumerate() {
                    if !awp_motion_respects_pir(x, w, m, fw.pir_max_ref_x) {
                        continue;
                    }
                    let mut tmp = CuInfo::default();
                    tmp.x = x;
                    tmp.y = y;
                    tmp.w = w;
                    tmp.h = h;
                    tmp.tree_comp = TreeComp::Luma;
                    tmp.inter_dir = m.dir;
                    tmp.ref_idx = m.ref_idx;
                    tmp.mv = m.mv;
                    let dst = &mut scratch.awp_cand_y[ci * area..(ci + 1) * area];
                    inter_pred_cu_scratch(
                        fw.dpb,
                        &tmp,
                        sqh.bit_depth,
                        Some((dst, w)),
                        None,
                        None,
                        &mut scratch.me,
                    );
                    let s = sad_u16(orig_y, o_stride, dst, w, w, h) as u64;
                    valid_cands[n_valid] = (ci as u8, s);
                    n_valid += 1;
                }

                if n_valid >= 2 {
                    /* Stable sort by single-cand SAD (tie-break by index for determinism) */
                    valid_cands[..n_valid].sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                    let pair_k = if awp_rdo_k >= 2 || fw.is_placebo {
                        n_valid.min(4)
                    } else {
                        n_valid.min(3)
                    };
                    let max_awp = awp_index_max_val(fw.ph.pic_type, w, h);
                    let awp_step = if fw.ph.pic_type == PicType::P {
                        1usize
                    } else {
                        fw.params.awp_step.max(1)
                    };
                    let mut top_awp_cost = [1e30_f64; 2];

                    let mut coded_idx = 0usize;
                    while coded_idx < max_awp {
                        let awp_eff = awp_effective_index(fw.ph.pic_type, w, h, coded_idx as u8);
                        let (w_y, _) = awp_weights_lut(
                            awp_eff,
                            w,
                            h,
                            fw.ph.pic_type,
                            fw.ph.picture_awp_refine_index,
                        );

                        for a in 0..pair_k {
                            let c0 = valid_cands[a].0;
                            let p1 = &scratch.awp_cand_y[(c0 as usize) * area..((c0 as usize) + 1) * area];
                            for b in 0..pair_k {
                                if a == b {
                                    continue;
                                }
                                let c1 = valid_cands[b].0;
                                /* Awp0 = cands[c1] gets weight wt; Awp1 = cands[c0] gets (8 - wt) */
                                let p0 = &scratch.awp_cand_y[(c1 as usize) * area..((c1 as usize) + 1) * area];
                                let dist = awp_blended_sad(orig_y, o_stride, p0, p1, w_y, w, h) as f64;
                                let est_bits = 8.0 + (c0 as f64) + (c1 as f64);
                                let scost = dist + fw.lambda_sad * est_bits;
                                if top_awp_cnt < awp_rdo_k || scost < top_awp_cost[top_awp_cnt - 1] {
                                    let pos = if top_awp_cnt < awp_rdo_k {
                                        let p = top_awp_cnt;
                                        top_awp_cnt += 1;
                                        p
                                    } else {
                                        awp_rdo_k - 1
                                    };
                                    top_awp[pos] = (coded_idx as u8, c0, c1);
                                    top_awp_cost[pos] = scost;
                                    if pos == 1 && top_awp_cost[1] < top_awp_cost[0] {
                                        top_awp.swap(0, 1);
                                        top_awp_cost.swap(0, 1);
                                    }
                                }
                            }
                        }
                        coded_idx += awp_step;
                    }
                    if awp_sig != 0 && top_awp_cnt > 0 {
                        if let Some(ce) = scratch.lcu_cache.entry_mut(fw.lcu_x0, fw.lcu_y0, x, y, w, h) {
                            ce.awp_sig = awp_sig;
                            ce.awp_cnt = top_awp_cnt as u8;
                            ce.awp_top[..top_awp_cnt].copy_from_slice(&top_awp[..top_awp_cnt]);
                        }
                    }
                }
            }

            if top_awp_cnt > 0 {
                let mut best_awp_skip: Option<(u8, u8, u8)> = None;
                let mut best_awp_skip_cost = 1e30_f64;

                for &(a_idx, c0, c1) in &top_awp[..top_awp_cnt] {
                    let mut cand = CuInfo::default();
                    cand.x = x;
                    cand.y = y;
                    cand.w = w;
                    cand.h = h;
                    cand.depth = depth;
                    cand.tree_comp = tree_comp;
                    cand.cons_pred = cons_pred;
                    cand.pred_mode = PredMode::Skip;
                    cand.awp_flag = true;
                    cand.awp_index = a_idx;
                    cand.awp_cand_idx = [c0, c1];

                    let b0 = base_bits_q8;
                    let (cost, dist) = eval_inter_cand(
                        &fw_s,
                        ae_rdo,
                        &rdo_mark,
                        state,
                        &state_saved,
                        scratch,
                        rec_pic,
                        &cand,
                    );
                    let dbits = ae_rdo.bits_q8() - b0;
                    has_valid_inter = true;
                    if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                        best_nores = Some((cand, cost, dist, dbits));
                    }
                    if cost < best_awp_skip_cost {
                        best_awp_skip_cost = cost;
                        best_awp_skip = Some((a_idx, c0, c1));
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        best_inter_sse = dist;
                        best_bits_q8 = dbits;
                        best_cu = cand;
                        best_is_last = true;
                    } else {
                        best_is_last = false;
                    }
                }

                if !side_gt_64 {
                    if let Some((a_idx, c0, c1)) = best_awp_skip {
                        let mut cand = CuInfo::default();
                        cand.x = x;
                        cand.y = y;
                        cand.w = w;
                        cand.h = h;
                        cand.depth = depth;
                        cand.tree_comp = tree_comp;
                        cand.cons_pred = cons_pred;
                        cand.pred_mode = PredMode::Direct;
                        cand.awp_flag = true;
                        cand.awp_index = a_idx;
                        cand.awp_cand_idx = [c0, c1];
                        cand.qp_delta = cu_qp_delta;

                        let b0 = base_bits_q8;
                        let (cost, dist) = eval_inter_cand(
                            &fw_s,
                            ae_rdo,
                            &rdo_mark,
                            state,
                            &state_saved,
                            scratch,
                            rec_pic,
                            &cand,
                        );
                        let dbits = ae_rdo.bits_q8() - b0;
                        if track_top2 {
                            top2.push(cand, cost);
                        }
                        if best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                            let cbf_y = scratch.last_cu.cbf[0];
                            best_res_inter = Some((cand, cost, cbf_y));
                            if need_sbt_cache && cbf_y != 0 {
                                snapshot_sbt_base(scratch, w, h, has_chroma);
                            }
                        }
                        if cost < best_cost {
                            best_cost = cost;
                            best_inter_sse = dist;
                            best_bits_q8 = dbits;
                            best_cu = cand;
                            best_is_last = true;
                        } else {
                            best_is_last = false;
                        }
                    }
                }
            }
        }

        /* 1d. Affine Skip/Direct (Merge) RDO (Sec 9.5.7.8.7, requires W >= 16 && H >= 16) */
        if sqh.affine_enable_flag != 0 && w >= 16 && h >= 16 {
            let aff_cands = derive_affine_merge_cands(
                sqh,
                fw.ph,
                rec_pic,
                fw.dpb,
                x,
                y,
                w,
                h,
                fw.patch_id,
            );
            let o_base = fw.orig_pic.y_origin + y * fw.orig_pic.stride_y + x;
            let o_stride = fw.orig_pic.stride_y;
            let aff_rdo_k = if fw.params.umve_max_steps >= 5 {
                2usize
            } else {
                1usize
            };
            let mut top_aff = [0u8; 2];
            let mut top_aff_cost = [1e30_f64; 2];
            let mut top_aff_cnt = 0usize;

            for (idx, ac) in aff_cands.iter().enumerate() {
                if !check_affine_cand_memory_access(w, h, ac) {
                    continue;
                }
                let sub_size =
                    if ac.inter_dir == InterDir::Bi || fw.ph.affine_subblock_size_flag != 0 {
                        8usize
                    } else {
                        4usize
                    };
                let n_sb = (w / sub_size) * (h / sub_size);
                let mut pir_ok = true;
                if ac.inter_dir != InterDir::L1 {
                    derive_affine_subblock_mvs(
                        w,
                        h,
                        sub_size,
                        ac.num_cp,
                        &ac.cpmv[0],
                        &mut scratch.affine_mv_l0[..n_sb],
                    );
                    if !affine_subblocks_respect_pir(
                        x,
                        w,
                        h,
                        sub_size,
                        &scratch.affine_mv_l0[..n_sb],
                        fw.pir_max_ref_x,
                    ) {
                        pir_ok = false;
                    }
                }
                if pir_ok && ac.inter_dir != InterDir::L0 {
                    derive_affine_subblock_mvs(
                        w,
                        h,
                        sub_size,
                        ac.num_cp,
                        &ac.cpmv[1],
                        &mut scratch.affine_mv_l1[..n_sb],
                    );
                    if !affine_subblocks_respect_pir(
                        x,
                        w,
                        h,
                        sub_size,
                        &scratch.affine_mv_l1[..n_sb],
                        fw.pir_max_ref_x,
                    ) {
                        pir_ok = false;
                    }
                }
                if !pir_ok {
                    continue;
                }

                mc_affine_block_bgc(
                    fw.dpb,
                    x,
                    y,
                    w,
                    h,
                    ac.inter_dir,
                    ac.ref_idx,
                    sub_size,
                    &scratch.affine_mv_l0[..n_sb],
                    &scratch.affine_mv_l1[..n_sb],
                    if sqh.bgc_enable_flag != 0
                        && ac.inter_dir == InterDir::Bi
                        && ac.bgc_flag != 0
                    {
                        Some(ac.bgc_idx & 1)
                    } else {
                        None
                    },
                    sqh.bit_depth,
                    Some((&mut scratch.pred_y[..area], w)),
                    None,
                    None,
                    &mut scratch.me,
                );
                let dist = sad_u16(
                    &fw.orig_pic.y_buf[o_base..],
                    o_stride,
                    &scratch.pred_y[..area],
                    w,
                    w,
                    h,
                ) as f64;
                let scost = dist + fw.lambda_sad * (3.0 + (idx as f64));
                if top_aff_cnt < aff_rdo_k || scost < top_aff_cost[top_aff_cnt - 1] {
                    let pos = if top_aff_cnt < aff_rdo_k {
                        let p = top_aff_cnt;
                        top_aff_cnt += 1;
                        p
                    } else {
                        aff_rdo_k - 1
                    };
                    top_aff[pos] = idx as u8;
                    top_aff_cost[pos] = scost;
                    if pos == 1 && top_aff_cost[1] < top_aff_cost[0] {
                        top_aff.swap(0, 1);
                        top_aff_cost.swap(0, 1);
                    }
                }
            }

            let mut best_aff_skip: Option<u8> = None;
            let mut best_aff_skip_cost = 1e30_f64;

            for &a_idx in &top_aff[..top_aff_cnt] {
                let mut cand = CuInfo::default();
                cand.x = x;
                cand.y = y;
                cand.w = w;
                cand.h = h;
                cand.depth = depth;
                cand.tree_comp = tree_comp;
                cand.cons_pred = cons_pred;
                cand.pred_mode = PredMode::Skip;
                cand.affine_flag = true;
                cand.affine_cand_idx = a_idx;

                let b0 = base_bits_q8;
                let (cost, dist) = eval_inter_cand(
                    &fw_s,
                    ae_rdo,
                    &rdo_mark,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    &cand,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                has_valid_inter = true;
                if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                    best_nores = Some((cand, cost, dist, dbits));
                }
                if cost < best_aff_skip_cost {
                    best_aff_skip_cost = cost;
                    best_aff_skip = Some(a_idx);
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_inter_sse = dist;
                    best_bits_q8 = dbits;
                    best_cu = cand;
                    best_is_last = true;
                } else {
                    best_is_last = false;
                }
            }

            if !side_gt_64 {
                if let Some(a_idx) = best_aff_skip {
                    let mut cand = CuInfo::default();
                    cand.x = x;
                    cand.y = y;
                    cand.w = w;
                    cand.h = h;
                    cand.depth = depth;
                    cand.tree_comp = tree_comp;
                    cand.cons_pred = cons_pred;
                    cand.pred_mode = PredMode::Direct;
                    cand.affine_flag = true;
                    cand.affine_cand_idx = a_idx;
                    cand.qp_delta = cu_qp_delta;

                    let b0 = base_bits_q8;
                    let (cost, dist) = eval_inter_cand(
                        &fw_s,
                        ae_rdo,
                        &rdo_mark,
                        state,
                        &state_saved,
                        scratch,
                        rec_pic,
                        &cand,
                    );
                    let dbits = ae_rdo.bits_q8() - b0;
                    if track_top2 {
                        top2.push(cand, cost);
                    }
                    if best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                        let cbf_y = scratch.last_cu.cbf[0];
                        best_res_inter = Some((cand, cost, cbf_y));
                        if need_sbt_cache && cbf_y != 0 {
                            snapshot_sbt_base(scratch, w, h, has_chroma);
                        }
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        best_inter_sse = dist;
                        best_bits_q8 = dbits;
                        best_cu = cand;
                        best_is_last = true;
                    } else {
                        best_is_last = false;
                    }
                }
            }
        }
    }

    /* 2. Inter AMVP + Motion Estimation (L0, L1, and Bi) */
    let mut start_l0 = [Mv::ZERO; 12];
    let mut n_start_l0 = 0usize;
    let mut start_l1 = [Mv::ZERO; 12];
    let mut n_start_l1 = 0usize;
    for sc in &skip_cands[..num_skip] {
        if n_start_l0 >= 12 {
            break;
        }
        if !sc.is_sbtmvp {
            if sc.ref_idx[0] >= 0 && n_start_l0 < 12 {
                start_l0[n_start_l0] = sc.mv[0];
                n_start_l0 += 1;
            }
            if sc.ref_idx[1] >= 0 && n_start_l1 < 12 {
                start_l1[n_start_l1] = sc.mv[1];
                n_start_l1 += 1;
            }
        }
    }

    let mut best_r0: usize = 0;
    let mut best_mv0 = Mv::ZERO;
    let mut best_me0 = u64::MAX;
    let num_act0 = fw.dpb.num_ref_active[0].min(fw.params.max_refs_l0.max(1));
    let search_range = if w >= 32 || h >= 32 {
        fw.params.me_search_range
    } else {
        (fw.params.me_search_range * 3 / 4).max(8)
    };

    let mut me_l0_hit = false;
    if fw.params.cu_cache_enable && num_act0 > 0 {
        if let Some(ce) = scratch.lcu_cache.get(fw.lcu_x0, fw.lcu_y0, x, y, w, h) {
            if ce.has_me_l0 && (ce.best_r0 as usize) < num_act0 {
                best_r0 = ce.best_r0 as usize;
                best_mv0 = ce.best_mv0;
                me_l0_hit = true;
            }
        }
    }
    if !me_l0_hit {
        for r in 0..num_act0 {
            let Some(ref0) = fw.dpb.ref_pic(0, r) else {
                continue;
            };
            let mvp0 = derive_mvp(rec_pic, fw.dpb, x, y, w, h, 0, r as i8, fw.patch_id);
            let (mv, c) = me_search_uni_fast(
                fw.orig_pic,
                ref0,
                x,
                y,
                w,
                h,
                mvp0,
                &start_l0[..n_start_l0],
                sqh.bit_depth,
                fw.lambda_sad,
                search_range,
                fw.params.me_subpel,
                fw.params.hierarchical_me,
                fw.pir_max_ref_x,
                &mut scratch.me,
            );
            if c < best_me0 {
                best_me0 = c;
                best_r0 = r;
                best_mv0 = mv;
            }
        }
        if fw.params.cu_cache_enable && best_me0 < u64::MAX {
            if let Some(ce) = scratch.lcu_cache.entry_mut(fw.lcu_x0, fw.lcu_y0, x, y, w, h) {
                ce.has_me_l0 = true;
                ce.best_r0 = best_r0 as u8;
                ce.best_mv0 = best_mv0;
            }
        }
    }

    if num_act0 > 0
        && fw.dpb.ref_pic(0, best_r0).is_some()
        && mv_respects_max_ref_x(x, w, best_mv0, fw.pir_max_ref_x)
    {
        let (n_amvr, amvr_cands) = screen_amvr_cands(
            &fw_s,
            rec_pic,
            scratch,
            x,
            y,
            w,
            h,
            InterDir::L0,
            [best_r0 as i8, -1],
            [best_mv0, Mv::ZERO],
        );
        for &(amvr_idx, mv_pair) in &amvr_cands[..n_amvr] {
            let mut cand = CuInfo::default();
            cand.x = x;
            cand.y = y;
            cand.w = w;
            cand.h = h;
            cand.depth = depth;
            cand.tree_comp = tree_comp;
            cand.cons_pred = cons_pred;
            cand.pred_mode = PredMode::Inter;
            cand.inter_dir = InterDir::L0;
            cand.ref_idx = [best_r0 as i8, -1];
            cand.mv[0] = mv_pair[0];
            cand.amvr_idx = amvr_idx;
            cand.ctp_zero_flag = u8::from(side_gt_64);
            cand.qp_delta = cu_qp_delta;

            let b0 = base_bits_q8;
            let (cost, dist) = eval_inter_cand(
                &fw_s,
                ae_rdo,
                &rdo_mark,
                state,
                &state_saved,
                scratch,
                rec_pic,
                &cand,
            );
            let dbits = ae_rdo.bits_q8() - b0;
            has_valid_inter = true;
            if side_gt_64 {
                if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                    best_nores = Some((cand, cost, dist, dbits));
                }
            } else if track_top2 {
                top2.push(cand, cost);
            }
            if !side_gt_64 && best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                let cbf_y = scratch.last_cu.cbf[0];
                best_res_inter = Some((cand, cost, cbf_y));
                if need_sbt_cache && cbf_y != 0 {
                    snapshot_sbt_base(scratch, w, h, has_chroma);
                }
            }
            if cost < best_cost {
                best_cost = cost;
                best_inter_sse = dist;
                best_bits_q8 = dbits;
                best_cu = cand;
                best_is_last = true;
            } else {
                best_is_last = false;
            }
        }
        /* EMVR (Extended MVR, Sec 9.5.7.6.4) L0 RDO */
        if sqh.emvr_enable_flag != 0 && sqh.amvr_enable_flag != 0 && state_saved.hmvp.cnt > 0 {
            let (n_emvr, emvr_cands) = screen_emvr_cands(
                &fw_s,
                &state_saved.hmvp,
                scratch,
                x,
                y,
                w,
                h,
                InterDir::L0,
                [best_r0 as i8, -1],
                [best_mv0, Mv::ZERO],
            );
            for &(amvr_idx, mv_pair) in &emvr_cands[..n_emvr] {
                let mut cand = CuInfo::default();
                cand.x = x;
                cand.y = y;
                cand.w = w;
                cand.h = h;
                cand.depth = depth;
                cand.tree_comp = tree_comp;
                cand.cons_pred = cons_pred;
                cand.pred_mode = PredMode::Inter;
                cand.inter_dir = InterDir::L0;
                cand.ref_idx = [best_r0 as i8, -1];
                cand.mv[0] = mv_pair[0];
                cand.amvr_idx = amvr_idx;
                cand.extend_mvr_flag = 1;
                cand.smvd_flag = false;
                cand.affine_flag = false;
                cand.ctp_zero_flag = u8::from(side_gt_64);
                cand.qp_delta = cu_qp_delta;

                let b0 = base_bits_q8;
                let (cost, dist) = eval_inter_cand(
                    &fw_s,
                    ae_rdo,
                    &rdo_mark,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    &cand,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                has_valid_inter = true;
                if side_gt_64 {
                    if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                        best_nores = Some((cand, cost, dist, dbits));
                    }
                } else if track_top2 {
                    top2.push(cand, cost);
                }
                if !side_gt_64 && best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                    let cbf_y = scratch.last_cu.cbf[0];
                    best_res_inter = Some((cand, cost, cbf_y));
                    if need_sbt_cache && cbf_y != 0 {
                        snapshot_sbt_base(scratch, w, h, has_chroma);
                    }
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_inter_sse = dist;
                    best_bits_q8 = dbits;
                    best_cu = cand;
                    best_is_last = true;
                } else {
                    best_is_last = false;
                }
            }
        }
    }

    let mut best_r1: usize = 0;
    let mut best_mv1 = Mv::ZERO;
    let mut best_me1 = u64::MAX;
    let num_act1 = if is_b {
        fw.dpb.num_ref_active[1].min(fw.params.max_refs_l1.max(1))
    } else {
        0
    };

    let mut me_l1_hit = false;
    if fw.params.cu_cache_enable && num_act1 > 0 {
        if let Some(ce) = scratch.lcu_cache.get(fw.lcu_x0, fw.lcu_y0, x, y, w, h) {
            if ce.has_me_l1 && (ce.best_r1 as usize) < num_act1 {
                best_r1 = ce.best_r1 as usize;
                best_mv1 = ce.best_mv1;
                me_l1_hit = true;
            }
        }
    }
    if !me_l1_hit {
        for r in 0..num_act1 {
            let Some(ref1) = fw.dpb.ref_pic(1, r) else {
                continue;
            };
            let mvp1 = derive_mvp(rec_pic, fw.dpb, x, y, w, h, 1, r as i8, fw.patch_id);
            let (mv, c) = me_search_uni_fast(
                fw.orig_pic,
                ref1,
                x,
                y,
                w,
                h,
                mvp1,
                &start_l1[..n_start_l1],
                sqh.bit_depth,
                fw.lambda_sad,
                search_range,
                fw.params.me_subpel,
                fw.params.hierarchical_me,
                fw.pir_max_ref_x,
                &mut scratch.me,
            );
            if c < best_me1 {
                best_me1 = c;
                best_r1 = r;
                best_mv1 = mv;
            }
        }
        if fw.params.cu_cache_enable && best_me1 < u64::MAX {
            if let Some(ce) = scratch.lcu_cache.entry_mut(fw.lcu_x0, fw.lcu_y0, x, y, w, h) {
                ce.has_me_l1 = true;
                ce.best_r1 = best_r1 as u8;
                ce.best_mv1 = best_mv1;
            }
        }
    }

    if is_b
        && num_act1 > 0
        && fw.dpb.ref_pic(1, best_r1).is_some()
        && mv_respects_max_ref_x(x, w, best_mv1, fw.pir_max_ref_x)
    {
        let (n_amvr, amvr_cands) = screen_amvr_cands(
            &fw_s,
            rec_pic,
            scratch,
            x,
            y,
            w,
            h,
            InterDir::L1,
            [-1, best_r1 as i8],
            [Mv::ZERO, best_mv1],
        );
        for &(amvr_idx, mv_pair) in &amvr_cands[..n_amvr] {
            let mut cand = CuInfo::default();
            cand.x = x;
            cand.y = y;
            cand.w = w;
            cand.h = h;
            cand.depth = depth;
            cand.tree_comp = tree_comp;
            cand.cons_pred = cons_pred;
            cand.pred_mode = PredMode::Inter;
            cand.inter_dir = InterDir::L1;
            cand.ref_idx = [-1, best_r1 as i8];
            cand.mv[1] = mv_pair[1];
            cand.amvr_idx = amvr_idx;
            cand.ctp_zero_flag = u8::from(side_gt_64);
            cand.qp_delta = cu_qp_delta;

            let b0 = base_bits_q8;
            let (cost, dist) = eval_inter_cand(
                &fw_s,
                ae_rdo,
                &rdo_mark,
                state,
                &state_saved,
                scratch,
                rec_pic,
                &cand,
            );
            let dbits = ae_rdo.bits_q8() - b0;
            has_valid_inter = true;
            if side_gt_64 {
                if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                    best_nores = Some((cand, cost, dist, dbits));
                }
            } else if track_top2 {
                top2.push(cand, cost);
            }
            if !side_gt_64 && best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                let cbf_y = scratch.last_cu.cbf[0];
                best_res_inter = Some((cand, cost, cbf_y));
                if need_sbt_cache && cbf_y != 0 {
                    snapshot_sbt_base(scratch, w, h, has_chroma);
                }
            }
            if cost < best_cost {
                best_cost = cost;
                best_inter_sse = dist;
                best_bits_q8 = dbits;
                best_cu = cand;
                best_is_last = true;
            } else {
                best_is_last = false;
            }
        }
        /* EMVR (Extended MVR, Sec 9.5.7.6.4) L1 RDO */
        if sqh.emvr_enable_flag != 0 && sqh.amvr_enable_flag != 0 && state_saved.hmvp.cnt > 0 {
            let (n_emvr, emvr_cands) = screen_emvr_cands(
                &fw_s,
                &state_saved.hmvp,
                scratch,
                x,
                y,
                w,
                h,
                InterDir::L1,
                [-1, best_r1 as i8],
                [Mv::ZERO, best_mv1],
            );
            for &(amvr_idx, mv_pair) in &emvr_cands[..n_emvr] {
                let mut cand = CuInfo::default();
                cand.x = x;
                cand.y = y;
                cand.w = w;
                cand.h = h;
                cand.depth = depth;
                cand.tree_comp = tree_comp;
                cand.cons_pred = cons_pred;
                cand.pred_mode = PredMode::Inter;
                cand.inter_dir = InterDir::L1;
                cand.ref_idx = [-1, best_r1 as i8];
                cand.mv[1] = mv_pair[1];
                cand.amvr_idx = amvr_idx;
                cand.extend_mvr_flag = 1;
                cand.smvd_flag = false;
                cand.affine_flag = false;
                cand.ctp_zero_flag = u8::from(side_gt_64);
                cand.qp_delta = cu_qp_delta;

                let b0 = base_bits_q8;
                let (cost, dist) = eval_inter_cand(
                    &fw_s,
                    ae_rdo,
                    &rdo_mark,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    &cand,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                has_valid_inter = true;
                if side_gt_64 {
                    if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                        best_nores = Some((cand, cost, dist, dbits));
                    }
                } else if track_top2 {
                    top2.push(cand, cost);
                }
                if !side_gt_64 && best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                    let cbf_y = scratch.last_cu.cbf[0];
                    best_res_inter = Some((cand, cost, cbf_y));
                    if need_sbt_cache && cbf_y != 0 {
                        snapshot_sbt_base(scratch, w, h, has_chroma);
                    }
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_inter_sse = dist;
                    best_bits_q8 = dbits;
                    best_cu = cand;
                    best_is_last = true;
                } else {
                    best_is_last = false;
                }
            }
        }
    }

    /* Bi-prediction (only in B-frame when area >= 64 per Appendix B.2) */
    let mut bi_seed0 = best_mv0;
    let mut bi_seed1 = best_mv1;
    if is_b
        && area >= 64
        && num_act0 > 0
        && num_act1 > 0
        && mv_respects_max_ref_x(x, w, best_mv0, fw.pir_max_ref_x)
        && mv_respects_max_ref_x(x, w, best_mv1, fw.pir_max_ref_x)
    {
        if let (Some(ref0), Some(ref1)) = (fw.dpb.ref_pic(0, best_r0), fw.dpb.ref_pic(1, best_r1)) {
            let mut bi0 = best_mv0;
            let mut bi1 = best_mv1;
            if fw.params.bi_refine_iters > 0 {
                let mut bi_hit = false;
                if fw.params.cu_cache_enable {
                    if let Some(ce) = scratch.lcu_cache.get(fw.lcu_x0, fw.lcu_y0, x, y, w, h) {
                        if ce.has_bi_mv && ce.bi_r0 == best_r0 as u8 && ce.bi_r1 == best_r1 as u8 {
                            bi0 = ce.bi_mv0;
                            bi1 = ce.bi_mv1;
                            bi_hit = true;
                        }
                    }
                }
                if !bi_hit {
                    let mvp0 = derive_mvp(rec_pic, fw.dpb, x, y, w, h, 0, best_r0 as i8, fw.patch_id);
                    let mvp1 = derive_mvp(rec_pic, fw.dpb, x, y, w, h, 1, best_r1 as i8, fw.patch_id);
                    let _ = me_refine_bi_fast(
                        fw.orig_pic,
                        ref0,
                        ref1,
                        x,
                        y,
                        w,
                        h,
                        mvp0,
                        mvp1,
                        &mut bi0,
                        &mut bi1,
                        sqh.bit_depth,
                        fw.lambda_sad,
                        fw.params.bi_refine_iters,
                        fw.pir_max_ref_x,
                        &mut scratch.me,
                    );
                    if fw.params.cu_cache_enable {
                        if let Some(ce) = scratch.lcu_cache.entry_mut(fw.lcu_x0, fw.lcu_y0, x, y, w, h) {
                            ce.has_bi_mv = true;
                            ce.bi_r0 = best_r0 as u8;
                            ce.bi_r1 = best_r1 as u8;
                            ce.bi_mv0 = bi0;
                            ce.bi_mv1 = bi1;
                        }
                    }
                }
            }
            bi_seed0 = bi0;
            bi_seed1 = bi1;

            let (n_amvr, amvr_cands) = screen_amvr_cands(
                &fw_s,
                rec_pic,
                scratch,
                x,
                y,
                w,
                h,
                InterDir::Bi,
                [best_r0 as i8, best_r1 as i8],
                [bi0, bi1],
            );
            let mut best_bi_amvp: Option<(CuInfo, f64)> = None;
            for &(amvr_idx, mv_pair) in &amvr_cands[..n_amvr] {
                let mut cand = CuInfo::default();
                cand.x = x;
                cand.y = y;
                cand.w = w;
                cand.h = h;
                cand.depth = depth;
                cand.tree_comp = tree_comp;
                cand.cons_pred = cons_pred;
                cand.pred_mode = PredMode::Inter;
                cand.inter_dir = InterDir::Bi;
                cand.ref_idx = [best_r0 as i8, best_r1 as i8];
                cand.mv = mv_pair;
                cand.amvr_idx = amvr_idx;
                cand.ctp_zero_flag = u8::from(side_gt_64);
                cand.qp_delta = cu_qp_delta;

                let b0 = base_bits_q8;
                let (cost, dist) = eval_inter_cand(
                    &fw_s,
                    ae_rdo,
                    &rdo_mark,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    &cand,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                has_valid_inter = true;
                if side_gt_64 {
                    if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                        best_nores = Some((cand, cost, dist, dbits));
                    }
                } else if track_top2 {
                    top2.push(cand, cost);
                }
                if best_bi_amvp.is_none_or(|(_, bc)| cost < bc) {
                    best_bi_amvp = Some((cand, cost));
                }
                if !side_gt_64 && best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                    let cbf_y = scratch.last_cu.cbf[0];
                    best_res_inter = Some((cand, cost, cbf_y));
                    if need_sbt_cache && cbf_y != 0 {
                        snapshot_sbt_base(scratch, w, h, has_chroma);
                    }
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_inter_sse = dist;
                    best_bits_q8 = dbits;
                    best_cu = cand;
                    best_is_last = true;
                } else {
                    best_is_last = false;
                }
            }
            /* EMVR (Extended MVR, Sec 9.5.7.6.4) Bi RDO (before BGC so winning EMVR Bi also gets BGC) */
            if sqh.emvr_enable_flag != 0 && sqh.amvr_enable_flag != 0 && state_saved.hmvp.cnt > 0 {
                let (n_emvr, emvr_cands) = screen_emvr_cands(
                    &fw_s,
                    &state_saved.hmvp,
                    scratch,
                    x,
                    y,
                    w,
                    h,
                    InterDir::Bi,
                    [best_r0 as i8, best_r1 as i8],
                    [bi0, bi1],
                );
                for &(amvr_idx, mv_pair) in &emvr_cands[..n_emvr] {
                    let mut cand = CuInfo::default();
                    cand.x = x;
                    cand.y = y;
                    cand.w = w;
                    cand.h = h;
                    cand.depth = depth;
                    cand.tree_comp = tree_comp;
                    cand.cons_pred = cons_pred;
                    cand.pred_mode = PredMode::Inter;
                    cand.inter_dir = InterDir::Bi;
                    cand.ref_idx = [best_r0 as i8, best_r1 as i8];
                    cand.mv = mv_pair;
                    cand.amvr_idx = amvr_idx;
                    cand.extend_mvr_flag = 1;
                    cand.smvd_flag = false;
                    cand.affine_flag = false;
                    cand.ctp_zero_flag = u8::from(side_gt_64);
                    cand.qp_delta = cu_qp_delta;

                    let b0 = base_bits_q8;
                    let (cost, dist) = eval_inter_cand(
                        &fw_s,
                        ae_rdo,
                        &rdo_mark,
                        state,
                        &state_saved,
                        scratch,
                        rec_pic,
                        &cand,
                    );
                    let dbits = ae_rdo.bits_q8() - b0;
                    has_valid_inter = true;
                    if side_gt_64 {
                        if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                            best_nores = Some((cand, cost, dist, dbits));
                        }
                    } else if track_top2 {
                        top2.push(cand, cost);
                    }
                    if best_bi_amvp.is_none_or(|(_, bc)| cost < bc) {
                        best_bi_amvp = Some((cand, cost));
                    }
                    if !side_gt_64 && best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                        let cbf_y = scratch.last_cu.cbf[0];
                        best_res_inter = Some((cand, cost, cbf_y));
                        if need_sbt_cache && cbf_y != 0 {
                            snapshot_sbt_base(scratch, w, h, has_chroma);
                        }
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        best_inter_sse = dist;
                        best_bits_q8 = dbits;
                        best_cu = cand;
                        best_is_last = true;
                    } else {
                        best_is_last = false;
                    }
                }
            }
            /* BGC (Bi-directional Gradient Correction, Sec 9.8.4.2) RDO on best Bi AMVP/EMVR CU */
            if sqh.bgc_enable_flag != 0 && area >= 256 {
                if let Some((base_bi, _)) = best_bi_amvp {
                    let try_bgc = screen_bgc_regular(&fw_s, scratch, &base_bi);
                    for bgc_idx in 0u8..2u8 {
                        if !try_bgc[bgc_idx as usize] {
                            continue;
                        }
                        let mut cand = base_bi;
                        cand.bgc_flag = 1;
                        cand.bgc_idx = bgc_idx;
                        let b0 = base_bits_q8;
                        let (cost, dist) = eval_inter_cand(
                            &fw_s,
                            ae_rdo,
                            &rdo_mark,
                            state,
                            &state_saved,
                            scratch,
                            rec_pic,
                            &cand,
                        );
                        let dbits = ae_rdo.bits_q8() - b0;
                        if side_gt_64 {
                            if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                                best_nores = Some((cand, cost, dist, dbits));
                            }
                        } else if track_top2 {
                            top2.push(cand, cost);
                        }
                        if !side_gt_64 && best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                            let cbf_y = scratch.last_cu.cbf[0];
                            best_res_inter = Some((cand, cost, cbf_y));
                            if need_sbt_cache && cbf_y != 0 {
                                snapshot_sbt_base(scratch, w, h, has_chroma);
                            }
                        }
                        if cost < best_cost {
                            best_cost = cost;
                            best_inter_sse = dist;
                            best_bits_q8 = dbits;
                            best_cu = cand;
                            best_is_last = true;
                        } else {
                            best_is_last = false;
                        }
                    }
                }
            }
        }
    }

    /* Symmetric MVD (SMVD) Bi-prediction (Table 35, Sec 7.2.6, coexists with AMVR) */
    if is_b
        && area >= 64
        && sqh.smvd_enable_flag != 0
        && smvd_apply_flag(fw.ph)
        && num_act0 > 0
        && num_act1 > 0
    {
        if let (Some(ref0), Some(ref1)) = (fw.dpb.ref_pic(0, 0), fw.dpb.ref_pic(1, 0)) {
            let modes: &[u8] = if sqh.amvr_enable_flag != 0 {
                amvr_mode_list(fw.params.amvr_max_modes)
            } else {
                &[0u8]
            };
            let rdo_k = if sqh.amvr_enable_flag != 0 && fw.params.amvr_max_modes >= 5 {
                2usize
            } else {
                1usize
            };
            let mut top_smvd = [(0u8, [Mv::ZERO; 2]); 2];
            let mut top_cost = [1e30_f64; 2];
            let mut top_cnt = 0usize;

            for &amvr in modes {
                let mvp0 = derive_mvp_with_amvr(
                    rec_pic,
                    fw.dpb,
                    x,
                    y,
                    w,
                    h,
                    0,
                    0,
                    fw.patch_id,
                    amvr,
                );
                let mvp1 = derive_mvp_with_amvr(
                    rec_pic,
                    fw.dpb,
                    x,
                    y,
                    w,
                    h,
                    1,
                    0,
                    fw.patch_id,
                    amvr,
                );
                let d0x = bi_seed0.x as i32 - mvp0.x as i32;
                let d0y = bi_seed0.y as i32 - mvp0.y as i32;
                let d1x = bi_seed1.x as i32 - mvp1.x as i32;
                let d1y = bi_seed1.y as i32 - mvp1.y as i32;
                let seeds = [
                    (rounding_shift((d0x - d1x) >> 1, amvr), rounding_shift((d0y - d1y) >> 1, amvr)),
                    (rounding_shift(d0x, amvr), rounding_shift(d0y, amvr)),
                    (rounding_shift(-d1x, amvr), rounding_shift(-d1y, amvr)),
                ];
                let refine_iters = fw.params.bi_refine_iters.max(1);
                let Some((smv0, smv1, scost)) = me_search_smvd_fast(
                    fw.orig_pic,
                    ref0,
                    ref1,
                    x,
                    y,
                    w,
                    h,
                    mvp0,
                    mvp1,
                    amvr,
                    &seeds,
                    sqh.bit_depth,
                    fw.lambda_sad,
                    refine_iters,
                    fw.pir_max_ref_x,
                    &mut scratch.me,
                ) else {
                    continue;
                };
                let amvr_pen = if sqh.amvr_enable_flag != 0 {
                    ((amvr as f64) + if amvr < 4 { 1.0 } else { 0.0 }) * fw.lambda_sad
                } else {
                    0.0
                };
                let tot = scost as f64 + amvr_pen;
                if top_cnt < rdo_k || tot < top_cost[top_cnt - 1] {
                    let mut pos = if top_cnt < rdo_k {
                        let p = top_cnt;
                        top_cnt += 1;
                        p
                    } else {
                        rdo_k - 1
                    };
                    top_smvd[pos] = (amvr, [smv0, smv1]);
                    top_cost[pos] = tot;
                    while pos > 0 && top_cost[pos] < top_cost[pos - 1] {
                        top_cost.swap(pos, pos - 1);
                        top_smvd.swap(pos, pos - 1);
                        pos -= 1;
                    }
                }
            }

            let mut best_smvd: Option<(CuInfo, f64)> = None;
            for &(amvr_idx, mv_pair) in &top_smvd[..top_cnt] {
                let mut cand = CuInfo::default();
                cand.x = x;
                cand.y = y;
                cand.w = w;
                cand.h = h;
                cand.depth = depth;
                cand.tree_comp = tree_comp;
                cand.cons_pred = cons_pred;
                cand.pred_mode = PredMode::Inter;
                cand.inter_dir = InterDir::Bi;
                cand.ref_idx = [0, 0];
                cand.mv = mv_pair;
                cand.amvr_idx = amvr_idx;
                cand.smvd_flag = true;
                cand.ctp_zero_flag = u8::from(side_gt_64);
                cand.qp_delta = cu_qp_delta;

                let b0 = base_bits_q8;
                let (cost, dist) = eval_inter_cand(
                    &fw_s,
                    ae_rdo,
                    &rdo_mark,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    &cand,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                has_valid_inter = true;
                if side_gt_64 {
                    if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                        best_nores = Some((cand, cost, dist, dbits));
                    }
                } else if track_top2 {
                    top2.push(cand, cost);
                }
                if best_smvd.is_none_or(|(_, bc)| cost < bc) {
                    best_smvd = Some((cand, cost));
                }
                if !side_gt_64 && best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                    let cbf_y = scratch.last_cu.cbf[0];
                    best_res_inter = Some((cand, cost, cbf_y));
                    if need_sbt_cache && cbf_y != 0 {
                        snapshot_sbt_base(scratch, w, h, has_chroma);
                    }
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_inter_sse = dist;
                    best_bits_q8 = dbits;
                    best_cu = cand;
                    best_is_last = true;
                } else {
                    best_is_last = false;
                }
            }
            /* BGC RDO on best SMVD Bi CU (Table 35: bgc_flag coexists with SMVD) */
            if sqh.bgc_enable_flag != 0 && area >= 256 {
                if let Some((base_smvd, _)) = best_smvd {
                    let try_bgc = screen_bgc_regular(&fw_s, scratch, &base_smvd);
                    for bgc_idx in 0u8..2u8 {
                        if !try_bgc[bgc_idx as usize] {
                            continue;
                        }
                        let mut cand = base_smvd;
                        cand.bgc_flag = 1;
                        cand.bgc_idx = bgc_idx;
                        let b0 = base_bits_q8;
                        let (cost, dist) = eval_inter_cand(
                            &fw_s,
                            ae_rdo,
                            &rdo_mark,
                            state,
                            &state_saved,
                            scratch,
                            rec_pic,
                            &cand,
                        );
                        let dbits = ae_rdo.bits_q8() - b0;
                        if side_gt_64 {
                            if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                                best_nores = Some((cand, cost, dist, dbits));
                            }
                        } else if track_top2 {
                            top2.push(cand, cost);
                        }
                        if !side_gt_64 && best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                            let cbf_y = scratch.last_cu.cbf[0];
                            best_res_inter = Some((cand, cost, cbf_y));
                            if need_sbt_cache && cbf_y != 0 {
                                snapshot_sbt_base(scratch, w, h, has_chroma);
                            }
                        }
                        if cost < best_cost {
                            best_cost = cost;
                            best_inter_sse = dist;
                            best_bits_q8 = dbits;
                            best_cu = cand;
                            best_is_last = true;
                        } else {
                            best_is_last = false;
                        }
                    }
                }
            }
        }
    }

    /* 2a-aff. Affine Inter AMVP (4-Parameter L0/L1/Bi, requires W >= 16 && H >= 16)
     * P1: Controlled by affine_search_level (0=merge-only, 1=gated+fast 1..2 AMVR, 2=full 3 AMVR)
     *     and accelerated by per-LCU affine CPMV cache (re-snapped + MemoryAccess/PIR verified). */
    let run_affine_inter = sqh.affine_enable_flag != 0
        && w >= 16
        && h >= 16
        && fw.params.affine_search_level > 0
        && (fw.params.affine_search_level >= 2
            || (best_cu.pred_mode != PredMode::Skip
                && best_res_inter.is_some_and(|(_, _, cbf_y)| cbf_y != 0)));
    if run_affine_inter {
        let aff_amvr_modes: &[u8] = if sqh.amvr_enable_flag == 0 || fw.params.affine_amvr_modes <= 1 {
            &[0u8]
        } else if fw.params.affine_amvr_modes == 2 {
            &[0u8, 2]
        } else {
            &[0u8, 1, 2]
        };
        let uni_sub_size = if fw.ph.affine_subblock_size_flag != 0 {
            8usize
        } else {
            4usize
        };
        let uni_n_sb = (w / uni_sub_size) * (h / uni_sub_size);

        let mut best_aff_l0: Option<(u8, [[i32; 2]; 2], f64)> = None;
        if num_act0 > 0 && fw.dpb.ref_pic(0, best_r0).is_some() {
            if fw.params.cu_cache_enable {
                if let Some(ce) = scratch.lcu_cache.get(fw.lcu_x0, fw.lcu_y0, x, y, w, h) {
                    if ce.has_aff_l0 && ce.aff_r0 == best_r0 as u8 {
                        let amvr_i = ce.aff_amvr0;
                        let mvr = affine_amvr_shift(amvr_i);
                        let mvp0 = derive_affine_mvp(
                            rec_pic, fw.dpb, x, y, w, h, 0, best_r0 as i8, fw.patch_id, amvr_i,
                        );
                        let mut snapped = [[0i32; 2]; 2];
                        for cp in 0..2 {
                            for axis in 0..2 {
                                let dq = rounding_shift(ce.aff_cp0[cp][axis] - mvp0[cp][axis], mvr);
                                snapped[cp][axis] = clip3(-131072, 131071, mvp0[cp][axis] + (dq << mvr));
                            }
                        }
                        let cp3 = [snapped[0], snapped[1], [0, 0]];
                        if check_affine_memory_access(w, h, 2, &cp3) {
                            derive_affine_subblock_mvs(
                                w, h, uni_sub_size, 2, &cp3, &mut scratch.affine_mv_l0[..uni_n_sb],
                            );
                            if affine_subblocks_respect_pir(
                                x, w, h, uni_sub_size, &scratch.affine_mv_l0[..uni_n_sb], fw.pir_max_ref_x,
                            ) {
                                best_aff_l0 = Some((amvr_i, snapped, 0.0));
                            }
                        }
                    }
                }
            }
            if best_aff_l0.is_none() {
                for &amvr_i in aff_amvr_modes {
                    if let Some((cp, sc)) = search_affine_inter_uni(
                        &fw_s,
                        rec_pic,
                        scratch,
                        x,
                        y,
                        w,
                        h,
                        0,
                        best_r0 as i8,
                        best_mv0,
                        None,
                        amvr_i,
                    ) {
                        let amvr_pen = if sqh.amvr_enable_flag != 0 {
                            ((amvr_i as f64) + 1.0) * fw.lambda_sad
                        } else {
                            0.0
                        };
                        let tot = sc + amvr_pen;
                        if best_aff_l0.is_none_or(|(_, _, bc)| tot < bc) {
                            best_aff_l0 = Some((amvr_i, cp, tot));
                        }
                    }
                }
                if fw.params.cu_cache_enable {
                    if let Some((amvr_i, cp0, _)) = best_aff_l0 {
                        if let Some(ce) = scratch.lcu_cache.entry_mut(fw.lcu_x0, fw.lcu_y0, x, y, w, h) {
                            ce.has_aff_l0 = true;
                            ce.aff_r0 = best_r0 as u8;
                            ce.aff_amvr0 = amvr_i;
                            ce.aff_cp0 = cp0;
                        }
                    }
                }
            }
            if let Some((amvr_i, cp0, _)) = best_aff_l0 {
                let mut cand = CuInfo::default();
                cand.x = x;
                cand.y = y;
                cand.w = w;
                cand.h = h;
                cand.depth = depth;
                cand.tree_comp = tree_comp;
                cand.cons_pred = cons_pred;
                cand.pred_mode = PredMode::Inter;
                cand.inter_dir = InterDir::L0;
                cand.ref_idx = [best_r0 as i8, -1];
                cand.affine_flag = true;
                cand.affine_amvr_idx = amvr_i;
                cand.affine_cpmv[0] = cp0;
                cand.smvd_flag = false;
                cand.ctp_zero_flag = u8::from(side_gt_64);
                cand.qp_delta = cu_qp_delta;

                let b0 = base_bits_q8;
                let (cost, dist) = eval_inter_cand(
                    &fw_s,
                    ae_rdo,
                    &rdo_mark,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    &cand,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                has_valid_inter = true;
                if side_gt_64 {
                    if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                        best_nores = Some((cand, cost, dist, dbits));
                    }
                } else if track_top2 {
                    top2.push(cand, cost);
                }
                if !side_gt_64 && best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                    let cbf_y = scratch.last_cu.cbf[0];
                    best_res_inter = Some((cand, cost, cbf_y));
                    if need_sbt_cache && cbf_y != 0 {
                        snapshot_sbt_base(scratch, w, h, has_chroma);
                    }
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_inter_sse = dist;
                    best_bits_q8 = dbits;
                    best_cu = cand;
                    best_is_last = true;
                } else {
                    best_is_last = false;
                }
            }
        }

        let mut best_aff_l1: Option<(u8, [[i32; 2]; 2], f64)> = None;
        if is_b && num_act1 > 0 && fw.dpb.ref_pic(1, best_r1).is_some() {
            if fw.params.cu_cache_enable {
                if let Some(ce) = scratch.lcu_cache.get(fw.lcu_x0, fw.lcu_y0, x, y, w, h) {
                    if ce.has_aff_l1 && ce.aff_r1 == best_r1 as u8 {
                        let amvr_i = ce.aff_amvr1;
                        let mvr = affine_amvr_shift(amvr_i);
                        let mvp1 = derive_affine_mvp(
                            rec_pic, fw.dpb, x, y, w, h, 1, best_r1 as i8, fw.patch_id, amvr_i,
                        );
                        let mut snapped = [[0i32; 2]; 2];
                        for cp in 0..2 {
                            for axis in 0..2 {
                                let dq = rounding_shift(ce.aff_cp1[cp][axis] - mvp1[cp][axis], mvr);
                                snapped[cp][axis] = clip3(-131072, 131071, mvp1[cp][axis] + (dq << mvr));
                            }
                        }
                        let cp3 = [snapped[0], snapped[1], [0, 0]];
                        if check_affine_memory_access(w, h, 2, &cp3) {
                            derive_affine_subblock_mvs(
                                w, h, uni_sub_size, 2, &cp3, &mut scratch.affine_mv_l1[..uni_n_sb],
                            );
                            if affine_subblocks_respect_pir(
                                x, w, h, uni_sub_size, &scratch.affine_mv_l1[..uni_n_sb], fw.pir_max_ref_x,
                            ) {
                                best_aff_l1 = Some((amvr_i, snapped, 0.0));
                            }
                        }
                    }
                }
            }
            if best_aff_l1.is_none() {
                for &amvr_i in aff_amvr_modes {
                    if let Some((cp, sc)) = search_affine_inter_uni(
                        &fw_s,
                        rec_pic,
                        scratch,
                        x,
                        y,
                        w,
                        h,
                        1,
                        best_r1 as i8,
                        best_mv1,
                        None,
                        amvr_i,
                    ) {
                        let amvr_pen = if sqh.amvr_enable_flag != 0 {
                            ((amvr_i as f64) + 1.0) * fw.lambda_sad
                        } else {
                            0.0
                        };
                        let tot = sc + amvr_pen;
                        if best_aff_l1.is_none_or(|(_, _, bc)| tot < bc) {
                            best_aff_l1 = Some((amvr_i, cp, tot));
                        }
                    }
                }
                if fw.params.cu_cache_enable {
                    if let Some((amvr_i, cp1, _)) = best_aff_l1 {
                        if let Some(ce) = scratch.lcu_cache.entry_mut(fw.lcu_x0, fw.lcu_y0, x, y, w, h) {
                            ce.has_aff_l1 = true;
                            ce.aff_r1 = best_r1 as u8;
                            ce.aff_amvr1 = amvr_i;
                            ce.aff_cp1 = cp1;
                        }
                    }
                }
            }
            if let Some((amvr_i, cp1, _)) = best_aff_l1 {
                let mut cand = CuInfo::default();
                cand.x = x;
                cand.y = y;
                cand.w = w;
                cand.h = h;
                cand.depth = depth;
                cand.tree_comp = tree_comp;
                cand.cons_pred = cons_pred;
                cand.pred_mode = PredMode::Inter;
                cand.inter_dir = InterDir::L1;
                cand.ref_idx = [-1, best_r1 as i8];
                cand.affine_flag = true;
                cand.affine_amvr_idx = amvr_i;
                cand.affine_cpmv[1] = cp1;
                cand.smvd_flag = false;
                cand.ctp_zero_flag = u8::from(side_gt_64);
                cand.qp_delta = cu_qp_delta;

                let b0 = base_bits_q8;
                let (cost, dist) = eval_inter_cand(
                    &fw_s,
                    ae_rdo,
                    &rdo_mark,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    &cand,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                has_valid_inter = true;
                if side_gt_64 {
                    if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                        best_nores = Some((cand, cost, dist, dbits));
                    }
                } else if track_top2 {
                    top2.push(cand, cost);
                }
                if !side_gt_64 && best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                    let cbf_y = scratch.last_cu.cbf[0];
                    best_res_inter = Some((cand, cost, cbf_y));
                    if need_sbt_cache && cbf_y != 0 {
                        snapshot_sbt_base(scratch, w, h, has_chroma);
                    }
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_inter_sse = dist;
                    best_bits_q8 = dbits;
                    best_cu = cand;
                    best_is_last = true;
                } else {
                    best_is_last = false;
                }
            }
        }

        /* Bi-pred 4-parameter Affine Inter AMVP (uses 8x8 subblocks per Sec 9.5.7.4.2) */
        if is_b && area >= 64 {
            if let (Some((amvr0, raw_cp0, _)), Some((_, raw_cp1, _))) = (best_aff_l0, best_aff_l1) {
                let bi_amvr = amvr0;
                let mvr = affine_amvr_shift(bi_amvr);
                let mvp0 = derive_affine_mvp(
                    rec_pic,
                    fw.dpb,
                    x,
                    y,
                    w,
                    h,
                    0,
                    best_r0 as i8,
                    fw.patch_id,
                    bi_amvr,
                );
                let mvp1 = derive_affine_mvp(
                    rec_pic,
                    fw.dpb,
                    x,
                    y,
                    w,
                    h,
                    1,
                    best_r1 as i8,
                    fw.patch_id,
                    bi_amvr,
                );
                let mut cp0 = [[0i32; 2]; 2];
                let mut cp1 = [[0i32; 2]; 2];
                for cp in 0..2 {
                    for axis in 0..2 {
                        let d0 = rounding_shift(raw_cp0[cp][axis] - mvp0[cp][axis], mvr);
                        cp0[cp][axis] = clip3(-131072, 131071, mvp0[cp][axis] + (d0 << mvr));
                        let d1 = rounding_shift(raw_cp1[cp][axis] - mvp1[cp][axis], mvr);
                        cp1[cp][axis] = clip3(-131072, 131071, mvp1[cp][axis] + (d1 << mvr));
                    }
                }
                let cp0_3 = [cp0[0], cp0[1], [0, 0]];
                let cp1_3 = [cp1[0], cp1[1], [0, 0]];
                if check_affine_memory_access(w, h, 2, &cp0_3)
                    && check_affine_memory_access(w, h, 2, &cp1_3)
                {
                    let n_sb = (w / 8) * (h / 8);
                    derive_affine_subblock_mvs(
                        w,
                        h,
                        8,
                        2,
                        &cp0_3,
                        &mut scratch.affine_mv_l0[..n_sb],
                    );
                    derive_affine_subblock_mvs(
                        w,
                        h,
                        8,
                        2,
                        &cp1_3,
                        &mut scratch.affine_mv_l1[..n_sb],
                    );
                    if affine_subblocks_respect_pir(
                        x,
                        w,
                        h,
                        8,
                        &scratch.affine_mv_l0[..n_sb],
                        fw.pir_max_ref_x,
                    ) && affine_subblocks_respect_pir(
                        x,
                        w,
                        h,
                        8,
                        &scratch.affine_mv_l1[..n_sb],
                        fw.pir_max_ref_x,
                    ) {
                        let mut base_aff_bi = CuInfo::default();
                        base_aff_bi.x = x;
                        base_aff_bi.y = y;
                        base_aff_bi.w = w;
                        base_aff_bi.h = h;
                        base_aff_bi.depth = depth;
                        base_aff_bi.tree_comp = tree_comp;
                        base_aff_bi.cons_pred = cons_pred;
                        base_aff_bi.pred_mode = PredMode::Inter;
                        base_aff_bi.inter_dir = InterDir::Bi;
                        base_aff_bi.ref_idx = [best_r0 as i8, best_r1 as i8];
                        base_aff_bi.affine_flag = true;
                        base_aff_bi.affine_amvr_idx = bi_amvr;
                        base_aff_bi.affine_cpmv[0] = cp0;
                        base_aff_bi.affine_cpmv[1] = cp1;
                        base_aff_bi.smvd_flag = false;
                        base_aff_bi.ctp_zero_flag = u8::from(side_gt_64);
                        base_aff_bi.qp_delta = cu_qp_delta;

                        let try_bgc = if sqh.bgc_enable_flag != 0 && area >= 256 {
                            screen_bgc_affine(&fw_s, scratch, &base_aff_bi, 8)
                        } else {
                            [false, false]
                        };
                        let bgc_trials = [
                            (true, 0u8, 0u8),
                            (try_bgc[0], 1u8, 0u8),
                            (try_bgc[1], 1u8, 1u8),
                        ];
                        for &(run_t, bf, bi) in &bgc_trials {
                            if !run_t {
                                continue;
                            }
                            let mut cand = base_aff_bi;
                            cand.bgc_flag = bf;
                            cand.bgc_idx = bi;
                            let b0 = base_bits_q8;
                            let (cost, dist) = eval_inter_cand(
                                &fw_s,
                                ae_rdo,
                                &rdo_mark,
                                state,
                                &state_saved,
                                scratch,
                                rec_pic,
                                &cand,
                            );
                            let dbits = ae_rdo.bits_q8() - b0;
                            has_valid_inter = true;
                            if side_gt_64 {
                                if best_nores.is_none_or(|(_, bc, _, _)| cost < bc) {
                                    best_nores = Some((cand, cost, dist, dbits));
                                }
                            } else if track_top2 {
                                top2.push(cand, cost);
                            }
                            if !side_gt_64 && best_res_inter.is_none_or(|(_, bc, _)| cost < bc) {
                                let cbf_y = scratch.last_cu.cbf[0];
                                best_res_inter = Some((cand, cost, cbf_y));
                                if need_sbt_cache && cbf_y != 0 {
                                    snapshot_sbt_base(scratch, w, h, has_chroma);
                                }
                            }
                            if cost < best_cost {
                                best_cost = cost;
                                best_inter_sse = dist;
                                best_bits_q8 = dbits;
                                best_cu = cand;
                                best_is_last = true;
                            } else {
                                best_is_last = false;
                            }
                        }
                    }
                }
            }
        }
    }

    /* 2b. Inter IST (DST-VII) & SBT (Sub-Block Transform) RDO on best residual-capable Inter CU
     * P0-3 / P1: Gate on !best_is_skip && base_cbf_y != 0, honor sbt_modes_mask (Half vs All),
     * and reuse cached pred_y + chroma recon/coeffs (zero repeat Inter/Chroma MC/TQ). */
    if let Some((base_inter, base_res_cost, base_cbf_y)) = best_res_inter {
        let try_ist = sqh.ist_enable_flag != 0
            && fw.params.try_ist_top_k > 0
            && !side_gt_64
            && w < 32
            && h < 32;
        let try_sbt = sqh.sbt_enable_flag != 0
            && fw.params.try_sbt
            && fw.params.sbt_modes_mask != 0
            && !side_gt_64
            && w <= 64
            && h <= 64
            && (w > 4 || h > 4);
        let res_competitive = fw.params.tree_prune_level < 2 || base_res_cost <= best_cost * 1.06;
        if (try_ist || try_sbt) && best_cu.pred_mode != PredMode::Skip && base_cbf_y != 0 && res_competitive {
            let orig_y = &fw.orig_pic.y_buf[fw.orig_pic.y_offset(x as isize, y as isize)..];
            sub_block(
                orig_y,
                fw.orig_pic.stride_y,
                &scratch.sbt_base.pred_y[..area],
                w,
                &mut scratch.res_in[..area],
                w,
                w,
                h,
            );

            if try_ist {
                let mut cand = base_inter;
                cand.sbt_info = 0;
                cand.ist_tu_flag = 1;
                let b0 = base_bits_q8;
                let (cost, dist) = eval_inter_luma_tq_only(
                    &fw_s,
                    ae_rdo,
                    &rdo_mark,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    1,
                    0,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                if track_top2 {
                    top2.push(cand, cost);
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_inter_sse = dist;
                    best_bits_q8 = dbits;
                    best_cu = cand;
                    best_is_last = true;
                } else {
                    best_is_last = false;
                }
            }

            if try_sbt {
                let max_ratio = sqh.max_part_ratio as usize;
                let allow_half = (fw.params.sbt_modes_mask & 1) != 0;
                let allow_quad = (fw.params.sbt_modes_mask & 2) != 0;
                let sbt_ver_half = allow_half && w >= 8 && h * 2 <= w * max_ratio;
                let sbt_ver_quad = allow_quad && w >= 16 && h * 4 <= w * max_ratio;
                let sbt_hor_half = allow_half && h >= 8 && w * 2 <= h * max_ratio;
                let sbt_hor_quad = allow_quad && h >= 16 && w * 4 <= h * max_ratio;

                let modes = [
                    (sbt_ver_half, 0u8, 0u8),
                    (sbt_hor_half, 0u8, 1u8),
                    (sbt_ver_quad, 1u8, 0u8),
                    (sbt_hor_quad, 1u8, 1u8),
                ];
                for &(allowed, quad, dir) in &modes {
                    if !allowed {
                        continue;
                    }
                    for pos in 0u8..2u8 {
                        let sinfo = sbt_info_pack(quad, dir, pos);
                        let mut cand = base_inter;
                        cand.ist_tu_flag = 0;
                        cand.sbt_info = sinfo;
                        let b0 = base_bits_q8;
                        let (cost, dist) = eval_inter_luma_tq_only(
                            &fw_s,
                            ae_rdo,
                            &rdo_mark,
                            state,
                            &state_saved,
                            scratch,
                            rec_pic,
                            0,
                            sinfo,
                        );
                        let dbits = ae_rdo.bits_q8() - b0;
                        if track_top2 {
                            top2.push(cand, cost);
                        }
                        if cost < best_cost {
                            best_cost = cost;
                            best_inter_sse = dist;
                            best_bits_q8 = dbits;
                            best_cu = cand;
                            best_is_last = true;
                        } else {
                            best_is_last = false;
                        }
                    }
                }
            }
        }
    }

    /* 3. Intra fallback (only if side <= 64, cons_pred != ConsPred::Inter, and calibrated threshold allows) */
    let intra_skip_mult = if best_cu.pred_mode == PredMode::Skip && fw.params.tree_prune_level >= 2 {
        1.5
    } else if fw.params.tree_prune_level >= 2 && best_res_inter.is_some_and(|(_, _, cbf)| cbf == 0) {
        1.15
    } else {
        0.85
    };
    let skip_intra_fast = !fw.is_placebo
        && has_valid_inter
        && fw.params.intra_in_inter_thresh > 0.0
        && (best_inter_sse as f64)
            <= fw.params.intra_in_inter_thresh * fw.lambda_sse * ((area as f64) * intra_skip_mult);

    let isc_pool_entry = isc_pool.len();
    if !side_gt_64 && cons_pred != ConsPred::Inter && !skip_intra_fast {
        ae_rdo.rdo_restore(&rdo_mark);
        *state = state_saved.clone();
        clear_scu_region(rec_pic, x, y, w, h);

        let (intra_cu, intra_cost, intra_dist, intra_bits_q8, intra_committed) = search_intra_cu(
            fw,
            ae_rdo,
            state,
            scratch,
            rec_pic,
            isc_pool,
            x,
            y,
            w,
            h,
            depth,
            tree_comp,
            cons_pred,
            false,
            if track_top2 { Some(&mut top2) } else { None },
        );
        if intra_cu.pred_mode == PredMode::Isc && best_nores.is_none_or(|(_, bc, _, _)| intra_cost < bc) {
            best_nores = Some((intra_cu, intra_cost, intra_dist, intra_bits_q8));
        }
        if intra_cost < best_cost {
            best_cost = intra_cost;
            best_inter_sse = intra_dist;
            best_bits_q8 = intra_bits_q8;
            best_cu = intra_cu;
            best_is_last = intra_committed;
        } else {
            isc_pool.truncate(isc_pool_entry);
            best_is_last = false;
        }
    }

    /* 4. P1 Unified Two-Stage RDOQ Refinement Pass (WinnerOnly: 1 pass; Top2: up to 2 passes) */
    if two_stage_rdoq {
        if fw.rdoq_mode == RdoqMode::WinnerOnly {
            if !matches!(best_cu.pred_mode, PredMode::Skip | PredMode::Isc)
                && !side_gt_64
                && best_cu.ctp_zero_flag == 0
            {
                ae_rdo.rdo_restore(&rdo_mark);
                *state = state_saved.clone();
                clear_scu_region(rec_pic, x, y, w, h);
                let b0 = ae_rdo.bits_q8();
                let dist = encode_and_commit_cu(fw, ae_rdo, state, scratch, rec_pic, &best_cu, isc_pool);
                let dbits = ae_rdo.bits_q8() - b0;
                let cost = calc_cu_rd_dist(fw, rec_pic, x, y, w, h, tree_comp, dist)
                    + fw.lambda_sse * (dbits as f64 * (1.0 / 256.0));
                best_cost = cost;
                best_inter_sse = dist;
                best_bits_q8 = dbits;
                best_is_last = true;
                if let Some((ncu, ncost, ndist, nbits)) = best_nores {
                    if ncost < best_cost {
                        best_cu = ncu;
                        best_cost = ncost;
                        best_inter_sse = ndist;
                        best_bits_q8 = nbits;
                        best_is_last = false;
                    }
                }
            }
        } else if fw.rdoq_mode == RdoqMode::Top2 && top2.cnt > 0 {
            if let Some((ncu, ncost, ndist, nbits)) = best_nores {
                best_cu = ncu;
                best_cost = ncost;
                best_inter_sse = ndist;
                best_bits_q8 = nbits;
                best_is_last = false;
            } else {
                best_cost = 1e30_f64;
                best_is_last = false;
            }
            for i in 0..top2.cnt {
                let cand = top2.cands[i].0;
                ae_rdo.rdo_restore(&rdo_mark);
                *state = state_saved.clone();
                clear_scu_region(rec_pic, x, y, w, h);
                let b0 = ae_rdo.bits_q8();
                let dist = encode_and_commit_cu(fw, ae_rdo, state, scratch, rec_pic, &cand, isc_pool);
                let dbits = ae_rdo.bits_q8() - b0;
                let cost = calc_cu_rd_dist(fw, rec_pic, x, y, w, h, tree_comp, dist)
                    + fw.lambda_sse * (dbits as f64 * (1.0 / 256.0));
                if cost < best_cost {
                    best_cost = cost;
                    best_inter_sse = dist;
                    best_bits_q8 = dbits;
                    best_cu = cand;
                    best_is_last = true;
                } else {
                    best_is_last = false;
                }
            }
        }
        if best_cu.pred_mode != PredMode::Isc {
            isc_pool.truncate(isc_pool_entry);
        }
    }

    if !best_is_last {
        /* Restore baseline state before returning (caller commits winning CU) */
        ae_rdo.rdo_rollback(rdo_mark);
        *state = state_saved;
        clear_scu_region(rec_pic, x, y, w, h);
    } else {
        ae_rdo.rdo_commit(rdo_mark);
    }

    (best_cu, best_cost, best_inter_sse, best_bits_q8, best_is_last)
}

/* =========================================================================
 * Recursive Coding Tree RDO Search (Table 34 + Appendix B.2)
 * ========================================================================= */

#[allow(clippy::too_many_arguments)]
fn search_tree_node(
    fw: &FrameWork<'_>,
    ae_rdo: &mut MaecEncoder,
    state: &mut TreeState,
    arena: &mut PlanArena,
    scratch: &mut EncScratch,
    rec_pic: &mut Avs3Pic,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    depth: i32,
    qt_allowed: bool,
    tree_comp: TreeComp,
    cons_pred: ConsPred,
    cost_limit: f64,
    mtt_depth: u8,
    forbid_split: SplitMode,
) -> f64 {
    let sqh = fw.sqh;
    let pic_w = sqh.pic_width_in_luma;
    let pic_h = sqh.pic_height_in_luma;
    let prune_lvl = fw.params.tree_prune_level;
    let use_ab = prune_lvl >= 1;
    let max_mtt_depth: u8 = fw.params.mtt_max_depth;
    let max_eqt_mtt_depth: u8 = match prune_lvl {
        0 => max_mtt_depth,
        1 => 1u8.min(max_mtt_depth),
        _ => 0,
    };

    let allow = get_allowed_splits(sqh, fw.ph.pic_type, x0, y0, w, h, depth, qt_allowed);

    /* Build legal candidate split list obeying Table 34 AND Appendix B.2 */
    let mut cand_splits = [SplitMode::None; 6];
    let mut num_splits = 0usize;

    let force_intra = fw.ph.pic_type == PicType::I || cons_pred == ConsPred::Intra || fw.pir_force_intra;

    if (fw.ph.pic_type == PicType::I || fw.pir_force_intra) && w == 128 && h == 128 && allow.allow_qt {
        /* Appendix B.2 mandatory: I-pic (or interior PIR Intra) 128x128 MUST use QT */
        cand_splits[num_splits] = SplitMode::Qt;
        num_splits += 1;
    } else if w == 128 && h == 64 {
        /* Appendix B.2: 128x64 if split MUST use BT_VER; in I-pic/PIR-Intra or boundary MUST split */
        if !allow.is_boundary && allow.allow_no_split && !force_intra {
            cand_splits[num_splits] = SplitMode::None;
            num_splits += 1;
        }
        cand_splits[num_splits] = SplitMode::BtVer;
        num_splits += 1;
    } else if w == 64 && h == 128 {
        /* Appendix B.2: 64x128 if split MUST use BT_HOR; in I-pic/PIR-Intra or boundary MUST split */
        if !allow.is_boundary && allow.allow_no_split && !force_intra {
            cand_splits[num_splits] = SplitMode::None;
            num_splits += 1;
        }
        cand_splits[num_splits] = SplitMode::BtHor;
        num_splits += 1;
    } else if allow.is_boundary {
        /* Forced boundary split per Table 34 */
        if allow.allow_qt {
            cand_splits[num_splits] = SplitMode::Qt;
            num_splits += 1;
        } else if allow.allow_bt_ver {
            cand_splits[num_splits] = SplitMode::BtVer;
            num_splits += 1;
        } else if allow.allow_bt_hor {
            cand_splits[num_splits] = SplitMode::BtHor;
            num_splits += 1;
        }
    } else {
        /* Normal interior node */
        let mut allow_leaf = allow.allow_no_split;
        if (w > 64 || h > 64) && force_intra {
            allow_leaf = false;
        }
        if allow_leaf {
            cand_splits[num_splits] = SplitMode::None;
            num_splits += 1;
        }

        /* Preset-driven RDO split exploration obeying Table 34 & Appendix B.2 */
        let p = &fw.params;
        let max_rdo_depth = p.max_rdo_depth;
        let bt_max_depth = if prune_lvl == 0 {
            p.max_rdo_depth
        } else if p.max_rdo_depth >= 6 {
            p.max_rdo_depth - 1
        } else {
            (p.max_rdo_depth - 1).max(2)
        };
        let eqt_max_depth = if prune_lvl == 0 {
            p.max_rdo_depth - 1
        } else if p.max_rdo_depth >= 6 {
            3
        } else {
            2
        };
        let min_eqt_sub = if prune_lvl >= 2 {
            p.min_cu_size_rdo
        } else {
            p.min_cu_size_rdo.min(4)
        };

        if depth < max_rdo_depth || num_splits == 0 {
            if allow.allow_qt && ((w >> 1) >= p.min_cu_size_rdo || num_splits == 0) {
                cand_splits[num_splits] = SplitMode::Qt;
                num_splits += 1;
            }
            if allow.allow_bt_hor
                && ((p.allow_bt
                    && w <= 64
                    && h <= 64
                    && (h >> 1) >= p.min_cu_size_rdo
                    && depth < bt_max_depth
                    && mtt_depth < max_mtt_depth
                    && forbid_split != SplitMode::BtHor)
                    || num_splits == 0)
            {
                cand_splits[num_splits] = SplitMode::BtHor;
                num_splits += 1;
            }
            if allow.allow_bt_ver
                && ((p.allow_bt
                    && w <= 64
                    && h <= 64
                    && (w >> 1) >= p.min_cu_size_rdo
                    && depth < bt_max_depth
                    && mtt_depth < max_mtt_depth
                    && forbid_split != SplitMode::BtVer)
                    || num_splits == 0)
            {
                cand_splits[num_splits] = SplitMode::BtVer;
                num_splits += 1;
            }
            if allow.allow_eqt_hor
                && p.allow_eqt
                && w <= p.max_eqt_size
                && h <= p.max_eqt_size
                && (h >> 2) >= min_eqt_sub
                && depth <= eqt_max_depth
                && mtt_depth <= max_eqt_mtt_depth
            {
                cand_splits[num_splits] = SplitMode::EqtHor;
                num_splits += 1;
            }
            if allow.allow_eqt_ver
                && p.allow_eqt
                && w <= p.max_eqt_size
                && h <= p.max_eqt_size
                && (w >> 2) >= min_eqt_sub
                && depth <= eqt_max_depth
                && mtt_depth <= max_eqt_mtt_depth
            {
                cand_splits[num_splits] = SplitMode::EqtVer;
                num_splits += 1;
            }
        }
    }

    /* Save baseline state at entry to this node via zero-alloc undo trail (skip when only 1 split option exists) */
    let entry_mark = if num_splits > 1 {
        Some(ae_rdo.rdo_checkpoint())
    } else {
        None
    };
    let state_entry = if num_splits > 1 {
        Some(state.clone())
    } else {
        None
    };
    let plan_start = arena.cur_plan_len;

    let has_bt_or_eqt = cand_splits[..num_splits]
        .iter()
        .any(|&s| matches!(s, SplitMode::BtHor | SplitMode::BtVer | SplitMode::EqtHor | SplitMode::EqtVer));
    let (grad_h, grad_v) = if prune_lvl >= 2 && has_bt_or_eqt {
        block_hv_gradient(fw.orig_pic, x0, y0, w, h)
    } else {
        (0, 0)
    };

    let mut best_cost = 1e30_f64;
    let mut best_valid = false;
    let mut best_len = 0usize;
    let mut best_idx = 0usize;
    let mut last_tested_si: Option<usize> = None;
    let mut early_stop = false;
    let mut skip_bt = false;
    let mut skip_eqt = false;
    let mut none_cost: Option<f64> = None;
    let mut qt_sub_costs = [0.0_f64; 4];
    let mut qt_sub_valid = false;
    let mut bt_hor_cost: Option<f64> = None;
    let mut bt_ver_cost: Option<f64> = None;
    let mut bt_hor_tried = false;
    let mut bt_ver_tried = false;
    let slot_d = (depth.max(0) as usize).min(MAX_PLAN_DEPTH - 1);

    for (si, &sp) in cand_splits[..num_splits].iter().enumerate() {
        if early_stop {
            break;
        }

        /* P1 Pre-split heuristic pruning (NEVER prune unless a valid candidate already exists) */
        if best_valid && prune_lvl >= 1 {
            let diff_hor = if qt_sub_valid {
                ((qt_sub_costs[0] + qt_sub_costs[1]) - (qt_sub_costs[2] + qt_sub_costs[3])).abs()
            } else {
                0.0
            };
            let diff_ver = if qt_sub_valid {
                ((qt_sub_costs[0] + qt_sub_costs[2]) - (qt_sub_costs[1] + qt_sub_costs[3])).abs()
            } else {
                0.0
            };
            match sp {
                SplitMode::BtHor => {
                    if skip_bt {
                        continue;
                    }
                    if prune_lvl >= 2 {
                        let ratio = if prune_lvl >= 3 { 16u64 } else { 22u64 };
                        if grad_h.saturating_mul(10) > grad_v.saturating_mul(ratio)
                            && (!qt_sub_valid || diff_ver >= diff_hor * 1.15)
                        {
                            continue;
                        }
                    }
                }
                SplitMode::BtVer => {
                    if skip_bt {
                        continue;
                    }
                    if prune_lvl >= 2 {
                        let ratio = if prune_lvl >= 3 { 16u64 } else { 22u64 };
                        if grad_v.saturating_mul(10) > grad_h.saturating_mul(ratio)
                            && (!qt_sub_valid || diff_hor >= diff_ver * 1.15)
                        {
                            continue;
                        }
                    }
                }
                SplitMode::EqtHor => {
                    if skip_eqt {
                        continue;
                    }
                    if prune_lvl >= 2 && bt_hor_tried && bt_ver_tried {
                        let min_bt = bt_hor_cost.unwrap_or(1e30).min(bt_ver_cost.unwrap_or(1e30));
                        if min_bt >= best_cost * 1.03 {
                            continue;
                        }
                    }
                    if let (Some(bh), Some(bv)) = (bt_hor_cost, bt_ver_cost) {
                        let dir_k = if prune_lvl >= 2 { 1.06 } else { 1.15 };
                        if bv * dir_k < bh {
                            continue;
                        }
                    }
                    if prune_lvl >= 2 && grad_h.saturating_mul(10) > grad_v.saturating_mul(18) {
                        continue;
                    }
                }
                SplitMode::EqtVer => {
                    if skip_eqt {
                        continue;
                    }
                    if prune_lvl >= 2 && bt_hor_tried && bt_ver_tried {
                        let min_bt = bt_hor_cost.unwrap_or(1e30).min(bt_ver_cost.unwrap_or(1e30));
                        if min_bt >= best_cost * 1.03 {
                            continue;
                        }
                    }
                    if let (Some(bh), Some(bv)) = (bt_hor_cost, bt_ver_cost) {
                        let dir_k = if prune_lvl >= 2 { 1.06 } else { 1.15 };
                        if bh * dir_k < bv {
                            continue;
                        }
                    }
                    if prune_lvl >= 2 && grad_v.saturating_mul(10) > grad_h.saturating_mul(18) {
                        continue;
                    }
                }
                SplitMode::None | SplitMode::Qt => {}
            }
        }

        /* Restore entry state for each split attempt (skip restore on first attempt) */
        if last_tested_si.is_some() {
            ae_rdo.rdo_restore(entry_mark.as_ref().unwrap());
            *state = state_entry.as_ref().unwrap().clone();
            clear_scu_region(rec_pic, x0, y0, w, h);
        }
        last_tested_si = Some(si);
        arena.cur_plan_len = plan_start;

        let need_cons = need_cons_pred_mode(fw.ph.pic_type, cons_pred, w, h, sp);
        let child_cons = if need_cons {
            if fw.pir_force_intra {
                ConsPred::Intra
            } else {
                /* Default to PRED_Inter_Only in Inter frames when splitting small blocks */
                ConsPred::Inter
            }
        } else {
            cons_pred
        };

        /* Emit split record */
        let split_rec_pos = arena.cur_plan_len;
        arena.cur_plan_len += 1;
        arena.cur_plan[split_rec_pos] = PlanRec {
            is_split: true,
            split: sp,
            child_cons,
            cu: CuInfo::default(),
        };

        let b_start = ae_rdo.bits_q8();
        cudqp_on_node(&mut state.cudqp, fw.ph, Some(fw.pht), x0, y0, w, h);
        cabac_encode_split(
            ae_rdo,
            sqh,
            Some(rec_pic),
            fw.ph.pic_type,
            fw.patch_id,
            x0,
            y0,
            w,
            h,
            depth,
            qt_allowed,
            sp,
            cons_pred,
            child_cons,
        );
        let split_bits = (ae_rdo.bits_q8() - b_start) as f64 * (1.0 / 256.0);
        let mut total_cost = fw.lambda_sse * split_bits;
        let cur_bound = if use_ab {
            best_cost.min(cost_limit)
        } else {
            best_cost
        };
        let mut pruned = use_ab && total_cost >= cur_bound;

        if sp == SplitMode::None {
            if !pruned {
                let (best_leaf, leaf_cost, leaf_dist, _leaf_bits_q8, already_committed) =
                    search_inter_and_intra_cu(
                        fw,
                        ae_rdo,
                        state,
                        scratch,
                        rec_pic,
                        &mut arena.isc_pool,
                        x0,
                        y0,
                        w,
                        h,
                        depth,
                        tree_comp,
                        cons_pred,
                    );

                /* Record winning leaf in plan */
                let cu_rec_pos = arena.cur_plan_len;
                arena.cur_plan_len += 1;
                arena.cur_plan[cu_rec_pos] = PlanRec {
                    is_split: false,
                    split: SplitMode::None,
                    child_cons: ConsPred::None,
                    cu: best_leaf,
                };

                let csse = if already_committed {
                    total_cost += leaf_cost;
                    leaf_dist
                } else {
                    let cb0 = ae_rdo.bits_q8();
                    let d = encode_and_commit_cu(
                        fw,
                        ae_rdo,
                        state,
                        scratch,
                        rec_pic,
                        &best_leaf,
                        &arena.isc_pool,
                    );
                    let cbits = (ae_rdo.bits_q8() - cb0) as f64 * (1.0 / 256.0);
                    total_cost += calc_cu_rd_dist(fw, rec_pic, x0, y0, w, h, tree_comp, d)
                        + fw.lambda_sse * cbits;
                    d
                };
                if fw.ph.picture_isc_os_enable_flag != 0 && tree_comp != TreeComp::Chroma {
                    scratch.isc_search.index_cu(rec_pic, x0, y0, w, h);
                }
                none_cost = Some(total_cost);
                if use_ab && total_cost >= cur_bound {
                    pruned = true;
                }

                /* P1 Skip / CBF==0 early split termination & neighbor-depth clamp (disabled on placebo) */
                if !fw.is_placebo {
                    let area_f = (w * h) as f64;
                    let bd_scale = (1u32 << (2 * (sqh.bit_depth - 8))) as f64;
                    let scu0 = (y0 >> 2) * rec_pic.scu_w + (x0 >> 2);
                    let cbf_zero = rec_pic.scu_hot[scu0].cbf_y() == 0;
                    let is_skip = best_leaf.pred_mode == PredMode::Skip;
                    let w_csse = (csse as f64) * calc_cu_aq_dist_weight(fw, x0, y0, w, h);

                    if (cbf_zero && w_csse <= 0.25 * bd_scale * area_f)
                        || (prune_lvl >= 1 && is_skip && w_csse <= 4.0 * fw.lambda_sse)
                        || (fw.params.skip_early_exit_scale > 0.0
                            && is_skip
                            && w_csse
                                <= fw.params.skip_early_exit_scale * fw.lambda_sse * (area_f * 0.25))
                    {
                        early_stop = true;
                    } else if prune_lvl >= 1 {
                        let size_att = if w >= 128 || h >= 128 {
                            0.12
                        } else if w >= 64 || h >= 64 {
                            0.25
                        } else {
                            1.0
                        };
                        let mse_k = match prune_lvl {
                            1 => 0.03,
                            2 => 0.08,
                            _ => 0.16,
                        };
                        let bits_k = match prune_lvl {
                            1 => 5.0,
                            2 => 8.0,
                            _ => 12.0,
                        };
                        if is_skip && w_csse <= (mse_k * size_att * area_f).max(bits_k) * fw.lambda_sse
                        {
                            early_stop = true;
                        } else if cbf_zero
                            && w <= 32
                            && h <= 32
                            && is_inter_mode(best_leaf.pred_mode as u8)
                            && w_csse <= (0.5 * mse_k * area_f).max(0.5 * bits_k) * fw.lambda_sse
                        {
                            early_stop = true;
                        } else if cbf_zero && w <= 32 && h <= 32 && prune_lvl >= 2 {
                            let intra_k = if prune_lvl >= 3 { 0.08 } else { 0.04 };
                            if w_csse <= (intra_k * area_f).max(4.0) * fw.lambda_sse {
                                early_stop = true;
                            }
                        }

                        /* Neighbor-depth clamp on fast/veryfast for tiny Inter CUs */
                        if !early_stop
                            && prune_lvl >= 3
                            && depth >= 2
                            && (w <= 8 || h <= 8)
                            && is_inter_mode(best_leaf.pred_mode as u8)
                            && x0 >= 4
                            && y0 >= 4
                        {
                            let l_scu = (y0 >> 2) * rec_pic.scu_w + ((x0 - 4) >> 2);
                            let t_scu = ((y0 - 4) >> 2) * rec_pic.scu_w + (x0 >> 2);
                            let h_l = rec_pic.scu_hot[l_scu];
                            let h_t = rec_pic.scu_hot[t_scu];
                            if h_l.is_avail(fw.patch_id)
                                && h_t.is_avail(fw.patch_id)
                                && h_l.cu_w() >= w
                                && h_l.cu_h() >= h
                                && h_t.cu_w() >= w
                                && h_t.cu_h() >= h
                            {
                                skip_bt = true;
                                skip_eqt = true;
                            }
                        }
                    }
                }
            }
        } else if !pruned {
            let occur4 = child_size_occur4(w, h, sp);
            let emit_chroma = occur4 && tree_comp == TreeComp::LumaChroma;
            let child_comp = if emit_chroma {
                TreeComp::Luma
            } else {
                tree_comp
            };

            let mut qt_children_done = 0usize;
            let next_mtt = if sp == SplitMode::Qt || allow.is_boundary || w == 128 || h == 128 {
                mtt_depth
            } else if matches!(sp, SplitMode::EqtHor | SplitMode::EqtVer)
                && prune_lvl >= 2
                && fw.params.min_cu_size_rdo >= 8
            {
                max_mtt_depth
            } else {
                mtt_depth.saturating_add(1)
            };
            macro_rules! run_child {
                ($cx:expr, $cy:expr, $cw:expr, $ch:expr, $cqt:expr, $cforbid:expr) => {{
                    let rem = if use_ab && cur_bound < 1e29 {
                        cur_bound - total_cost
                    } else {
                        1e30_f64
                    };
                    if rem <= 0.0 {
                        pruned = true;
                        1e30_f64
                    } else {
                        let cc = search_tree_node(
                            fw,
                            ae_rdo,
                            state,
                            arena,
                            scratch,
                            rec_pic,
                            $cx,
                            $cy,
                            $cw,
                            $ch,
                            depth + 1,
                            $cqt,
                            child_comp,
                            child_cons,
                            rem,
                            next_mtt,
                            $cforbid,
                        );
                        if cc >= 1e29 {
                            pruned = true;
                        } else {
                            total_cost += cc;
                            if total_cost >= cur_bound {
                                pruned = true;
                            }
                        }
                        cc
                    }
                }};
            }

            match sp {
                SplitMode::Qt => {
                    let hw = w >> 1;
                    let hh = h >> 1;
                    let c0 = run_child!(x0, y0, hw, hh, true, SplitMode::None);
                    qt_sub_costs[0] = c0;
                    qt_children_done = 1;
                    if !pruned && x0 + hw < pic_w {
                        let c1 = run_child!(x0 + hw, y0, hw, hh, true, SplitMode::None);
                        qt_sub_costs[1] = c1;
                        qt_children_done = 2;
                    }
                    if !pruned && y0 + hh < pic_h {
                        let c2 = run_child!(x0, y0 + hh, hw, hh, true, SplitMode::None);
                        qt_sub_costs[2] = c2;
                        qt_children_done = 3;
                    }
                    if !pruned && x0 + hw < pic_w && y0 + hh < pic_h {
                        let c3 = run_child!(x0 + hw, y0 + hh, hw, hh, true, SplitMode::None);
                        qt_sub_costs[3] = c3;
                        qt_children_done = 4;
                        if !pruned {
                            qt_sub_valid = true;
                        }
                    }
                }
                SplitMode::BtVer => {
                    let hw = w >> 1;
                    let c0_pos = arena.cur_plan_len;
                    let _ = run_child!(x0, y0, hw, h, false, SplitMode::None);
                    if !pruned && x0 + hw < pic_w {
                        let c1_forbid = if prune_lvl >= 1
                            && qt_allowed
                            && w == h
                            && c0_pos < arena.cur_plan_len
                            && arena.cur_plan[c0_pos].is_split
                            && arena.cur_plan[c0_pos].split == SplitMode::BtHor
                        {
                            SplitMode::BtHor
                        } else {
                            SplitMode::None
                        };
                        let _ = run_child!(x0 + hw, y0, hw, h, false, c1_forbid);
                    }
                }
                SplitMode::BtHor => {
                    let hh = h >> 1;
                    let c0_pos = arena.cur_plan_len;
                    let _ = run_child!(x0, y0, w, hh, false, SplitMode::None);
                    if !pruned && y0 + hh < pic_h {
                        let c1_forbid = if prune_lvl >= 1
                            && qt_allowed
                            && w == h
                            && c0_pos < arena.cur_plan_len
                            && arena.cur_plan[c0_pos].is_split
                            && arena.cur_plan[c0_pos].split == SplitMode::BtVer
                        {
                            SplitMode::BtVer
                        } else {
                            SplitMode::None
                        };
                        let _ = run_child!(x0, y0 + hh, w, hh, false, c1_forbid);
                    }
                }
                SplitMode::EqtVer => {
                    let qw = w >> 2;
                    let hw = w >> 1;
                    let hh = h >> 1;
                    let _ = run_child!(x0, y0, qw, h, false, SplitMode::None);
                    if !pruned {
                        let _ = run_child!(x0 + qw, y0, hw, hh, false, SplitMode::None);
                    }
                    if !pruned {
                        let _ = run_child!(x0 + qw, y0 + hh, hw, hh, false, SplitMode::None);
                    }
                    if !pruned {
                        let _ = run_child!(x0 + 3 * qw, y0, qw, h, false, SplitMode::None);
                    }
                }
                SplitMode::EqtHor => {
                    let qh = h >> 2;
                    let hw = w >> 1;
                    let hh = h >> 1;
                    let _ = run_child!(x0, y0, w, qh, false, SplitMode::None);
                    if !pruned {
                        let _ = run_child!(x0, y0 + qh, hw, hh, false, SplitMode::None);
                    }
                    if !pruned {
                        let _ = run_child!(x0 + hw, y0 + qh, hw, hh, false, SplitMode::None);
                    }
                    if !pruned {
                        let _ = run_child!(x0, y0 + 3 * qh, w, qh, false, SplitMode::None);
                    }
                }
                SplitMode::None => unreachable!(),
            }

            if !pruned && emit_chroma {
                let mut ch_cu = CuInfo::default();
                ch_cu.x = x0;
                ch_cu.y = y0;
                ch_cu.w = w;
                ch_cu.h = h;
                ch_cu.depth = depth;
                ch_cu.tree_comp = TreeComp::Chroma;
                ch_cu.cons_pred = ConsPred::None;

                let br_scu = ((y0 + h - 4) >> 2) * rec_pic.scu_w + ((x0 + w - 4) >> 2);
                let br_h = rec_pic.scu_hot[br_scu];
                let br_pm = br_h.pred_mode();
                if is_intra_like(br_pm) {
                    ch_cu.pred_mode = PredMode::Intra;
                    let dm_luma = if br_pm == PredMode::Ibc as u8 || br_pm == PredMode::Isc as u8 {
                        INTRA_DC
                    } else {
                        br_h.intra_mode
                    };
                    ch_cu.chroma_mode = select_chroma_intra_mode(
                        fw, ae_rdo, scratch, rec_pic, x0, y0, w, h, dm_luma, None,
                    );
                } else {
                    ch_cu.pred_mode = PredMode::Inter;
                }

                let ch_rec_pos = arena.cur_plan_len;
                arena.cur_plan_len += 1;
                arena.cur_plan[ch_rec_pos] = PlanRec {
                    is_split: false,
                    split: SplitMode::None,
                    child_cons: ConsPred::None,
                    cu: ch_cu,
                };

                let cb0 = ae_rdo.bits_q8();
                let csse = encode_and_commit_cu(
                    fw,
                    ae_rdo,
                    state,
                    scratch,
                    rec_pic,
                    &ch_cu,
                    &arena.isc_pool,
                );
                let cbits = (ae_rdo.bits_q8() - cb0) as f64 * (1.0 / 256.0);
                total_cost += calc_cu_rd_dist(fw, rec_pic, x0, y0, w, h, TreeComp::Chroma, csse)
                    + fw.lambda_sse * cbits;
                if use_ab && total_cost >= cur_bound {
                    pruned = true;
                }
            }

            /* Post-split QT/BT pruning signals */
            match sp {
                SplitMode::Qt => {
                    if prune_lvl >= 1 {
                        if let Some(nc) = none_cost {
                            if !pruned {
                                if prune_lvl >= 3 && total_cost > nc * 1.08 {
                                    early_stop = true;
                                } else if prune_lvl == 2 {
                                    if total_cost > nc * 1.12 {
                                        skip_eqt = true;
                                    }
                                    if total_cost > nc * 1.22 {
                                        early_stop = true;
                                    }
                                } else if prune_lvl == 1 && total_cost > nc * 1.25 {
                                    skip_eqt = true;
                                }
                            } else if prune_lvl >= 3 && qt_children_done <= 2 {
                                early_stop = true;
                            } else if prune_lvl == 2 {
                                if qt_children_done <= 1 {
                                    early_stop = true;
                                } else if qt_children_done <= 3 {
                                    skip_eqt = true;
                                }
                            }
                        }
                    }
                }
                SplitMode::BtHor => {
                    bt_hor_tried = true;
                    if !pruned {
                        bt_hor_cost = Some(total_cost);
                    }
                }
                SplitMode::BtVer => {
                    bt_ver_tried = true;
                    if !pruned {
                        bt_ver_cost = Some(total_cost);
                    }
                }
                _ => {}
            }
        }

        if !pruned && total_cost < best_cost && (!use_ab || total_cost < cost_limit) {
            best_cost = total_cost;
            best_valid = true;
            best_idx = si;
            best_len = arena.cur_plan_len - plan_start;
            if num_splits > 1 {
                arena.best_plan[slot_d][..best_len]
                    .copy_from_slice(&arena.cur_plan[plan_start..plan_start + best_len]);
            }
        }
    }

    if !best_valid {
        if let Some(m) = entry_mark {
            ae_rdo.rdo_rollback(m);
        }
        return 1e30_f64;
    }

    /* If the winning split was NOT the final tested split, restore & replay it into RDO state */
    if num_splits > 1 {
        let em = entry_mark.unwrap();
        arena.cur_plan[plan_start..plan_start + best_len]
            .copy_from_slice(&arena.best_plan[slot_d][..best_len]);
        arena.cur_plan_len = plan_start + best_len;

        if last_tested_si != Some(best_idx) {
            ae_rdo.rdo_restore(&em);
            *state = state_entry.unwrap();
            clear_scu_region(rec_pic, x0, y0, w, h);
            let mut cursor = plan_start;
            replay_tree_node(
                fw,
                ae_rdo,
                state,
                scratch,
                rec_pic,
                x0,
                y0,
                w,
                h,
                depth,
                qt_allowed,
                tree_comp,
                cons_pred,
                &arena.cur_plan,
                &arena.isc_pool,
                &mut cursor,
                None,
            );
            if fw.ph.picture_isc_os_enable_flag != 0 && tree_comp != TreeComp::Chroma {
                let iw = w.min(rec_pic.coded_w.saturating_sub(x0));
                let ih = h.min(rec_pic.coded_h.saturating_sub(y0));
                scratch.isc_search.index_cu(rec_pic, x0, y0, iw, ih);
            }
        }
        ae_rdo.rdo_commit(em);
    }

    best_cost
}

/* =========================================================================
 * Single-Pass Top-Down LCU Commit for `ultrafast` / `zl-ultrafast`
 * ========================================================================= */

#[inline]
fn fast_block_sad_luma(
    orig: &Avs3Pic,
    x: usize,
    y: usize,
    pred: &[Pel],
    pred_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    let o_off = orig.y_offset(x as isize, y as isize);
    sad_u16(&orig.y_buf[o_off..], orig.stride_y, pred, pred_stride, w, h)
}

/// Fast deterministic leaf mode selector for single-pass (`ultrafast` / `zl-ultrafast`).
/// Uses SAD/SATD + estimated mode/MV bits without `ae_rdo` or full TQ/ITQ trials.
/// Returns `(winning_cu, luma_sad_or_satd, est_bits)`.
#[allow(clippy::too_many_arguments)]
fn select_leaf_single_pass(
    fw: &FrameWork<'_>,
    state: &TreeState,
    scratch: &mut EncScratch,
    rec_pic: &Avs3Pic,
    isc_pool: &mut Vec<IscPart>,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    depth: i32,
    tree_comp: TreeComp,
    cons_pred: ConsPred,
) -> (CuInfo, u32, f64) {
    let sqh = fw.sqh;
    let bd = sqh.bit_depth;
    let bd_scale = (1u32 << (bd - 8).max(0)) as f64;
    let area = w * h;
    let side_gt_64 = w > 64 || h > 64;
    let force_intra =
        fw.ph.pic_type == PicType::I || cons_pred == ConsPred::Intra || fw.pir_force_intra;
    let cu_qp_delta = calc_cudqp_delta(fw, state, rec_pic, x, y, w, h);

    let mut best_cu = CuInfo::default();
    best_cu.x = x;
    best_cu.y = y;
    best_cu.w = w;
    best_cu.h = h;
    best_cu.depth = depth;
    best_cu.tree_comp = tree_comp;
    best_cu.cons_pred = cons_pred;
    best_cu.qp_delta = cu_qp_delta;

    let mut best_cost = 1e30_f64;
    let mut best_sad = u32::MAX;
    let mut best_est_bits = 8.0_f64;

    if !force_intra {
        /* 1. Fast Skip evaluation (legal only when area >= 64 and cons_pred != ConsPred::Intra) */
        if area >= 64 && cons_pred != ConsPred::Intra {
            let max_skip = fw.params.skip_top_k.clamp(1, 3);
            let mut skip_cands = [MotionCand::default(); 16];
            let n_skip = derive_skip_direct_cands(
                sqh,
                fw.ph,
                rec_pic,
                fw.dpb,
                &state.hmvp,
                x,
                y,
                w,
                h,
                fw.patch_id,
                &mut skip_cands,
            );
            let try_n = n_skip.min(max_skip);
            for (idx, cand) in skip_cands[..try_n].iter().enumerate() {
                if !cand_respects_pir(x, w, cand, fw.pir_max_ref_x) {
                    continue;
                }
                let mut cu = best_cu;
                cu.pred_mode = PredMode::Skip;
                cu.skip_idx = idx as u8;
                cu.sbtmvp_flag = u8::from(cand.is_sbtmvp);
                cu.inter_dir = cand.inter_dir;
                cu.mv = cand.mv;
                cu.ref_idx = cand.ref_idx;
                cu.sub_mv = cand.sub_mv;
                cu.sub_ref_idx = cand.sub_ref_idx;
                cu.bgc_flag = if sqh.bgc_enable_flag != 0
                    && !cand.is_sbtmvp
                    && cand.inter_dir == InterDir::Bi
                {
                    cand.bgc_flag
                } else {
                    0
                };
                cu.bgc_idx = if cu.bgc_flag != 0 {
                    cand.bgc_idx & 1
                } else {
                    0
                };

                inter_pred_cu_scratch(
                    fw.dpb,
                    &cu,
                    bd,
                    Some((&mut scratch.pred_y[..area], w)),
                    None,
                    None,
                    &mut scratch.me,
                );
                let d = fast_block_sad_luma(fw.orig_pic, x, y, &scratch.pred_y[..area], w, w, h);
                let est_b = 1.5 + (idx as f64) * 1.2;
                let cost = (d as f64) + fw.lambda_sad * est_b;
                if cost < best_cost {
                    best_cost = cost;
                    best_sad = d;
                    best_est_bits = est_b;
                    best_cu = cu;
                }
            }

            /* Fast UMVE Skip check when UMVE is enabled (e.g. zl-ultrafast --tune zl-scc) */
            if sqh.umve_enable_flag != 0
                && fw.params.umve_max_steps > 0
                && (best_sad as f64) > 1.2 * bd_scale * (area as f64)
            {
                let bases = derive_umve_bases(
                    sqh,
                    fw.ph,
                    rec_pic,
                    fw.dpb,
                    x,
                    y,
                    w,
                    h,
                    fw.patch_id,
                );
                let max_steps = fw.params.umve_max_steps.min(2);
                let base = &bases[0];
                for st in 0..max_steps {
                    for dir in 0..4usize {
                        let uc = apply_umve_offset(base, rec_pic, fw.dpb, st, dir);
                        if !cand_respects_pir(x, w, &uc, fw.pir_max_ref_x) {
                            continue;
                        }
                        let mut cu = best_cu;
                        cu.pred_mode = PredMode::Skip;
                        cu.umve_flag = 1;
                        cu.umve_mv_idx = 0;
                        cu.umve_step_idx = st as u8;
                        cu.umve_dir_idx = dir as u8;
                        cu.sbtmvp_flag = 0;
                        cu.inter_dir = uc.inter_dir;
                        cu.mv = uc.mv;
                        cu.ref_idx = uc.ref_idx;
                        cu.bgc_flag = if sqh.bgc_enable_flag != 0 && uc.inter_dir == InterDir::Bi {
                            uc.bgc_flag
                        } else {
                            0
                        };
                        cu.bgc_idx = if cu.bgc_flag != 0 {
                            uc.bgc_idx & 1
                        } else {
                            0
                        };

                        inter_pred_cu_scratch(
                            fw.dpb,
                            &cu,
                            bd,
                            Some((&mut scratch.pred_y[..area], w)),
                            None,
                            None,
                            &mut scratch.me,
                        );
                        let d = fast_block_sad_luma(
                            fw.orig_pic,
                            x,
                            y,
                            &scratch.pred_y[..area],
                            w,
                            w,
                            h,
                        );
                        let est_b = 5.5 + (st as f64);
                        let cost = (d as f64) + fw.lambda_sad * est_b;
                        if cost < best_cost {
                            best_cost = cost;
                            best_sad = d;
                            best_est_bits = est_b;
                            best_cu = cu;
                        }
                    }
                }
            }

            /* Ultra-fast skip early exit on clean static/background blocks */
            if best_cu.pred_mode == PredMode::Skip
                && (best_sad as f64) <= 1.25 * bd_scale * (area as f64)
            {
                return (best_cu, best_sad, best_est_bits);
            }
        }

        /* 2. Fast Uni-Inter L0 ME (and L1 on B-frames if active) */
        let try_lists: usize = if fw.ph.pic_type == PicType::B && fw.ph.num_ref_active[1] > 0 {
            2
        } else {
            1
        };
        for list in 0..try_lists {
            let Some(ref_pic) = fw.dpb.ref_pic(list, 0) else {
                continue;
            };
            let mvp = derive_mvp(rec_pic, fw.dpb, x, y, w, h, list, 0, fw.patch_id);
            let mut starts = [Mv::ZERO; 6];
            let mut n_starts = 0usize;
            starts[n_starts] = mvp;
            n_starts += 1;
            if mvp != Mv::ZERO {
                starts[n_starts] = Mv::ZERO;
                n_starts += 1;
            }
            if state.hmvp.cnt > 0 {
                let he = state.hmvp.list[state.hmvp.cnt - 1];
                if he.ref_idx[list] == 0 {
                    starts[n_starts] = he.mv[list];
                    n_starts += 1;
                }
            }

            let (me_mv, me_cost) = me_search_uni_fast(
                fw.orig_pic,
                ref_pic,
                x,
                y,
                w,
                h,
                mvp,
                &starts[..n_starts],
                bd,
                fw.lambda_sad,
                fw.params.me_search_range,
                fw.params.me_subpel,
                false,
                fw.pir_max_ref_x,
                &mut scratch.me,
            );
            let base_mvd = Mv::new(me_mv.x - mvp.x, me_mv.y - mvp.y);
            let base_mv_pen = (fw.lambda_sad * est_mvd_bits_fast(base_mvd)) as u64;
            let me_sad = me_cost.saturating_sub(base_mv_pen).min(u32::MAX as u64) as u32;

            /* Select AMVR resolution if enabled (prefer 1-pel index=2 when integer MV) */
            let (eff_amvr, eff_mvp, eff_mv, eff_mvd, amvr_bits) = if sqh.amvr_enable_flag != 0 {
                let mut best_a = (
                    0u8,
                    mvp,
                    me_mv,
                    base_mvd,
                    1.0 + est_mvd_bits_fast(base_mvd),
                );
                if fw.params.amvr_max_modes >= 2 && (me_mv.x & 3) == 0 && (me_mv.y & 3) == 0 {
                    let mvp2 = derive_mvp_with_amvr(
                        rec_pic,
                        fw.dpb,
                        x,
                        y,
                        w,
                        h,
                        list,
                        0,
                        fw.patch_id,
                        2,
                    );
                    let dx = rounding_shift(me_mv.x as i32 - mvp2.x as i32, 2);
                    let dy = rounding_shift(me_mv.y as i32 - mvp2.y as i32, 2);
                    let r_mv = Mv::new(
                        clip3(-32768, 32767, (dx << 2) + mvp2.x as i32) as i16,
                        clip3(-32768, 32767, (dy << 2) + mvp2.y as i32) as i16,
                    );
                    if r_mv == me_mv {
                        let mvd2 = Mv::new(dx as i16, dy as i16);
                        let b2 = 3.0 + est_mvd_bits_fast(mvd2);
                        if b2 < best_a.4 {
                            best_a = (2, mvp2, r_mv, mvd2, b2);
                        }
                    }
                }
                best_a
            } else {
                (0, mvp, me_mv, base_mvd, est_mvd_bits_fast(base_mvd))
            };

            let mut cu = best_cu;
            cu.pred_mode = PredMode::Inter;
            cu.umve_flag = 0;
            cu.sbtmvp_flag = 0;
            cu.bgc_flag = 0;
            cu.bgc_idx = 0;
            cu.amvr_idx = eff_amvr;
            cu.extend_mvr_flag = 0;
            cu.ctp_zero_flag = u8::from(side_gt_64);
            cu.inter_dir = if list == 0 { InterDir::L0 } else { InterDir::L1 };
            cu.ref_idx = if list == 0 { [0, -1] } else { [-1, 0] };
            cu.mv = if list == 0 {
                [eff_mv, Mv::ZERO]
            } else {
                [Mv::ZERO, eff_mv]
            };
            cu.mvp = if list == 0 {
                [eff_mvp, Mv::ZERO]
            } else {
                [Mv::ZERO, eff_mvp]
            };
            cu.mvd = if list == 0 {
                [eff_mvd, Mv::ZERO]
            } else {
                [Mv::ZERO, eff_mvd]
            };

            let est_b = 5.0 + amvr_bits;
            let cost = (me_sad as f64) + fw.lambda_sad * est_b;
            if cost < best_cost {
                best_cost = cost;
                best_sad = me_sad;
                best_est_bits = est_b;
                best_cu = cu;
            }
        }
    }

    /* 3. Fast Intra & IBC evaluation (always in I/PIR-Intra; conditional fallback in Inter) */
    let try_intra = force_intra
        || (!side_gt_64
            && cons_pred != ConsPred::Inter
            && (best_sad == u32::MAX
                || (best_sad as f64) > 3.2 * bd_scale * (area as f64)));

    if try_intra && !side_gt_64 {
        let luma_ref = get_luma_ref(rec_pic, x, y, w, h, fw.patch_id);
        let mpm = derive_mpm(rec_pic, x, y, fw.patch_id);
        let mipf = sqh.mipf_enable_flag != 0;
        let orig_y = &fw.orig_pic.y_buf[fw.orig_pic.y_offset(x as isize, y as isize)..];

        /* Compact 7-mode candidate set: MPM0, MPM1, DC, Plane, Bi, Ver, Hor (deduplicated) */
        let raw_modes = [mpm[0], mpm[1], INTRA_DC, INTRA_PLANE, INTRA_BI, INTRA_VER, INTRA_HOR];
        let mut seen = [false; NUM_INTRA_MODES];
        let mut best_mode = mpm[0];
        let mut best_intra_cost = 1e30_f64;
        let mut best_intra_sad = u32::MAX;
        let mut best_intra_bits = 10.0_f64;

        for &m in &raw_modes {
            if (m as usize) >= NUM_INTRA_MODES || m == INTRA_PCM || seen[m as usize] {
                continue;
            }
            seen[m as usize] = true;
            pred_luma_with_ref(&luma_ref, m, mipf, &mut scratch.pred_y[..area], w);
            let d = if w <= 16 && h <= 16 {
                satd(orig_y, fw.orig_pic.stride_y, &scratch.pred_y[..area], w, w, h)
            } else {
                sad_u16(orig_y, fw.orig_pic.stride_y, &scratch.pred_y[..area], w, w, h)
            };
            let mbits = if m == mpm[0] || m == mpm[1] { 2.0 } else { 7.0 };
            let extra = if force_intra { 0.0 } else { 4.0 };
            let cost = (d as f64) + fw.lambda_sad * (mbits + extra);
            if cost < best_intra_cost {
                best_intra_cost = cost;
                best_intra_sad = d;
                best_intra_bits = mbits + extra;
                best_mode = m;
            }
        }

        if best_intra_cost < best_cost {
            best_cost = best_intra_cost;
            best_sad = best_intra_sad;
            best_est_bits = best_intra_bits;
            best_cu.pred_mode = PredMode::Intra;
            best_cu.luma_mode = best_mode;
            best_cu.mpm = mpm;
            best_cu.chroma_mode = CHROMA_DM;
            best_cu.umve_flag = 0;
            best_cu.sbtmvp_flag = 0;
            best_cu.amvr_idx = 0;
            best_cu.extend_mvr_flag = 0;
            best_cu.bgc_flag = 0;
            best_cu.bgc_idx = 0;
            best_cu.ctp_zero_flag = 0;
        }

        /* Fast IBC check when picture_ibc_enable_flag != 0 (e.g. zl-ultrafast --tune zl-scc) */
        if fw.ph.picture_ibc_enable_flag != 0
            && matches!(cons_pred, ConsPred::None | ConsPred::Intra)
        {
            let (n_ibc, ibc_cands) = ibc_search_cu(
                sqh,
                fw.pht,
                fw.orig_pic,
                rec_pic,
                &state.intra_hmvp,
                fw.ph.pic_type,
                x,
                y,
                w,
                h,
                fw.patch_id,
                fw.lambda_sad,
                fw.params.ibc_search_range,
                1,
            );
            if n_ibc > 0 {
                let ic = ibc_cands[0];
                let ibc_bias = if force_intra { 0.98 } else { 0.95 };
                if ic.cost * ibc_bias < best_cost {
                    let rx = (x as i32 + (ic.bv.x >> 2) as i32) as usize;
                    let ry = (y as i32 + (ic.bv.y >> 2) as i32) as usize;
                    let r_off = rec_pic.y_offset(rx as isize, ry as isize);
                    let ibc_sad = sad_u16(
                        orig_y,
                        fw.orig_pic.stride_y,
                        &rec_pic.y_buf[r_off..],
                        rec_pic.stride_y,
                        w,
                        h,
                    );
                    best_cost = ic.cost * ibc_bias;
                    best_sad = ibc_sad;
                    best_est_bits = 10.0;
                    best_cu.pred_mode = PredMode::Ibc;
                    best_cu.bv = ic.bv;
                    best_cu.cbvp_idx = ic.cbvp_idx;
                    best_cu.abvr_idx = ic.abvr_idx;
                    best_cu.umve_flag = 0;
                    best_cu.sbtmvp_flag = 0;
                    best_cu.amvr_idx = 0;
                    best_cu.extend_mvr_flag = 0;
                    best_cu.bgc_flag = 0;
                    best_cu.bgc_idx = 0;
                    best_cu.ctp_zero_flag = 0;
                }
            }
        }

        /* Fast ISC Ordinary String check when picture_isc_os_enable_flag != 0 (e.g. zl-ultrafast --tune zl-scc) */
        if fw.ph.picture_isc_os_enable_flag != 0
            && w <= 32
            && h <= 32
            && matches!(cons_pred, ConsPred::None | ConsPred::Intra)
        {
            let has_chroma = tree_comp == TreeComp::LumaChroma;
            let cw = w >> 1;
            let ch = h >> 1;
            let area_c = cw * ch;
            if let Some(stats) = isc_os_search_cu_into(
                fw.orig_pic,
                rec_pic,
                sqh,
                fw.pht,
                &state.intra_hmvp,
                &mut scratch.isc_search,
                x,
                y,
                w,
                h,
                has_chroma,
                fw.patch_id,
                fw.lambda_sse,
                1e30,
                isc_pool,
                &mut scratch.pred_y[..area],
                w,
                if has_chroma {
                    Some((&mut scratch.pred_u[..area_c], cw))
                } else {
                    None
                },
                if has_chroma {
                    Some((&mut scratch.pred_v[..area_c], cw))
                } else {
                    None
                },
            ) {
                let isc_d = if w <= 16 && h <= 16 {
                    satd(orig_y, fw.orig_pic.stride_y, &scratch.pred_y[..area], w, w, h)
                } else {
                    sad_u16(orig_y, fw.orig_pic.stride_y, &scratch.pred_y[..area], w, w, h)
                };
                let isc_cost = (isc_d as f64) + fw.lambda_sad * stats.est_bits;
                let isc_bias = if force_intra { 0.98 } else { 0.95 };
                if isc_cost * isc_bias < best_cost {
                    let isc_sad = sad_u16(orig_y, fw.orig_pic.stride_y, &scratch.pred_y[..area], w, w, h);
                    best_sad = isc_sad;
                    best_est_bits = stats.est_bits;
                    best_cu.pred_mode = PredMode::Isc;
                    best_cu.isc_subtype_flag = 0;
                    best_cu.isc_parts_start = stats.parts_start;
                    best_cu.isc_parts_len = stats.parts_len;
                    best_cu.umve_flag = 0;
                    best_cu.sbtmvp_flag = 0;
                    best_cu.amvr_idx = 0;
                    best_cu.extend_mvr_flag = 0;
                    best_cu.bgc_flag = 0;
                    best_cu.bgc_idx = 0;
                    best_cu.ctp_zero_flag = 0;
                } else {
                    isc_pool.truncate(stats.parts_start as usize);
                }
            }
        }

        /* Fast ISC EVS/UBVS check when picture_isc_evs_ubvs_enable_flag != 0 */
        if fw.ph.picture_isc_evs_ubvs_enable_flag != 0
            && w <= 32
            && h <= 32
            && matches!(cons_pred, ConsPred::None | ConsPred::Intra)
            && matches!(tree_comp, TreeComp::Luma | TreeComp::LumaChroma)
        {
            let has_chroma = tree_comp == TreeComp::LumaChroma;
            let cw = w >> 1;
            let ch = h >> 1;
            let area_c = cw * ch;
            if let Some(evs) = isc_evs_ubvs_search_cu(
                fw.orig_pic,
                rec_pic,
                &state.isc_evs_row,
                x,
                y,
                w,
                h,
                tree_comp,
                bd,
                sqh.lcu_size,
                fw.pht.lcu_x * sqh.lcu_size,
                fw.pht.lcu_y * sqh.lcu_size,
            ) {
                let mut tmp_cu = best_cu;
                tmp_cu.x = x;
                tmp_cu.y = y;
                tmp_cu.w = w;
                tmp_cu.h = h;
                tmp_cu.tree_comp = tree_comp;
                tmp_cu.pred_mode = PredMode::Isc;
                tmp_cu.isc_subtype_flag = 1;
                isc_evs_ubvs_predict_cu(
                    rec_pic,
                    &state.isc_evs_row,
                    &tmp_cu,
                    &evs,
                    &mut scratch.pred_y[..area],
                    if has_chroma {
                        &mut scratch.pred_u[..area_c]
                    } else {
                        &mut []
                    },
                    if has_chroma {
                        &mut scratch.pred_v[..area_c]
                    } else {
                        &mut []
                    },
                );
                let evs_d = if w <= 16 && h <= 16 {
                    satd(orig_y, fw.orig_pic.stride_y, &scratch.pred_y[..area], w, w, h)
                } else {
                    sad_u16(orig_y, fw.orig_pic.stride_y, &scratch.pred_y[..area], w, w, h)
                };
                let est_b = 4.0 + ((evs.strings.len() * 3) as f64) + ((evs.num_new_pv as f64) * 6.0);
                let evs_cost = (evs_d as f64) + fw.lambda_sad * est_b;
                let evs_bias = if force_intra { 0.98 } else { 0.95 };
                if evs_cost * evs_bias < best_cost {
                    let evs_sad =
                        sad_u16(orig_y, fw.orig_pic.stride_y, &scratch.pred_y[..area], w, w, h);
                    let evs_idx = scratch.evs_pool.len();
                    scratch.evs_pool.push(evs);
                    best_sad = evs_sad;
                    best_est_bits = est_b;
                    best_cu.pred_mode = PredMode::Isc;
                    best_cu.isc_subtype_flag = 1;
                    best_cu.isc_parts_start = evs_idx as u32;
                    best_cu.isc_parts_len = 1;
                    best_cu.umve_flag = 0;
                    best_cu.sbtmvp_flag = 0;
                    best_cu.amvr_idx = 0;
                    best_cu.extend_mvr_flag = 0;
                    best_cu.bgc_flag = 0;
                    best_cu.bgc_idx = 0;
                    best_cu.ctp_zero_flag = 0;
                }
            }
        }
    }

    (best_cu, best_sad, best_est_bits)
}

/// Compute simple 4-quadrant mean heterogeneity for fast top-down QT split decision.
fn should_split_qt_fast(
    fw: &FrameWork<'_>,
    leaf_cu: &CuInfo,
    leaf_sad: u32,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
) -> bool {
    let bd_scale = (1u32 << (fw.sqh.bit_depth - 8).max(0)) as f64;
    let area = (w * h) as f64;
    let sad_per_pel = (leaf_sad as f64) / area.max(1.0);

    if w == 128 && h == 128 {
        /* P/B 128x128: only keep unsplit when Skip matches very cleanly */
        return !(leaf_cu.pred_mode == PredMode::Skip && sad_per_pel <= 1.8 * bd_scale);
    }

    if leaf_cu.pred_mode == PredMode::Skip && sad_per_pel <= 2.2 * bd_scale {
        return false;
    }
    if matches!(leaf_cu.pred_mode, PredMode::Ibc | PredMode::Isc) && sad_per_pel <= 2.0 * bd_scale {
        return false;
    }

    /* Threshold scales with lambda_sad and bit depth */
    let base_thr = (0.35 * fw.lambda_sad + 1.8 * bd_scale).max(2.5 * bd_scale);
    if sad_per_pel <= base_thr {
        return false;
    }
    if sad_per_pel >= base_thr * 1.85 {
        return true;
    }

    /* Check quadrant mean disparity on moderate-SAD blocks */
    let hw = w >> 1;
    let hh = h >> 1;
    let mut q_mean = [0u64; 4];
    for q in 0..4usize {
        let qx = x0 + if (q & 1) != 0 { hw } else { 0 };
        let qy = y0 + if (q & 2) != 0 { hh } else { 0 };
        let mut s = 0u64;
        let mut cnt = 0u64;
        let mut j = 0usize;
        while j < hh {
            let off = fw.orig_pic.y_offset(qx as isize, (qy + j) as isize);
            let row = &fw.orig_pic.y_buf[off..off + hw];
            let mut i = 0usize;
            while i < hw {
                s += row[i] as u64;
                cnt += 1;
                i += 2;
            }
            j += 2;
        }
        q_mean[q] = s / cnt.max(1);
    }
    let min_m = *q_mean.iter().min().unwrap();
    let max_m = *q_mean.iter().max().unwrap();
    (max_m - min_m) as f64 >= 12.0 * bd_scale
}

/// Recursive single-pass LCU encoder committing splits & leaves directly into `ae_real`
/// and `rec_pic` (bypassing `ae_rdo`, `PlanArena`, `TreeState::clone`, and `replay_tree_node`).
/// Returns a deterministic estimated bit count for patch-local CBR CUDQP tracking.
#[allow(clippy::too_many_arguments)]
fn encode_lcu_single_pass(
    fw: &FrameWork<'_>,
    ae_real: &mut MaecEncoder,
    state: &mut TreeState,
    scratch: &mut EncScratch,
    rec_pic: &mut Avs3Pic,
    isc_pool: &mut Vec<IscPart>,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    depth: i32,
    qt_allowed: bool,
    tree_comp: TreeComp,
    cons_pred: ConsPred,
) -> u64 {
    let sqh = fw.sqh;
    let pic_w = sqh.pic_width_in_luma;
    let pic_h = sqh.pic_height_in_luma;
    let allow = get_allowed_splits(sqh, fw.ph.pic_type, x0, y0, w, h, depth, qt_allowed);
    let force_intra = fw.ph.pic_type == PicType::I || cons_pred == ConsPred::Intra || fw.pir_force_intra;

    /* 1. Determine mandatory split per Table 34 & Appendix B.2 */
    let mut forced_split: Option<SplitMode> = None;
    if (fw.ph.pic_type == PicType::I || fw.pir_force_intra)
        && w == 128
        && h == 128
        && allow.allow_qt
    {
        forced_split = Some(SplitMode::Qt);
    } else if w == 128 && h == 64 {
        if allow.is_boundary || !allow.allow_no_split || force_intra {
            forced_split = Some(SplitMode::BtVer);
        }
    } else if w == 64 && h == 128 {
        if allow.is_boundary || !allow.allow_no_split || force_intra {
            forced_split = Some(SplitMode::BtHor);
        }
    } else if allow.is_boundary {
        if allow.allow_qt {
            forced_split = Some(SplitMode::Qt);
        } else if allow.allow_bt_ver {
            forced_split = Some(SplitMode::BtVer);
        } else if allow.allow_bt_hor {
            forced_split = Some(SplitMode::BtHor);
        }
    } else if !allow.allow_no_split || ((w > 64 || h > 64) && force_intra) {
        if allow.allow_qt {
            forced_split = Some(SplitMode::Qt);
        } else if allow.allow_bt_ver {
            forced_split = Some(SplitMode::BtVer);
        } else if allow.allow_bt_hor {
            forced_split = Some(SplitMode::BtHor);
        }
    }

    /* 2. Choose split vs leaf */
    let (chosen_split, leaf_opt, leaf_est_bits) = if let Some(sp) = forced_split {
        (sp, None, 2u64)
    } else {
        isc_pool.clear();
        scratch.evs_pool.clear();
        let (leaf_cu, leaf_sad, est_b) = select_leaf_single_pass(
            fw, state, scratch, rec_pic, isc_pool, x0, y0, w, h, depth, tree_comp, cons_pred,
        );
        let side_gt_64 = w > 64 || h > 64;
        /* Table B.2: CU > 64 only allows SKIP or INTER; never commit Intra on >64 */
        let invalid_gt64_leaf = side_gt_64 && is_intra_like(leaf_cu.pred_mode as u8);
        let can_qt = allow.allow_qt
            && (invalid_gt64_leaf
                || (depth < fw.params.max_rdo_depth
                    && (w >> 1) >= fw.params.min_cu_size_rdo))
            && !(w == 128 && h == 64)
            && !(w == 64 && h == 128);
        if can_qt && (invalid_gt64_leaf || should_split_qt_fast(fw, &leaf_cu, leaf_sad, x0, y0, w, h))
        {
            (SplitMode::Qt, None, 2u64)
        } else if (w == 128 && h == 64)
            && (invalid_gt64_leaf
                || !(leaf_cu.pred_mode == PredMode::Skip
                    && (leaf_sad as f64)
                        <= 1.8 * (1u32 << (sqh.bit_depth - 8)) as f64 * (w * h) as f64))
        {
            (SplitMode::BtVer, None, 2u64)
        } else if (w == 64 && h == 128)
            && (invalid_gt64_leaf
                || !(leaf_cu.pred_mode == PredMode::Skip
                    && (leaf_sad as f64)
                        <= 1.8 * (1u32 << (sqh.bit_depth - 8)) as f64 * (w * h) as f64))
        {
            (SplitMode::BtHor, None, 2u64)
        } else {
            (SplitMode::None, Some(leaf_cu), est_b.round().max(1.0) as u64)
        }
    };

    let need_cons = need_cons_pred_mode(fw.ph.pic_type, cons_pred, w, h, chosen_split);
    let child_cons = if need_cons {
        if fw.pir_force_intra {
            ConsPred::Intra
        } else {
            ConsPred::Inter
        }
    } else {
        cons_pred
    };

    /* 3. Emit split syntax directly into ae_real */
    cudqp_on_node(&mut state.cudqp, fw.ph, Some(fw.pht), x0, y0, w, h);
    cabac_encode_split(
        ae_real,
        sqh,
        Some(rec_pic),
        fw.ph.pic_type,
        fw.patch_id,
        x0,
        y0,
        w,
        h,
        depth,
        qt_allowed,
        chosen_split,
        cons_pred,
        child_cons,
    );

    if chosen_split == SplitMode::None {
        let cu = leaf_opt.expect("leaf CU required for SplitMode::None");
        let _sse = encode_and_commit_cu(fw, ae_real, state, scratch, rec_pic, &cu, isc_pool);
        if fw.ph.picture_isc_os_enable_flag != 0 && tree_comp != TreeComp::Chroma {
            scratch.isc_search.index_cu(rec_pic, x0, y0, w, h);
        }
        let scu0 = (y0 >> 2) * rec_pic.scu_w + (x0 >> 2);
        let cbf_bonus = if rec_pic.scu_hot[scu0].cbf_y() != 0 {
            ((w * h) >> 4).max(8) as u64
        } else {
            0
        };
        return leaf_est_bits + cbf_bonus;
    }

    let occur4 = child_size_occur4(w, h, chosen_split);
    let emit_chroma = occur4 && tree_comp == TreeComp::LumaChroma;
    let child_comp = if emit_chroma {
        TreeComp::Luma
    } else {
        tree_comp
    };

    let mut bits_acc = 2u64;
    match chosen_split {
        SplitMode::Qt => {
            let hw = w >> 1;
            let hh = h >> 1;
            bits_acc += encode_lcu_single_pass(
                fw, ae_real, state, scratch, rec_pic, isc_pool, x0, y0, hw, hh, depth + 1, true,
                child_comp, child_cons,
            );
            if x0 + hw < pic_w {
                bits_acc += encode_lcu_single_pass(
                    fw, ae_real, state, scratch, rec_pic, isc_pool, x0 + hw, y0, hw, hh, depth + 1,
                    true, child_comp, child_cons,
                );
            }
            if y0 + hh < pic_h {
                bits_acc += encode_lcu_single_pass(
                    fw, ae_real, state, scratch, rec_pic, isc_pool, x0, y0 + hh, hw, hh, depth + 1,
                    true, child_comp, child_cons,
                );
            }
            if x0 + hw < pic_w && y0 + hh < pic_h {
                bits_acc += encode_lcu_single_pass(
                    fw, ae_real, state, scratch, rec_pic, isc_pool, x0 + hw, y0 + hh, hw, hh,
                    depth + 1, true, child_comp, child_cons,
                );
            }
        }
        SplitMode::BtVer => {
            let hw = w >> 1;
            bits_acc += encode_lcu_single_pass(
                fw, ae_real, state, scratch, rec_pic, isc_pool, x0, y0, hw, h, depth + 1, false,
                child_comp, child_cons,
            );
            if x0 + hw < pic_w {
                bits_acc += encode_lcu_single_pass(
                    fw, ae_real, state, scratch, rec_pic, isc_pool, x0 + hw, y0, hw, h, depth + 1,
                    false, child_comp, child_cons,
                );
            }
        }
        SplitMode::BtHor => {
            let hh = h >> 1;
            bits_acc += encode_lcu_single_pass(
                fw, ae_real, state, scratch, rec_pic, isc_pool, x0, y0, w, hh, depth + 1, false,
                child_comp, child_cons,
            );
            if y0 + hh < pic_h {
                bits_acc += encode_lcu_single_pass(
                    fw, ae_real, state, scratch, rec_pic, isc_pool, x0, y0 + hh, w, hh, depth + 1,
                    false, child_comp, child_cons,
                );
            }
        }
        SplitMode::EqtVer | SplitMode::EqtHor | SplitMode::None => unreachable!(),
    }

    if emit_chroma {
        let mut ch_cu = CuInfo::default();
        ch_cu.x = x0;
        ch_cu.y = y0;
        ch_cu.w = w;
        ch_cu.h = h;
        ch_cu.depth = depth;
        ch_cu.tree_comp = TreeComp::Chroma;
        ch_cu.cons_pred = ConsPred::None;
        let br_scu = ((y0 + h - 4) >> 2) * rec_pic.scu_w + ((x0 + w - 4) >> 2);
        let br_pm = rec_pic.scu_hot[br_scu].pred_mode();
        if is_intra_like(br_pm) {
            ch_cu.pred_mode = PredMode::Intra;
            ch_cu.chroma_mode = CHROMA_DM;
        } else {
            ch_cu.pred_mode = PredMode::Inter;
        }
        let _csse = encode_and_commit_cu(fw, ae_real, state, scratch, rec_pic, &ch_cu, &[]);
        bits_acc += 4;
    }

    bits_acc
}

/* =========================================================================
 * Deterministic Patch Encoding & Multi-Patch Threading Helpers
 * ========================================================================= */

/// Extract reconstructed Y/U/V pixels and 4x4 SCU metadata for ONLY one patch rectangle
/// `[px0..px1, py0..py1]` from a worker's `Avs3Pic` into a reused `CompactPatchResult`.
fn extract_compact_patch(
    src: &Avs3Pic,
    pht: &Avs3PatchHdr,
    lcu_size: usize,
    out: &mut CompactPatchResult,
) {
    let px0 = pht.lcu_x * lcu_size;
    let py0 = pht.lcu_y * lcu_size;
    let px1 = ((pht.lcu_x + pht.lcu_w) * lcu_size).min(src.coded_w);
    let py1 = ((pht.lcu_y + pht.lcu_h) * lcu_size).min(src.coded_h);
    let pw = px1 - px0;
    let ph = py1 - py0;

    out.pht = pht.clone();
    out.pw = pw;
    out.ph = ph;

    out.y_buf.resize(pw * ph, 0);
    for j in 0..ph {
        let s0 = src.y_offset(px0 as isize, (py0 + j) as isize);
        let d0 = j * pw;
        out.y_buf[d0..d0 + pw].copy_from_slice(&src.y_buf[s0..s0 + pw]);
    }

    let cx0 = px0 >> 1;
    let cy0 = py0 >> 1;
    let cw = pw >> 1;
    let ch = ph >> 1;
    out.u_buf.resize(cw * ch, 0);
    out.v_buf.resize(cw * ch, 0);
    for j in 0..ch {
        let s0 = src.c_offset(cx0 as isize, (cy0 + j) as isize);
        let d0 = j * cw;
        out.u_buf[d0..d0 + cw].copy_from_slice(&src.u_buf[s0..s0 + cw]);
        out.v_buf[d0..d0 + cw].copy_from_slice(&src.v_buf[s0..s0 + cw]);
    }

    let sx0 = px0 >> 2;
    let sy0 = py0 >> 2;
    let sw = pw >> 2;
    let sh = ph >> 2;
    let n_scu = sw * sh;
    out.scu_hot.resize(n_scu, ScuHot::EMPTY);
    out.scu_cu_id.resize(n_scu, 0);

    for j in 0..sh {
        let row_s = (sy0 + j) * src.scu_w + sx0;
        let row_d = j * sw;
        out.scu_hot[row_d..row_d + sw].copy_from_slice(&src.scu_hot[row_s..row_s + sw]);
        out.scu_cu_id[row_d..row_d + sw].copy_from_slice(&src.scu_cu_id[row_s..row_s + sw]);
    }
    if src.scu_bv.is_empty() {
        out.scu_bv.clear();
    } else {
        out.scu_bv.resize(n_scu, Mv::ZERO);
        for j in 0..sh {
            let row_s = (sy0 + j) * src.scu_w + sx0;
            let row_d = j * sw;
            out.scu_bv[row_d..row_d + sw].copy_from_slice(&src.scu_bv[row_s..row_s + sw]);
        }
    }
    if src.scu_affine_pos.is_empty() {
        out.scu_affine_pos.clear();
    } else {
        out.scu_affine_pos.resize(n_scu, (0, 0));
        for j in 0..sh {
            let row_s = (sy0 + j) * src.scu_w + sx0;
            let row_d = j * sw;
            out.scu_affine_pos[row_d..row_d + sw]
                .copy_from_slice(&src.scu_affine_pos[row_s..row_s + sw]);
        }
    }
}

/// Apply one `CompactPatchResult` into the master reconstructed picture.
fn apply_compact_patch(dst: &mut Avs3Pic, res: &CompactPatchResult, lcu_size: usize) {
    let px0 = res.pht.lcu_x * lcu_size;
    let py0 = res.pht.lcu_y * lcu_size;
    let pw = res.pw;
    let ph = res.ph;

    for j in 0..ph {
        let s0 = j * pw;
        let d0 = dst.y_offset(px0 as isize, (py0 + j) as isize);
        dst.y_buf[d0..d0 + pw].copy_from_slice(&res.y_buf[s0..s0 + pw]);
    }

    let cx0 = px0 >> 1;
    let cy0 = py0 >> 1;
    let cw = pw >> 1;
    let ch = ph >> 1;
    for j in 0..ch {
        let s0 = j * cw;
        let d0 = dst.c_offset(cx0 as isize, (cy0 + j) as isize);
        dst.u_buf[d0..d0 + cw].copy_from_slice(&res.u_buf[s0..s0 + cw]);
        dst.v_buf[d0..d0 + cw].copy_from_slice(&res.v_buf[s0..s0 + cw]);
    }

    let sx0 = px0 >> 2;
    let sy0 = py0 >> 2;
    let sw = pw >> 2;
    let sh = ph >> 2;
    let scu_w = dst.scu_w;
    for j in 0..sh {
        let row_s = j * sw;
        let row_d = (sy0 + j) * scu_w + sx0;
        dst.scu_hot[row_d..row_d + sw].copy_from_slice(&res.scu_hot[row_s..row_s + sw]);
        dst.scu_cu_id[row_d..row_d + sw].copy_from_slice(&res.scu_cu_id[row_s..row_s + sw]);
    }
    if !res.scu_bv.is_empty() {
        let dst_bv = dst.ensure_scu_bv();
        for j in 0..sh {
            let row_s = j * sw;
            let row_d = (sy0 + j) * scu_w + sx0;
            dst_bv[row_d..row_d + sw].copy_from_slice(&res.scu_bv[row_s..row_s + sw]);
        }
    } else if !dst.scu_bv.is_empty() {
        for j in 0..sh {
            let row_d = (sy0 + j) * scu_w + sx0;
            dst.scu_bv[row_d..row_d + sw].fill(Mv::ZERO);
        }
    }
    if !res.scu_affine_pos.is_empty() {
        let dst_aff = dst.ensure_scu_affine_pos();
        for j in 0..sh {
            let row_s = j * sw;
            let row_d = (sy0 + j) * scu_w + sx0;
            dst_aff[row_d..row_d + sw].copy_from_slice(&res.scu_affine_pos[row_s..row_s + sw]);
        }
    } else if !dst.scu_affine_pos.is_empty() {
        for j in 0..sh {
            let row_d = (sy0 + j) * scu_w + sx0;
            dst.scu_affine_pos[row_d..row_d + sw].fill((0, 0));
        }
    }
}

/// Reset ONLY the SCU metadata inside patch `pht` on a worker's persistent `rec_pic`
/// so the worker's whole `rec_pic` stays `coded_flag == 0` and `patch_id == u16::MAX`
/// everywhere between patches in O(patch_area) instead of O(frame_area).
fn clear_patch_scu_region(pic: &mut Avs3Pic, pht: &Avs3PatchHdr, lcu_size: usize) {
    let px0 = pht.lcu_x * lcu_size;
    let py0 = pht.lcu_y * lcu_size;
    let px1 = ((pht.lcu_x + pht.lcu_w) * lcu_size).min(pic.coded_w);
    let py1 = ((pht.lcu_y + pht.lcu_h) * lcu_size).min(pic.coded_h);
    clear_scu_region(pic, px0, py0, px1 - px0, py1 - py0);
}

/// Compact per-LCU export buffer (only one `[x0..x1, y0..y1]` LCU rectangle of Y/U/V
/// pixels + Hot/Cold 4x4 SCU slices) for zero-`unsafe` lossless LCU-row wavefront (`Row-MT`).
#[derive(Default)]
struct CompactLcuExport {
    x0: usize,
    y0: usize,
    pw: usize,
    ph: usize,
    y_buf: Vec<Pel>,
    u_buf: Vec<Pel>,
    v_buf: Vec<Pel>,
    scu_hot: Vec<ScuHot>,
    scu_cu_id: Vec<u32>,
    scu_bv: Vec<Mv>,
    scu_affine_pos: Vec<(u16, u16)>,
}

/// Extract reconstructed Y/U/V pixels and 4x4 SCU metadata for ONLY one LCU rectangle
/// `[x0..min(x0+lcu_size, coded_w), y0..min(y0+lcu_size, coded_h)]`.
fn extract_compact_lcu(
    src: &Avs3Pic,
    x0: usize,
    y0: usize,
    lcu_size: usize,
    out: &mut CompactLcuExport,
) {
    let x1 = (x0 + lcu_size).min(src.coded_w);
    let y1 = (y0 + lcu_size).min(src.coded_h);
    let pw = x1 - x0;
    let ph = y1 - y0;

    out.x0 = x0;
    out.y0 = y0;
    out.pw = pw;
    out.ph = ph;

    out.y_buf.resize(pw * ph, 0);
    for j in 0..ph {
        let s0 = src.y_offset(x0 as isize, (y0 + j) as isize);
        let d0 = j * pw;
        out.y_buf[d0..d0 + pw].copy_from_slice(&src.y_buf[s0..s0 + pw]);
    }

    let cx0 = x0 >> 1;
    let cy0 = y0 >> 1;
    let cw = pw >> 1;
    let ch = ph >> 1;
    out.u_buf.resize(cw * ch, 0);
    out.v_buf.resize(cw * ch, 0);
    for j in 0..ch {
        let s0 = src.c_offset(cx0 as isize, (cy0 + j) as isize);
        let d0 = j * cw;
        out.u_buf[d0..d0 + cw].copy_from_slice(&src.u_buf[s0..s0 + cw]);
        out.v_buf[d0..d0 + cw].copy_from_slice(&src.v_buf[s0..s0 + cw]);
    }

    let sx0 = x0 >> 2;
    let sy0 = y0 >> 2;
    let sw = pw >> 2;
    let sh = ph >> 2;
    let n_scu = sw * sh;
    out.scu_hot.resize(n_scu, ScuHot::EMPTY);
    out.scu_cu_id.resize(n_scu, 0);

    for j in 0..sh {
        let row_s = (sy0 + j) * src.scu_w + sx0;
        let row_d = j * sw;
        out.scu_hot[row_d..row_d + sw].copy_from_slice(&src.scu_hot[row_s..row_s + sw]);
        out.scu_cu_id[row_d..row_d + sw].copy_from_slice(&src.scu_cu_id[row_s..row_s + sw]);
    }
    if src.scu_bv.is_empty() {
        out.scu_bv.clear();
    } else {
        out.scu_bv.resize(n_scu, Mv::ZERO);
        for j in 0..sh {
            let row_s = (sy0 + j) * src.scu_w + sx0;
            let row_d = j * sw;
            out.scu_bv[row_d..row_d + sw].copy_from_slice(&src.scu_bv[row_s..row_s + sw]);
        }
    }
    if src.scu_affine_pos.is_empty() {
        out.scu_affine_pos.clear();
    } else {
        out.scu_affine_pos.resize(n_scu, (0, 0));
        for j in 0..sh {
            let row_s = (sy0 + j) * src.scu_w + sx0;
            let row_d = j * sw;
            out.scu_affine_pos[row_d..row_d + sw]
                .copy_from_slice(&src.scu_affine_pos[row_s..row_s + sw]);
        }
    }
}

/// Merge one `CompactLcuExport` into a worker or master `Avs3Pic` (also syncing `y_buf_u8` on 8-bit).
fn merge_compact_lcu(dst: &mut Avs3Pic, src: &CompactLcuExport) {
    let x0 = src.x0;
    let y0 = src.y0;
    let pw = src.pw;
    let ph = src.ph;

    let sync_u8 = dst.bit_depth == 8 && dst.y_buf_u8.len() == dst.y_buf.len();
    for j in 0..ph {
        let s0 = j * pw;
        let d0 = dst.y_offset(x0 as isize, (y0 + j) as isize);
        let s_row = &src.y_buf[s0..s0 + pw];
        dst.y_buf[d0..d0 + pw].copy_from_slice(s_row);
        if sync_u8 {
            let d_u8 = &mut dst.y_buf_u8[d0..d0 + pw];
            for i in 0..pw {
                d_u8[i] = s_row[i] as u8;
            }
        }
    }

    let cx0 = x0 >> 1;
    let cy0 = y0 >> 1;
    let cw = pw >> 1;
    let ch = ph >> 1;
    for j in 0..ch {
        let s0 = j * cw;
        let d0 = dst.c_offset(cx0 as isize, (cy0 + j) as isize);
        dst.u_buf[d0..d0 + cw].copy_from_slice(&src.u_buf[s0..s0 + cw]);
        dst.v_buf[d0..d0 + cw].copy_from_slice(&src.v_buf[s0..s0 + cw]);
    }

    let sx0 = x0 >> 2;
    let sy0 = y0 >> 2;
    let sw = pw >> 2;
    let sh = ph >> 2;
    let scu_w = dst.scu_w;
    for j in 0..sh {
        let row_s = j * sw;
        let row_d = (sy0 + j) * scu_w + sx0;
        dst.scu_hot[row_d..row_d + sw].copy_from_slice(&src.scu_hot[row_s..row_s + sw]);
        dst.scu_cu_id[row_d..row_d + sw].copy_from_slice(&src.scu_cu_id[row_s..row_s + sw]);
    }
    if !src.scu_bv.is_empty() {
        let dst_bv = dst.ensure_scu_bv();
        for j in 0..sh {
            let row_s = j * sw;
            let row_d = (sy0 + j) * scu_w + sx0;
            dst_bv[row_d..row_d + sw].copy_from_slice(&src.scu_bv[row_s..row_s + sw]);
        }
    } else if !dst.scu_bv.is_empty() {
        for j in 0..sh {
            let row_d = (sy0 + j) * scu_w + sx0;
            dst.scu_bv[row_d..row_d + sw].fill(Mv::ZERO);
        }
    }
    if !src.scu_affine_pos.is_empty() {
        let dst_aff = dst.ensure_scu_affine_pos();
        for j in 0..sh {
            let row_s = j * sw;
            let row_d = (sy0 + j) * scu_w + sx0;
            dst_aff[row_d..row_d + sw].copy_from_slice(&src.scu_affine_pos[row_s..row_s + sw]);
        }
    } else if !dst.scu_affine_pos.is_empty() {
        for j in 0..sh {
            let row_d = (sy0 + j) * scu_w + sx0;
            dst.scu_affine_pos[row_d..row_d + sw].fill((0, 0));
        }
    }
}

/// Clear ONLY `coded_flag` inside one LCU rectangle `[x0..x1, y0..y1]` before causal
/// `replay_tree_node_cabac_only` emission on a committed LCU.
#[inline]
fn clear_lcu_coded_flag(pic: &mut Avs3Pic, x0: usize, y0: usize, lcu_size: usize) {
    let x1 = (x0 + lcu_size).min(pic.coded_w);
    let y1 = (y0 + lcu_size).min(pic.coded_h);
    let sx0 = x0 >> 2;
    let sy0 = y0 >> 2;
    let sx1 = x1 >> 2;
    let sy1 = y1 >> 2;
    let scu_w = pic.scu_w;
    for sy in sy0..sy1 {
        let row = sy * scu_w;
        for h in &mut pic.scu_hot[row + sx0..row + sx1] {
            h.set_coded(false);
        }
    }
}

/// Clear all 6 vectors of a `PatchPlanBuf` while preserving heap capacities.
#[inline]
fn clear_patch_plan_buf(pb: &mut PatchPlanBuf) {
    pb.recs.clear();
    pb.lcu_ranges.clear();
    pb.isc_parts.clear();
    pb.evs_cus.clear();
    pb.cu_logs.clear();
    pb.coeffs.clear();
}

/// Append one LCU-row `PatchPlanBuf` onto a full-patch `PatchPlanBuf` with exact offset fixups
/// for `lcu_ranges`, `coeffs`, `isc_parts`, and `evs_cus`.
fn append_patch_plan_buf(dst: &mut PatchPlanBuf, src: &mut PatchPlanBuf) {
    let rec_base = dst.recs.len();
    let cu_base = dst.cu_logs.len();
    let isc_base = dst.isc_parts.len() as u32;
    let evs_base = dst.evs_cus.len() as u32;
    let coeff_base = dst.coeffs.len() as u32;

    dst.recs.extend_from_slice(&src.recs);
    dst.lcu_ranges.reserve(src.lcu_ranges.len());
    for &(rs, cs) in &src.lcu_ranges {
        dst.lcu_ranges.push((rs + rec_base, cs + cu_base));
    }
    dst.isc_parts.extend_from_slice(&src.isc_parts);
    dst.evs_cus.extend(src.evs_cus.drain(..));
    dst.coeffs.extend_from_slice(&src.coeffs);

    dst.cu_logs.reserve(src.cu_logs.len());
    for mut log in src.cu_logs.iter().copied() {
        if log.coeff_y_len > 0 {
            log.coeff_y_off += coeff_base;
        }
        if log.coeff_u_len > 0 {
            log.coeff_u_off += coeff_base;
        }
        if log.coeff_v_len > 0 {
            log.coeff_v_off += coeff_base;
        }
        if log.cu.pred_mode == PredMode::Isc {
            if log.cu.isc_subtype_flag == 1 {
                log.cu.isc_parts_start += evs_base;
            } else {
                log.cu.isc_parts_start += isc_base;
            }
        }
        dst.cu_logs.push(log);
    }
}

/// Normative single-patch Row-MT AE-sync activation gate (shared by 1T, Row-MT NT, and FPP).
#[inline]
fn is_row_mt_ae_sync(
    cfg: &Avs3Cfg,
    params: PresetParams,
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pht: &Avs3PatchHdr,
    num_patches: usize,
    two_stage_lf: bool,
) -> bool {
    let use_single_pass = params.single_pass_commit && !two_stage_lf;
    let lcu_size = sqh.lcu_size;
    cfg.row_mt
        && num_patches == 1
        && !use_single_pass
        && pht.lcu_h >= 2
        && (ph.cu_delta_qp_flag == 0 || lcu_size * lcu_size >= ph.cu_qp_group_area)
}

/// Compute `(lag_cols, sync_col, sync_rows)` dependency span for lossless LCU-row wavefront.
#[inline]
fn row_mt_dep_span(
    ph: &Avs3PicHdr,
    pht: &Avs3PatchHdr,
    params: PresetParams,
    lcu_size: usize,
) -> (usize, usize, usize) {
    let lag_cols = if ph.picture_ibc_enable_flag != 0 {
        ((params.ibc_search_range + lcu_size - 1) / lcu_size).max(1) + 1
    } else {
        2
    };
    let sync_col = (lag_cols - 1).min(pht.lcu_w.saturating_sub(1));
    let sync_rows = if ph.picture_ibc_enable_flag != 0 {
        ((params.ibc_search_range + lcu_size - 1) / lcu_size).max(1)
    } else {
        1
    };
    (lag_cols, sync_col, sync_rows)
}

#[derive(Clone, Copy)]
struct DbfBandJob {
    plane: u8, // 0 = Y, 1 = U, 2 = V
    a: usize,  // y0 (ver) or e0 (hor)
    b: usize,  // y1 (ver) or e1 (hor)
}

/// Zero-`unsafe`, 0B-exact 2-pass parallel AVS3 Deblocking Filter using `Avs3ThreadPool`.
/// Pass 1 runs all vertical edges (Y + U + V) in one parallel dispatch; Pass 2 runs all
/// horizontal edges (Y + U + V) in one second parallel dispatch. Falls back to `deblock_pic`
/// when single-threaded or on tiny frames.
fn deblock_pic_with_pool(
    pool: Option<&Avs3ThreadPool>,
    eff_threads: usize,
    rec_arc: &mut Arc<Avs3Pic>,
    sqh: &Arc<Avs3Sqh>,
    ph: &Arc<Avs3PicHdr>,
    dpb: Option<&Arc<Dpb>>,
    dbf_bands: &mut Arc<Vec<Mutex<Vec<Pel>>>>,
) {
    if ph.deblocking_filter_disable_flag != 0 {
        return;
    }
    let coded_h = rec_arc.coded_h;
    let Some(pool) = pool.filter(|_| coded_h >= 64) else {
        let pic = Arc::get_mut(rec_arc).expect("unique rec_pic for DBF");
        deblock_pic(pic, sqh, ph, dpb.map(|d| d.as_ref()));
        return;
    };

    let ch = coded_h >> 1;
    let max_y_bands = (eff_threads * 2).max(2);
    let max_c_bands = eff_threads.max(1);

    /* Pass 1: All vertical edges across Y, U, V row bands in 1 parallel dispatch */
    let mut ver_jobs = Vec::with_capacity(max_y_bands + 2 * max_c_bands);
    for (y0, y1) in dbf_ver_band_ranges(coded_h, max_y_bands) {
        ver_jobs.push(DbfBandJob { plane: 0, a: y0, b: y1 });
    }
    for (cy0, cy1) in dbf_ver_band_ranges(ch, max_c_bands) {
        ver_jobs.push(DbfBandJob { plane: 1, a: cy0, b: cy1 });
    }
    for (cy0, cy1) in dbf_ver_band_ranges(ch, max_c_bands) {
        ver_jobs.push(DbfBandJob { plane: 2, a: cy0, b: cy1 });
    }
    let n_ver = ver_jobs.len();
    {
        let bands_v = Arc::get_mut(dbf_bands).expect("unique dbf_bands");
        while bands_v.len() < n_ver {
            bands_v.push(Mutex::new(Vec::new()));
        }
    }
    if n_ver > 0 {
        let jobs_arc = Arc::new(ver_jobs);
        let pic_c = Arc::clone(rec_arc);
        let sqh_c = Arc::clone(sqh);
        let ph_c = Arc::clone(ph);
        let dpb_c = dpb.map(Arc::clone);
        let bands_c = Arc::clone(dbf_bands);
        let jobs_c = Arc::clone(&jobs_arc);
        pool.parallel_for(
            n_ver,
            Arc::new(move |idx| {
                let job = jobs_c[idx];
                let mut buf = bands_c[idx].lock().unwrap();
                match job.plane {
                    0 => deblock_luma_ver_band(
                        &pic_c,
                        &sqh_c,
                        &ph_c,
                        dpb_c.as_deref(),
                        job.a,
                        job.b,
                        &mut buf,
                    ),
                    1 => deblock_chroma_ver_band(
                        &pic_c,
                        &sqh_c,
                        &ph_c,
                        dpb_c.as_deref(),
                        COMP_U,
                        job.a,
                        job.b,
                        &mut buf,
                    ),
                    _ => deblock_chroma_ver_band(
                        &pic_c,
                        &sqh_c,
                        &ph_c,
                        dpb_c.as_deref(),
                        COMP_V,
                        job.a,
                        job.b,
                        &mut buf,
                    ),
                }
            }),
        );

        let pic = Arc::get_mut(rec_arc).expect("unique rec_pic after DBF pass 1");
        let stride_y = pic.stride_y;
        let margin_y = pic.margin_y;
        let stride_c = pic.stride_c;
        let margin_c = pic.margin_c;
        let bands_v = Arc::get_mut(dbf_bands).expect("unique dbf_bands");
        for (idx, job) in jobs_arc.iter().enumerate() {
            let buf = bands_v[idx].get_mut().unwrap();
            match job.plane {
                0 => {
                    let dst_off = (margin_y + job.a) * stride_y;
                    pic.y_buf[dst_off..dst_off + buf.len()].copy_from_slice(buf);
                }
                1 => {
                    let dst_off = (margin_c + job.a) * stride_c;
                    pic.u_buf[dst_off..dst_off + buf.len()].copy_from_slice(buf);
                }
                _ => {
                    let dst_off = (margin_c + job.a) * stride_c;
                    pic.v_buf[dst_off..dst_off + buf.len()].copy_from_slice(buf);
                }
            }
        }
    }

    /* Pass 2: All horizontal edges across Y, U, V row bands in 1 parallel dispatch */
    let mut hor_jobs = Vec::with_capacity(max_y_bands + 2 * max_c_bands);
    for (e0, e1) in dbf_hor_edge_ranges(coded_h, max_y_bands) {
        hor_jobs.push(DbfBandJob { plane: 0, a: e0, b: e1 });
    }
    for (e0, e1) in dbf_hor_edge_ranges(ch, max_c_bands) {
        hor_jobs.push(DbfBandJob { plane: 1, a: e0, b: e1 });
    }
    for (e0, e1) in dbf_hor_edge_ranges(ch, max_c_bands) {
        hor_jobs.push(DbfBandJob { plane: 2, a: e0, b: e1 });
    }
    let n_hor = hor_jobs.len();
    {
        let bands_v = Arc::get_mut(dbf_bands).expect("unique dbf_bands");
        while bands_v.len() < n_hor {
            bands_v.push(Mutex::new(Vec::new()));
        }
    }
    if n_hor > 0 {
        let jobs_arc = Arc::new(hor_jobs);
        let pic_c = Arc::clone(rec_arc);
        let sqh_c = Arc::clone(sqh);
        let ph_c = Arc::clone(ph);
        let dpb_c = dpb.map(Arc::clone);
        let bands_c = Arc::clone(dbf_bands);
        let jobs_c = Arc::clone(&jobs_arc);
        pool.parallel_for(
            n_hor,
            Arc::new(move |idx| {
                let job = jobs_c[idx];
                let mut buf = bands_c[idx].lock().unwrap();
                match job.plane {
                    0 => deblock_luma_hor_band(
                        &pic_c,
                        &sqh_c,
                        &ph_c,
                        dpb_c.as_deref(),
                        job.a,
                        job.b,
                        &mut buf,
                    ),
                    1 => deblock_chroma_hor_band(
                        &pic_c,
                        &sqh_c,
                        &ph_c,
                        dpb_c.as_deref(),
                        COMP_U,
                        job.a,
                        job.b,
                        &mut buf,
                    ),
                    _ => deblock_chroma_hor_band(
                        &pic_c,
                        &sqh_c,
                        &ph_c,
                        dpb_c.as_deref(),
                        COMP_V,
                        job.a,
                        job.b,
                        &mut buf,
                    ),
                }
            }),
        );

        let pic = Arc::get_mut(rec_arc).expect("unique rec_pic after DBF pass 2");
        let stride_y = pic.stride_y;
        let margin_y = pic.margin_y;
        let stride_c = pic.stride_c;
        let margin_c = pic.margin_c;
        let bands_v = Arc::get_mut(dbf_bands).expect("unique dbf_bands");
        for (idx, job) in jobs_arc.iter().enumerate() {
            let buf = bands_v[idx].get_mut().unwrap();
            let r0 = job.a - 4;
            match job.plane {
                0 => {
                    let dst_off = (margin_y + r0) * stride_y;
                    pic.y_buf[dst_off..dst_off + buf.len()].copy_from_slice(buf);
                }
                1 => {
                    let dst_off = (margin_c + r0) * stride_c;
                    pic.u_buf[dst_off..dst_off + buf.len()].copy_from_slice(buf);
                }
                _ => {
                    let dst_off = (margin_c + r0) * stride_c;
                    pic.v_buf[dst_off..dst_off + buf.len()].copy_from_slice(buf);
                }
            }
        }
    }
}

/// Hierarchical RA-B Reference Picture List builder guaranteeing 100% 0B ST == MT exactness
/// for lossless Frame-Parallel Processing (FPP):
/// - Active references (`0..active_l0`, `0..active_l1`) strictly use `tid < cur_tid`
///   (or `tid == 0` when `cur_tid == 0`) and NEVER include leaf frames (`tid >= leaf_tid`);
/// - Inactive DPB-retention tail in `rpl0` (`active_l0..num_ref_pic`) retains all `tid < leaf_tid`
///   DPB refs + same-wave non-leaf peers (`extra_keep_refs`) sorted ascending by DOI per Section 9.2.4.
#[allow(clippy::too_many_arguments)]
fn build_rpl_rab_hierarchical(
    dpb: &Dpb,
    cur_doi: i32,
    cur_poi: i32,
    cur_tid: u8,
    leaf_tid: u8,
    max_refs_l0: usize,
    max_refs_l1: usize,
    reorder_delay: i32,
    extra_keep_refs: &[(i32, i32)],
) -> (Rpl, Rpl, usize, usize) {
    let mut rpl0 = Rpl::default();
    let mut rpl1 = Rpl::default();

    let cap = dpb.max_dpb_size.saturating_sub(1).min(AVS3_MAX_REFS).max(1);
    let t0_cap = if cur_tid == 0 {
        let reserve = if leaf_tid >= 4 && reorder_delay >= 8 {
            10
        } else if leaf_tid >= 3 && dpb.max_dpb_size >= 8 {
            6
        } else {
            5
        };
        dpb.max_dpb_size.saturating_sub(reserve).max(1)
    } else {
        cap
    };
    let want_l0 = max_refs_l0.max(1).min(cap).min(t0_cap);
    let want_l1 = max_refs_l1.max(1).min(cap).min(t0_cap);

    let mut active_past: Vec<(i32, i32)> = Vec::with_capacity(AVS3_MAX_DPB_SIZE);
    let mut active_future: Vec<(i32, i32)> = Vec::with_capacity(AVS3_MAX_DPB_SIZE);
    let mut keep_refs: Vec<(i32, i32)> = Vec::with_capacity(AVS3_MAX_DPB_SIZE);
    let mut fallback_past: Vec<(i32, i32)> = Vec::with_capacity(AVS3_MAX_DPB_SIZE);
    let mut fallback_future: Vec<(i32, i32)> = Vec::with_capacity(AVS3_MAX_DPB_SIZE);

    for i in 0..dpb.max_dpb_size {
        if let Some(ref p) = dpb.slots[i] {
            if !p.in_use || !p.is_referenced || (p.poi - cur_poi).abs() >= 128 {
                continue;
            }
            if p.poi < cur_poi {
                fallback_past.push((p.poi, p.doi));
            } else if p.poi > cur_poi {
                fallback_future.push((p.poi, p.doi));
            }
            if p.temporal_id >= leaf_tid {
                continue;
            }
            let is_active = if cur_tid == 0 {
                p.temporal_id == 0
            } else {
                p.temporal_id < cur_tid
            };
            if is_active {
                if p.poi < cur_poi {
                    active_past.push((p.poi, p.doi));
                } else if p.poi > cur_poi {
                    active_future.push((p.poi, p.doi));
                }
            }
            if cur_tid > 0 {
                keep_refs.push((p.poi, p.doi));
            }
        }
    }
    if cur_tid > 0 {
        for &(poi, doi) in extra_keep_refs {
            if (poi - cur_poi).abs() < 128 {
                keep_refs.push((poi, doi));
            }
        }
    }

    if active_past.is_empty() && active_future.is_empty() {
        active_past = fallback_past;
        active_future = fallback_future;
    }

    active_past.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    active_future.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));

    let rpl_has_doi = |rpl: &Rpl, doi: i32| -> bool {
        (0..rpl.num_ref_pic).any(|k| rpl.ref_doi[k] == doi)
    };
    let rpl_push = |rpl: &mut Rpl, poi: i32, doi: i32| {
        let idx = rpl.num_ref_pic;
        rpl.ref_poi[idx] = poi;
        rpl.ref_doi[idx] = doi;
        rpl.num_ref_pic += 1;
    };

    /* Deterministic DPB-slot guard parameterized by `output_reorder_delay`:
     * pictures with `poi <= cur_doi - (reorder_delay + 1)` are already output,
     * so capping their count guarantees zero DPB overflow across GOP-4/8/16 and
     * arbitrary dynamic Mini-GOPs while remaining 100% independent of `p.is_output`
     * (0B ST == FPP MT exact). */
    let unout_limit = reorder_delay + 1;
    let extra_out_budget = if reorder_delay >= 8 {
        if dpb.max_dpb_size < 16 {
            dpb.max_dpb_size.saturating_sub(10)
        } else {
            AVS3_MAX_DPB_SIZE
        }
    } else if dpb.max_dpb_size < 10 {
        dpb.max_dpb_size.saturating_sub(5)
    } else {
        AVS3_MAX_DPB_SIZE
    };
    let mut used_out_dois: Vec<i32> = Vec::with_capacity(AVS3_MAX_DPB_SIZE);
    let mut try_allow_ref = |poi: i32, doi: i32, force_non_empty: bool| -> bool {
        if poi > cur_doi - unout_limit {
            return true;
        }
        if used_out_dois.contains(&doi) {
            return true;
        }
        if force_non_empty || used_out_dois.len() < extra_out_budget {
            used_out_dois.push(doi);
            return true;
        }
        false
    };

    for &(poi, doi) in &active_past {
        if rpl0.num_ref_pic >= want_l0 {
            break;
        }
        if !rpl_has_doi(&rpl0, doi) && try_allow_ref(poi, doi, rpl0.num_ref_pic == 0) {
            rpl_push(&mut rpl0, poi, doi);
        }
    }
    for &(poi, doi) in &active_future {
        if rpl0.num_ref_pic >= want_l0 {
            break;
        }
        if !rpl_has_doi(&rpl0, doi) && try_allow_ref(poi, doi, rpl0.num_ref_pic == 0) {
            rpl_push(&mut rpl0, poi, doi);
        }
    }
    let active_l0 = rpl0.num_ref_pic.max(1);

    for &(poi, doi) in &active_future {
        if rpl1.num_ref_pic >= want_l1 {
            break;
        }
        if !rpl_has_doi(&rpl1, doi) && try_allow_ref(poi, doi, rpl1.num_ref_pic == 0) {
            rpl_push(&mut rpl1, poi, doi);
        }
    }
    for &(poi, doi) in &active_past {
        if rpl1.num_ref_pic >= want_l1 {
            break;
        }
        if !rpl_has_doi(&rpl1, doi) && try_allow_ref(poi, doi, rpl1.num_ref_pic == 0) {
            rpl_push(&mut rpl1, poi, doi);
        }
    }
    let active_l1 = rpl1.num_ref_pic.max(1);

    if cur_tid > 0 {
        /* Prioritize highest-POI refs under tight DPB budget, then sort accepted tail by DOI */
        keep_refs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut accepted_tail: Vec<(i32, i32)> = Vec::with_capacity(keep_refs.len());
        let mut seen_dois: Vec<i32> = Vec::with_capacity(keep_refs.len());
        for &(poi, doi) in &keep_refs {
            if seen_dois.contains(&doi) || rpl_has_doi(&rpl0, doi) || rpl_has_doi(&rpl1, doi) {
                continue;
            }
            seen_dois.push(doi);
            if try_allow_ref(poi, doi, false) {
                accepted_tail.push((poi, doi));
            }
        }
        accepted_tail.sort_by(|a, b| a.1.cmp(&b.1));
        for &(poi, doi) in &accepted_tail {
            if rpl0.num_ref_pic >= cap {
                break;
            }
            rpl_push(&mut rpl0, poi, doi);
        }
    }

    for rpl in [&mut rpl0, &mut rpl1] {
        let mut doi_base = cur_doi;
        rpl.ref_to_lib_enable = false;
        for i in 0..rpl.num_ref_pic {
            rpl.lib_idx_flag[i] = 0;
            rpl.delta_doi[i] = doi_base - rpl.ref_doi[i];
            doi_base = rpl.ref_doi[i];
        }
    }

    (rpl0, rpl1, active_l0, active_l1)
}

/// Clone ONLY the unique active reference slots of `ph` from `master_dpb` into their exact
/// same DPB slot indices so an FPP worker reads identical `ref_list`/`ref_pic` to 1T.
fn dpb_clone_active_view(master_dpb: &Dpb, ph: &Avs3PicHdr) -> Dpb {
    let mut view = Dpb::new(master_dpb.max_dpb_size);
    view.doi_prev = ph.decode_order_index as i32;
    view.doi_cycle_cnt = master_dpb.doi_cycle_cnt;
    if (ph.decode_order_index as i32) < master_dpb.doi_prev {
        view.doi_cycle_cnt += 1;
    }
    let num_lists = match ph.pic_type {
        PicType::I => 0,
        PicType::P => 1,
        PicType::B => 2,
    };
    for l in 0..num_lists {
        let mut doi_base = ph.doi;
        let n = ph.rpl[l].num_ref_pic.min(AVS3_MAX_REFS);
        view.num_ref_list[l] = n;
        view.num_ref_active[l] = ph.num_ref_active[l];
        for j in 0..n {
            let r_doi = doi_base - ph.rpl[l].delta_doi[j];
            doi_base = r_doi;
            if j < ph.num_ref_active[l] {
                if let Some(slot_idx) = (0..master_dpb.max_dpb_size).find(|&i| {
                    master_dpb.slots[i]
                        .as_ref()
                        .is_some_and(|p| p.in_use && p.doi == r_doi)
                }) {
                    view.ref_list[l][j] = Some(slot_idx);
                    if view.slots[slot_idx].is_none() {
                        view.slots[slot_idx] = master_dpb.slots[slot_idx].clone();
                        view.num_pics += 1;
                    }
                }
            }
        }
    }
    view
}

/// Select a free DPB slot index matching `dpb_take_free_slot` priority (1: `!in_use`,
/// 2: `None`, 3: evict `!is_referenced && is_output`), recycling any displaced `Avs3Pic`.
fn dpb_alloc_slot_idx(dpb: &mut Dpb, rec_pool: &mut Vec<Avs3Pic>) -> Option<usize> {
    for i in 0..dpb.max_dpb_size {
        if dpb.slots[i].as_ref().is_some_and(|p| !p.in_use) {
            if let Some(old) = dpb.slots[i].take() {
                if rec_pool.len() < 4 {
                    rec_pool.push(old);
                }
            }
            return Some(i);
        }
    }
    for i in 0..dpb.max_dpb_size {
        if dpb.slots[i].is_none() {
            return Some(i);
        }
    }
    for i in 0..dpb.max_dpb_size {
        if dpb.slots[i]
            .as_ref()
            .is_some_and(|p| p.in_use && !p.is_referenced && p.is_output)
        {
            if let Some(mut old) = dpb.slots[i].take() {
                old.in_use = false;
                if dpb.num_pics > 0 {
                    dpb.num_pics -= 1;
                }
                if rec_pool.len() < 4 {
                    rec_pool.push(old);
                }
            }
            return Some(i);
        }
    }
    None
}

/// Encode a single self-contained patch deterministically into `bs` and `rec_pic`.
/// Identical execution for both `--threads 1` and `--threads N` guarantees 0-byte diff!
#[allow(clippy::too_many_arguments)]
fn encode_single_patch(
    sqh: &Avs3Sqh,
    dpb: &Dpb,
    ph: &Avs3PicHdr,
    pht: &Avs3PatchHdr,
    orig_pic: &Avs3Pic,
    patch_id: u16,
    lambda_sse: f64,
    lambda_sad: f64,
    params: PresetParams,
    rdoq_mode: RdoqMode,
    is_placebo: bool,
    pir_refresh_col: Option<usize>,
    rc: &RateControl,
    cutree_qp_map: Option<&[i8]>,
    cutree_bw: usize,
    vaq_qp_map: Option<&[i8]>,
    vaq_bw: usize,
    orig_ac_prefix: Option<&[u64]>,
    orig_ac_pw: usize,
    psy_rd_scale: f64,
    psy_rdoq: f64,
    chroma_wt_cb: f64,
    chroma_wt_cr: f64,
    bs: &mut Bitstream,
    ae_real: &mut MaecEncoder,
    ae_rdo: &mut MaecEncoder,
    state: &mut TreeState,
    arena: &mut PlanArena,
    scratch: &mut EncScratch,
    rec_pic: &mut Avs3Pic,
    mut save_plan: Option<&mut PatchPlanBuf>,
    row_mt_ae_sync: bool,
) {
    let lcu_size = sqh.lcu_size;
    let emit_bs = save_plan.is_none();
    let use_single_pass = params.single_pass_commit && emit_bs;
    let row_mt_sync = row_mt_ae_sync && !use_single_pass && pht.lcu_h >= 2;
    if emit_bs {
        write_patch_hdr(bs, sqh, ph, pht);
    } else if let Some(pb) = save_plan.as_deref_mut() {
        clear_patch_plan_buf(pb);
    }
    if rec_pic.bit_depth == 8 && rec_pic.y_buf_u8.len() == rec_pic.y_buf.len() {
        rec_pic.y_u8_valid = true;
    }

    ae_real.reset(ph.pic_type);
    if !use_single_pass {
        ae_rdo.reset_rdo(ph.pic_type);
    }
    /* Disjoint per-patch CU ID space guarantees identical DBF decisions under MT & ST */
    state.next_cu_id = (patch_id as u32) << 20;
    state.last_luma_cu_qp = pht.patch_qp as i32;
    let mut prev_delta_qp = 0i32;

    let total_lcus = pht.lcu_w * pht.lcu_h;
    let pic_total_lcus = (sqh.pic_width_in_lcu * sqh.pic_height_in_lcu).max(1);
    let patch_area_frac = (total_lcus as f64) / (pic_total_lcus as f64);
    let row_area_frac = patch_area_frac / (pht.lcu_h.max(1) as f64);
    let mut lcu_done = 0usize;
    let mut patch_bits_est = 0u64;

    let (_lag_cols, sync_col, _sync_rows) = row_mt_dep_span(ph, pht, params, lcu_size);
    let mut prev_row_snap = MaecRdoState::default();
    let mut cur_row_snap = MaecRdoState::default();
    let mut lcu_plan = PatchPlanBuf::default();

    let mut fw = FrameWork {
        sqh,
        dpb,
        ph,
        pht,
        orig_pic,
        patch_id,
        lambda_sse,
        lambda_sad,
        params,
        rdoq_enable: rdoq_mode.is_enabled(),
        rdoq_mode,
        is_placebo,
        pir_force_intra: false,
        pir_max_ref_x: None,
        rc_lcu_qp_off: 0,
        cutree_qp_map,
        cutree_bw,
        vaq_qp_map,
        vaq_bw,
        orig_ac_prefix,
        orig_ac_pw,
        psy_rd_scale,
        psy_rdoq,
        chroma_wt_cb,
        chroma_wt_cr,
        lcu_x0: 0,
        lcu_y0: 0,
    };

    for ry in 0..pht.lcu_h {
        let ly = pht.lcu_y + ry;
        /* Section 9.4 Step 1: Reset Inter-HMVP and Intra-HMVP at start of every LCU row in patch */
        state.hmvp.reset(sqh.num_of_hmvp_cand as usize);
        state.intra_hmvp.reset(sqh.num_of_intra_hmvp_cand as usize);
        if ph.picture_isc_os_enable_flag != 0 {
            scratch.isc_search.reset_lcu_row();
        }
        let mut row_bits_est = 0u64;
        if row_mt_sync {
            if ry == 0 {
                ae_rdo.reset_rdo(ph.pic_type);
            } else {
                ae_rdo.load_rdo(&prev_row_snap);
            }
            state.cudqp = CudqpState::default();
            state.next_cu_id = ((patch_id as u32) << 24) | ((ry as u32) << 16);
            state.last_luma_cu_qp = pht.patch_qp as i32;
        }

        for cx in 0..pht.lcu_w {
            let lx = pht.lcu_x + cx;
            let x0 = lx * lcu_size;
            let y0 = ly * lcu_size;
            fw.lcu_x0 = x0;
            fw.lcu_y0 = y0;
            if fw.params.cu_cache_enable {
                scratch.lcu_cache.reset();
            }
            if ph.picture_isc_evs_ubvs_enable_flag != 0 {
                scratch.evs_pool.clear();
                isc_evs_on_lcu_start(
                    &mut state.isc_evs_row,
                    rec_pic,
                    x0,
                    y0,
                    lcu_size,
                    pht.lcu_x * lcu_size,
                );
            }

            /* Periodic Intra Refresh rolling column constraints (P-frames only) */
            if let Some(ref_col) = pir_refresh_col {
                if lx == ref_col {
                    fw.pir_force_intra = true;
                    fw.pir_max_ref_x = None;
                } else if lx < ref_col {
                    fw.pir_force_intra = false;
                    fw.pir_max_ref_x = Some((ref_col * lcu_size) as i32);
                } else {
                    fw.pir_force_intra = false;
                    fw.pir_max_ref_x = None;
                }
            }

            /* Deterministic patch-local (or row-local under Row-MT) CBR QP nudge when CUDQP is active */
            fw.rc_lcu_qp_off = if rc.enabled && ph.cu_delta_qp_flag != 0 {
                if row_mt_sync {
                    rc.patch_row_qp_offset(row_area_frac, cx, pht.lcu_w, row_bits_est)
                } else {
                    rc.patch_row_qp_offset(patch_area_frac, lcu_done, total_lcus, patch_bits_est)
                }
            } else {
                0
            };

            lcu_done += 1;
            let is_last_lcu = lcu_done == total_lcus;

            if row_mt_sync {
                /* Lossless Row-MT AE-sync protocol (0B identical to encode_single_patch_row_mt):
                 * Both Phase 1 & Phase 2 use `ae_rdo` (snapshotted at `cx == sync_col`), and
                 * direct `!two_stage_lf` emission replays logged CUs/coeffs via CABAC-only `ae_real`. */
                let mut st_lcu = MaecRdoState::default();
                ae_rdo.save_rdo(&mut st_lcu);
                let b_lcu_start = ae_rdo.bits_q8();
                let state_lcu = state.clone();

                /* Phase 1: RDO partition + mode search */
                arena.cur_plan_len = 0;
                arena.isc_pool.clear();
                search_tree_node(
                    &fw,
                    ae_rdo,
                    state,
                    arena,
                    scratch,
                    rec_pic,
                    x0,
                    y0,
                    lcu_size,
                    lcu_size,
                    0,
                    true,
                    TreeComp::LumaChroma,
                    ConsPred::None,
                    1e30_f64,
                    0,
                    SplitMode::None,
                );
                row_bits_est += (ae_rdo.bits_q8().saturating_sub(b_lcu_start) >> 8) as u64;

                /* Phase 2: Deterministic commit with `ae_rdo` (matching Row-MT worker RDOQ context!) */
                *state = state_lcu;
                clear_scu_region(rec_pic, x0, y0, lcu_size, lcu_size);
                ae_rdo.load_rdo(&st_lcu);

                if let Some(pb) = save_plan.as_deref_mut() {
                    let rec_start = pb.recs.len();
                    let cu_log_start = pb.cu_logs.len();
                    pb.recs.extend_from_slice(&arena.cur_plan[..arena.cur_plan_len]);
                    pb.lcu_ranges.push((rec_start, cu_log_start));

                    let mut cursor = 0usize;
                    replay_tree_node(
                        &fw,
                        ae_rdo,
                        state,
                        scratch,
                        rec_pic,
                        x0,
                        y0,
                        lcu_size,
                        lcu_size,
                        0,
                        true,
                        TreeComp::LumaChroma,
                        ConsPred::None,
                        &arena.cur_plan,
                        &arena.isc_pool,
                        &mut cursor,
                        Some(pb),
                    );
                } else {
                    let cu_id_before = state.next_cu_id;
                    let cudqp_before = state.cudqp;
                    clear_patch_plan_buf(&mut lcu_plan);
                    lcu_plan
                        .recs
                        .extend_from_slice(&arena.cur_plan[..arena.cur_plan_len]);

                    let mut cursor = 0usize;
                    replay_tree_node(
                        &fw,
                        ae_rdo,
                        state,
                        scratch,
                        rec_pic,
                        x0,
                        y0,
                        lcu_size,
                        lcu_size,
                        0,
                        true,
                        TreeComp::LumaChroma,
                        ConsPred::None,
                        &arena.cur_plan,
                        &arena.isc_pool,
                        &mut cursor,
                        Some(&mut lcu_plan),
                    );

                    /* Emit exact logged CUs/coeffs to real sequential `ae_real` */
                    let cu_id_after = state.next_cu_id;
                    let cudqp_after = state.cudqp;
                    state.next_cu_id = cu_id_before;
                    state.cudqp = cudqp_before;
                    clear_lcu_coded_flag(rec_pic, x0, y0, lcu_size);

                    cabac_encode_lcu_hdr(
                        ae_real,
                        sqh,
                        ph,
                        Some(pht),
                        0,
                        Some(&mut prev_delta_qp),
                        None,
                        None,
                        None,
                    );
                    let mut rec_cursor = 0usize;
                    let mut cu_cursor = 0usize;
                    replay_tree_node_cabac_only(
                        sqh,
                        ph,
                        pht,
                        patch_id,
                        ae_real,
                        state,
                        rec_pic,
                        x0,
                        y0,
                        lcu_size,
                        lcu_size,
                        0,
                        true,
                        TreeComp::LumaChroma,
                        ConsPred::None,
                        &lcu_plan,
                        &mut rec_cursor,
                        &mut cu_cursor,
                    );
                    cabac_encode_lcu_end(ae_real, is_last_lcu);
                    debug_assert_eq!(state.next_cu_id, cu_id_after);
                    debug_assert_eq!(state.cudqp, cudqp_after);
                }

                if ph.picture_isc_os_enable_flag != 0 {
                    let iw = lcu_size.min(rec_pic.coded_w.saturating_sub(x0));
                    let ih = lcu_size.min(rec_pic.coded_h.saturating_sub(y0));
                    scratch.isc_search.index_cu(rec_pic, x0, y0, iw, ih);
                }
                if cx == sync_col {
                    ae_rdo.save_rdo(&mut cur_row_snap);
                }
                continue;
            }

            /* LCU header */
            cabac_encode_lcu_hdr(
                ae_real,
                sqh,
                ph,
                Some(pht),
                0,
                Some(&mut prev_delta_qp),
                None,
                None,
                None,
            );

            if use_single_pass {
                /* Single-pass direct commit (ultrafast / zl-ultrafast): zero ae_rdo/replay overhead */
                patch_bits_est += encode_lcu_single_pass(
                    &fw,
                    ae_real,
                    state,
                    scratch,
                    rec_pic,
                    &mut arena.isc_pool,
                    x0,
                    y0,
                    lcu_size,
                    lcu_size,
                    0,
                    true,
                    TreeComp::LumaChroma,
                    ConsPred::None,
                );
            } else {
                /* Snapshot real LCU-start state for deterministic Phase 2 commit */
                let mut st_lcu = MaecRdoState::default();
                ae_real.save_rdo(&mut st_lcu);
                ae_rdo.load_rdo(&st_lcu);
                let b_lcu_start = ae_rdo.bits_q8();
                let state_lcu = state.clone();

                /* Phase 1: RDO partition + mode search */
                arena.cur_plan_len = 0;
                arena.isc_pool.clear();
                search_tree_node(
                    &fw,
                    ae_rdo,
                    state,
                    arena,
                    scratch,
                    rec_pic,
                    x0,
                    y0,
                    lcu_size,
                    lcu_size,
                    0,
                    true,
                    TreeComp::LumaChroma,
                    ConsPred::None,
                    1e30_f64,
                    0,
                    SplitMode::None,
                );
                patch_bits_est += (ae_rdo.bits_q8().saturating_sub(b_lcu_start) >> 8) as u64;

                if let Some(pb) = save_plan.as_deref_mut() {
                    let rec_start = pb.recs.len();
                    let cu_log_start = pb.cu_logs.len();
                    pb.recs.extend_from_slice(&arena.cur_plan[..arena.cur_plan_len]);
                    pb.lcu_ranges.push((rec_start, cu_log_start));
                }

                /* Phase 2: Deterministic commit into real MAEC & rec_pic (logging finalized CUs+coeffs for Stage 3) */
                *state = state_lcu;
                clear_scu_region(rec_pic, x0, y0, lcu_size, lcu_size);

                let mut cursor = 0usize;
                replay_tree_node(
                    &fw,
                    ae_real,
                    state,
                    scratch,
                    rec_pic,
                    x0,
                    y0,
                    lcu_size,
                    lcu_size,
                    0,
                    true,
                    TreeComp::LumaChroma,
                    ConsPred::None,
                    &arena.cur_plan,
                    &arena.isc_pool,
                    &mut cursor,
                    save_plan.as_deref_mut(),
                );
                if ph.picture_isc_os_enable_flag != 0 {
                    let iw = lcu_size.min(rec_pic.coded_w.saturating_sub(x0));
                    let ih = lcu_size.min(rec_pic.coded_h.saturating_sub(y0));
                    scratch.isc_search.index_cu(rec_pic, x0, y0, iw, ih);
                }
            }

            cabac_encode_lcu_end(ae_real, is_last_lcu);
        }
        if row_mt_sync {
            prev_row_snap = cur_row_snap;
        }
    }

    if emit_bs {
        ae_real.finish(bs);
        write_patch_end(bs);
    }
}

/// Stage 3 deterministic patch emission for two-stage ESAO/CCSAO/ALF/EALF picture packaging.
/// P0-4: Zero-recompute CABAC-only replay — emits exact LCU loop-filter enable flags
/// (`CTX_ESAO_LCU_ENABLE=398`, `CTX_CCSAO_LCU_ENABLE=399`, `CTX_ALF_LCU_ENABLE=9`, disjoint from
/// all CU/SRCC contexts) right before replaying each saved LCU `PlanRec` + `CommittedCuLog`
/// tree without re-running MC, Intra pred, transforms, quantization/RDOQ, or pixel writes.
#[allow(clippy::too_many_arguments)]
fn replay_single_patch_with_lf(
    sqh: &Avs3Sqh,
    ph: &Avs3PicHdr,
    pht: &Avs3PatchHdr,
    patch_id: u16,
    plan_buf: &PatchPlanBuf,
    bs: &mut Bitstream,
    ae_real: &mut MaecEncoder,
    state: &mut TreeState,
    replay_pic: &mut Avs3Pic,
    row_mt_ae_sync: bool,
) {
    let lcu_size = sqh.lcu_size;
    write_patch_hdr(bs, sqh, ph, pht);

    ae_real.reset(ph.pic_type);
    state.next_cu_id = (patch_id as u32) << 20;
    state.last_luma_cu_qp = pht.patch_qp as i32;
    let mut prev_delta_qp = 0i32;

    let total_lcus = pht.lcu_w * pht.lcu_h;
    let mut lcu_done = 0usize;

    for ry in 0..pht.lcu_h {
        let ly = pht.lcu_y + ry;
        if row_mt_ae_sync {
            state.cudqp = CudqpState::default();
            state.next_cu_id = ((patch_id as u32) << 24) | ((ry as u32) << 16);
        }
        for cx in 0..pht.lcu_w {
            let lx = pht.lcu_x + cx;
            let x0 = lx * lcu_size;
            let y0 = ly * lcu_size;
            let lcu_idx = ly * sqh.pic_width_in_lcu + lx;
            let (rec_start, cu_start) = plan_buf.lcu_ranges[lcu_done];

            lcu_done += 1;
            let is_last_lcu = lcu_done == total_lcus;

            cabac_encode_lcu_hdr(
                ae_real,
                sqh,
                ph,
                Some(pht),
                0,
                Some(&mut prev_delta_qp),
                None,
                None,
                None,
            );
            cabac_encode_lcu_loop_filter_flags(ae_real, sqh, ph, lcu_idx);

            let mut rec_cursor = rec_start;
            let mut cu_cursor = cu_start;
            replay_tree_node_cabac_only(
                sqh,
                ph,
                pht,
                patch_id,
                ae_real,
                state,
                replay_pic,
                x0,
                y0,
                lcu_size,
                lcu_size,
                0,
                true,
                TreeComp::LumaChroma,
                ConsPred::None,
                plan_buf,
                &mut rec_cursor,
                &mut cu_cursor,
            );

            cabac_encode_lcu_end(ae_real, is_last_lcu);
        }
    }

    ae_real.finish(bs);
    write_patch_end(bs);
}

/* =========================================================================
 * Single Frame Encoding Pipeline
 * ========================================================================= */

#[inline]
fn need_hpel_for_pic(
    cfg: &Avs3Cfg,
    pp: &PresetParams,
    pic_type: PicType,
    temporal_id: u8,
    leaf_tid: u8,
) -> bool {
    if pp.me_subpel == MeSubpel::None || cfg.intra_period == 1 {
        return false;
    }
    if pic_type == PicType::B && temporal_id >= leaf_tid {
        return false;
    }
    true
}

/// Pure-`u64` deterministic saturation-adaptive per-frame chroma QP delta derivation (`[-16, 16]`).
/// Independently evaluates Cb and Cr active display planes (`width/2 x height/2`) via
/// `score = 0.65 * sat + 0.35 * std` normalized to 8-bit scale, lowering chroma QP on saturated
/// planes and slightly raising chroma QP on monochrome/neutral planes.
fn compute_adaptive_chroma_qp_deltas(
    orig_pic: &Avs3Pic,
    bit_depth: i32,
    base_cb: i32,
    base_cr: i32,
) -> (i8, i8) {
    let cw = orig_pic.width >> 1;
    let ch = orig_pic.height >> 1;
    let n = (cw * ch) as u64;
    if n == 0 {
        return (clip3(-16, 16, base_cb) as i8, clip3(-16, 16, base_cr) as i8);
    }
    let mid = 1u64 << (bit_depth - 1);
    let bd_shift = (bit_depth - 8).max(0) as u32;
    let scale1 = (1u64 << bd_shift) as f64;
    let scale2 = (1u64 << (2 * bd_shift)) as f64;
    let nf = n as f64;

    let plane_adapt = |buf: &[Pel]| -> i32 {
        let mut sum_abs_dev = 0u64;
        let mut sum = 0u64;
        let mut sum_sq = 0u64;
        for y in 0..ch {
            let off = orig_pic.c_origin + y * orig_pic.stride_c;
            let row = &buf[off..off + cw];
            for &p in row {
                let v = p as u64;
                sum_abs_dev += v.abs_diff(mid);
                sum += v;
                sum_sq += v * v;
            }
        }
        let sat = ((sum_abs_dev as f64) / nf) / scale1;
        let mean = (sum as f64) / nf;
        let var = ((sum_sq as f64) / nf - mean * mean).max(0.0);
        let std = (var / scale2).sqrt();
        let score = 0.65 * sat + 0.35 * std;
        if score < 4.0 {
            2
        } else if score < 10.0 {
            1
        } else if score < 22.0 {
            0
        } else if score < 36.0 {
            -1
        } else if score < 52.0 {
            -2
        } else if score < 72.0 {
            -3
        } else {
            -4
        }
    };

    let adapt_cb = plane_adapt(&orig_pic.u_buf);
    let adapt_cr = plane_adapt(&orig_pic.v_buf);
    (
        clip3(-16, 16, base_cb + adapt_cb) as i8,
        clip3(-16, 16, base_cr + adapt_cr) as i8,
    )
}

impl EncCore {
    /// Zero-`unsafe`, deadlock-free, 0B `1T == NT` lossless single-patch LCU-row wavefront
    /// (`Row-MT`) over `Avs3ThreadPool::parallel_for_with_scratch`.
    /// When `save_plan == false` (`!two_stage_lf`), emits exact patch CABAC bitstream into `self.bs`;
    /// when `save_plan == true` (`two_stage_lf`), concatenates per-row `PatchPlanBuf`s into
    /// `self.st_patch_plans[0]` for seamless Stage 2 parallel LF + Stage 3 CABAC replay.
    #[allow(clippy::too_many_arguments)]
    fn encode_single_patch_row_mt(
        &mut self,
        ph_arc: &Arc<Avs3PicHdr>,
        pht: &Avs3PatchHdr,
        orig_pic: &Arc<Avs3Pic>,
        lambda_sse: f64,
        lambda_sad: f64,
        rdoq_mode: RdoqMode,
        pir_refresh_col: Option<usize>,
        cutree_qp_map: Option<&Arc<Vec<i8>>>,
        cutree_bw: usize,
        vaq_qp_map: Option<&Arc<Vec<i8>>>,
        vaq_bw: usize,
        orig_ac_prefix: Option<&Arc<Vec<u64>>>,
        orig_ac_pw: usize,
        psy_rd_scale: f64,
        psy_rdoq: f64,
        chroma_wt_cb: f64,
        chroma_wt_cr: f64,
        rec_arc: &mut Arc<Avs3Pic>,
        save_plan: bool,
    ) {
        let lcu_size = self.sqh.lcu_size;
        let lcu_w = pht.lcu_w;
        let lcu_h = pht.lcu_h;
        let total_lcus = lcu_w * lcu_h;
        let patch_id = 0u16;
        let (lag_cols, sync_col, sync_rows) = row_mt_dep_span(ph_arc, pht, self.params, lcu_size);

        let pic_total_lcus = (self.sqh.pic_width_in_lcu * self.sqh.pic_height_in_lcu).max(1);
        let patch_area_frac = (total_lcus as f64) / (pic_total_lcus as f64);
        let row_area_frac = patch_area_frac / (lcu_h.max(1) as f64);

        {
            let exps = Arc::get_mut(&mut self.lcu_exports).expect("unique lcu_exports");
            while exps.len() < total_lcus {
                exps.push(RwLock::new(CompactLcuExport::default()));
            }
            let rps = Arc::get_mut(&mut self.row_plans).expect("unique row_plans");
            while rps.len() < lcu_h {
                rps.push(Mutex::new(PatchPlanBuf::default()));
            }
            let snaps = Arc::get_mut(&mut self.row_ae_snaps).expect("unique row_ae_snaps");
            while snaps.len() < lcu_h {
                snaps.push(Mutex::new(MaecRdoState::default()));
            }
        }

        let next_row = Arc::new(AtomicUsize::new(0));
        let row_done_cols = Arc::new(
            (0..lcu_h)
                .map(|_| AtomicUsize::new(0))
                .collect::<Vec<_>>(),
        );
        let row_notify = Arc::new(
            (0..lcu_h)
                .map(|_| (Mutex::new(0usize), Condvar::new()))
                .collect::<Vec<_>>(),
        );
        let pht_arc = Arc::new(pht.clone());

        let sqh_c = Arc::clone(&self.sqh);
        let dpb_c = Arc::clone(&self.dpb);
        let ph_c = Arc::clone(ph_arc);
        let pht_c = Arc::clone(&pht_arc);
        let orig_c = Arc::clone(orig_pic);
        let rc_c = Arc::clone(&self.rc);
        let ct_c = cutree_qp_map.map(Arc::clone);
        let vaq_c = vaq_qp_map.map(Arc::clone);
        let ac_c = orig_ac_prefix.map(Arc::clone);
        let lcu_exports_c = Arc::clone(&self.lcu_exports);
        let row_plans_c = Arc::clone(&self.row_plans);
        let row_ae_snaps_c = Arc::clone(&self.row_ae_snaps);
        let next_row_c = Arc::clone(&next_row);
        let row_done_cols_c = Arc::clone(&row_done_cols);
        let row_notify_c = Arc::clone(&row_notify);
        let params = self.params;
        let is_placebo = self.is_placebo;

        let num_workers = self.eff_threads.min(lcu_h);
        self.pool.as_ref().unwrap().parallel_for_with_scratch(
            &mut self.main_ws,
            num_workers,
            move |ws, _worker_slot| {
                let mut claimed_any = false;
                let mut local_synced_cols: Vec<usize> = Vec::new();

                loop {
                    let ry = next_row_c.fetch_add(1, Ordering::Relaxed);
                    if ry >= lcu_h {
                        break;
                    }
                    if !claimed_any {
                        claimed_any = true;
                        local_synced_cols.resize(lcu_h, 0);
                        ws.init_rec_pic(&sqh_c);
                        let ws_rec = ws.rec_pic.as_mut().unwrap();
                        ws_rec.doi = ph_c.doi;
                        ws_rec.doi_mod = ph_c.decode_order_index as i32;
                        ws_rec.poi = ph_c.poi;
                        ws_rec.temporal_id = ph_c.temporal_id;
                        ws_rec.pic_type = ph_c.pic_type;
                        ws_rec.qp = ph_c.picture_qp as i32;
                        ws_rec.cu_delta_qp_flag = ph_c.cu_delta_qp_flag;
                        if ws_rec.bit_depth == 8 && ws_rec.y_buf_u8.len() == ws_rec.y_buf.len() {
                            ws_rec.y_u8_valid = true;
                        }
                    }

                    let ws_rec = ws.rec_pic.as_mut().unwrap();
                    clear_patch_plan_buf(&mut ws.plan_buf);

                    /* Row-start resets (exact match to sequential encode_single_patch) */
                    ws.state.hmvp.reset(sqh_c.num_of_hmvp_cand as usize);
                    ws.state
                        .intra_hmvp
                        .reset(sqh_c.num_of_intra_hmvp_cand as usize);
                    if ph_c.picture_isc_os_enable_flag != 0 {
                        ws.scratch.isc_search.reset_lcu_row();
                    }
                    ws.state.cudqp = CudqpState::default();
                    ws.state.next_cu_id = ((patch_id as u32) << 24) | ((ry as u32) << 16);
                    ws.state.last_luma_cu_qp = pht_c.patch_qp as i32;
                    let mut row_bits_est = 0u64;

                    if ry == 0 {
                        ws.ae_rdo.reset_rdo(ph_c.pic_type);
                    }

                    let mut fw = FrameWork {
                        sqh: &sqh_c,
                        dpb: &dpb_c,
                        ph: &ph_c,
                        pht: &pht_c,
                        orig_pic: &orig_c,
                        patch_id,
                        lambda_sse,
                        lambda_sad,
                        params,
                        rdoq_enable: rdoq_mode.is_enabled(),
                        rdoq_mode,
                        is_placebo,
                        pir_force_intra: false,
                        pir_max_ref_x: None,
                        rc_lcu_qp_off: 0,
                        cutree_qp_map: ct_c.as_deref().map(|v| v.as_slice()),
                        cutree_bw,
                        vaq_qp_map: vaq_c.as_deref().map(|v| v.as_slice()),
                        vaq_bw,
                        orig_ac_prefix: ac_c.as_deref().map(|v| v.as_slice()),
                        orig_ac_pw,
                        psy_rd_scale,
                        psy_rdoq,
                        chroma_wt_cb,
                        chroma_wt_cr,
                        lcu_x0: 0,
                        lcu_y0: 0,
                    };

                    let ly = pht_c.lcu_y + ry;
                    for cx in 0..lcu_w {
                        if ry > 0 {
                            let need_prev = (cx + lag_cols).min(lcu_w);
                            if row_done_cols_c[ry - 1].load(Ordering::Acquire) < need_prev {
                                let (ref lock, ref cvar) = row_notify_c[ry - 1];
                                let mut g = lock.lock().unwrap();
                                while *g < need_prev {
                                    g = cvar.wait(g).unwrap();
                                }
                                let _ = row_done_cols_c[ry - 1].load(Ordering::Acquire);
                            }
                            if cx == 0 {
                                let snap = row_ae_snaps_c[ry - 1].lock().unwrap();
                                ws.ae_rdo.load_rdo(&snap);
                            }
                            for r in ry.saturating_sub(sync_rows)..ry {
                                let avail = row_done_cols_c[r].load(Ordering::Acquire);
                                if local_synced_cols[r] < avail {
                                    for c in local_synced_cols[r]..avail {
                                        let exp = lcu_exports_c[r * lcu_w + c].read().unwrap();
                                        merge_compact_lcu(ws_rec, &exp);
                                    }
                                    local_synced_cols[r] = avail;
                                }
                            }
                        }

                        let lx = pht_c.lcu_x + cx;
                        let x0 = lx * lcu_size;
                        let y0 = ly * lcu_size;
                        fw.lcu_x0 = x0;
                        fw.lcu_y0 = y0;
                        if fw.params.cu_cache_enable {
                            ws.scratch.lcu_cache.reset();
                        }
                        if ph_c.picture_isc_evs_ubvs_enable_flag != 0 {
                            ws.scratch.evs_pool.clear();
                            isc_evs_on_lcu_start(
                                &mut ws.state.isc_evs_row,
                                ws_rec,
                                x0,
                                y0,
                                lcu_size,
                                pht_c.lcu_x * lcu_size,
                            );
                        }

                        if let Some(ref_col) = pir_refresh_col {
                            if lx == ref_col {
                                fw.pir_force_intra = true;
                                fw.pir_max_ref_x = None;
                            } else if lx < ref_col {
                                fw.pir_force_intra = false;
                                fw.pir_max_ref_x = Some((ref_col * lcu_size) as i32);
                            } else {
                                fw.pir_force_intra = false;
                                fw.pir_max_ref_x = None;
                            }
                        }

                        fw.rc_lcu_qp_off = if rc_c.enabled && ph_c.cu_delta_qp_flag != 0 {
                            rc_c.patch_row_qp_offset(row_area_frac, cx, lcu_w, row_bits_est)
                        } else {
                            0
                        };

                        /* Snapshot LCU-start `ae_rdo` + `state` */
                        let mut st_lcu = MaecRdoState::default();
                        ws.ae_rdo.save_rdo(&mut st_lcu);
                        let b_lcu_start = ws.ae_rdo.bits_q8();
                        let state_lcu = ws.state.clone();

                        /* Phase 1: RDO partition + mode search */
                        ws.arena.cur_plan_len = 0;
                        ws.arena.isc_pool.clear();
                        search_tree_node(
                            &fw,
                            &mut ws.ae_rdo,
                            &mut ws.state,
                            &mut ws.arena,
                            &mut ws.scratch,
                            ws_rec,
                            x0,
                            y0,
                            lcu_size,
                            lcu_size,
                            0,
                            true,
                            TreeComp::LumaChroma,
                            ConsPred::None,
                            1e30_f64,
                            0,
                            SplitMode::None,
                        );
                        row_bits_est +=
                            (ws.ae_rdo.bits_q8().saturating_sub(b_lcu_start) >> 8) as u64;

                        /* Phase 2: Deterministic commit with `ae_rdo` + log finalized CUs/coeffs */
                        ws.state = state_lcu;
                        clear_scu_region(ws_rec, x0, y0, lcu_size, lcu_size);
                        ws.ae_rdo.load_rdo(&st_lcu);

                        let rec_start = ws.plan_buf.recs.len();
                        let cu_log_start = ws.plan_buf.cu_logs.len();
                        ws.plan_buf
                            .recs
                            .extend_from_slice(&ws.arena.cur_plan[..ws.arena.cur_plan_len]);
                        ws.plan_buf.lcu_ranges.push((rec_start, cu_log_start));

                        let mut cursor = 0usize;
                        replay_tree_node(
                            &fw,
                            &mut ws.ae_rdo,
                            &mut ws.state,
                            &mut ws.scratch,
                            ws_rec,
                            x0,
                            y0,
                            lcu_size,
                            lcu_size,
                            0,
                            true,
                            TreeComp::LumaChroma,
                            ConsPred::None,
                            &ws.arena.cur_plan,
                            &ws.arena.isc_pool,
                            &mut cursor,
                            Some(&mut ws.plan_buf),
                        );

                        if ph_c.picture_isc_os_enable_flag != 0 {
                            let iw = lcu_size.min(ws_rec.coded_w.saturating_sub(x0));
                            let ih = lcu_size.min(ws_rec.coded_h.saturating_sub(y0));
                            ws.scratch.isc_search.index_cu(ws_rec, x0, y0, iw, ih);
                        }

                        /* Publish CompactLcuExport + optional AE snapshot BEFORE Release progress */
                        {
                            let mut exp = lcu_exports_c[ry * lcu_w + cx].write().unwrap();
                            extract_compact_lcu(ws_rec, x0, y0, lcu_size, &mut exp);
                        }
                        if cx == sync_col {
                            let mut snap = row_ae_snaps_c[ry].lock().unwrap();
                            ws.ae_rdo.save_rdo(&mut snap);
                        }

                        let done = cx + 1;
                        row_done_cols_c[ry].store(done, Ordering::Release);
                        let (ref lock, ref cvar) = row_notify_c[ry];
                        {
                            let mut g = lock.lock().unwrap();
                            *g = done;
                        }
                        cvar.notify_all();
                    }

                    /* Row ry is already present in this worker's ws_rec if it claims ry+1 next */
                    local_synced_cols[ry] = lcu_w;
                    {
                        let mut dst = row_plans_c[ry].lock().unwrap();
                        std::mem::swap(&mut *dst, &mut ws.plan_buf);
                    }
                }

                /* Preserve global clean-worker-rec_pic invariant for subsequent frames/stages */
                if claimed_any {
                    let ws_rec = ws.rec_pic.as_mut().unwrap();
                    ws_rec.clear_maps_uncoded();
                }
            },
        );

        /* Merge all finished LCU exports back into master rec_pic (including 8-bit y_buf_u8) */
        {
            let rec_m = Arc::get_mut(rec_arc).expect("unique rec_pic");
            if rec_m.bit_depth == 8 && rec_m.y_buf_u8.len() == rec_m.y_buf.len() {
                rec_m.y_u8_valid = true;
            }
            let exps = Arc::get_mut(&mut self.lcu_exports).expect("unique lcu_exports");
            for idx in 0..total_lcus {
                let exp = exps[idx].get_mut().unwrap();
                merge_compact_lcu(rec_m, exp);
            }
        }

        let row_plans_m = Arc::get_mut(&mut self.row_plans).expect("unique row_plans");
        if save_plan {
            if self.st_patch_plans.is_empty() {
                self.st_patch_plans.push(PatchPlanBuf::default());
            }
            let dst = &mut self.st_patch_plans[0];
            clear_patch_plan_buf(dst);
            for ry in 0..lcu_h {
                let rp = row_plans_m[ry].get_mut().unwrap();
                append_patch_plan_buf(dst, rp);
            }
        } else {
            let replay_pic = self.replay_pic.get_or_insert_with(|| {
                Avs3Pic::new(
                    self.sqh.horizontal_size as usize,
                    self.sqh.vertical_size as usize,
                    self.sqh.lcu_size,
                    self.sqh.bit_depth,
                    true,
                )
            });
            replay_pic.doi = ph_arc.doi;
            replay_pic.doi_mod = ph_arc.decode_order_index as i32;
            replay_pic.poi = ph_arc.poi;
            replay_pic.temporal_id = ph_arc.temporal_id;
            replay_pic.pic_type = ph_arc.pic_type;
            replay_pic.qp = ph_arc.picture_qp as i32;
            replay_pic.cu_delta_qp_flag = ph_arc.cu_delta_qp_flag;
            replay_pic.clear_maps_uncoded();

            write_patch_hdr(&mut self.bs, &self.sqh, ph_arc, pht);
            self.main_ws.ae_real.reset(ph_arc.pic_type);
            self.main_ws.state.last_luma_cu_qp = pht.patch_qp as i32;
            let mut prev_delta_qp = 0i32;
            let mut lcu_done = 0usize;

            for ry in 0..lcu_h {
                self.main_ws.state.cudqp = CudqpState::default();
                self.main_ws.state.next_cu_id =
                    ((patch_id as u32) << 24) | ((ry as u32) << 16);
                let rp = row_plans_m[ry].get_mut().unwrap();
                let ly = pht.lcu_y + ry;
                for cx in 0..lcu_w {
                    let lx = pht.lcu_x + cx;
                    let x0 = lx * lcu_size;
                    let y0 = ly * lcu_size;
                    let (rec_start, cu_start) = rp.lcu_ranges[cx];
                    lcu_done += 1;
                    let is_last_lcu = lcu_done == total_lcus;

                    cabac_encode_lcu_hdr(
                        &mut self.main_ws.ae_real,
                        &self.sqh,
                        ph_arc,
                        Some(pht),
                        0,
                        Some(&mut prev_delta_qp),
                        None,
                        None,
                        None,
                    );
                    let mut rec_cursor = rec_start;
                    let mut cu_cursor = cu_start;
                    replay_tree_node_cabac_only(
                        &self.sqh,
                        ph_arc,
                        pht,
                        patch_id,
                        &mut self.main_ws.ae_real,
                        &mut self.main_ws.state,
                        replay_pic,
                        x0,
                        y0,
                        lcu_size,
                        lcu_size,
                        0,
                        true,
                        TreeComp::LumaChroma,
                        ConsPred::None,
                        rp,
                        &mut rec_cursor,
                        &mut cu_cursor,
                    );
                    cabac_encode_lcu_end(&mut self.main_ws.ae_real, is_last_lcu);
                }
            }
            self.main_ws.ae_real.finish(&mut self.bs);
            write_patch_end(&mut self.bs);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_frame<F: FnMut(usize, &[u8])>(
        &mut self,
        orig_pic: &Arc<Avs3Pic>,
        pic_type: PicType,
        doi: i32,
        poi: i32,
        temporal_id: u8,
        leaf_tid: u8,
        qp: i32,
        lookahead_cplx: Option<f64>,
        cutree_qp_map: Option<&Arc<Vec<i8>>>,
        cutree_bw: usize,
        out_buf: &mut Vec<u8>,
        mut on_patch: F,
    ) -> Result<EncStat, String> {
        /* Frame-level CBR/CRF/BBV QP selection (no-op in CQP mode) */
        let eff_qp = Arc::get_mut(&mut self.rc)
            .expect("unique rc")
            .choose_frame_qp_with_cplx(pic_type, temporal_id, qp, lookahead_cplx);

        /* Prepare Picture Header */
        let mut ph_raw = pic_hdr_init(&self.sqh, &self.cfg, pic_type, doi, poi, eff_qp);
        ph_raw.temporal_id = temporal_id;
        if self.cfg.chroma_qp_adapt {
            let (cb_d, cr_d) = compute_adaptive_chroma_qp_deltas(
                orig_pic,
                self.sqh.bit_depth,
                self.cfg.cb_qp_delta,
                self.cfg.cr_qp_delta,
            );
            ph_raw.chroma_quant_param_delta_cb = cb_d;
            ph_raw.chroma_quant_param_delta_cr = cr_d;
            ph_raw.chroma_quant_param_disable_flag = u8::from(cb_d == 0 && cr_d == 0);
        }

        /* Build RPL0 / RPL1 before updating DPB (respecting preset max_refs_l0 / l1) */
        match pic_type {
            PicType::P => {
                let dpb_cap = self.sqh.max_dpb_size.saturating_sub(1).max(1);
                let max_refs = self.params.max_refs_l0.max(1).min(dpb_cap).min(4);
                ph_raw.rpl[0] = dpb_build_rpl_ldp(&self.dpb, doi, poi, max_refs);
                ph_raw.num_ref_active[0] = self
                    .params
                    .max_refs_l0
                    .max(1)
                    .min(ph_raw.rpl[0].num_ref_pic)
                    .max(1);
                ph_raw.num_ref_active[1] = 0;
                ph_raw.num_ref_active_override_flag = u8::from(
                    ph_raw.num_ref_active[0] != (self.sqh.num_ref_default_active_minus1[0] + 1),
                );
                ph_raw.num_ref_active_minus1[0] = ph_raw.num_ref_active[0] - 1;
                ph_raw.num_ref_active_minus1[1] = 0;
            }
            PicType::B => {
                let (rpl0, rpl1, act0, act1) = build_rpl_rab_hierarchical(
                    &self.dpb,
                    doi,
                    poi,
                    temporal_id,
                    leaf_tid,
                    self.params.max_refs_l0,
                    self.params.max_refs_l1,
                    self.sqh.output_reorder_delay as i32,
                    &[],
                );
                ph_raw.rpl[0] = rpl0;
                ph_raw.rpl[1] = rpl1;
                ph_raw.num_ref_active[0] = act0;
                ph_raw.num_ref_active[1] = act1;
                let def0 = self.sqh.num_ref_default_active_minus1[0] + 1;
                let def1 = self.sqh.num_ref_default_active_minus1[1] + 1;
                ph_raw.num_ref_active_override_flag =
                    u8::from(ph_raw.num_ref_active[0] != def0 || ph_raw.num_ref_active[1] != def1);
                ph_raw.num_ref_active_minus1[0] = ph_raw.num_ref_active[0] - 1;
                ph_raw.num_ref_active_minus1[1] = ph_raw.num_ref_active[1] - 1;
            }
            PicType::I => {
                ph_raw.num_ref_active = [0, 0];
            }
        }

        /* Section 9.2.2, 9.2.4, 9.2.5: Update DPB & construct ref_list[0/1] */
        let (slot_idx, mut rec_pic_raw) = {
            let dpb_m = Arc::get_mut(&mut self.dpb).expect("unique dpb");
            dpb_update_before_pic(dpb_m, &ph_raw);
            dpb_take_free_slot(dpb_m, &self.sqh)
                .ok_or_else(|| "DPB has no free picture slot".to_string())?
        };
        rec_pic_raw.doi = doi;
        rec_pic_raw.doi_mod = ph_raw.decode_order_index as i32;
        rec_pic_raw.poi = poi;
        rec_pic_raw.temporal_id = temporal_id;
        rec_pic_raw.pic_type = pic_type;
        rec_pic_raw.qp = ph_raw.picture_qp as i32;
        rec_pic_raw.cu_delta_qp_flag = ph_raw.cu_delta_qp_flag;
        rec_pic_raw.reset_patch_ids(u16::MAX);

        let mut rec_arc = Arc::new(rec_pic_raw);
        let mut ph_arc = Arc::new(ph_raw);

        /* Periodic Intra Refresh rolling LCU column index on P-frames */
        let pir_refresh_col = if self.cfg.intra_refresh && pic_type == PicType::P && doi > 0 {
            let cols = self.sqh.pic_width_in_lcu.max(1);
            Some(((doi - 1) as usize) % cols)
        } else {
            None
        };

        let emit_sqh = !self.seq_hdr_emitted || (self.cfg.repeat_headers && pic_type == PicType::I);
        let use_bbv_delay = self.cfg.bbv_delay_enable && self.sqh.temporal_id_enable_flag == 0;
        let max_qp = 63 + 8 * (self.sqh.bit_depth - 8);
        let num_patches = self.sqh.num_patch_cols * self.sqh.num_patch_rows;
        let lcu_size = self.sqh.lcu_size;

        /* Compute exact SQH prefix bytes FIRST so Appendix C Method 1 bbv_delay is exact */
        self.bs.reset();
        if emit_sqh {
            write_sqh(&mut self.bs, &self.sqh);
        }
        let sqh_prefix_bytes = self.bs.byte_count();
        if use_bbv_delay {
            let bbv_d = Arc::get_mut(&mut self.rc)
                .expect("unique rc")
                .compute_bbv_delay(sqh_prefix_bytes);
            Arc::get_mut(&mut ph_arc).expect("unique ph").bbv_delay = bbv_d;
        }

        let mut after_pic_hdr_len = 0usize;
        let mut patch_ranges: Vec<(usize, usize)> = Vec::with_capacity(num_patches);
        let two_stage_lf = self.sqh.esao_enable_flag != 0
            || self.sqh.ccsao_enable_flag != 0
            || self.sqh.alf_enable_flag != 0;

        /* Precompute deterministic frame-level VAQ map & 4x4 Hadamard AC prefix sum (once per frame) */
        let (vaq_qp_map, vaq_bw) = if ph_arc.cu_delta_qp_flag != 0 {
            compute_vaq_qp_map(
                orig_pic,
                self.cfg.aq_mode,
                self.cfg.aq_strength,
                self.sqh.bit_depth,
            )
            .map_or((None, 0), |(m, bw)| (Some(m), bw))
        } else {
            (None, 0)
        };
        let (orig_ac_prefix, orig_ac_pw) = if self.cfg.psy_rd > 0.0 {
            let (p, pw) = compute_orig_ac_prefix(orig_pic);
            (Some(p), pw)
        } else {
            (None, 0)
        };
        let psy_rdoq = self.cfg.psy_rdoq.max(0.0) as f64;
        let alf_hist_view = if self.sqh.alf_enable_flag != 0 {
            Some(self.alf_history.view_for(
                pic_type,
                temporal_id,
                self.sqh.ealf_enable_flag != 0,
            ))
        } else {
            None
        };

        /* Deterministic CBR/VBV Underflow Re-encode Guard (runs once unless BBV budget exceeded) */
        let max_attempts = if use_bbv_delay && (self.rc.enabled || self.rc.vbv_capped) {
            4usize
        } else {
            1usize
        };

        for attempt in 0..max_attempts {
            if attempt > 0 {
                self.bs.reset();
                if emit_sqh {
                    write_sqh(&mut self.bs, &self.sqh);
                }
                {
                    let rec_m = Arc::get_mut(&mut rec_arc).expect("unique rec_pic");
                    rec_m.clear_maps_uncoded();
                }
                {
                    let ph_m = Arc::get_mut(&mut ph_arc).expect("unique ph");
                    ph_m.esao = EsaoPicParam::default();
                    ph_m.ccsao = CcsaoPicParam::default();
                    ph_m.alf = AlfPicParam::default();
                    ph_m.alf.is_ealf = self.sqh.ealf_enable_flag != 0;
                    ph_m.alf.luma_filter_num = 1;
                    ph_m.picture_alf_enable_flag = [0; 3];
                }
            }
            {
                let rec_m = Arc::get_mut(&mut rec_arc).expect("unique rec_pic");
                rec_m.qp = ph_arc.picture_qp as i32;
                rec_m.cu_delta_qp_flag = ph_arc.cu_delta_qp_flag;
            }
            let lambda_sse = calc_lambda_sse(ph_arc.picture_qp as i32, pic_type);
            let lambda_sad = lambda_sse.sqrt();
            let (chroma_wt_cb, chroma_wt_cr) =
                calc_chroma_rdo_weights(&ph_arc, self.sqh.bit_depth);
            let psy_rd_scale = if self.cfg.psy_rd > 0.0 {
                (self.cfg.psy_rd as f64) * 0.25 * lambda_sad
            } else {
                0.0
            };
            let rdoq_mode = if self.params.single_pass_commit && !two_stage_lf {
                RdoqMode::Off
            } else {
                self.params.resolve_rdoq_mode(self.cfg.rdoq_enable)
            };

            let pht0 = patch_hdr_init(&self.sqh, &ph_arc, 0);
            let row_mt_ae_sync = is_row_mt_ae_sync(
                &self.cfg,
                self.params,
                &self.sqh,
                &ph_arc,
                &pht0,
                num_patches,
                two_stage_lf,
            );

            if !two_stage_lf {
                /* Direct zero-overhead path (ESAO, CCSAO & ALF/EALF disabled) */
                if pic_type == PicType::I {
                    write_intra_pic_hdr(&mut self.bs, &self.sqh, &ph_arc);
                } else {
                    write_inter_pic_hdr(&mut self.bs, &self.sqh, &ph_arc);
                }
                after_pic_hdr_len = self.bs.byte_count();
                patch_ranges.clear();

                if row_mt_ae_sync && self.pool.is_some() {
                    let p_start = self.bs.byte_count();
                    self.encode_single_patch_row_mt(
                        &ph_arc,
                        &pht0,
                        orig_pic,
                        lambda_sse,
                        lambda_sad,
                        rdoq_mode,
                        pir_refresh_col,
                        cutree_qp_map,
                        cutree_bw,
                        vaq_qp_map.as_ref(),
                        vaq_bw,
                        orig_ac_prefix.as_ref(),
                        orig_ac_pw,
                        psy_rd_scale,
                        psy_rdoq,
                        chroma_wt_cb,
                        chroma_wt_cr,
                        &mut rec_arc,
                        false,
                    );
                    let p_end = self.bs.byte_count();
                    patch_ranges.push((p_start, p_end));
                } else if num_patches <= 1 || self.pool.is_none() {
                    let rec_m = Arc::get_mut(&mut rec_arc).expect("unique rec_pic");
                    let ct_slice = cutree_qp_map.map(|v| v.as_slice());
                    let vaq_slice = vaq_qp_map.as_deref().map(|v| v.as_slice());
                    let ac_slice = orig_ac_prefix.as_deref().map(|v| v.as_slice());
                    for p in 0..num_patches {
                        let pht = patch_hdr_init(&self.sqh, &ph_arc, p);
                        let p_start = self.bs.byte_count();
                        encode_single_patch(
                            &self.sqh,
                            &self.dpb,
                            &ph_arc,
                            &pht,
                            orig_pic,
                            p as u16,
                            lambda_sse,
                            lambda_sad,
                            self.params,
                            rdoq_mode,
                            self.is_placebo,
                            pir_refresh_col,
                            &self.rc,
                            ct_slice,
                            cutree_bw,
                            vaq_slice,
                            vaq_bw,
                            ac_slice,
                            orig_ac_pw,
                            psy_rd_scale,
                            psy_rdoq,
                            chroma_wt_cb,
                            chroma_wt_cr,
                            &mut self.bs,
                            &mut self.main_ws.ae_real,
                            &mut self.main_ws.ae_rdo,
                            &mut self.main_ws.state,
                            &mut self.main_ws.arena,
                            &mut self.main_ws.scratch,
                            rec_m,
                            None,
                            row_mt_ae_sync,
                        );
                        let p_end = self.bs.byte_count();
                        patch_ranges.push((p_start, p_end));
                    }
                } else {
                    {
                        let po = Arc::get_mut(&mut self.patch_out).expect("unique patch_out");
                        while po.len() < num_patches {
                            po.push(Mutex::new(CompactPatchResult::default()));
                        }
                    }
                    let patch_hdrs = Arc::new(
                        (0..num_patches)
                            .map(|p| patch_hdr_init(&self.sqh, &ph_arc, p))
                            .collect::<Vec<_>>(),
                    );
                    let sqh_c = Arc::clone(&self.sqh);
                    let dpb_c = Arc::clone(&self.dpb);
                    let ph_c = Arc::clone(&ph_arc);
                    let patch_hdrs_c = Arc::clone(&patch_hdrs);
                    let orig_c = Arc::clone(orig_pic);
                    let rc_c = Arc::clone(&self.rc);
                    let ct_c = cutree_qp_map.map(Arc::clone);
                    let vaq_c = vaq_qp_map.as_ref().map(Arc::clone);
                    let ac_c = orig_ac_prefix.as_ref().map(Arc::clone);
                    let patch_out_c = Arc::clone(&self.patch_out);
                    let params = self.params;
                    let is_placebo = self.is_placebo;

                    self.pool.as_ref().unwrap().parallel_for_with_scratch(
                        &mut self.main_ws,
                        num_patches,
                        move |ws, p| {
                            let pht = &patch_hdrs_c[p];
                            ws.init_rec_pic(&sqh_c);
                            let ws_rec = ws.rec_pic.as_mut().unwrap();
                            ws_rec.doi = ph_c.doi;
                            ws_rec.doi_mod = ph_c.decode_order_index as i32;
                            ws_rec.poi = ph_c.poi;
                            ws_rec.temporal_id = ph_c.temporal_id;
                            ws_rec.pic_type = ph_c.pic_type;
                            ws_rec.qp = ph_c.picture_qp as i32;
                            ws_rec.cu_delta_qp_flag = ph_c.cu_delta_qp_flag;
                            ws.bs.reset();

                            encode_single_patch(
                                &sqh_c,
                                &dpb_c,
                                &ph_c,
                                pht,
                                &orig_c,
                                p as u16,
                                lambda_sse,
                                lambda_sad,
                                params,
                                rdoq_mode,
                                is_placebo,
                                pir_refresh_col,
                                &rc_c,
                                ct_c.as_deref().map(|v| v.as_slice()),
                                cutree_bw,
                                vaq_c.as_deref().map(|v| v.as_slice()),
                                vaq_bw,
                                ac_c.as_deref().map(|v| v.as_slice()),
                                orig_ac_pw,
                                psy_rd_scale,
                                psy_rdoq,
                                chroma_wt_cb,
                                chroma_wt_cr,
                                &mut ws.bs,
                                &mut ws.ae_real,
                                &mut ws.ae_rdo,
                                &mut ws.state,
                                &mut ws.arena,
                                &mut ws.scratch,
                                ws_rec,
                                None,
                                false,
                            );

                            let mut out = patch_out_c[p].lock().unwrap();
                            extract_compact_patch(ws_rec, pht, lcu_size, &mut out);
                            out.bs_bytes.clear();
                            out.bs_bytes.extend_from_slice(ws.bs.as_slice());
                            drop(out);
                            clear_patch_scu_region(ws_rec, pht, lcu_size);
                        },
                    );

                    let rec_m = Arc::get_mut(&mut rec_arc).expect("unique rec_pic");
                    let po = Arc::get_mut(&mut self.patch_out).expect("unique patch_out");
                    for p in 0..num_patches {
                        let res = po[p].get_mut().unwrap();
                        let p_start = self.bs.byte_count();
                        self.bs.write_raw_bytes(&res.bs_bytes);
                        let p_end = self.bs.byte_count();
                        patch_ranges.push((p_start, p_end));
                        apply_compact_patch(rec_m, res, lcu_size);
                    }
                }
            } else {
                /* Two-Stage Picture Packaging for ESAO + CCSAO + ALF/EALF:
                 * Stage 1: Encode all patches (saving per-LCU PlanRecs) & merge rec_pic
                 * Stage 1.5/2: Run parallel DBF -> ESAO -> CCSAO -> ALF/EALF & populate ph
                 * Stage 3: Emit PicHdr with final LF params + parallel CABAC-only patch replay */
                let patch_hdrs = Arc::new(
                    (0..num_patches)
                        .map(|p| patch_hdr_init(&self.sqh, &ph_arc, p))
                        .collect::<Vec<_>>(),
                );

                if row_mt_ae_sync && self.pool.is_some() {
                    self.encode_single_patch_row_mt(
                        &ph_arc,
                        &patch_hdrs[0],
                        orig_pic,
                        lambda_sse,
                        lambda_sad,
                        rdoq_mode,
                        pir_refresh_col,
                        cutree_qp_map,
                        cutree_bw,
                        vaq_qp_map.as_ref(),
                        vaq_bw,
                        orig_ac_prefix.as_ref(),
                        orig_ac_pw,
                        psy_rd_scale,
                        psy_rdoq,
                        chroma_wt_cb,
                        chroma_wt_cr,
                        &mut rec_arc,
                        true,
                    );
                } else if num_patches <= 1 || self.pool.is_none() {
                    while self.st_patch_plans.len() < num_patches {
                        self.st_patch_plans.push(PatchPlanBuf::default());
                    }
                    let rec_m = Arc::get_mut(&mut rec_arc).expect("unique rec_pic");
                    let ct_slice = cutree_qp_map.map(|v| v.as_slice());
                    let vaq_slice = vaq_qp_map.as_deref().map(|v| v.as_slice());
                    let ac_slice = orig_ac_prefix.as_deref().map(|v| v.as_slice());
                    for p in 0..num_patches {
                        encode_single_patch(
                            &self.sqh,
                            &self.dpb,
                            &ph_arc,
                            &patch_hdrs[p],
                            orig_pic,
                            p as u16,
                            lambda_sse,
                            lambda_sad,
                            self.params,
                            rdoq_mode,
                            self.is_placebo,
                            pir_refresh_col,
                            &self.rc,
                            ct_slice,
                            cutree_bw,
                            vaq_slice,
                            vaq_bw,
                            ac_slice,
                            orig_ac_pw,
                            psy_rd_scale,
                            psy_rdoq,
                            chroma_wt_cb,
                            chroma_wt_cr,
                            &mut self.bs,
                            &mut self.main_ws.ae_real,
                            &mut self.main_ws.ae_rdo,
                            &mut self.main_ws.state,
                            &mut self.main_ws.arena,
                            &mut self.main_ws.scratch,
                            rec_m,
                            Some(&mut self.st_patch_plans[p]),
                            row_mt_ae_sync,
                        );
                    }
                } else {
                    {
                        let po = Arc::get_mut(&mut self.patch_out).expect("unique patch_out");
                        while po.len() < num_patches {
                            po.push(Mutex::new(CompactPatchResult::default()));
                        }
                    }
                    let sqh_c = Arc::clone(&self.sqh);
                    let dpb_c = Arc::clone(&self.dpb);
                    let ph_c = Arc::clone(&ph_arc);
                    let patch_hdrs_c = Arc::clone(&patch_hdrs);
                    let orig_c = Arc::clone(orig_pic);
                    let rc_c = Arc::clone(&self.rc);
                    let ct_c = cutree_qp_map.map(Arc::clone);
                    let vaq_c = vaq_qp_map.as_ref().map(Arc::clone);
                    let ac_c = orig_ac_prefix.as_ref().map(Arc::clone);
                    let patch_out_c = Arc::clone(&self.patch_out);
                    let params = self.params;
                    let is_placebo = self.is_placebo;

                    self.pool.as_ref().unwrap().parallel_for_with_scratch(
                        &mut self.main_ws,
                        num_patches,
                        move |ws, p| {
                            let pht = &patch_hdrs_c[p];
                            ws.init_rec_pic(&sqh_c);
                            let ws_rec = ws.rec_pic.as_mut().unwrap();
                            ws_rec.doi = ph_c.doi;
                            ws_rec.doi_mod = ph_c.decode_order_index as i32;
                            ws_rec.poi = ph_c.poi;
                            ws_rec.temporal_id = ph_c.temporal_id;
                            ws_rec.pic_type = ph_c.pic_type;
                            ws_rec.qp = ph_c.picture_qp as i32;
                            ws_rec.cu_delta_qp_flag = ph_c.cu_delta_qp_flag;

                            encode_single_patch(
                                &sqh_c,
                                &dpb_c,
                                &ph_c,
                                pht,
                                &orig_c,
                                p as u16,
                                lambda_sse,
                                lambda_sad,
                                params,
                                rdoq_mode,
                                is_placebo,
                                pir_refresh_col,
                                &rc_c,
                                ct_c.as_deref().map(|v| v.as_slice()),
                                cutree_bw,
                                vaq_c.as_deref().map(|v| v.as_slice()),
                                vaq_bw,
                                ac_c.as_deref().map(|v| v.as_slice()),
                                orig_ac_pw,
                                psy_rd_scale,
                                psy_rdoq,
                                chroma_wt_cb,
                                chroma_wt_cr,
                                &mut ws.bs,
                                &mut ws.ae_real,
                                &mut ws.ae_rdo,
                                &mut ws.state,
                                &mut ws.arena,
                                &mut ws.scratch,
                                ws_rec,
                                Some(&mut ws.plan_buf),
                                false,
                            );

                            let mut out = patch_out_c[p].lock().unwrap();
                            extract_compact_patch(ws_rec, pht, lcu_size, &mut out);
                            std::mem::swap(&mut out.plan_buf, &mut ws.plan_buf);
                            drop(out);
                            clear_patch_scu_region(ws_rec, pht, lcu_size);
                        },
                    );

                    let rec_m = Arc::get_mut(&mut rec_arc).expect("unique rec_pic");
                    let po = Arc::get_mut(&mut self.patch_out).expect("unique patch_out");
                    for p in 0..num_patches {
                        let res = po[p].get_mut().unwrap();
                        apply_compact_patch(rec_m, res, lcu_size);
                    }
                }

                /* Stage 1.5: Parallel 2-Pass In-Loop Deblocking Filter (Sec 9.10) */
                deblock_pic_with_pool(
                    self.pool.as_ref(),
                    self.eff_threads,
                    &mut rec_arc,
                    &self.sqh,
                    &ph_arc,
                    Some(&self.dpb),
                    &mut self.dbf_bands,
                );

                /* Stage 2: Solve & Apply ESAO (Sec 9.11.2) -> CCSAO (Sec 9.11.3) -> ALF/EALF (Sec 9.12) */
                {
                    let rec_m = Arc::get_mut(&mut rec_arc).expect("unique rec_pic");
                    let ph_m = Arc::get_mut(&mut ph_arc).expect("unique ph");
                    if self.sqh.ccsao_enable_flag != 0 {
                        let dbf_pic = self.ccsao_dbf_pic.get_or_insert_with(|| {
                            Avs3Pic::new(
                                self.sqh.horizontal_size as usize,
                                self.sqh.vertical_size as usize,
                                self.sqh.lcu_size,
                                self.sqh.bit_depth,
                                false,
                            )
                        });
                        dbf_pic.y_buf.copy_from_slice(&rec_m.y_buf);
                        dbf_pic.u_buf.copy_from_slice(&rec_m.u_buf);
                        dbf_pic.v_buf.copy_from_slice(&rec_m.v_buf);
                    }
                    if let Some(ref pool) = self.pool {
                        let par_for = |count: usize, f: Arc<dyn Fn(usize) + Send + Sync + 'static>| {
                            pool.parallel_for(count, f);
                        };
                        if self.sqh.esao_enable_flag != 0 {
                            esao_encode_picture_par(
                                orig_pic,
                                rec_m,
                                &self.sqh,
                                ph_m,
                                lambda_sse,
                                &par_for,
                            );
                        }
                        if self.sqh.ccsao_enable_flag != 0 {
                            let dbf_ref = self
                                .ccsao_dbf_pic
                                .as_ref()
                                .expect("ccsao_dbf_pic snapshot initialized");
                            ccsao_encode_picture_par(
                                orig_pic,
                                dbf_ref,
                                rec_m,
                                &self.sqh,
                                ph_m,
                                lambda_sse,
                                &par_for,
                            );
                        }
                        if self.sqh.alf_enable_flag != 0 {
                            alf_encode_picture_par_with_hist(
                                orig_pic,
                                rec_m,
                                &self.sqh,
                                ph_m,
                                lambda_sse,
                                &par_for,
                                alf_hist_view.as_ref(),
                            );
                        }
                    } else {
                        if self.sqh.esao_enable_flag != 0 {
                            esao_encode_picture(orig_pic, rec_m, &self.sqh, ph_m, lambda_sse);
                        }
                        if self.sqh.ccsao_enable_flag != 0 {
                            let dbf_ref = self
                                .ccsao_dbf_pic
                                .as_ref()
                                .expect("ccsao_dbf_pic snapshot initialized");
                            ccsao_encode_picture(
                                orig_pic,
                                dbf_ref,
                                rec_m,
                                &self.sqh,
                                ph_m,
                                lambda_sse,
                            );
                        }
                        if self.sqh.alf_enable_flag != 0 {
                            alf_encode_picture_with_hist(
                                orig_pic,
                                rec_m,
                                &self.sqh,
                                ph_m,
                                lambda_sse,
                                alf_hist_view.as_ref(),
                            );
                        }
                    }
                }

                /* Stage 3: Emit Final PicHdr (with solved ESAO/CCSAO/ALF params) + Patch Replay */
                self.bs.reset();
                if emit_sqh {
                    write_sqh(&mut self.bs, &self.sqh);
                }
                if pic_type == PicType::I {
                    write_intra_pic_hdr(&mut self.bs, &self.sqh, &ph_arc);
                } else {
                    write_inter_pic_hdr(&mut self.bs, &self.sqh, &ph_arc);
                }
                after_pic_hdr_len = self.bs.byte_count();
                patch_ranges.clear();

                if num_patches <= 1 || self.pool.is_none() {
                    let replay_pic = self.replay_pic.get_or_insert_with(|| {
                        Avs3Pic::new(
                            self.sqh.horizontal_size as usize,
                            self.sqh.vertical_size as usize,
                            self.sqh.lcu_size,
                            self.sqh.bit_depth,
                            true,
                        )
                    });
                    replay_pic.doi = doi;
                    replay_pic.doi_mod = ph_arc.decode_order_index as i32;
                    replay_pic.poi = poi;
                    replay_pic.temporal_id = temporal_id;
                    replay_pic.pic_type = pic_type;
                    replay_pic.qp = ph_arc.picture_qp as i32;
                    replay_pic.cu_delta_qp_flag = ph_arc.cu_delta_qp_flag;
                    replay_pic.clear_maps_uncoded();

                    for p in 0..num_patches {
                        let p_start = self.bs.byte_count();
                        replay_single_patch_with_lf(
                            &self.sqh,
                            &ph_arc,
                            &patch_hdrs[p],
                            p as u16,
                            &self.st_patch_plans[p],
                            &mut self.bs,
                            &mut self.main_ws.ae_real,
                            &mut self.main_ws.state,
                            replay_pic,
                            row_mt_ae_sync,
                        );
                        let p_end = self.bs.byte_count();
                        patch_ranges.push((p_start, p_end));
                    }
                } else {
                    let sqh_c = Arc::clone(&self.sqh);
                    let ph_c = Arc::clone(&ph_arc);
                    let patch_hdrs_c = Arc::clone(&patch_hdrs);
                    let patch_out_c = Arc::clone(&self.patch_out);

                    self.pool.as_ref().unwrap().parallel_for_with_scratch(
                        &mut self.main_ws,
                        num_patches,
                        move |ws, p| {
                            {
                                let mut out = patch_out_c[p].lock().unwrap();
                                std::mem::swap(&mut ws.plan_buf, &mut out.plan_buf);
                            }
                            let pht = &patch_hdrs_c[p];
                            ws.init_rec_pic(&sqh_c);
                            let ws_rec = ws.rec_pic.as_mut().unwrap();
                            ws_rec.doi = ph_c.doi;
                            ws_rec.doi_mod = ph_c.decode_order_index as i32;
                            ws_rec.poi = ph_c.poi;
                            ws_rec.temporal_id = ph_c.temporal_id;
                            ws_rec.pic_type = ph_c.pic_type;
                            ws_rec.qp = ph_c.picture_qp as i32;
                            ws_rec.cu_delta_qp_flag = ph_c.cu_delta_qp_flag;
                            ws.bs.reset();

                            replay_single_patch_with_lf(
                                &sqh_c,
                                &ph_c,
                                pht,
                                p as u16,
                                &ws.plan_buf,
                                &mut ws.bs,
                                &mut ws.ae_real,
                                &mut ws.state,
                                ws_rec,
                                false,
                            );
                            clear_patch_scu_region(ws_rec, pht, lcu_size);

                            let mut out = patch_out_c[p].lock().unwrap();
                            out.bs_bytes.clear();
                            out.bs_bytes.extend_from_slice(ws.bs.as_slice());
                            std::mem::swap(&mut ws.plan_buf, &mut out.plan_buf);
                        },
                    );

                    let po = Arc::get_mut(&mut self.patch_out).expect("unique patch_out");
                    for p in 0..num_patches {
                        let res = po[p].get_mut().unwrap();
                        let p_start = self.bs.byte_count();
                        self.bs.write_raw_bytes(&res.bs_bytes);
                        let p_end = self.bs.byte_count();
                        patch_ranges.push((p_start, p_end));
                    }
                }
            }

            /* Check CBR/VBV BBV underflow guard before committing */
            if attempt + 1 < max_attempts && (ph_arc.picture_qp as i32) < max_qp {
                let body_bits =
                    ((self.bs.byte_count().saturating_sub(sqh_prefix_bytes + 4)) * 8) as f64;
                let budget_bits = self.rc.current_bbv_budget_bits();
                if body_bits > 0.88 * budget_bits {
                    let ratio = (body_bits / (budget_bits * 0.80).max(256.0)).max(1.1);
                    let bump = (8.0 * ratio.log2()).ceil().max(4.0) as i32;
                    Arc::get_mut(&mut ph_arc).expect("unique ph").picture_qp =
                        clip3(0, max_qp, ph_arc.picture_qp as i32 + bump) as u8;
                    continue;
                }
            }
            break;
        }

        if emit_sqh {
            self.seq_hdr_emitted = true;
        }

        /* Invoke patch streaming callback ONLY on the final accepted pass */
        let final_raw = self.bs.as_slice();
        for (p, &(s, e)) in patch_ranges.iter().enumerate() {
            on_patch(p, &final_raw[s..e]);
        }

        /* Section 9.10: Parallel 2-Pass In-loop Deblocking Filter (already ran in Stage 1.5 if two_stage_lf) */
        if !two_stage_lf {
            deblock_pic_with_pool(
                self.pool.as_ref(),
                self.eff_threads,
                &mut rec_arc,
                &self.sqh,
                &ph_arc,
                Some(&self.dpb),
                &mut self.dbf_bands,
            );
        }

        let mut rec_pic = Arc::try_unwrap(rec_arc).ok().expect("unique rec_pic");
        let ph = Arc::try_unwrap(ph_arc).ok().expect("unique ph");

        /* Table 13 extension_and_user_data(1): Picture MD5 user_data (0xB2) */
        let md5_user_data = if self.cfg.emit_md5 {
            let digest = md5_pic_coded_u16(&rec_pic);
            let mut ubs = Bitstream::with_capacity(32);
            write_pic_md5_user_data(&mut ubs, &digest);
            Some(ubs)
        } else {
            None
        };

        /* Pad border margins (also refreshes 8-bit y_buf_u8) and build Hpel cache if referenced */
        pic_pad_border(&mut rec_pic);
        if need_hpel_for_pic(&self.cfg, &self.params, ph.pic_type, ph.temporal_id, leaf_tid) {
            build_pic_hpel_planes(&mut rec_pic);
        }

        /* Insert reconstructed picture back into DPB */
        dpb_insert_pic(
            Arc::get_mut(&mut self.dpb).expect("unique dpb"),
            slot_idx,
            rec_pic,
            &ph,
        );
        if self.sqh.alf_enable_flag != 0 {
            self.alf_history.record(pic_type, temporal_id, &ph);
        }
        self.last_coded_doi = doi;
        self.has_coded_pic = true;

        out_buf.clear();
        let raw = self.bs.as_slice();
        if let Some(ref ubs) = md5_user_data {
            out_buf.extend_from_slice(&raw[..after_pic_hdr_len]);
            out_buf.extend_from_slice(ubs.as_slice());
            out_buf.extend_from_slice(&raw[after_pic_hdr_len..]);
        } else {
            out_buf.extend_from_slice(raw);
        }

        /* Update CBR/CRF/BBV complexity & exact Appendix C d*_n payload byte count */
        let pic_after_sc_bytes = out_buf.len().saturating_sub(sqh_prefix_bytes + 4);
        let rc_m = Arc::get_mut(&mut self.rc).expect("unique rc");
        rc_m.update_after_frame_with_sc(
            pic_type,
            ph.picture_qp as i32,
            out_buf.len(),
            pic_after_sc_bytes,
        );
        if self.cfg.pass == 1 {
            let actual_qp = ph.picture_qp as i32;
            let cplx = rc_m.compute_frame_cplx(actual_qp, out_buf.len());
            rc_m.record_pass1_stat(Pass1FrameStat {
                doi,
                poi,
                pic_type,
                temporal_id,
                qp: actual_qp,
                bytes: out_buf.len(),
                sc_bytes: pic_after_sc_bytes,
                cplx,
            });
        }

        Ok(EncStat {
            has_pkt: true,
            pkt_bytes: out_buf.len(),
            pic_type,
            doi,
            poi,
            qp: ph.picture_qp as i32,
        })
    }

    /// Encode a wave of `W >= 2` mutually-independent RA-B frames (`{B1, B3}`, `{B2, B6}`,
    /// or `{B1, B3, B5, B7}`) concurrently across `Avs3ThreadPool` while remaining **100% 0B
    /// bit-identical** to sequential `--threads 1` encoding (even at `--patch-cols 1 --patch-rows 1`!).
    fn encode_fpp_wave(
        &mut self,
        frames: &[FppFrameInput],
        cutree_bw: usize,
    ) -> Result<Vec<FppReadyFrame>, String> {
        let w_len = frames.len();
        let num_patches = self.sqh.num_patch_cols * self.sqh.num_patch_rows;
        let lcu_size = self.sqh.lcu_size;
        let two_stage_lf = self.sqh.esao_enable_flag != 0
            || self.sqh.ccsao_enable_flag != 0
            || self.sqh.alf_enable_flag != 0;
        let rdoq_mode = if self.params.single_pass_commit && !two_stage_lf {
            RdoqMode::Off
        } else {
            self.params.resolve_rdoq_mode(self.cfg.rdoq_enable)
        };

        struct FppJobFrame {
            orig_pic: Arc<Avs3Pic>,
            ph: Arc<Avs3PicHdr>,
            leaf_tid: u8,
            view_dpb: Arc<Dpb>,
            patch_hdrs: Vec<Avs3PatchHdr>,
            lambda_sse: f64,
            lambda_sad: f64,
            cutree_qp_off: Option<Arc<Vec<i8>>>,
            vaq_qp_map: Option<Arc<Vec<i8>>>,
            vaq_bw: usize,
            orig_ac_prefix: Option<Arc<Vec<u64>>>,
            orig_ac_pw: usize,
            psy_rd_scale: f64,
            psy_rdoq: f64,
            chroma_wt_cb: f64,
            chroma_wt_cr: f64,
            row_mt_ae_sync: bool,
        }

        /* Step 1: Deterministic DOI-order QP selection, hierarchical RPL, and active DPB views */
        let mut peer_keep_refs: Vec<(i32, i32)> = Vec::with_capacity(w_len);
        let mut job_frames: Vec<FppJobFrame> = Vec::with_capacity(w_len);
        let mut rec_pics: Vec<Avs3Pic> = Vec::with_capacity(w_len);
        let psy_rdoq = self.cfg.psy_rdoq.max(0.0) as f64;

        for f in frames {
            let eff_qp = Arc::get_mut(&mut self.rc)
                .expect("unique rc")
                .choose_frame_qp_with_cplx(PicType::B, f.temporal_id, f.qp, f.lookahead_cplx);

            let mut ph = pic_hdr_init(&self.sqh, &self.cfg, PicType::B, f.doi, f.poi, eff_qp);
            ph.temporal_id = f.temporal_id;
            if self.cfg.chroma_qp_adapt {
                let (cb_d, cr_d) = compute_adaptive_chroma_qp_deltas(
                    &f.orig_pic,
                    self.sqh.bit_depth,
                    self.cfg.cb_qp_delta,
                    self.cfg.cr_qp_delta,
                );
                ph.chroma_quant_param_delta_cb = cb_d;
                ph.chroma_quant_param_delta_cr = cr_d;
                ph.chroma_quant_param_disable_flag = u8::from(cb_d == 0 && cr_d == 0);
            }

            let (rpl0, rpl1, act0, act1) = build_rpl_rab_hierarchical(
                &self.dpb,
                f.doi,
                f.poi,
                f.temporal_id,
                f.leaf_tid,
                self.params.max_refs_l0,
                self.params.max_refs_l1,
                self.sqh.output_reorder_delay as i32,
                &peer_keep_refs,
            );
            ph.rpl[0] = rpl0;
            ph.rpl[1] = rpl1;
            ph.num_ref_active[0] = act0;
            ph.num_ref_active[1] = act1;
            let def0 = self.sqh.num_ref_default_active_minus1[0] + 1;
            let def1 = self.sqh.num_ref_default_active_minus1[1] + 1;
            ph.num_ref_active_override_flag = u8::from(act0 != def0 || act1 != def1);
            ph.num_ref_active_minus1[0] = act0 - 1;
            ph.num_ref_active_minus1[1] = act1 - 1;

            if f.temporal_id < f.leaf_tid {
                peer_keep_refs.push((f.poi, f.doi));
            }

            let view_dpb = Arc::new(dpb_clone_active_view(&self.dpb, &ph));
            let patch_hdrs: Vec<Avs3PatchHdr> = (0..num_patches)
                .map(|p| patch_hdr_init(&self.sqh, &ph, p))
                .collect();
            let row_mt_ae_sync = is_row_mt_ae_sync(
                &self.cfg,
                self.params,
                &self.sqh,
                &ph,
                &patch_hdrs[0],
                num_patches,
                two_stage_lf,
            );
            let lambda_sse = calc_lambda_sse(ph.picture_qp as i32, PicType::B);
            let lambda_sad = lambda_sse.sqrt();
            let (chroma_wt_cb, chroma_wt_cr) = calc_chroma_rdo_weights(&ph, self.sqh.bit_depth);
            let (vaq_qp_map, vaq_bw) = if ph.cu_delta_qp_flag != 0 {
                compute_vaq_qp_map(
                    &f.orig_pic,
                    self.cfg.aq_mode,
                    self.cfg.aq_strength,
                    self.sqh.bit_depth,
                )
                .map_or((None, 0), |(m, bw)| (Some(m), bw))
            } else {
                (None, 0)
            };
            let (orig_ac_prefix, orig_ac_pw) = if self.cfg.psy_rd > 0.0 {
                let (p, pw) = compute_orig_ac_prefix(&f.orig_pic);
                (Some(p), pw)
            } else {
                (None, 0)
            };
            let psy_rd_scale = if self.cfg.psy_rd > 0.0 {
                (self.cfg.psy_rd as f64) * 0.25 * lambda_sad
            } else {
                0.0
            };

            let mut rpic = self.fpp_rec_pool.pop().unwrap_or_else(|| {
                Avs3Pic::new(
                    self.sqh.horizontal_size as usize,
                    self.sqh.vertical_size as usize,
                    self.sqh.lcu_size,
                    self.sqh.bit_depth,
                    true,
                )
            });
            rpic.clear_maps_uncoded();
            rpic.doi = f.doi;
            rpic.doi_mod = ph.decode_order_index as i32;
            rpic.poi = f.poi;
            rpic.temporal_id = f.temporal_id;
            rpic.pic_type = PicType::B;
            rpic.qp = ph.picture_qp as i32;
            rpic.cu_delta_qp_flag = ph.cu_delta_qp_flag;
            rec_pics.push(rpic);

            job_frames.push(FppJobFrame {
                orig_pic: Arc::clone(&f.orig_pic),
                ph: Arc::new(ph),
                leaf_tid: f.leaf_tid,
                view_dpb,
                patch_hdrs,
                lambda_sse,
                lambda_sad,
                cutree_qp_off: f.cutree_qp_off.as_ref().map(Arc::clone),
                vaq_qp_map,
                vaq_bw,
                orig_ac_prefix,
                orig_ac_pw,
                psy_rd_scale,
                psy_rdoq,
                chroma_wt_cb,
                chroma_wt_cr,
                row_mt_ae_sync,
            });
        }

        let total_jobs = w_len * num_patches;
        {
            let po = Arc::get_mut(&mut self.patch_out).expect("unique patch_out");
            while po.len() < total_jobs {
                po.push(Mutex::new(CompactPatchResult::default()));
            }
        }

        let jobs_arc = Arc::new(job_frames);

        /* Step 2 (Stage 1): Flat parallel patch encoding across all W * num_patches jobs */
        if num_patches == 1 {
            /* Zero-copy 1x1 patch path: each worker encodes directly into rec_slots[k]! */
            let rec_slots = Arc::new(rec_pics.into_iter().map(Mutex::new).collect::<Vec<_>>());
            let sqh_c = Arc::clone(&self.sqh);
            let jobs_c = Arc::clone(&jobs_arc);
            let rc_c = Arc::clone(&self.rc);
            let po_c = Arc::clone(&self.patch_out);
            let rec_slots_c = Arc::clone(&rec_slots);
            let params = self.params;
            let is_placebo = self.is_placebo;

            self.pool.as_ref().unwrap().parallel_for_with_scratch(
                &mut self.main_ws,
                w_len,
                move |ws, k| {
                    let jf = &jobs_c[k];
                    let pht = &jf.patch_hdrs[0];
                    let mut rpic = rec_slots_c[k].lock().unwrap();
                    ws.bs.reset();

                    encode_single_patch(
                        &sqh_c,
                        &jf.view_dpb,
                        &jf.ph,
                        pht,
                        &jf.orig_pic,
                        0,
                        jf.lambda_sse,
                        jf.lambda_sad,
                        params,
                        rdoq_mode,
                        is_placebo,
                        None,
                        &rc_c,
                        jf.cutree_qp_off.as_deref().map(|v| v.as_slice()),
                        cutree_bw,
                        jf.vaq_qp_map.as_deref().map(|v| v.as_slice()),
                        jf.vaq_bw,
                        jf.orig_ac_prefix.as_deref().map(|v| v.as_slice()),
                        jf.orig_ac_pw,
                        jf.psy_rd_scale,
                        jf.psy_rdoq,
                        jf.chroma_wt_cb,
                        jf.chroma_wt_cr,
                        &mut ws.bs,
                        &mut ws.ae_real,
                        &mut ws.ae_rdo,
                        &mut ws.state,
                        &mut ws.arena,
                        &mut ws.scratch,
                        &mut rpic,
                        if two_stage_lf {
                            Some(&mut ws.plan_buf)
                        } else {
                            None
                        },
                        jf.row_mt_ae_sync,
                    );
                    drop(rpic);

                    let mut out = po_c[k].lock().unwrap();
                    if two_stage_lf {
                        std::mem::swap(&mut out.plan_buf, &mut ws.plan_buf);
                    } else {
                        out.bs_bytes.clear();
                        out.bs_bytes.extend_from_slice(ws.bs.as_slice());
                    }
                },
            );

            rec_pics = Arc::try_unwrap(rec_slots)
                .ok()
                .expect("unique rec_slots")
                .into_iter()
                .map(|m| m.into_inner().unwrap())
                .collect();
        } else {
            /* Multi-patch FPP: flat W * num_patches work-stealing across persistent pool */
            let sqh_c = Arc::clone(&self.sqh);
            let jobs_c = Arc::clone(&jobs_arc);
            let rc_c = Arc::clone(&self.rc);
            let po_c = Arc::clone(&self.patch_out);
            let params = self.params;
            let is_placebo = self.is_placebo;

            self.pool.as_ref().unwrap().parallel_for_with_scratch(
                &mut self.main_ws,
                total_jobs,
                move |ws, j| {
                    let k = j / num_patches;
                    let p = j % num_patches;
                    let jf = &jobs_c[k];
                    let pht = &jf.patch_hdrs[p];
                    ws.init_rec_pic(&sqh_c);
                            let ws_rec = ws.rec_pic.as_mut().unwrap();
                    ws_rec.doi = jf.ph.doi;
                    ws_rec.doi_mod = jf.ph.decode_order_index as i32;
                    ws_rec.poi = jf.ph.poi;
                    ws_rec.temporal_id = jf.ph.temporal_id;
                    ws_rec.pic_type = PicType::B;
                    ws_rec.qp = jf.ph.picture_qp as i32;
                    ws_rec.cu_delta_qp_flag = jf.ph.cu_delta_qp_flag;
                    ws.bs.reset();

                    encode_single_patch(
                        &sqh_c,
                        &jf.view_dpb,
                        &jf.ph,
                        pht,
                        &jf.orig_pic,
                        p as u16,
                        jf.lambda_sse,
                        jf.lambda_sad,
                        params,
                        rdoq_mode,
                        is_placebo,
                        None,
                        &rc_c,
                        jf.cutree_qp_off.as_deref().map(|v| v.as_slice()),
                        cutree_bw,
                        jf.vaq_qp_map.as_deref().map(|v| v.as_slice()),
                        jf.vaq_bw,
                        jf.orig_ac_prefix.as_deref().map(|v| v.as_slice()),
                        jf.orig_ac_pw,
                        jf.psy_rd_scale,
                        jf.psy_rdoq,
                        jf.chroma_wt_cb,
                        jf.chroma_wt_cr,
                        &mut ws.bs,
                        &mut ws.ae_real,
                        &mut ws.ae_rdo,
                        &mut ws.state,
                        &mut ws.arena,
                        &mut ws.scratch,
                        ws_rec,
                        if two_stage_lf {
                            Some(&mut ws.plan_buf)
                        } else {
                            None
                        },
                        false,
                    );

                    let mut out = po_c[j].lock().unwrap();
                    extract_compact_patch(ws_rec, pht, lcu_size, &mut out);
                    if two_stage_lf {
                        std::mem::swap(&mut out.plan_buf, &mut ws.plan_buf);
                    } else {
                        out.bs_bytes.clear();
                        out.bs_bytes.extend_from_slice(ws.bs.as_slice());
                    }
                    drop(out);
                    clear_patch_scu_region(ws_rec, pht, lcu_size);
                },
            );

            let po = Arc::get_mut(&mut self.patch_out).expect("unique patch_out");
            for k in 0..w_len {
                for p in 0..num_patches {
                    let res = po[k * num_patches + p].get_mut().unwrap();
                    apply_compact_patch(&mut rec_pics[k], res, lcu_size);
                }
            }
        }

        let job_frames = Arc::try_unwrap(jobs_arc).ok().expect("unique job_frames");

        /* Step 3 (Stage 2 + optional Stage 3): DBF, optional ESAO/CCSAO/ALF, MD5, pad, packet assembly */
        let emit_md5 = self.cfg.emit_md5;

        if !two_stage_lf {
            /* Pre-assemble header + patch bytes, then run DBF + MD5 + pad + sync_y_u8 in parallel across W frames */
            struct PostDirectItem {
                rec_pic: Avs3Pic,
                ph: Avs3PicHdr,
                view_dpb: Arc<Dpb>,
                raw_bs: Vec<u8>,
                after_pic_hdr_len: usize,
                patch_ranges: Vec<(usize, usize)>,
                build_hpel: bool,
                out_ready: Option<FppReadyFrame>,
            }

            let po = Arc::get_mut(&mut self.patch_out).expect("unique patch_out");
            let mut items = Vec::with_capacity(w_len);
            for (k, (jf, rpic)) in job_frames.into_iter().zip(rec_pics.into_iter()).enumerate() {
                let ph = Arc::try_unwrap(jf.ph).ok().expect("unique ph");
                let mut fbs = Bitstream::with_capacity(65536);
                write_inter_pic_hdr(&mut fbs, &self.sqh, &ph);
                let after_hdr = fbs.byte_count();
                let mut pranges = Vec::with_capacity(num_patches);
                for p in 0..num_patches {
                    let res = po[k * num_patches + p].get_mut().unwrap();
                    let s = fbs.byte_count();
                    fbs.write_raw_bytes(&res.bs_bytes);
                    let e = fbs.byte_count();
                    pranges.push((s, e));
                }
                    let build_hpel = need_hpel_for_pic(
                        &self.cfg,
                        &self.params,
                        ph.pic_type,
                        ph.temporal_id,
                        jf.leaf_tid,
                    );
                    items.push(Mutex::new(PostDirectItem {
                    rec_pic: rpic,
                    ph,
                    view_dpb: jf.view_dpb,
                    raw_bs: fbs.as_slice().to_vec(),
                    after_pic_hdr_len: after_hdr,
                    patch_ranges: pranges,
                    build_hpel,
                    out_ready: None,
                }));
            }

            let items_arc = Arc::new(items);
            let sqh_c = Arc::clone(&self.sqh);
            let items_c = Arc::clone(&items_arc);
            self.pool.as_ref().unwrap().parallel_for(
                w_len,
                Arc::new(move |k| {
                    let mut it = items_c[k].lock().unwrap();
                    let PostDirectItem {
                        ref mut rec_pic,
                        ref ph,
                        ref view_dpb,
                        ref raw_bs,
                        after_pic_hdr_len,
                        ref mut patch_ranges,
                        build_hpel,
                        ..
                    } = *it;

                    deblock_pic(rec_pic, &sqh_c, ph, Some(view_dpb));

                    let md5_bytes = if emit_md5 {
                        let digest = md5_pic_coded_u16(rec_pic);
                        let mut ubs = Bitstream::with_capacity(32);
                        write_pic_md5_user_data(&mut ubs, &digest);
                        Some(ubs.as_slice().to_vec())
                    } else {
                        None
                    };

                    pic_pad_border(rec_pic);
                    if build_hpel {
                        build_pic_hpel_planes(rec_pic);
                    }

                    let mut pkt_bytes =
                        Vec::with_capacity(raw_bs.len() + md5_bytes.as_ref().map_or(0, Vec::len));
                    let md5_shift = if let Some(ref mb) = md5_bytes {
                        pkt_bytes.extend_from_slice(&raw_bs[..after_pic_hdr_len]);
                        pkt_bytes.extend_from_slice(mb);
                        pkt_bytes.extend_from_slice(&raw_bs[after_pic_hdr_len..]);
                        mb.len()
                    } else {
                        pkt_bytes.extend_from_slice(raw_bs);
                        0
                    };
                    if md5_shift > 0 {
                        for (s, e) in patch_ranges.iter_mut() {
                            *s += md5_shift;
                            *e += md5_shift;
                        }
                    }

                    let stat = EncStat {
                        has_pkt: true,
                        pkt_bytes: pkt_bytes.len(),
                        pic_type: PicType::B,
                        doi: ph.doi,
                        poi: ph.poi,
                        qp: ph.picture_qp as i32,
                    };
                    let rec_owned = std::mem::replace(
                        &mut it.rec_pic,
                        Avs3Pic::new(8, 8, 32, sqh_c.bit_depth, false),
                    );
                    let ph_owned = std::mem::take(&mut it.ph);
                    let pr_owned = std::mem::take(&mut it.patch_ranges);
                    it.out_ready = Some(FppReadyFrame {
                        rec_pic: rec_owned,
                        ph: ph_owned,
                        pkt_bytes,
                        patch_ranges: pr_owned,
                        sqh_prefix_bytes: 0,
                        stat,
                    });
                }),
            );

            let ready = Arc::try_unwrap(items_arc)
                .ok()
                .expect("unique items_arc")
                .into_iter()
                .map(|m| m.into_inner().unwrap().out_ready.unwrap())
                .collect();
            return Ok(ready);
        }

        /* Two-stage LF path (ESAO / CCSAO / ALF / EALF) for FPP wave */
        let mut final_recs: Vec<Avs3Pic> = Vec::with_capacity(w_len);
        let mut final_phs: Vec<Arc<Avs3PicHdr>> = Vec::with_capacity(w_len);
        let mut final_patch_hdrs: Vec<Vec<Avs3PatchHdr>> = Vec::with_capacity(w_len);
        let mut final_row_mt: Vec<bool> = Vec::with_capacity(w_len);
        let mut final_md5s: Vec<Option<Vec<u8>>> = Vec::with_capacity(w_len);

        let use_inner_par =
            self.eff_threads >= w_len * 2 && self.sqh.pic_height_in_luma >= 256;
        let alf_hist_wave = if self.sqh.alf_enable_flag != 0 {
            Some(Arc::new(self.alf_history.view_for(
                PicType::B,
                frames[0].temporal_id,
                self.sqh.ealf_enable_flag != 0,
            )))
        } else {
            None
        };

        if use_inner_par {
            /* Use all eff_threads cores on each frame's parallel DBF + parallel ESAO/CCSAO/ALF */
            for (jf, rpic) in job_frames.into_iter().zip(rec_pics.into_iter()) {
                let mut r_arc = Arc::new(rpic);
                let mut ph_arc = jf.ph;
                deblock_pic_with_pool(
                    self.pool.as_ref(),
                    self.eff_threads,
                    &mut r_arc,
                    &self.sqh,
                    &ph_arc,
                    Some(&jf.view_dpb),
                    &mut self.dbf_bands,
                );
                {
                    let rec_m = Arc::get_mut(&mut r_arc).expect("unique r_arc");
                    let ph_m = Arc::get_mut(&mut ph_arc).expect("unique ph_arc");
                    let pool = self.pool.as_ref().unwrap();
                    let par_for = |count: usize, f: Arc<dyn Fn(usize) + Send + Sync + 'static>| {
                        pool.parallel_for(count, f);
                    };
                    if self.sqh.ccsao_enable_flag != 0 {
                        let dbf_pic = self.ccsao_dbf_pic.get_or_insert_with(|| {
                            Avs3Pic::new(
                                self.sqh.horizontal_size as usize,
                                self.sqh.vertical_size as usize,
                                self.sqh.lcu_size,
                                self.sqh.bit_depth,
                                false,
                            )
                        });
                        dbf_pic.y_buf.copy_from_slice(&rec_m.y_buf);
                        dbf_pic.u_buf.copy_from_slice(&rec_m.u_buf);
                        dbf_pic.v_buf.copy_from_slice(&rec_m.v_buf);
                    }
                    if self.sqh.esao_enable_flag != 0 {
                        esao_encode_picture_par(
                            &jf.orig_pic,
                            rec_m,
                            &self.sqh,
                            ph_m,
                            jf.lambda_sse,
                            &par_for,
                        );
                    }
                    if self.sqh.ccsao_enable_flag != 0 {
                        let dbf_ref = self
                            .ccsao_dbf_pic
                            .as_ref()
                            .expect("ccsao_dbf_pic snapshot initialized");
                        ccsao_encode_picture_par(
                            &jf.orig_pic,
                            dbf_ref,
                            rec_m,
                            &self.sqh,
                            ph_m,
                            jf.lambda_sse,
                            &par_for,
                        );
                    }
                    if self.sqh.alf_enable_flag != 0 {
                        alf_encode_picture_par_with_hist(
                            &jf.orig_pic,
                            rec_m,
                            &self.sqh,
                            ph_m,
                            jf.lambda_sse,
                            &par_for,
                            alf_hist_wave.as_deref(),
                        );
                    }
                }
                let mut r_owned = Arc::try_unwrap(r_arc).ok().expect("unique r_arc");
                let md5_b = if emit_md5 {
                    let digest = md5_pic_coded_u16(&r_owned);
                    let mut ubs = Bitstream::with_capacity(32);
                    write_pic_md5_user_data(&mut ubs, &digest);
                    Some(ubs.as_slice().to_vec())
                } else {
                    None
                };
                pic_pad_border(&mut r_owned);
                if need_hpel_for_pic(
                    &self.cfg,
                    &self.params,
                    ph_arc.pic_type,
                    ph_arc.temporal_id,
                    jf.leaf_tid,
                ) {
                    build_pic_hpel_planes(&mut r_owned);
                }
                final_recs.push(r_owned);
                final_phs.push(ph_arc);
                final_patch_hdrs.push(jf.patch_hdrs);
                final_row_mt.push(jf.row_mt_ae_sync);
                final_md5s.push(md5_b);
            }
        } else {
            /* Run all W frames' DBF -> ESAO -> CCSAO -> ALF -> MD5 -> pad -> sync_y_u8 in parallel! */
            struct PostLfItem {
                orig_pic: Arc<Avs3Pic>,
                rec_pic: Avs3Pic,
                ph: Avs3PicHdr,
                view_dpb: Arc<Dpb>,
                patch_hdrs: Vec<Avs3PatchHdr>,
                row_mt_ae_sync: bool,
                lambda_sse: f64,
                build_hpel: bool,
                md5_bytes: Option<Vec<u8>>,
            }

            let items = job_frames
                .into_iter()
                .zip(rec_pics.into_iter())
                .map(|(jf, rpic)| {
                    let ph = Arc::try_unwrap(jf.ph).ok().expect("unique ph");
                    let build_hpel = need_hpel_for_pic(
                        &self.cfg,
                        &self.params,
                        ph.pic_type,
                        ph.temporal_id,
                        jf.leaf_tid,
                    );
                    Mutex::new(PostLfItem {
                        orig_pic: jf.orig_pic,
                        rec_pic: rpic,
                        ph,
                        view_dpb: jf.view_dpb,
                        patch_hdrs: jf.patch_hdrs,
                        row_mt_ae_sync: jf.row_mt_ae_sync,
                        lambda_sse: jf.lambda_sse,
                        build_hpel,
                        md5_bytes: None,
                    })
                })
                .collect::<Vec<_>>();
            let items_arc = Arc::new(items);
            let sqh_c = Arc::clone(&self.sqh);
            let items_c = Arc::clone(&items_arc);
            let alf_hist_c = alf_hist_wave.clone();

            self.pool.as_ref().unwrap().parallel_for(
                w_len,
                Arc::new(move |k| {
                    let mut it = items_c[k].lock().unwrap();
                    let PostLfItem {
                        ref orig_pic,
                        ref mut rec_pic,
                        ref mut ph,
                        ref view_dpb,
                        lambda_sse,
                        build_hpel,
                        ref mut md5_bytes,
                        ..
                    } = *it;

                    deblock_pic(rec_pic, &sqh_c, ph, Some(view_dpb));

                    let ccsao_dbf = if sqh_c.ccsao_enable_flag != 0 {
                        let mut dbf_pic = Avs3Pic::new(
                            sqh_c.horizontal_size as usize,
                            sqh_c.vertical_size as usize,
                            sqh_c.lcu_size,
                            sqh_c.bit_depth,
                            false,
                        );
                        dbf_pic.y_buf.copy_from_slice(&rec_pic.y_buf);
                        dbf_pic.u_buf.copy_from_slice(&rec_pic.u_buf);
                        dbf_pic.v_buf.copy_from_slice(&rec_pic.v_buf);
                        Some(dbf_pic)
                    } else {
                        None
                    };
                    if sqh_c.esao_enable_flag != 0 {
                        esao_encode_picture(orig_pic, rec_pic, &sqh_c, ph, lambda_sse);
                    }
                    if let Some(ref dbf_ref) = ccsao_dbf {
                        ccsao_encode_picture(orig_pic, dbf_ref, rec_pic, &sqh_c, ph, lambda_sse);
                    }
                    if sqh_c.alf_enable_flag != 0 {
                        alf_encode_picture_with_hist(
                            orig_pic,
                            rec_pic,
                            &sqh_c,
                            ph,
                            lambda_sse,
                            alf_hist_c.as_deref(),
                        );
                    }

                    if emit_md5 {
                        let digest = md5_pic_coded_u16(rec_pic);
                        let mut ubs = Bitstream::with_capacity(32);
                        write_pic_md5_user_data(&mut ubs, &digest);
                        *md5_bytes = Some(ubs.as_slice().to_vec());
                    }
                    pic_pad_border(rec_pic);
                    if build_hpel {
                        build_pic_hpel_planes(rec_pic);
                    }
                }),
            );

            for m in Arc::try_unwrap(items_arc).ok().expect("unique items_arc") {
                let it = m.into_inner().unwrap();
                final_recs.push(it.rec_pic);
                final_phs.push(Arc::new(it.ph));
                final_patch_hdrs.push(it.patch_hdrs);
                final_row_mt.push(it.row_mt_ae_sync);
                final_md5s.push(it.md5_bytes);
            }
        }

        /* Stage 3: Flat W * num_patches parallel CABAC-only replay with solved LF params */
        let phs_arc = Arc::new(final_phs);
        let phts_arc = Arc::new(final_patch_hdrs);
        let rmt_arc = Arc::new(final_row_mt);
        {
            let sqh_c = Arc::clone(&self.sqh);
            let phs_c = Arc::clone(&phs_arc);
            let phts_c = Arc::clone(&phts_arc);
            let rmt_c = Arc::clone(&rmt_arc);
            let po_c = Arc::clone(&self.patch_out);

            self.pool.as_ref().unwrap().parallel_for_with_scratch(
                &mut self.main_ws,
                total_jobs,
                move |ws, j| {
                    let k = j / num_patches;
                    let p = j % num_patches;
                    let ph = &phs_c[k];
                    let pht = &phts_c[k][p];
                    let rmt = rmt_c[k];
                    {
                        let mut out = po_c[j].lock().unwrap();
                        std::mem::swap(&mut ws.plan_buf, &mut out.plan_buf);
                    }
                    ws.init_rec_pic(&sqh_c);
                    let ws_rec = ws.rec_pic.as_mut().unwrap();
                    ws_rec.doi = ph.doi;
                    ws_rec.doi_mod = ph.decode_order_index as i32;
                    ws_rec.poi = ph.poi;
                    ws_rec.temporal_id = ph.temporal_id;
                    ws_rec.pic_type = PicType::B;
                    ws_rec.qp = ph.picture_qp as i32;
                    ws_rec.cu_delta_qp_flag = ph.cu_delta_qp_flag;
                    ws.bs.reset();

                    replay_single_patch_with_lf(
                        &sqh_c,
                        ph,
                        pht,
                        p as u16,
                        &ws.plan_buf,
                        &mut ws.bs,
                        &mut ws.ae_real,
                        &mut ws.state,
                        ws_rec,
                        rmt,
                    );
                    clear_patch_scu_region(ws_rec, pht, lcu_size);

                    let mut out = po_c[j].lock().unwrap();
                    out.bs_bytes.clear();
                    out.bs_bytes.extend_from_slice(ws.bs.as_slice());
                    std::mem::swap(&mut ws.plan_buf, &mut out.plan_buf);
                },
            );
        }

        let final_phs = Arc::try_unwrap(phs_arc).ok().expect("unique phs_arc");
        let po = Arc::get_mut(&mut self.patch_out).expect("unique patch_out");
        let mut ready = Vec::with_capacity(w_len);

        for (k, ((rpic, ph_arc), md5_b)) in final_recs
            .into_iter()
            .zip(final_phs.into_iter())
            .zip(final_md5s.into_iter())
            .enumerate()
        {
            let ph = Arc::try_unwrap(ph_arc).ok().expect("unique ph");
            let mut fbs = Bitstream::with_capacity(65536);
            write_inter_pic_hdr(&mut fbs, &self.sqh, &ph);
            let after_hdr = fbs.byte_count();
            let mut pranges = Vec::with_capacity(num_patches);
            for p in 0..num_patches {
                let res = po[k * num_patches + p].get_mut().unwrap();
                let s = fbs.byte_count();
                fbs.write_raw_bytes(&res.bs_bytes);
                let e = fbs.byte_count();
                pranges.push((s, e));
            }
            let raw = fbs.as_slice();
            let mut pkt_bytes = Vec::with_capacity(raw.len() + md5_b.as_ref().map_or(0, Vec::len));
            let md5_shift = if let Some(ref mb) = md5_b {
                pkt_bytes.extend_from_slice(&raw[..after_hdr]);
                pkt_bytes.extend_from_slice(mb);
                pkt_bytes.extend_from_slice(&raw[after_hdr..]);
                mb.len()
            } else {
                pkt_bytes.extend_from_slice(raw);
                0
            };
            if md5_shift > 0 {
                for (s, e) in pranges.iter_mut() {
                    *s += md5_shift;
                    *e += md5_shift;
                }
            }
            let stat = EncStat {
                has_pkt: true,
                pkt_bytes: pkt_bytes.len(),
                pic_type: PicType::B,
                doi: ph.doi,
                poi: ph.poi,
                qp: ph.picture_qp as i32,
            };
            ready.push(FppReadyFrame {
                rec_pic: rpic,
                ph,
                pkt_bytes,
                patch_ranges: pranges,
                sqh_prefix_bytes: 0,
                stat,
            });
        }

        Ok(ready)
    }

    /// Encode a wave of `W >= 2` independent All-Intra (`PicType::I`) frames concurrently across
    /// `Avs3ThreadPool` while remaining **100% 0B bit-identical** to sequential `--threads 1`
    /// encoding (supporting 1x1 & multi-patch, `single_pass_commit`, `ESAO+CCSAO+ALF/EALF`,
    /// `row_mt_ae_sync`, `repeat_headers`, and `emit_md5`).
    fn encode_ai_fpp_wave(
        &mut self,
        frames: &[FppFrameInput],
    ) -> Result<Vec<FppReadyFrame>, String> {
        let w_len = frames.len();
        let num_patches = self.sqh.num_patch_cols * self.sqh.num_patch_rows;
        let lcu_size = self.sqh.lcu_size;
        let two_stage_lf = self.sqh.esao_enable_flag != 0
            || self.sqh.ccsao_enable_flag != 0
            || self.sqh.alf_enable_flag != 0;
        let rdoq_mode = if self.params.single_pass_commit && !two_stage_lf {
            RdoqMode::Off
        } else {
            self.params.resolve_rdoq_mode(self.cfg.rdoq_enable)
        };

        struct AiJobFrame {
            orig_pic: Arc<Avs3Pic>,
            ph: Arc<Avs3PicHdr>,
            patch_hdrs: Vec<Avs3PatchHdr>,
            lambda_sse: f64,
            lambda_sad: f64,
            vaq_qp_map: Option<Arc<Vec<i8>>>,
            vaq_bw: usize,
            orig_ac_prefix: Option<Arc<Vec<u64>>>,
            orig_ac_pw: usize,
            psy_rd_scale: f64,
            psy_rdoq: f64,
            chroma_wt_cb: f64,
            chroma_wt_cr: f64,
            row_mt_ae_sync: bool,
            emit_sqh: bool,
        }

        let mut job_frames: Vec<AiJobFrame> = Vec::with_capacity(w_len);
        let mut rec_pics: Vec<Avs3Pic> = Vec::with_capacity(w_len);
        let psy_rdoq = self.cfg.psy_rdoq.max(0.0) as f64;
        let repeat_headers = self.cfg.repeat_headers;

        for f in frames {
            let eff_qp = Arc::get_mut(&mut self.rc)
                .expect("unique rc")
                .choose_frame_qp_with_cplx(PicType::I, 0, f.qp, None);

            let mut ph = pic_hdr_init(&self.sqh, &self.cfg, PicType::I, f.doi, f.poi, eff_qp);
            ph.temporal_id = 0;
            ph.num_ref_active = [0, 0];
            if self.cfg.chroma_qp_adapt {
                let (cb_d, cr_d) = compute_adaptive_chroma_qp_deltas(
                    &f.orig_pic,
                    self.sqh.bit_depth,
                    self.cfg.cb_qp_delta,
                    self.cfg.cr_qp_delta,
                );
                ph.chroma_quant_param_delta_cb = cb_d;
                ph.chroma_quant_param_delta_cr = cr_d;
                ph.chroma_quant_param_disable_flag = u8::from(cb_d == 0 && cr_d == 0);
            }

            let patch_hdrs: Vec<Avs3PatchHdr> = (0..num_patches)
                .map(|p| patch_hdr_init(&self.sqh, &ph, p))
                .collect();
            let row_mt_ae_sync = is_row_mt_ae_sync(
                &self.cfg,
                self.params,
                &self.sqh,
                &ph,
                &patch_hdrs[0],
                num_patches,
                two_stage_lf,
            );
            let lambda_sse = calc_lambda_sse(ph.picture_qp as i32, PicType::I);
            let lambda_sad = lambda_sse.sqrt();
            let (chroma_wt_cb, chroma_wt_cr) = calc_chroma_rdo_weights(&ph, self.sqh.bit_depth);
            let (vaq_qp_map, vaq_bw) = if ph.cu_delta_qp_flag != 0 {
                compute_vaq_qp_map(
                    &f.orig_pic,
                    self.cfg.aq_mode,
                    self.cfg.aq_strength,
                    self.sqh.bit_depth,
                )
                .map_or((None, 0), |(m, bw)| (Some(m), bw))
            } else {
                (None, 0)
            };
            let (orig_ac_prefix, orig_ac_pw) = if self.cfg.psy_rd > 0.0 {
                let (p, pw) = compute_orig_ac_prefix(&f.orig_pic);
                (Some(p), pw)
            } else {
                (None, 0)
            };
            let psy_rd_scale = if self.cfg.psy_rd > 0.0 {
                (self.cfg.psy_rd as f64) * 0.25 * lambda_sad
            } else {
                0.0
            };

            let mut rpic = self.fpp_rec_pool.pop().unwrap_or_else(|| {
                Avs3Pic::new(
                    self.sqh.horizontal_size as usize,
                    self.sqh.vertical_size as usize,
                    self.sqh.lcu_size,
                    self.sqh.bit_depth,
                    true,
                )
            });
            rpic.clear_maps_uncoded();
            rpic.doi = f.doi;
            rpic.doi_mod = ph.decode_order_index as i32;
            rpic.poi = f.poi;
            rpic.temporal_id = 0;
            rpic.pic_type = PicType::I;
            rpic.qp = ph.picture_qp as i32;
            rpic.cu_delta_qp_flag = ph.cu_delta_qp_flag;
            rec_pics.push(rpic);

            let emit_sqh = f.doi == 0 || repeat_headers;
            job_frames.push(AiJobFrame {
                orig_pic: Arc::clone(&f.orig_pic),
                ph: Arc::new(ph),
                patch_hdrs,
                lambda_sse,
                lambda_sad,
                vaq_qp_map,
                vaq_bw,
                orig_ac_prefix,
                orig_ac_pw,
                psy_rd_scale,
                psy_rdoq,
                chroma_wt_cb,
                chroma_wt_cr,
                row_mt_ae_sync,
                emit_sqh,
            });
        }

        let total_jobs = w_len * num_patches;
        {
            let po = Arc::get_mut(&mut self.patch_out).expect("unique patch_out");
            while po.len() < total_jobs {
                po.push(Mutex::new(CompactPatchResult::default()));
            }
        }

        let jobs_arc = Arc::new(job_frames);

        /* Step 2 (Stage 1): Parallel coding across all W * num_patches jobs */
        if num_patches == 1 {
            let rec_slots = Arc::new(rec_pics.into_iter().map(Mutex::new).collect::<Vec<_>>());
            let sqh_c = Arc::clone(&self.sqh);
            let dpb_c = Arc::clone(&self.dpb);
            let jobs_c = Arc::clone(&jobs_arc);
            let rc_c = Arc::clone(&self.rc);
            let po_c = Arc::clone(&self.patch_out);
            let rec_slots_c = Arc::clone(&rec_slots);
            let params = self.params;
            let is_placebo = self.is_placebo;

            self.pool.as_ref().unwrap().parallel_for_with_scratch(
                &mut self.main_ws,
                w_len,
                move |ws, k| {
                    let jf = &jobs_c[k];
                    let pht = &jf.patch_hdrs[0];
                    let mut rpic = rec_slots_c[k].lock().unwrap();
                    ws.bs.reset();

                    encode_single_patch(
                        &sqh_c,
                        &dpb_c,
                        &jf.ph,
                        pht,
                        &jf.orig_pic,
                        0,
                        jf.lambda_sse,
                        jf.lambda_sad,
                        params,
                        rdoq_mode,
                        is_placebo,
                        None,
                        &rc_c,
                        None,
                        0,
                        jf.vaq_qp_map.as_deref().map(|v| v.as_slice()),
                        jf.vaq_bw,
                        jf.orig_ac_prefix.as_deref().map(|v| v.as_slice()),
                        jf.orig_ac_pw,
                        jf.psy_rd_scale,
                        jf.psy_rdoq,
                        jf.chroma_wt_cb,
                        jf.chroma_wt_cr,
                        &mut ws.bs,
                        &mut ws.ae_real,
                        &mut ws.ae_rdo,
                        &mut ws.state,
                        &mut ws.arena,
                        &mut ws.scratch,
                        &mut rpic,
                        if two_stage_lf {
                            Some(&mut ws.plan_buf)
                        } else {
                            None
                        },
                        jf.row_mt_ae_sync,
                    );
                    drop(rpic);

                    let mut out = po_c[k].lock().unwrap();
                    if two_stage_lf {
                        std::mem::swap(&mut out.plan_buf, &mut ws.plan_buf);
                    } else {
                        out.bs_bytes.clear();
                        out.bs_bytes.extend_from_slice(ws.bs.as_slice());
                    }
                },
            );

            rec_pics = Arc::try_unwrap(rec_slots)
                .ok()
                .expect("unique rec_slots")
                .into_iter()
                .map(|m| m.into_inner().unwrap())
                .collect();
        } else {
            let sqh_c = Arc::clone(&self.sqh);
            let dpb_c = Arc::clone(&self.dpb);
            let jobs_c = Arc::clone(&jobs_arc);
            let rc_c = Arc::clone(&self.rc);
            let po_c = Arc::clone(&self.patch_out);
            let params = self.params;
            let is_placebo = self.is_placebo;

            self.pool.as_ref().unwrap().parallel_for_with_scratch(
                &mut self.main_ws,
                total_jobs,
                move |ws, j| {
                    let k = j / num_patches;
                    let p = j % num_patches;
                    let jf = &jobs_c[k];
                    let pht = &jf.patch_hdrs[p];
                    ws.init_rec_pic(&sqh_c);
                    let ws_rec = ws.rec_pic.as_mut().unwrap();
                    ws_rec.doi = jf.ph.doi;
                    ws_rec.doi_mod = jf.ph.decode_order_index as i32;
                    ws_rec.poi = jf.ph.poi;
                    ws_rec.temporal_id = 0;
                    ws_rec.pic_type = PicType::I;
                    ws_rec.qp = jf.ph.picture_qp as i32;
                    ws_rec.cu_delta_qp_flag = jf.ph.cu_delta_qp_flag;
                    ws.bs.reset();

                    encode_single_patch(
                        &sqh_c,
                        &dpb_c,
                        &jf.ph,
                        pht,
                        &jf.orig_pic,
                        p as u16,
                        jf.lambda_sse,
                        jf.lambda_sad,
                        params,
                        rdoq_mode,
                        is_placebo,
                        None,
                        &rc_c,
                        None,
                        0,
                        jf.vaq_qp_map.as_deref().map(|v| v.as_slice()),
                        jf.vaq_bw,
                        jf.orig_ac_prefix.as_deref().map(|v| v.as_slice()),
                        jf.orig_ac_pw,
                        jf.psy_rd_scale,
                        jf.psy_rdoq,
                        jf.chroma_wt_cb,
                        jf.chroma_wt_cr,
                        &mut ws.bs,
                        &mut ws.ae_real,
                        &mut ws.ae_rdo,
                        &mut ws.state,
                        &mut ws.arena,
                        &mut ws.scratch,
                        ws_rec,
                        if two_stage_lf {
                            Some(&mut ws.plan_buf)
                        } else {
                            None
                        },
                        false,
                    );

                    let mut out = po_c[j].lock().unwrap();
                    extract_compact_patch(ws_rec, pht, lcu_size, &mut out);
                    if two_stage_lf {
                        std::mem::swap(&mut out.plan_buf, &mut ws.plan_buf);
                    } else {
                        out.bs_bytes.clear();
                        out.bs_bytes.extend_from_slice(ws.bs.as_slice());
                    }
                    drop(out);
                    clear_patch_scu_region(ws_rec, pht, lcu_size);
                },
            );

            let po = Arc::get_mut(&mut self.patch_out).expect("unique patch_out");
            for k in 0..w_len {
                for p in 0..num_patches {
                    let res = po[k * num_patches + p].get_mut().unwrap();
                    apply_compact_patch(&mut rec_pics[k], res, lcu_size);
                }
            }
        }

        let job_frames = Arc::try_unwrap(jobs_arc).ok().expect("unique job_frames");
        let emit_md5 = self.cfg.emit_md5;

        if !two_stage_lf {
            struct AiPostDirectItem {
                rec_pic: Avs3Pic,
                ph: Avs3PicHdr,
                raw_bs: Vec<u8>,
                sqh_prefix_bytes: usize,
                after_pic_hdr_len: usize,
                patch_ranges: Vec<(usize, usize)>,
                out_ready: Option<FppReadyFrame>,
            }

            let po = Arc::get_mut(&mut self.patch_out).expect("unique patch_out");
            let mut items = Vec::with_capacity(w_len);
            for (k, (jf, rpic)) in job_frames.into_iter().zip(rec_pics.into_iter()).enumerate() {
                let ph = Arc::try_unwrap(jf.ph).ok().expect("unique ph");
                let mut fbs = Bitstream::with_capacity(65536);
                if jf.emit_sqh {
                    write_sqh(&mut fbs, &self.sqh);
                }
                let sqh_prefix_bytes = fbs.byte_count();
                write_intra_pic_hdr(&mut fbs, &self.sqh, &ph);
                let after_hdr = fbs.byte_count();
                let mut pranges = Vec::with_capacity(num_patches);
                for p in 0..num_patches {
                    let res = po[k * num_patches + p].get_mut().unwrap();
                    let s = fbs.byte_count();
                    fbs.write_raw_bytes(&res.bs_bytes);
                    let e = fbs.byte_count();
                    pranges.push((s, e));
                }
                items.push(Mutex::new(AiPostDirectItem {
                    rec_pic: rpic,
                    ph,
                    raw_bs: fbs.as_slice().to_vec(),
                    sqh_prefix_bytes,
                    after_pic_hdr_len: after_hdr,
                    patch_ranges: pranges,
                    out_ready: None,
                }));
            }

            let items_arc = Arc::new(items);
            let sqh_c = Arc::clone(&self.sqh);
            let items_c = Arc::clone(&items_arc);
            self.pool.as_ref().unwrap().parallel_for(
                w_len,
                Arc::new(move |k| {
                    let mut it = items_c[k].lock().unwrap();
                    let AiPostDirectItem {
                        ref mut rec_pic,
                        ref ph,
                        ref raw_bs,
                        sqh_prefix_bytes,
                        after_pic_hdr_len,
                        ref mut patch_ranges,
                        ..
                    } = *it;

                    deblock_pic(rec_pic, &sqh_c, ph, None);

                    let md5_bytes = if emit_md5 {
                        let digest = md5_pic_coded_u16(rec_pic);
                        let mut ubs = Bitstream::with_capacity(32);
                        write_pic_md5_user_data(&mut ubs, &digest);
                        Some(ubs.as_slice().to_vec())
                    } else {
                        None
                    };

                    pic_pad_border(rec_pic);

                    let mut pkt_bytes =
                        Vec::with_capacity(raw_bs.len() + md5_bytes.as_ref().map_or(0, Vec::len));
                    let md5_shift = if let Some(ref mb) = md5_bytes {
                        pkt_bytes.extend_from_slice(&raw_bs[..after_pic_hdr_len]);
                        pkt_bytes.extend_from_slice(mb);
                        pkt_bytes.extend_from_slice(&raw_bs[after_pic_hdr_len..]);
                        mb.len()
                    } else {
                        pkt_bytes.extend_from_slice(raw_bs);
                        0
                    };
                    if md5_shift > 0 {
                        for (s, e) in patch_ranges.iter_mut() {
                            *s += md5_shift;
                            *e += md5_shift;
                        }
                    }

                    let stat = EncStat {
                        has_pkt: true,
                        pkt_bytes: pkt_bytes.len(),
                        pic_type: PicType::I,
                        doi: ph.doi,
                        poi: ph.poi,
                        qp: ph.picture_qp as i32,
                    };
                    let rec_owned = std::mem::replace(
                        &mut it.rec_pic,
                        Avs3Pic::new(8, 8, 32, sqh_c.bit_depth, false),
                    );
                    let ph_owned = std::mem::take(&mut it.ph);
                    let pr_owned = std::mem::take(&mut it.patch_ranges);
                    it.out_ready = Some(FppReadyFrame {
                        rec_pic: rec_owned,
                        ph: ph_owned,
                        pkt_bytes,
                        patch_ranges: pr_owned,
                        sqh_prefix_bytes,
                        stat,
                    });
                }),
            );

            let ready = Arc::try_unwrap(items_arc)
                .ok()
                .expect("unique items_arc")
                .into_iter()
                .map(|m| m.into_inner().unwrap().out_ready.unwrap())
                .collect();
            return Ok(ready);
        }

        /* Two-stage LF path (ESAO / CCSAO / ALF / EALF) for AI wave */
        let mut final_recs: Vec<Avs3Pic> = Vec::with_capacity(w_len);
        let mut final_phs: Vec<Arc<Avs3PicHdr>> = Vec::with_capacity(w_len);
        let mut final_patch_hdrs: Vec<Vec<Avs3PatchHdr>> = Vec::with_capacity(w_len);
        let mut final_row_mt: Vec<bool> = Vec::with_capacity(w_len);
        let mut final_emit_sqh: Vec<bool> = Vec::with_capacity(w_len);
        let mut final_md5s: Vec<Option<Vec<u8>>> = Vec::with_capacity(w_len);

        let use_inner_par =
            self.eff_threads >= w_len * 2 && self.sqh.pic_height_in_luma >= 256;

        if use_inner_par {
            for (jf, rpic) in job_frames.into_iter().zip(rec_pics.into_iter()) {
                let mut r_arc = Arc::new(rpic);
                let mut ph_arc = jf.ph;
                deblock_pic_with_pool(
                    self.pool.as_ref(),
                    self.eff_threads,
                    &mut r_arc,
                    &self.sqh,
                    &ph_arc,
                    None,
                    &mut self.dbf_bands,
                );
                {
                    let rec_m = Arc::get_mut(&mut r_arc).expect("unique r_arc");
                    let ph_m = Arc::get_mut(&mut ph_arc).expect("unique ph_arc");
                    let pool = self.pool.as_ref().unwrap();
                    let par_for = |count: usize, f: Arc<dyn Fn(usize) + Send + Sync + 'static>| {
                        pool.parallel_for(count, f);
                    };
                    if self.sqh.ccsao_enable_flag != 0 {
                        let dbf_pic = self.ccsao_dbf_pic.get_or_insert_with(|| {
                            Avs3Pic::new(
                                self.sqh.horizontal_size as usize,
                                self.sqh.vertical_size as usize,
                                self.sqh.lcu_size,
                                self.sqh.bit_depth,
                                false,
                            )
                        });
                        dbf_pic.y_buf.copy_from_slice(&rec_m.y_buf);
                        dbf_pic.u_buf.copy_from_slice(&rec_m.u_buf);
                        dbf_pic.v_buf.copy_from_slice(&rec_m.v_buf);
                    }
                    if self.sqh.esao_enable_flag != 0 {
                        esao_encode_picture_par(
                            &jf.orig_pic,
                            rec_m,
                            &self.sqh,
                            ph_m,
                            jf.lambda_sse,
                            &par_for,
                        );
                    }
                    if self.sqh.ccsao_enable_flag != 0 {
                        let dbf_ref = self
                            .ccsao_dbf_pic
                            .as_ref()
                            .expect("ccsao_dbf_pic snapshot initialized");
                        ccsao_encode_picture_par(
                            &jf.orig_pic,
                            dbf_ref,
                            rec_m,
                            &self.sqh,
                            ph_m,
                            jf.lambda_sse,
                            &par_for,
                        );
                    }
                    if self.sqh.alf_enable_flag != 0 {
                        alf_encode_picture_par_with_hist(
                            &jf.orig_pic,
                            rec_m,
                            &self.sqh,
                            ph_m,
                            jf.lambda_sse,
                            &par_for,
                            None,
                        );
                    }
                }
                let mut r_owned = Arc::try_unwrap(r_arc).ok().expect("unique r_arc");
                let md5_b = if emit_md5 {
                    let digest = md5_pic_coded_u16(&r_owned);
                    let mut ubs = Bitstream::with_capacity(32);
                    write_pic_md5_user_data(&mut ubs, &digest);
                    Some(ubs.as_slice().to_vec())
                } else {
                    None
                };
                pic_pad_border(&mut r_owned);
                final_recs.push(r_owned);
                final_phs.push(ph_arc);
                final_patch_hdrs.push(jf.patch_hdrs);
                final_row_mt.push(jf.row_mt_ae_sync);
                final_emit_sqh.push(jf.emit_sqh);
                final_md5s.push(md5_b);
            }
        } else {
            struct AiPostLfItem {
                orig_pic: Arc<Avs3Pic>,
                rec_pic: Avs3Pic,
                ph: Avs3PicHdr,
                patch_hdrs: Vec<Avs3PatchHdr>,
                row_mt_ae_sync: bool,
                emit_sqh: bool,
                lambda_sse: f64,
                md5_bytes: Option<Vec<u8>>,
            }

            let items = job_frames
                .into_iter()
                .zip(rec_pics.into_iter())
                .map(|(jf, rpic)| {
                    let ph = Arc::try_unwrap(jf.ph).ok().expect("unique ph");
                    Mutex::new(AiPostLfItem {
                        orig_pic: jf.orig_pic,
                        rec_pic: rpic,
                        ph,
                        patch_hdrs: jf.patch_hdrs,
                        row_mt_ae_sync: jf.row_mt_ae_sync,
                        emit_sqh: jf.emit_sqh,
                        lambda_sse: jf.lambda_sse,
                        md5_bytes: None,
                    })
                })
                .collect::<Vec<_>>();
            let items_arc = Arc::new(items);
            let sqh_c = Arc::clone(&self.sqh);
            let items_c = Arc::clone(&items_arc);

            self.pool.as_ref().unwrap().parallel_for(
                w_len,
                Arc::new(move |k| {
                    let mut it = items_c[k].lock().unwrap();
                    let AiPostLfItem {
                        ref orig_pic,
                        ref mut rec_pic,
                        ref mut ph,
                        lambda_sse,
                        ref mut md5_bytes,
                        ..
                    } = *it;

                    deblock_pic(rec_pic, &sqh_c, ph, None);

                    let ccsao_dbf = if sqh_c.ccsao_enable_flag != 0 {
                        let mut dbf_pic = Avs3Pic::new(
                            sqh_c.horizontal_size as usize,
                            sqh_c.vertical_size as usize,
                            sqh_c.lcu_size,
                            sqh_c.bit_depth,
                            false,
                        );
                        dbf_pic.y_buf.copy_from_slice(&rec_pic.y_buf);
                        dbf_pic.u_buf.copy_from_slice(&rec_pic.u_buf);
                        dbf_pic.v_buf.copy_from_slice(&rec_pic.v_buf);
                        Some(dbf_pic)
                    } else {
                        None
                    };
                    if sqh_c.esao_enable_flag != 0 {
                        esao_encode_picture(orig_pic, rec_pic, &sqh_c, ph, lambda_sse);
                    }
                    if let Some(ref dbf_ref) = ccsao_dbf {
                        ccsao_encode_picture(orig_pic, dbf_ref, rec_pic, &sqh_c, ph, lambda_sse);
                    }
                    if sqh_c.alf_enable_flag != 0 {
                        alf_encode_picture_with_hist(
                            orig_pic,
                            rec_pic,
                            &sqh_c,
                            ph,
                            lambda_sse,
                            None,
                        );
                    }

                    if emit_md5 {
                        let digest = md5_pic_coded_u16(rec_pic);
                        let mut ubs = Bitstream::with_capacity(32);
                        write_pic_md5_user_data(&mut ubs, &digest);
                        *md5_bytes = Some(ubs.as_slice().to_vec());
                    }
                    pic_pad_border(rec_pic);
                }),
            );

            for m in Arc::try_unwrap(items_arc).ok().expect("unique items_arc") {
                let it = m.into_inner().unwrap();
                final_recs.push(it.rec_pic);
                final_phs.push(Arc::new(it.ph));
                final_patch_hdrs.push(it.patch_hdrs);
                final_row_mt.push(it.row_mt_ae_sync);
                final_emit_sqh.push(it.emit_sqh);
                final_md5s.push(it.md5_bytes);
            }
        }

        /* Stage 3: Flat W * num_patches parallel CABAC-only replay with solved LF params */
        let phs_arc = Arc::new(final_phs);
        let phts_arc = Arc::new(final_patch_hdrs);
        let rmt_arc = Arc::new(final_row_mt);
        {
            let sqh_c = Arc::clone(&self.sqh);
            let phs_c = Arc::clone(&phs_arc);
            let phts_c = Arc::clone(&phts_arc);
            let rmt_c = Arc::clone(&rmt_arc);
            let po_c = Arc::clone(&self.patch_out);

            self.pool.as_ref().unwrap().parallel_for_with_scratch(
                &mut self.main_ws,
                total_jobs,
                move |ws, j| {
                    let k = j / num_patches;
                    let p = j % num_patches;
                    let ph = &phs_c[k];
                    let pht = &phts_c[k][p];
                    let rmt = rmt_c[k];
                    {
                        let mut out = po_c[j].lock().unwrap();
                        std::mem::swap(&mut ws.plan_buf, &mut out.plan_buf);
                    }
                    ws.init_rec_pic(&sqh_c);
                    let ws_rec = ws.rec_pic.as_mut().unwrap();
                    ws_rec.doi = ph.doi;
                    ws_rec.doi_mod = ph.decode_order_index as i32;
                    ws_rec.poi = ph.poi;
                    ws_rec.temporal_id = 0;
                    ws_rec.pic_type = PicType::I;
                    ws_rec.qp = ph.picture_qp as i32;
                    ws_rec.cu_delta_qp_flag = ph.cu_delta_qp_flag;
                    ws.bs.reset();

                    replay_single_patch_with_lf(
                        &sqh_c,
                        ph,
                        pht,
                        p as u16,
                        &ws.plan_buf,
                        &mut ws.bs,
                        &mut ws.ae_real,
                        &mut ws.state,
                        ws_rec,
                        rmt,
                    );
                    clear_patch_scu_region(ws_rec, pht, lcu_size);

                    let mut out = po_c[j].lock().unwrap();
                    out.bs_bytes.clear();
                    out.bs_bytes.extend_from_slice(ws.bs.as_slice());
                    std::mem::swap(&mut ws.plan_buf, &mut out.plan_buf);
                },
            );
        }

        let final_phs = Arc::try_unwrap(phs_arc).ok().expect("unique phs_arc");
        let po = Arc::get_mut(&mut self.patch_out).expect("unique patch_out");
        let mut ready = Vec::with_capacity(w_len);

        for (k, (((rpic, ph_arc), md5_b), emit_sqh)) in final_recs
            .into_iter()
            .zip(final_phs.into_iter())
            .zip(final_md5s.into_iter())
            .zip(final_emit_sqh.into_iter())
            .enumerate()
        {
            let ph = Arc::try_unwrap(ph_arc).ok().expect("unique ph");
            let mut fbs = Bitstream::with_capacity(65536);
            if emit_sqh {
                write_sqh(&mut fbs, &self.sqh);
            }
            let sqh_prefix_bytes = fbs.byte_count();
            write_intra_pic_hdr(&mut fbs, &self.sqh, &ph);
            let after_hdr = fbs.byte_count();
            let mut pranges = Vec::with_capacity(num_patches);
            for p in 0..num_patches {
                let res = po[k * num_patches + p].get_mut().unwrap();
                let s = fbs.byte_count();
                fbs.write_raw_bytes(&res.bs_bytes);
                let e = fbs.byte_count();
                pranges.push((s, e));
            }
            let raw = fbs.as_slice();
            let mut pkt_bytes = Vec::with_capacity(raw.len() + md5_b.as_ref().map_or(0, Vec::len));
            let md5_shift = if let Some(ref mb) = md5_b {
                pkt_bytes.extend_from_slice(&raw[..after_hdr]);
                pkt_bytes.extend_from_slice(mb);
                pkt_bytes.extend_from_slice(&raw[after_hdr..]);
                mb.len()
            } else {
                pkt_bytes.extend_from_slice(raw);
                0
            };
            if md5_shift > 0 {
                for (s, e) in pranges.iter_mut() {
                    *s += md5_shift;
                    *e += md5_shift;
                }
            }
            let stat = EncStat {
                has_pkt: true,
                pkt_bytes: pkt_bytes.len(),
                pic_type: PicType::I,
                doi: ph.doi,
                poi: ph.poi,
                qp: ph.picture_qp as i32,
            };
            ready.push(FppReadyFrame {
                rec_pic: rpic,
                ph,
                pkt_bytes,
                patch_ranges: pranges,
                sqh_prefix_bytes,
                stat,
            });
        }

        Ok(ready)
    }

    /// Commit one completed FPP wave frame into DPB, RC, `out_buf`, and `on_patch`
    /// in strict DOI order (bit-identical to `encode_frame`).
    fn commit_fpp_frame<F: FnMut(usize, &[u8])>(
        &mut self,
        ready: FppReadyFrame,
        out_buf: &mut Vec<u8>,
        mut on_patch: F,
    ) -> Result<EncStat, String> {
        let dpb_m = Arc::get_mut(&mut self.dpb).expect("unique dpb");
        dpb_update_before_pic(dpb_m, &ready.ph);
        let slot_idx = dpb_alloc_slot_idx(dpb_m, &mut self.fpp_rec_pool)
            .ok_or_else(|| "DPB has no free picture slot".to_string())?;
        dpb_insert_pic(dpb_m, slot_idx, ready.rec_pic, &ready.ph);
        if self.sqh.alf_enable_flag != 0 {
            self.alf_history
                .record(ready.stat.pic_type, ready.ph.temporal_id, &ready.ph);
        }
        if ready.sqh_prefix_bytes > 0 {
            self.seq_hdr_emitted = true;
        }

        self.last_coded_doi = ready.stat.doi;
        self.has_coded_pic = true;

        for (p, &(s, e)) in ready.patch_ranges.iter().enumerate() {
            on_patch(p, &ready.pkt_bytes[s..e]);
        }

        out_buf.clear();
        out_buf.extend_from_slice(&ready.pkt_bytes);

        let pic_after_sc_bytes = out_buf.len().saturating_sub(ready.sqh_prefix_bytes + 4);
        let rc_m = Arc::get_mut(&mut self.rc).expect("unique rc");
        rc_m.update_after_frame_with_sc(
            ready.stat.pic_type,
            ready.stat.qp,
            out_buf.len(),
            pic_after_sc_bytes,
        );
        if self.cfg.pass == 1 {
            let cplx = rc_m.compute_frame_cplx(ready.stat.qp, out_buf.len());
            rc_m.record_pass1_stat(Pass1FrameStat {
                doi: ready.stat.doi,
                poi: ready.stat.poi,
                pic_type: ready.stat.pic_type,
                temporal_id: ready.ph.temporal_id,
                qp: ready.stat.qp,
                bytes: out_buf.len(),
                sc_bytes: pic_after_sc_bytes,
                cplx,
            });
        }

        Ok(ready.stat)
    }
}

/* =========================================================================
 * GOP Reordering Scheduler (AI / LD-P / RA-B GOP 4 & 8) & Top-Level API
 * ========================================================================= */

impl Avs3Encoder {
    pub fn new(cfg: &Avs3Cfg) -> Result<Self, String> {
        let sqh = sqh_init(cfg)?;
        let dpb = dpb_init(sqh.max_dpb_size);
        let params = PresetParams::from_preset(cfg.preset, cfg.tune);
        let is_placebo = cfg.preset.base_level() == Preset::Placebo;
        let eff_threads = resolve_threads(cfg.threads);
        let mut rc = RateControl::new_with_crf(
            &sqh,
            cfg.bitrate_kbps,
            cfg.crf,
            cfg.vbv_maxrate_kbps,
            cfg.vbv_bufsize_kbits,
            cfg.intra_period,
            cfg.intra_refresh,
            params.is_zerolatency,
            cfg.bbv_delay_enable,
            cfg.qp,
        );
        rc.set_qcomp(cfg.qcomp);
        if cfg.pass == 2 {
            if cfg.bitrate_kbps == 0 {
                return Err("--pass 2 requires --bitrate <kbps> > 0".to_string());
            }
            if cfg.crf.is_some() {
                return Err("--pass 2 cannot be combined with --crf".to_string());
            }
            let stats_path = cfg.stats_path.as_deref().unwrap_or("avs3_2pass.log");
            let p1_stats = read_pass1_stats_file(stats_path)?;
            let vbv_enforced = rc.vbv_constrained || rc.vbv_capped || rc.bbv_delay_enable;
            let plan = TwoPassPlan::solve(
                &p1_stats,
                rc.bitrate_bps,
                rc.fps,
                rc.qp_bd_offset,
                rc.min_qp,
                rc.max_qp,
                rc.intra_period,
                rc.qcomp,
                vbv_enforced,
                rc.maxrate_bps,
                rc.buf_size_bits,
                rc.bbv_level,
            )?;
            rc.attach_pass2_plan(plan);
        }
        let eff_la_depth = if cfg.lookahead == 0 || params.is_zerolatency || cfg.intra_period == 1 {
            0
        } else {
            cfg.lookahead.min(40)
        };
        let eff_cutree = cfg.cutree && eff_la_depth > 0 && cfg.cudqp_enable;
        let eff_sc_thresh = if cfg.intra_period == 1 || cfg.intra_refresh {
            0
        } else {
            cfg.scenecut_thresh
        };
        let la_queue = LookaheadQueue::new(
            eff_la_depth,
            eff_cutree,
            eff_sc_thresh,
            sqh.pic_width_in_luma,
            sqh.pic_height_in_luma,
        );
        let sc_analyzer = if eff_la_depth == 0 && eff_sc_thresh > 0 {
            Some(HalfResAnalyzer::new(
                sqh.pic_width_in_luma,
                sqh.pic_height_in_luma,
                true,
            ))
        } else {
            None
        };

        let num_slots = if sqh.low_delay != 0 { 1 } else { MAX_GOP_BUF };
        let gop_buf = (0..num_slots)
            .map(|_| {
                GopSlot::new(
                    sqh.horizontal_size as usize,
                    sqh.vertical_size as usize,
                    sqh.lcu_size,
                    sqh.bit_depth,
                )
            })
            .collect();
        let ready_q = if sqh.low_delay != 0 {
            Vec::new()
        } else {
            (0..MAX_READY_Q)
                .map(|_| {
                    GopSlot::new(
                        sqh.horizontal_size as usize,
                        sqh.vertical_size as usize,
                        sqh.lcu_size,
                        sqh.bit_depth,
                    )
                })
                .collect()
        };

        let init_bs_cap = (sqh.pic_width_in_luma * sqh.pic_height_in_luma).max(65536);
        let pool = Avs3ThreadPool::new(eff_threads);

        Ok(Self {
            core: EncCore {
                cfg: cfg.clone(),
                sqh: Arc::new(sqh),
                params,
                is_placebo,
                eff_threads,
                rc: Arc::new(rc),
                dpb: Arc::new(dpb),
                bs: Bitstream::with_capacity(init_bs_cap),
                main_ws: WorkerScratch::new(None),
                pool,
                patch_out: Arc::new(Vec::new()),
                lcu_exports: Arc::new(Vec::new()),
                row_plans: Arc::new(Vec::new()),
                row_ae_snaps: Arc::new(Vec::new()),
                dbf_bands: Arc::new(Vec::new()),
                fpp_rec_pool: Vec::new(),
                last_coded_doi: 0,
                has_coded_pic: false,
                seq_hdr_emitted: false,
                replay_pic: None,
                ccsao_dbf_pic: None,
                alf_history: AlfHistory::new(),
                st_patch_plans: Vec::new(),
            },
            next_doi: 0,
            next_wave_id: 1,
            has_ingested_first: false,
            last_keyframe_poi: 0,
            gop_buf,
            gop_cnt: 0,
            ready_q,
            ready_head: 0,
            ready_cnt: 0,
            fpp_cache: VecDeque::new(),
            ai_pending: VecDeque::new(),
            ai_in_pool: Vec::new(),
            la_queue,
            sc_analyzer,
        })
    }

    pub fn sqh(&self) -> &Avs3Sqh {
        &self.core.sqh
    }

    /// Write deterministic Pass-1 per-frame statistics file (strict ascending DOI order).
    pub fn write_pass1_stats(&self) -> Result<(), String> {
        let path = self
            .core
            .cfg
            .stats_path
            .as_deref()
            .unwrap_or("avs3_2pass.log");
        write_pass1_stats_file(
            path,
            &self.core.sqh,
            self.core.cfg.gop_size,
            self.core.cfg.intra_period,
            self.core.rc.pass1_stats(),
        )
    }

    fn alloc_wave_id(&mut self) -> u32 {
        let id = self.next_wave_id;
        self.next_wave_id = self.next_wave_id.wrapping_add(1);
        if self.next_wave_id == 0 {
            self.next_wave_id = 1;
        }
        id
    }

    fn enqueue_ready_from_gop(
        &mut self,
        gop_idx: usize,
        pic_type: PicType,
        temporal_id: u8,
        qp_offset: i32,
        wave_id: u32,
        leaf_tid: u8,
    ) {
        let pos = (self.ready_head + self.ready_cnt) % MAX_READY_Q;
        let dst = &mut self.ready_q[pos];
        let src = &mut self.gop_buf[gop_idx];

        /* Swap pixel buffers in O(1) to avoid full frame memcpy */
        std::mem::swap(&mut dst.pic, &mut src.pic);
        std::mem::swap(&mut dst.cutree_qp_off, &mut src.cutree_qp_off);

        dst.poi = src.poi;
        dst.temporal_id = if pic_type == PicType::I { 0 } else { temporal_id };
        dst.pic_type = pic_type;
        dst.qp_offset = qp_offset;
        dst.wave_id = wave_id;
        dst.leaf_tid = leaf_tid;
        dst.force_keyframe = false;
        dst.lookahead_cplx = src.lookahead_cplx;
        self.ready_cnt += 1;
    }

    fn emit_dyadic(
        lo: usize,
        hi: usize,
        tid: u8,
        leaf_tid: u8,
        out: &mut Vec<(usize, u8, i32)>,
    ) {
        if lo > hi {
            return;
        }
        if lo == hi {
            let qpo = (leaf_tid as i32 + 1).min(5);
            out.push((lo, leaf_tid, qpo));
            return;
        }
        let mid = (lo + hi) / 2;
        let cur_tid = tid.min(leaf_tid - 1);
        let qpo = (cur_tid as i32 + 1).min(4);
        out.push((mid, cur_tid, qpo));
        if mid > lo {
            Self::emit_dyadic(lo, mid - 1, cur_tid + 1, leaf_tid, out);
        }
        if mid < hi {
            Self::emit_dyadic(mid + 1, hi, cur_tid + 1, leaf_tid, out);
        }
    }

    fn schedule_gop_buffer(&mut self, force_no_internal_i: bool) {
        let n = self.gop_cnt;
        if n == 0 {
            return;
        }
        let ip = self.core.cfg.intra_period;
        let sc_thresh = if self.core.cfg.intra_period == 1 || self.core.cfg.intra_refresh {
            0
        } else {
            self.core.cfg.scenecut_thresh
        };
        let dyn_gop = self.core.cfg.dynamic_gop;

        let is_internal_i = |gop_buf: &[GopSlot], gi: usize| -> bool {
            if force_no_internal_i {
                return false;
            }
            if sc_thresh == 0 {
                ip > 0 && (gop_buf[gi].poi % ip) == 0
            } else if dyn_gop {
                false
            } else {
                gop_buf[gi].force_keyframe
            }
        };

        if n == 16 {
            if self.core.sqh.max_dpb_size >= 11 && self.core.sqh.output_reorder_delay >= 8 {
                /* Level-order Hierarchical GOP-16 (2-way -> 4-way -> 8-way lossless FPP):
                 * [15(T0), 7(T1), {3,11}(T2), {1,5,9,13}(T3), {0,2,4,6,8,10,12,14}(T4)] */
                const ORD16: [usize; 16] =
                    [15, 7, 3, 11, 1, 5, 9, 13, 0, 2, 4, 6, 8, 10, 12, 14];
                const TID16: [u8; 16] = [0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];
                const QPO16: [i32; 16] = [1, 2, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5];
                let mut pts = [PicType::B; 16];
                for i in 0..16 {
                    if is_internal_i(&self.gop_buf, ORD16[i]) {
                        pts[i] = PicType::I;
                    }
                }
                let w2 = if pts[2] == PicType::B && pts[3] == PicType::B {
                    self.alloc_wave_id()
                } else {
                    0
                };
                let w3 = if pts[4..8].iter().all(|&p| p == PicType::B) {
                    self.alloc_wave_id()
                } else {
                    0
                };
                let w4 = if pts[8..16].iter().all(|&p| p == PicType::B) {
                    self.alloc_wave_id()
                } else {
                    0
                };
                let wids = [0, 0, w2, w2, w3, w3, w3, w3, w4, w4, w4, w4, w4, w4, w4, w4];
                for i in 0..16 {
                    let gi = ORD16[i];
                    let pt = pts[i];
                    let qpo = if pt == PicType::I { 0 } else { QPO16[i] };
                    self.enqueue_ready_from_gop(gi, pt, TID16[i], qpo, wids[i], 4);
                }
            } else {
                /* Tight-DPB subtree-divided GOP-16 (max(doi - poi) <= 4, four 2-way leaf waves) */
                const ORD16_SM: [usize; 16] =
                    [15, 7, 3, 1, 0, 2, 5, 4, 6, 11, 9, 8, 10, 13, 12, 14];
                const TID16_SM: [u8; 16] = [0, 1, 2, 3, 4, 4, 3, 4, 4, 2, 3, 4, 4, 3, 4, 4];
                const QPO16_SM: [i32; 16] = [1, 2, 3, 4, 5, 5, 4, 5, 5, 3, 4, 5, 5, 4, 5, 5];
                let mut pts = [PicType::B; 16];
                for i in 0..16 {
                    if is_internal_i(&self.gop_buf, ORD16_SM[i]) {
                        pts[i] = PicType::I;
                    }
                }
                let w0 = if pts[4] == PicType::B && pts[5] == PicType::B {
                    self.alloc_wave_id()
                } else {
                    0
                };
                let w1 = if pts[7] == PicType::B && pts[8] == PicType::B {
                    self.alloc_wave_id()
                } else {
                    0
                };
                let w2 = if pts[11] == PicType::B && pts[12] == PicType::B {
                    self.alloc_wave_id()
                } else {
                    0
                };
                let w3 = if pts[14] == PicType::B && pts[15] == PicType::B {
                    self.alloc_wave_id()
                } else {
                    0
                };
                let wids = [0, 0, 0, 0, w0, w0, 0, w1, w1, 0, 0, w2, w2, 0, w3, w3];
                for i in 0..16 {
                    let gi = ORD16_SM[i];
                    let pt = pts[i];
                    let qpo = if pt == PicType::I { 0 } else { QPO16_SM[i] };
                    self.enqueue_ready_from_gop(gi, pt, TID16_SM[i], qpo, wids[i], 4);
                }
            }
        } else if n == 8 {
            if self.core.sqh.max_dpb_size >= 8 {
                /* Level-order Hierarchical GOP-8: [7 (T0), 3 (T1), {1 (T2), 5 (T2)}, {0, 2, 4, 6 (T3)}] */
                const ORD8: [usize; 8] = [7, 3, 1, 5, 0, 2, 4, 6];
                const TID8: [u8; 8] = [0, 1, 2, 2, 3, 3, 3, 3];
                const QPO8: [i32; 8] = [1, 2, 3, 3, 4, 4, 4, 4];
                let mut pts = [PicType::B; 8];
                for i in 0..8 {
                    if is_internal_i(&self.gop_buf, ORD8[i]) {
                        pts[i] = PicType::I;
                    }
                }
                let w2 = if pts[2] == PicType::B && pts[3] == PicType::B {
                    self.alloc_wave_id()
                } else {
                    0
                };
                let w3 = if pts[4..8].iter().all(|&p| p == PicType::B) {
                    self.alloc_wave_id()
                } else {
                    0
                };
                let wids = [0, 0, w2, w2, w3, w3, w3, w3];
                for i in 0..8 {
                    let gi = ORD8[i];
                    let pt = pts[i];
                    let qpo = if pt == PicType::I { 0 } else { QPO8[i] };
                    self.enqueue_ready_from_gop(gi, pt, TID8[i], qpo, wids[i], 3);
                }
            } else {
                /* Small-DPB fallback GOP-8: [7, 3, 1, {0, 2}, 5, {4, 6}] */
                const ORD8_SM: [usize; 8] = [7, 3, 1, 0, 2, 5, 4, 6];
                const TID8_SM: [u8; 8] = [0, 1, 2, 3, 3, 2, 3, 3];
                const QPO8_SM: [i32; 8] = [1, 2, 3, 4, 4, 3, 4, 4];
                let mut pts = [PicType::B; 8];
                for i in 0..8 {
                    if is_internal_i(&self.gop_buf, ORD8_SM[i]) {
                        pts[i] = PicType::I;
                    }
                }
                let wa = if pts[3] == PicType::B && pts[4] == PicType::B {
                    self.alloc_wave_id()
                } else {
                    0
                };
                let wb = if pts[6] == PicType::B && pts[7] == PicType::B {
                    self.alloc_wave_id()
                } else {
                    0
                };
                let wids = [0, 0, 0, wa, wa, 0, wb, wb];
                for i in 0..8 {
                    let gi = ORD8_SM[i];
                    let pt = pts[i];
                    let qpo = if pt == PicType::I { 0 } else { QPO8_SM[i] };
                    self.enqueue_ready_from_gop(gi, pt, TID8_SM[i], qpo, wids[i], 3);
                }
            }
        } else if n == 4 {
            /* Hierarchical GOP-4 coding order: [3 (T0), 1 (T1), {0 (T2), 2 (T2)} wave] */
            const ORD4: [usize; 4] = [3, 1, 0, 2];
            const TID4: [u8; 4] = [0, 1, 2, 2];
            const QPO4: [i32; 4] = [1, 2, 3, 3];
            let mut pts = [PicType::B; 4];
            for i in 0..4 {
                if is_internal_i(&self.gop_buf, ORD4[i]) {
                    pts[i] = PicType::I;
                }
            }
            let leaf_wave = if pts[2] == PicType::B && pts[3] == PicType::B {
                self.alloc_wave_id()
            } else {
                0
            };
            let wids = [0, 0, leaf_wave, leaf_wave];
            for i in 0..4 {
                let gi = ORD4[i];
                let pt = pts[i];
                let qpo = if pt == PicType::I { 0 } else { QPO4[i] };
                self.enqueue_ready_from_gop(gi, pt, TID4[i], qpo, wids[i], 2);
            }
        } else if n == 1 {
            let pt = if is_internal_i(&self.gop_buf, 0) {
                PicType::I
            } else {
                PicType::B
            };
            self.enqueue_ready_from_gop(0, pt, 0, if pt == PicType::I { 0 } else { 1 }, 0, 255);
        } else if n == 2 {
            let p1 = if is_internal_i(&self.gop_buf, 1) {
                PicType::I
            } else {
                PicType::B
            };
            let p0 = if is_internal_i(&self.gop_buf, 0) {
                PicType::I
            } else {
                PicType::B
            };
            self.enqueue_ready_from_gop(1, p1, 0, if p1 == PicType::I { 0 } else { 1 }, 0, 1);
            self.enqueue_ready_from_gop(0, p0, 1, if p0 == PicType::I { 0 } else { 2 }, 0, 1);
        } else if n == 3 {
            for &(gi, tid, qpo) in &[(2usize, 0u8, 1i32), (1, 1, 2), (0, 2, 3)] {
                let pt = if is_internal_i(&self.gop_buf, gi) {
                    PicType::I
                } else {
                    PicType::B
                };
                self.enqueue_ready_from_gop(gi, pt, tid, if pt == PicType::I { 0 } else { qpo }, 0, 2);
            }
        } else {
            /* Dynamic / trailing hierarchical dyadic Mini-GOP for n in {5..=7, 9..=15}:
             * anchor (n - 1) first as T0, then left-first DFS bisection over [0..=n-2]
             * guaranteeing max(doi - poi) <= 4 and strict tid < child_tid. */
            let leaf_tid: u8 = if n >= 9 { 4 } else { 3 };
            let last = n - 1;
            let lpt = if is_internal_i(&self.gop_buf, last) {
                PicType::I
            } else {
                PicType::B
            };
            self.enqueue_ready_from_gop(
                last,
                lpt,
                0,
                if lpt == PicType::I { 0 } else { 1 },
                0,
                leaf_tid,
            );
            let mut seq: Vec<(usize, u8, i32)> = Vec::with_capacity(n - 1);
            Self::emit_dyadic(0, n - 2, 1, leaf_tid, &mut seq);
            for (gi, tid, qpo) in seq {
                let pt = if is_internal_i(&self.gop_buf, gi) {
                    PicType::I
                } else {
                    PicType::B
                };
                self.enqueue_ready_from_gop(
                    gi,
                    pt,
                    tid,
                    if pt == PicType::I { 0 } else { qpo },
                    0,
                    leaf_tid,
                );
            }
        }

        self.gop_cnt = 0;
    }

    fn ingest_rab_frame(
        &mut self,
        la_frame: Option<LookaheadFrame>,
        direct_pic: Option<&Avs3Pic>,
        gop_size: usize,
    ) {
        if !self.has_ingested_first {
            let pos = (self.ready_head + self.ready_cnt) % MAX_READY_Q;
            let poi = if let Some(mut lf) = la_frame {
                let dst = &mut self.ready_q[pos];
                std::mem::swap(&mut dst.pic, &mut lf.pic);
                dst.poi = lf.poi;
                dst.lookahead_cplx = Some(lf.frame_cplx);
                dst.cutree_qp_off = lf.cutree_qp_off;
                let p = lf.poi;
                self.la_queue.recycle_pic(lf.pic);
                p
            } else if let Some(pic) = direct_pic {
                let dst = &mut self.ready_q[pos];
                copy_pic_pixels(Arc::get_mut(&mut dst.pic).expect("unique ready_q pic"), pic);
                dst.poi = pic.poi;
                dst.lookahead_cplx = None;
                Arc::get_mut(&mut dst.cutree_qp_off)
                    .expect("unique cutree_qp_off")
                    .clear();
                if let Some(ref mut an) = self.sc_analyzer {
                    let _ = an.analyze_scenecut_only(&dst.pic, self.core.pool.as_ref());
                }
                pic.poi
            } else {
                return;
            };
            let dst = &mut self.ready_q[pos];
            dst.temporal_id = 0;
            dst.pic_type = PicType::I;
            dst.qp_offset = 0;
            dst.wave_id = 0;
            dst.leaf_tid = 255;
            dst.force_keyframe = false;
            self.ready_cnt += 1;
            self.has_ingested_first = true;
            self.last_keyframe_poi = poi;
            return;
        }

        let cur_idx = self.gop_cnt;
        let (poi, sc_stats) = if let Some(mut lf) = la_frame {
            let slot = &mut self.gop_buf[cur_idx];
            std::mem::swap(&mut slot.pic, &mut lf.pic);
            slot.poi = lf.poi;
            slot.lookahead_cplx = Some(lf.frame_cplx);
            slot.cutree_qp_off = lf.cutree_qp_off;
            slot.force_keyframe = false;
            let res = (lf.poi, lf.sc_stats);
            self.la_queue.recycle_pic(lf.pic);
            res
        } else if let Some(pic) = direct_pic {
            let slot = &mut self.gop_buf[cur_idx];
            copy_pic_pixels(Arc::get_mut(&mut slot.pic).expect("unique gop_buf pic"), pic);
            slot.poi = pic.poi;
            slot.lookahead_cplx = None;
            Arc::get_mut(&mut slot.cutree_qp_off)
                .expect("unique cutree_qp_off")
                .clear();
            slot.force_keyframe = false;
            let st = if let Some(ref mut an) = self.sc_analyzer {
                an.analyze_scenecut_only(&slot.pic, self.core.pool.as_ref())
            } else {
                ScenecutStats::default()
            };
            (pic.poi, st)
        } else {
            return;
        };

        let ip = self.core.cfg.intra_period;
        let sc_thresh = if self.core.cfg.intra_period == 1 || self.core.cfg.intra_refresh {
            0
        } else {
            self.core.cfg.scenecut_thresh
        };
        let dist = poi - self.last_keyframe_poi;
        let is_periodic = ip == 1 || (ip > 1 && dist >= ip);
        let is_sc = !is_periodic && eval_scenecut(sc_stats, dist, ip, sc_thresh);

        if self.core.cfg.dynamic_gop && (is_sc || (sc_thresh > 0 && is_periodic)) {
            if self.gop_cnt > 0 {
                self.schedule_gop_buffer(true);
            }
            self.enqueue_ready_from_gop(cur_idx, PicType::I, 0, 0, 0, 255);
            self.last_keyframe_poi = poi;
        } else {
            let is_kf = sc_thresh > 0 && (is_sc || is_periodic);
            self.gop_buf[cur_idx].force_keyframe = is_kf;
            if is_kf {
                self.last_keyframe_poi = poi;
            }
            self.gop_cnt += 1;
            if self.gop_cnt >= gop_size {
                self.schedule_gop_buffer(false);
            }
        }
    }

    /// Encode one input picture (or pass `None` to flush reordered RA-B frames),
    /// invoking `on_patch(patch_idx, patch_bytes)` for each finalized patch packet
    /// (enabling sub-frame patch-level streaming in zerolatency pipelines).
    pub fn encode_with_patch_cb<F: FnMut(usize, &[u8])>(
        &mut self,
        in_pic: Option<&Avs3Pic>,
        out_buf: &mut Vec<u8>,
        on_patch: F,
    ) -> Result<Option<EncStat>, String> {
        out_buf.clear();

        /* Low-delay path (AI & LD-P) */
        if self.core.sqh.low_delay != 0 {
            let ai_fpp_active = self.core.cfg.intra_period == 1
                && self.core.cfg.frame_threads
                && !self.core.cfg.flush_per_frame
                && !self.core.rc.enabled
                && !self.core.rc.vbv_capped
                && !self.core.rc.is_pass2()
                && !self.core.cfg.bbv_delay_enable
                && self.core.pool.is_some();
            if ai_fpp_active {
                /* Step 1: Ingest incoming AI frame first so no input picture is ever dropped */
                if let Some(pic) = in_pic {
                    let mut dst = self.ai_in_pool.pop().unwrap_or_else(|| {
                        Arc::new(Avs3Pic::new(
                            self.core.sqh.horizontal_size as usize,
                            self.core.sqh.vertical_size as usize,
                            self.core.sqh.lcu_size,
                            self.core.sqh.bit_depth,
                            false,
                        ))
                    });
                    {
                        let dst_m = Arc::get_mut(&mut dst).expect("unique ai_in_pool pic");
                        copy_pic_pixels(dst_m, pic);
                        dst_m.poi = pic.poi;
                    }
                    self.ai_pending.push_back(dst);
                }

                /* Step 2: Emit next already-encoded AI FPP frame in strict DOI == POI order */
                if let Some(ready) = self.fpp_cache.pop_front() {
                    let stat = self.core.commit_fpp_frame(ready, out_buf, on_patch)?;
                    return Ok(Some(stat));
                }

                /* Step 3: Trigger AI wave when full (eff_threads.min(8)) or flushing */
                let ai_wave_len = self.core.eff_threads.min(8).max(2);
                if self.ai_pending.len() >= ai_wave_len
                    || (in_pic.is_none() && !self.ai_pending.is_empty())
                {
                    let n = self.ai_pending.len().min(ai_wave_len);
                    if n == 1 {
                        let pic_arc = self.ai_pending.pop_front().unwrap();
                        let doi = self.next_doi;
                        self.next_doi += 1;
                        let poi = pic_arc.poi;
                        self.last_keyframe_poi = poi;
                        let stat = self.core.encode_frame(
                            &pic_arc,
                            PicType::I,
                            doi,
                            poi,
                            0,
                            255,
                            self.core.cfg.qp,
                            None,
                            None,
                            0,
                            out_buf,
                            on_patch,
                        )?;
                        self.ai_in_pool.push(pic_arc);
                        return Ok(Some(stat));
                    }

                    let mut wave_inputs = Vec::with_capacity(n);
                    for _ in 0..n {
                        let pic_arc = self.ai_pending.pop_front().unwrap();
                        let doi = self.next_doi;
                        self.next_doi += 1;
                        let poi = pic_arc.poi;
                        self.last_keyframe_poi = poi;
                        wave_inputs.push(FppFrameInput {
                            orig_pic: pic_arc,
                            doi,
                            poi,
                            temporal_id: 0,
                            leaf_tid: 255,
                            qp: self.core.cfg.qp,
                            lookahead_cplx: None,
                            cutree_qp_off: None,
                        });
                    }
                    let mut ready_frames = self.core.encode_ai_fpp_wave(&wave_inputs)?;
                    for wi in wave_inputs {
                        self.ai_in_pool.push(wi.orig_pic);
                    }
                    let mut it = ready_frames.drain(..);
                    let first = it.next().expect("non-empty AI FPP wave");
                    for rf in it {
                        self.fpp_cache.push_back(rf);
                    }
                    let stat = self.core.commit_fpp_frame(first, out_buf, on_patch)?;
                    return Ok(Some(stat));
                }

                return Ok(None);
            }

            let (la_frame_opt, direct_pic_opt) = if self.la_queue.is_active() {
                if let Some(pic) = in_pic {
                    self.la_queue
                        .push_frame(pic, self.core.sqh.lcu_size, self.core.pool.as_ref());
                    if self.la_queue.len() <= self.la_queue.depth {
                        return Ok(None);
                    }
                    (self.la_queue.pop_analyzed(), None)
                } else {
                    (self.la_queue.pop_analyzed(), None)
                }
            } else {
                (None, in_pic)
            };

            let mut cutree_holder: Option<Arc<Vec<i8>>> = None;
            let (poi, la_cplx, sc_stats): (i32, Option<f64>, ScenecutStats) =
                if let Some(mut lf) = la_frame_opt {
                    std::mem::swap(&mut self.gop_buf[0].pic, &mut lf.pic);
                    let res = (lf.poi, Some(lf.frame_cplx), lf.sc_stats);
                    if !lf.cutree_qp_off.is_empty() {
                        cutree_holder = Some(lf.cutree_qp_off);
                    }
                    self.la_queue.recycle_pic(lf.pic);
                    res
                } else if let Some(pic) = direct_pic_opt {
                    copy_pic_pixels(
                        Arc::get_mut(&mut self.gop_buf[0].pic).expect("unique gop_buf pic"),
                        pic,
                    );
                    let st = if let Some(ref mut an) = self.sc_analyzer {
                        an.analyze_scenecut_only(&self.gop_buf[0].pic, self.core.pool.as_ref())
                    } else {
                        ScenecutStats::default()
                    };
                    (pic.poi, None, st)
                } else {
                    return Ok(None);
                };
            let cutree_opt = cutree_holder.as_ref();

            let doi = self.next_doi;
            self.next_doi += 1;
            let ip = self.core.cfg.intra_period;
            let sc_thresh = if ip == 1 || self.core.cfg.intra_refresh {
                0
            } else {
                self.core.cfg.scenecut_thresh
            };
            let dist = poi - self.last_keyframe_poi;
            let pt = if doi == 0 {
                PicType::I
            } else if self.core.cfg.intra_refresh {
                /* Periodic Intra Refresh: Frame 0 is I, all subsequent frames are P with rolling intra column */
                PicType::P
            } else {
                let periodic_i = if sc_thresh == 0 {
                    ip == 1 || (ip > 1 && (poi % ip) == 0)
                } else {
                    ip == 1 || (ip > 1 && dist >= ip)
                };
                if periodic_i || eval_scenecut(sc_stats, dist, ip, sc_thresh) {
                    PicType::I
                } else {
                    PicType::P
                }
            };
            if pt == PicType::I {
                self.last_keyframe_poi = poi;
            }
            let qp = self.core.cfg.qp + if pt == PicType::P { 1 } else { 0 };
            let stat = self.core.encode_frame(
                &self.gop_buf[0].pic,
                pt,
                doi,
                poi,
                0,
                255,
                qp,
                la_cplx,
                cutree_opt,
                self.la_queue.bw(),
                out_buf,
                on_patch,
            )?;
            return Ok(Some(stat));
        }

        /* RA-B Reordering Path (with optional LookaheadQueue prefix + Scenecut Dynamic Mini-GOP + Lossless FPP waves) */
        let gop_size = match self.core.cfg.gop_size {
            4 => 4usize,
            8 => 8usize,
            16 => 16usize,
            _ => 4usize,
        };

        /* Step 1: Ingest incoming frame first so no input picture is ever dropped while draining fpp_cache */
        if self.la_queue.is_active() {
            if let Some(pic) = in_pic {
                self.la_queue
                    .push_frame(pic, self.core.sqh.lcu_size, self.core.pool.as_ref());
                if self.la_queue.len() > self.la_queue.depth {
                    if let Some(lf) = self.la_queue.pop_analyzed() {
                        self.ingest_rab_frame(Some(lf), None, gop_size);
                    }
                }
            } else if self.fpp_cache.is_empty() && self.ready_cnt == 0 {
                /* Flush: drain la_queue until at least one scheduled batch enters ready_q,
                 * avoiding dropped frames or queue overflow on trailing scenecuts. */
                while self.ready_cnt == 0 && !self.la_queue.is_empty() {
                    if let Some(lf) = self.la_queue.pop_analyzed() {
                        self.ingest_rab_frame(Some(lf), None, gop_size);
                    }
                }
                if self.ready_cnt == 0 && self.gop_cnt > 0 {
                    self.schedule_gop_buffer(false);
                }
            }
        } else if let Some(pic) = in_pic {
            self.ingest_rab_frame(None, Some(pic), gop_size);
        } else if self.fpp_cache.is_empty() && self.ready_cnt == 0 && self.gop_cnt > 0 {
            /* Flush: schedule any partial trailing GOP */
            self.schedule_gop_buffer(false);
        }

        /* Step 2: Emit next already-encoded FPP wave frame in strict DOI order */
        if let Some(ready) = self.fpp_cache.pop_front() {
            let stat = self.core.commit_fpp_frame(ready, out_buf, on_patch)?;
            return Ok(Some(stat));
        }

        if self.ready_cnt == 0 {
            return Ok(None);
        }

        /* Step 3: Lossless RA-B Frame-Parallel Wave dispatch when eligible */
        let fpp_allowed = self.core.cfg.frame_threads
            && self.core.pool.is_some()
            && self.core.seq_hdr_emitted
            && !self.core.rc.enabled
            && !self.core.rc.vbv_capped
            && !self.core.rc.is_pass2()
            && !self.core.cfg.bbv_delay_enable;
        if fpp_allowed {
            let w_id = self.ready_q[self.ready_head].wave_id;
            if w_id != 0 {
                let mut wave_len = 0usize;
                while wave_len < self.ready_cnt {
                    let pos = (self.ready_head + wave_len) % MAX_READY_Q;
                    let s = &self.ready_q[pos];
                    if s.wave_id == w_id && s.pic_type == PicType::B {
                        wave_len += 1;
                    } else {
                        break;
                    }
                }
                if wave_len >= 2 {
                    let max_qp = 63 + 8 * (self.core.sqh.bit_depth - 8);
                    let mut wave_inputs = Vec::with_capacity(wave_len);
                    for _ in 0..wave_len {
                        let slot = &self.ready_q[self.ready_head];
                        let doi = self.next_doi;
                        self.next_doi += 1;
                        let qp = clip3(0, max_qp, self.core.cfg.qp + slot.qp_offset);
                        let ct = if slot.cutree_qp_off.is_empty() {
                            None
                        } else {
                            Some(Arc::clone(&slot.cutree_qp_off))
                        };
                        wave_inputs.push(FppFrameInput {
                            orig_pic: Arc::clone(&slot.pic),
                            doi,
                            poi: slot.poi,
                            temporal_id: slot.temporal_id,
                            leaf_tid: slot.leaf_tid,
                            qp,
                            lookahead_cplx: slot.lookahead_cplx,
                            cutree_qp_off: ct,
                        });
                        self.ready_head = (self.ready_head + 1) % MAX_READY_Q;
                        self.ready_cnt -= 1;
                    }
                    let mut ready_frames =
                        self.core.encode_fpp_wave(&wave_inputs, self.la_queue.bw())?;
                    drop(wave_inputs);
                    let mut it = ready_frames.drain(..);
                    let first = it.next().expect("non-empty FPP wave");
                    for rf in it {
                        self.fpp_cache.push_back(rf);
                    }
                    let stat = self.core.commit_fpp_frame(first, out_buf, on_patch)?;
                    return Ok(Some(stat));
                }
            }
        }

        let slot = &self.ready_q[self.ready_head];
        let doi = self.next_doi;
        self.next_doi += 1;
        let max_qp = 63 + 8 * (self.core.sqh.bit_depth - 8);
        let qp = clip3(0, max_qp, self.core.cfg.qp + slot.qp_offset);
        let ct = if slot.cutree_qp_off.is_empty() {
            None
        } else {
            Some(&slot.cutree_qp_off)
        };

        let stat = self.core.encode_frame(
            &slot.pic,
            slot.pic_type,
            doi,
            slot.poi,
            slot.temporal_id,
            slot.leaf_tid,
            qp,
            slot.lookahead_cplx,
            ct,
            self.la_queue.bw(),
            out_buf,
            on_patch,
        )?;
        self.ready_head = (self.ready_head + 1) % MAX_READY_Q;
        self.ready_cnt -= 1;
        Ok(Some(stat))
    }

    /// Encode one input picture (or pass `None` to flush reordered RA-B frames).
    /// Returns `Ok(Some(stat))` with the encoded bitstream written into `out_buf`
    /// (excluding Sequence End `0xB1`, which is emitted by the caller), or
    /// `Ok(None)` when buffering a GOP or when flush is complete.
    pub fn encode(
        &mut self,
        in_pic: Option<&Avs3Pic>,
        out_buf: &mut Vec<u8>,
    ) -> Result<Option<EncStat>, String> {
        self.encode_with_patch_cb(in_pic, out_buf, |_, _| {})
    }

    /// Pop next reconstructed picture in ascending display (POI) order.
    pub fn pop_recon(&mut self, force_all: bool) -> Option<&Avs3Pic> {
        if !self.core.has_coded_pic {
            return None;
        }
        let max_output_poi =
            self.core.last_coded_doi - (self.core.sqh.output_reorder_delay as i32);
        dpb_pop_output(
            Arc::get_mut(&mut self.core.dpb).expect("unique dpb"),
            max_output_poi,
            force_all,
        )
    }
}

/* =========================================================================
 * Unit Tests (AI 8-bit, AI 10-bit, LD-P smoke tests)
 * ========================================================================= */

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AVS3_PROFILE_HIGH_10, AVS3_PROFILE_HIGH_8};

    fn make_pattern_pic(w: usize, h: usize, bd: i32, offset: usize) -> Avs3Pic {
        let mut pic = Avs3Pic::new(w, h, 128, bd, false);
        let max_v = ((1u32 << bd) - 1) as Pel;
        let shift = (bd - 8) as u32;
        for y in 0..h {
            let row = pic.y_row_mut(y as isize);
            for x in 0..w {
                let v = ((((x * 3 + y * 5 + offset * 17) & 0xFF) as u32) << shift) as Pel;
                row[x] = v.min(max_v);
            }
        }
        for y in 0..(h >> 1) {
            {
                let urow = pic.u_row_mut(y as isize);
                for x in 0..(w >> 1) {
                    urow[x] = ((128u32 << shift) as Pel).min(max_v);
                }
            }
            {
                let vrow = pic.v_row_mut(y as isize);
                for x in 0..(w >> 1) {
                    vrow[x] = (((120 + ((x + y + offset) & 15)) as u32) << shift) as Pel;
                }
            }
        }
        pic
    }

    #[test]
    fn test_encode_ai_8bit_and_10bit() {
        for (bd, prof) in [(8, AVS3_PROFILE_HIGH_8), (10, AVS3_PROFILE_HIGH_10)] {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 128;
            cfg.height = 128;
            cfg.bit_depth = bd;
            cfg.sample_precision = bd;
            cfg.profile_id = prof;
            cfg.qp = 32;
            cfg.intra_period = 1;
            cfg.low_delay = true;

            let mut enc = Avs3Encoder::new(&cfg).expect("create encoder");
            let mut pic = make_pattern_pic(128, 128, bd, 0);
            pic.poi = 0;

            let mut out = Vec::new();
            let stat = enc
                .encode(Some(&pic), &mut out)
                .expect("encode")
                .expect("packet");
            assert!(stat.has_pkt);
            assert_eq!(stat.pic_type, PicType::I);
            assert_eq!(stat.poi, 0);
            assert_eq!(&out[0..4], &[0x00, 0x00, 0x01, 0xB0]); // SQH start code
            assert_eq!(&out[out.len() - 4..], &[0x00, 0x00, 0x01, 0x8F]); // Patch end

            let rec = enc.pop_recon(false).expect("recon available");
            assert_eq!(rec.poi, 0);
            assert_eq!(rec.width, 128);
            assert_eq!(rec.height, 128);
        }
    }

    #[test]
    fn test_encode_ldp_two_frames() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.bit_depth = 8;
        cfg.sample_precision = 8;
        cfg.qp = 32;
        cfg.intra_period = 8;
        cfg.gop_size = 1;
        cfg.low_delay = true;
        cfg.num_hmvp_cand = 8;

        let mut enc = Avs3Encoder::new(&cfg).expect("create encoder");
        let mut out = Vec::new();

        for f in 0..2 {
            let mut pic = make_pattern_pic(128, 128, 8, f);
            pic.poi = f as i32;
            let stat = enc
                .encode(Some(&pic), &mut out)
                .expect("encode")
                .expect("packet");
            assert_eq!(stat.pic_type, if f == 0 { PicType::I } else { PicType::P });
            assert_eq!(stat.doi, f as i32);
            assert_eq!(stat.poi, f as i32);
            assert_eq!(&out[out.len() - 4..], &[0x00, 0x00, 0x01, 0x8F]);
            let rec = enc.pop_recon(false).expect("recon");
            assert_eq!(rec.poi, f as i32);
        }
    }

    #[test]
    fn test_m3_cudqp_tscpm_ist_sbt() {
        let mut base_cfg = Avs3Cfg::default();
        base_cfg.width = 128;
        base_cfg.height = 128;
        base_cfg.bit_depth = 8;
        base_cfg.sample_precision = 8;
        base_cfg.qp = 30;
        base_cfg.intra_period = 8;
        base_cfg.gop_size = 1;
        base_cfg.low_delay = true;
        base_cfg.num_hmvp_cand = 8;

        let run_2f = |cfg: &Avs3Cfg| -> (Vec<u8>, Vec<u8>) {
            let mut enc = Avs3Encoder::new(cfg).expect("create encoder");
            let mut pkts = Vec::new();
            let mut out = Vec::new();
            for f in 0..2 {
                let mut pic = make_pattern_pic(128, 128, 8, f * 3);
                pic.poi = f as i32;
                let _ = enc.encode(Some(&pic), &mut out).expect("encode").expect("pkt");
                pkts.push(out.clone());
                let _ = enc.pop_recon(false).expect("recon");
            }
            (pkts[0].clone(), pkts[1].clone())
        };

        let (base_i, base_p) = run_2f(&base_cfg);

        /* CUDQP emits non-trivial delta QP changing bitstream */
        let mut cfg_cudqp = base_cfg.clone();
        cfg_cudqp.cudqp_enable = true;
        let (cudqp_i, cudqp_p) = run_2f(&cfg_cudqp);
        assert_ne!(cudqp_i, base_i);
        assert_ne!(cudqp_p, base_p);

        /* TSCPM + IST + SBT + DBF + MD5 combined smoke (checks all parity debug_asserts & 0xB2) */
        let mut cfg_all = base_cfg.clone();
        cfg_all.dbf_enable = true;
        cfg_all.cudqp_enable = true;
        cfg_all.tscpm_enable = true;
        cfg_all.ist_enable = true;
        cfg_all.sbt_enable = true;
        cfg_all.emit_md5 = true;
        let (all_i, all_p) = run_2f(&cfg_all);
        assert_ne!(all_i, base_i);
        assert_ne!(all_p, base_p);
        assert!(all_i.windows(5).any(|w| w == [0x00, 0x00, 0x01, 0xB2, 0x10]));
        assert!(all_p.windows(5).any(|w| w == [0x00, 0x00, 0x01, 0xB2, 0x10]));
    }

    #[test]
    fn test_m4_mt_and_simd_bit_exact_determinism() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        let mut cfg = Avs3Cfg::default();
        cfg.width = 512;
        cfg.height = 256;
        cfg.bit_depth = 8;
        cfg.sample_precision = 8;
        cfg.qp = 32;
        cfg.intra_period = 8;
        cfg.gop_size = 1;
        cfg.low_delay = true;
        cfg.num_hmvp_cand = 8;
        apply_preset_to_cfg(&mut cfg, Preset::Veryfast, Tune::Default);
        cfg.lookahead = 0;
        cfg.intra_period = 8;
        cfg.patch_cols = 2;
        cfg.patch_rows = 2;
        cfg.cudqp_enable = true;
        cfg.bitrate_kbps = 600;

        let run_cfg = |threads: usize, simd: bool| -> (Vec<u8>, Vec<Pel>, usize) {
            set_simd_enabled(simd);
            let mut c = cfg.clone();
            c.threads = threads;
            let mut enc = Avs3Encoder::new(&c).expect("create encoder");
            assert_eq!(enc.sqh().num_patch_cols * enc.sqh().num_patch_rows, 4);
            let mut stream = Vec::new();
            let mut recon = Vec::new();
            let mut out = Vec::new();
            let mut patch_cb_cnt = 0usize;
            for f in 0..3 {
                let mut pic = make_pattern_pic(512, 256, 8, f * 5);
                pic.poi = f as i32;
                let _ = enc
                    .encode_with_patch_cb(Some(&pic), &mut out, |pidx, pbytes| {
                        assert_eq!(pidx, patch_cb_cnt % 4);
                        assert!(!pbytes.is_empty());
                        patch_cb_cnt += 1;
                    })
                    .expect("encode")
                    .expect("pkt");
                stream.extend_from_slice(&out);
                let rec = enc.pop_recon(false).expect("recon");
                for y in 0..rec.height {
                    recon.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                }
            }
            (stream, recon, patch_cb_cnt)
        };

        let (bs_st_simd, rec_st_simd, cb_st) = run_cfg(1, true);
        let (bs_mt_simd, rec_mt_simd, cb_mt) = run_cfg(4, true);
        let (bs_st_scal, rec_st_scal, _) = run_cfg(1, false);
        set_simd_enabled(true);

        assert_eq!(cb_st, 12);
        assert_eq!(cb_mt, 12);
        assert_eq!(bs_st_simd, bs_mt_simd, "MT vs ST bitstream mismatch");
        assert_eq!(rec_st_simd, rec_mt_simd, "MT vs ST recon mismatch");
        assert_eq!(bs_st_simd, bs_st_scal, "SIMD vs scalar bitstream mismatch");
        assert_eq!(rec_st_simd, rec_st_scal, "SIMD vs scalar recon mismatch");
    }

    #[test]
    fn test_m4_pir_repeat_headers_and_presets_smoke() {
        use crate::preset::{apply_preset_to_cfg, Tune};

        /* Repeat headers + PIR across 4 frames (256x128 = 2 LCU cols -> full refresh wave) */
        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 128;
        apply_preset_to_cfg(&mut cfg, Preset::ZlUltrafast, Tune::Zerolatency);
        cfg.intra_refresh = true;
        cfg.bitrate_kbps = 400;
        cfg.threads = 1;

        let mut enc = Avs3Encoder::new(&cfg).expect("create PIR enc");
        let mut out = Vec::new();
        for f in 0..4 {
            let mut pic = make_pattern_pic(256, 128, 8, f * 7);
            pic.poi = f as i32;
            let stat = enc.encode(Some(&pic), &mut out).expect("enc").expect("pkt");
            assert_eq!(stat.pic_type, if f == 0 { PicType::I } else { PicType::P });
            if f == 0 {
                assert_eq!(&out[0..4], &[0x00, 0x00, 0x01, 0xB0]);
            }
            let _ = enc.pop_recon(false).expect("recon");
        }

        /* Repeat headers on periodic I-frames */
        let mut cfg_rh = Avs3Cfg::default();
        cfg_rh.width = 128;
        cfg_rh.height = 128;
        apply_preset_to_cfg(&mut cfg_rh, Preset::Ultrafast, Tune::Default);
        cfg_rh.intra_period = 2;
        cfg_rh.repeat_headers = true;
        cfg_rh.threads = 1;
        let mut enc_rh = Avs3Encoder::new(&cfg_rh).expect("create RH enc");
        for f in 0..3 {
            let mut pic = make_pattern_pic(128, 128, 8, f);
            pic.poi = f as i32;
            let stat = enc_rh.encode(Some(&pic), &mut out).expect("enc").expect("pkt");
            if stat.pic_type == PicType::I {
                assert_eq!(&out[0..4], &[0x00, 0x00, 0x01, 0xB0]);
            }
            let _ = enc_rh.pop_recon(false).expect("recon");
        }

        /* Placebo 1-frame smoke */
        let mut cfg_pl = Avs3Cfg::default();
        cfg_pl.width = 64;
        cfg_pl.height = 64;
        apply_preset_to_cfg(&mut cfg_pl, Preset::Placebo, Tune::Default);
        cfg_pl.lookahead = 0;
        cfg_pl.intra_period = 1;
        cfg_pl.threads = 1;
        let mut enc_pl = Avs3Encoder::new(&cfg_pl).expect("create placebo enc");
        let pic = make_pattern_pic(64, 64, 8, 0);
        let stat = enc_pl.encode(Some(&pic), &mut out).expect("enc").expect("pkt");
        assert!(stat.has_pkt && !out.is_empty());
    }

    #[test]
    fn test_m5_ibc_amvr_umve_and_zl_scc_mt_determinism() {
        use crate::preset::{apply_preset_to_cfg, Tune};

        /* Repeating 16x16 UI-like tile pattern: ideal for IBC */
        let make_scc_pic = |w: usize, h: usize, shift_x: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(w, h, 128, 8, false);
            for y in 0..h {
                let row = pic.y_row_mut(y as isize);
                for x in 0..w {
                    let tx = (x + shift_x) & 15;
                    let ty = y & 15;
                    row[x] = if tx == 0 || ty == 0 {
                        220
                    } else if (tx >= 4 && tx <= 11) && (ty == 4 || ty == 11) {
                        30
                    } else {
                        180
                    };
                }
            }
            for y in 0..(h >> 1) {
                pic.u_row_mut(y as isize)[..(w >> 1)].fill(128);
                pic.v_row_mut(y as isize)[..(w >> 1)].fill(128);
            }
            pic
        };

        /* 1. Verify IBC activates and shrinks I-frame bitstream on repeating screen content */
        let mut cfg_no_ibc = Avs3Cfg::default();
        cfg_no_ibc.width = 128;
        cfg_no_ibc.height = 128;
        cfg_no_ibc.qp = 28;
        cfg_no_ibc.intra_period = 1;
        cfg_no_ibc.threads = 1;
        apply_preset_to_cfg(&mut cfg_no_ibc, Preset::Fast, Tune::Default);
        cfg_no_ibc.lookahead = 0;
        cfg_no_ibc.intra_period = 1;
        cfg_no_ibc.ibc_enable = false;

        let mut cfg_ibc = cfg_no_ibc.clone();
        cfg_ibc.ibc_enable = true;
        cfg_ibc.num_intra_hmvp_cand = 12;

        let pic_scc = make_scc_pic(128, 128, 0);
        let mut out_no_ibc = Vec::new();
        let mut out_ibc = Vec::new();
        Avs3Encoder::new(&cfg_no_ibc)
            .unwrap()
            .encode(Some(&pic_scc), &mut out_no_ibc)
            .unwrap();
        Avs3Encoder::new(&cfg_ibc)
            .unwrap()
            .encode(Some(&pic_scc), &mut out_ibc)
            .unwrap();
        assert_ne!(out_ibc, out_no_ibc);
        assert!(
            out_ibc.len() < out_no_ibc.len(),
            "IBC should reduce SCC I-frame bits: ibc={} vs no_ibc={}",
            out_ibc.len(),
            out_no_ibc.len()
        );

        /* 2. Verify zl-scc (IBC + AMVR + Enhanced UMVE step_set=1) MT vs ST 0-byte determinism */
        let run_scc = |threads: usize| -> (Vec<u8>, Vec<Pel>) {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 512;
            cfg.height = 256;
            apply_preset_to_cfg(&mut cfg, Preset::Fast, Tune::ZerolatencyScc);
            cfg.patch_cols = 2;
            cfg.patch_rows = 2;
            cfg.threads = threads;
            let mut enc = Avs3Encoder::new(&cfg).expect("create zl-scc enc");
            let mut bs = Vec::new();
            let mut rec_y = Vec::new();
            let mut out = Vec::new();
            for f in 0..2 {
                let mut p = make_scc_pic(512, 256, f * 4);
                p.poi = f as i32;
                let _ = enc.encode(Some(&p), &mut out).unwrap().unwrap();
                bs.extend_from_slice(&out);
                let rec = enc.pop_recon(false).unwrap();
                for y in 0..rec.height {
                    rec_y.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                }
            }
            (bs, rec_y)
        };
        let (bs1, rec1) = run_scc(1);
        let (bs4, rec4) = run_scc(4);
        assert_eq!(bs1, bs4, "zl-scc MT vs ST bitstream mismatch");
        assert_eq!(rec1, rec4, "zl-scc MT vs ST recon mismatch");
    }

    #[test]
    fn test_m6_single_pass_bbv_and_crf_cutree_determinism() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        let make_frame = |w: usize, h: usize, t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(w, h, 128, 8, false);
            for y in 0..h {
                let row = pic.y_row_mut(y as isize);
                for x in 0..w {
                    row[x] = (((x + t * 5) * 3 + (y + t * 3) * 5) & 255) as Pel;
                }
            }
            for y in 0..(h >> 1) {
                pic.u_row_mut(y as isize)[..(w >> 1)].fill((110 + (t * 3)) as Pel);
                pic.v_row_mut(y as isize)[..(w >> 1)].fill((140 - (t * 2)) as Pel);
            }
            pic.poi = t as i32;
            pic
        };

        /* 1. Single-pass zl-ultrafast + CBR + exact bbv_delay + PIR: MT vs ST & SIMD 0B exact */
        let run_uf = |threads: usize, simd: bool| -> (Vec<u8>, Vec<Pel>) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 320;
            cfg.height = 192;
            apply_preset_to_cfg(&mut cfg, Preset::ZlUltrafast, Tune::Zerolatency);
            cfg.intra_period = 6;
            cfg.gop_size = 1;
            cfg.bitrate_kbps = 400;
            cfg.vbv_bufsize_kbits = 200;
            cfg.bbv_delay_enable = true;
            cfg.intra_refresh = true;
            cfg.patch_cols = 2;
            cfg.patch_rows = 2;
            cfg.threads = threads;
            let mut enc = Avs3Encoder::new(&cfg).expect("create zl-uf enc");
            let mut bs = Vec::new();
            let mut rec_y = Vec::new();
            let mut out = Vec::new();
            for t in 0..4 {
                let p = make_frame(320, 192, t);
                let st = enc.encode(Some(&p), &mut out).unwrap().unwrap();
                assert!(st.pkt_bytes > 0);
                bs.extend_from_slice(&out);
                let rec = enc.pop_recon(false).unwrap();
                for y in 0..rec.height {
                    rec_y.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                }
            }
            set_simd_enabled(true);
            (bs, rec_y)
        };
        let (uf_bs1, uf_rec1) = run_uf(1, true);
        let (uf_bs4, uf_rec4) = run_uf(4, true);
        let (uf_bs0, uf_rec0) = run_uf(1, false);
        assert_eq!(uf_bs1, uf_bs4, "zl-ultrafast MT vs ST bitstream mismatch");
        assert_eq!(uf_rec1, uf_rec4, "zl-ultrafast MT vs ST recon mismatch");
        assert_eq!(uf_bs1, uf_bs0, "zl-ultrafast SIMD vs scalar bitstream mismatch");
        assert_eq!(uf_rec1, uf_rec0, "zl-ultrafast SIMD vs scalar recon mismatch");

        /* 2. Lookahead CRF + Cutree (RA-B GOP-4, 6 frames flushed cleanly) + MT 0B exact */
        let run_crf = |threads: usize| -> (usize, Vec<u8>, Vec<Pel>) {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 128;
            apply_preset_to_cfg(&mut cfg, Preset::Fast, Tune::Default);
            cfg.intra_period = 8;
            cfg.gop_size = 4;
            cfg.low_delay = false;
            cfg.crf = Some(26.0);
            cfg.cutree = true;
            cfg.lookahead = 4;
            cfg.cudqp_enable = true;
            cfg.patch_cols = 2;
            cfg.patch_rows = 1;
            cfg.threads = threads;
            let mut enc = Avs3Encoder::new(&cfg).expect("create crf+cutree enc");
            let mut bs = Vec::new();
            let mut rec_y = Vec::new();
            let mut out = Vec::new();
            let mut coded = 0usize;
            for t in 0..6 {
                let p = make_frame(256, 128, t);
                if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                    if st.has_pkt {
                        coded += 1;
                        bs.extend_from_slice(&out);
                    }
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_y.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                }
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => {
                        coded += 1;
                        bs.extend_from_slice(&out);
                    }
                    _ => break,
                }
            }
            while let Some(rec) = enc.pop_recon(true) {
                for y in 0..rec.height {
                    rec_y.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                }
            }
            (coded, bs, rec_y)
        };
        let (n1, c_bs1, c_rec1) = run_crf(1);
        let (n2, c_bs2, c_rec2) = run_crf(2);
        assert_eq!(n1, 6, "all 6 lookahead+RA-B frames must flush cleanly");
        assert_eq!(n1, n2);
        assert_eq!(c_bs1, c_bs2, "CRF+Cutree MT vs ST bitstream mismatch");
        assert_eq!(c_rec1, c_rec2, "CRF+Cutree MT vs ST recon mismatch");
    }

    #[test]
    fn test_m6_lookahead_flush_exact_frame_counts() {
        use crate::preset::{apply_preset_to_cfg, Tune};

        let make_small = |t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(64, 64, 64, 8, false);
            for y in 0..64 {
                let row = pic.y_row_mut(y as isize);
                for x in 0..64 {
                    row[x] = (((x + t * 3) * 4 + (y + t * 2) * 3) & 255) as Pel;
                }
            }
            for y in 0..32 {
                pic.u_row_mut(y as isize)[..32].fill(128);
                pic.v_row_mut(y as isize)[..32].fill(128);
            }
            pic.poi = t as i32;
            pic
        };

        let cases: &[(i32, bool, usize, &[usize])] = &[
            (1, true, 0, &[1, 2, 4, 5, 6, 9, 10]),
            (4, false, 0, &[1, 2, 4, 5, 6, 9, 10]),
            (8, false, 0, &[1, 2, 4, 5, 6, 9, 10]),
            (16, false, 0, &[1, 5, 16, 17, 25, 33]),
            (16, false, 8, &[1, 5, 16, 17, 25, 33]),
        ];

        for &(gop_size, low_delay, max_dpb, frame_counts) in cases {
            for &n_frames in frame_counts {
                let mut cfg = Avs3Cfg::default();
                cfg.width = 64;
                cfg.height = 64;
                cfg.lcu_size = 64;
                apply_preset_to_cfg(&mut cfg, Preset::Ultrafast, Tune::Default);
                cfg.intra_period = 64;
                cfg.gop_size = gop_size;
                cfg.low_delay = low_delay;
                cfg.max_dpb_size = max_dpb;
                cfg.crf = Some(28.0);
                cfg.cutree = true;
                cfg.lookahead = 8;
                cfg.cudqp_enable = true;
                cfg.threads = 1;

                let mut enc = Avs3Encoder::new(&cfg).expect("create lookahead flush enc");
                if gop_size == 16 && !low_delay {
                    if max_dpb == 8 {
                        assert_eq!(enc.sqh().output_reorder_delay, 4);
                    } else {
                        assert_eq!(enc.sqh().output_reorder_delay, 8);
                    }
                }
                let mut out = Vec::new();
                let mut coded = 0usize;
                let mut recon_pois = Vec::new();

                for t in 0..n_frames {
                    let p = make_small(t);
                    if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                        if st.has_pkt {
                            coded += 1;
                        }
                    }
                    while let Some(rec) = enc.pop_recon(false) {
                        recon_pois.push(rec.poi);
                    }
                }
                loop {
                    match enc.encode(None, &mut out).unwrap() {
                        Some(st) if st.has_pkt => coded += 1,
                        _ => break,
                    }
                    while let Some(rec) = enc.pop_recon(false) {
                        recon_pois.push(rec.poi);
                    }
                }
                while let Some(rec) = enc.pop_recon(true) {
                    recon_pois.push(rec.poi);
                }

                assert_eq!(
                    coded, n_frames,
                    "encoded frame count mismatch for gop={gop_size} dpb={max_dpb} low_delay={low_delay} N={n_frames}"
                );
                let expected_pois: Vec<i32> = (0..n_frames as i32).collect();
                assert_eq!(
                    recon_pois, expected_pois,
                    "recon POI sequence mismatch for gop={gop_size} dpb={max_dpb} low_delay={low_delay} N={n_frames}"
                );
            }
        }
    }

    #[test]
    fn test_m7_rdoq_and_smvd_determinism() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        let make_b_frame = |t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(256, 128, 128, 8, false);
            for y in 0..128 {
                let row = pic.y_row_mut(y as isize);
                for x in 0..256 {
                    let sx = (x + t * 4) as i32;
                    let sy = (y + t * 2) as i32;
                    row[x] = ((sx * 3 + sy * 5 + ((sx ^ sy) >> 2)) & 255) as Pel;
                }
            }
            for y in 0..64 {
                let u = pic.u_row_mut(y as isize);
                for x in 0..128 {
                    u[x] = (100 + ((x + y + t * 2) & 63)) as Pel;
                }
                let v = pic.v_row_mut(y as isize);
                for x in 0..128 {
                    v[x] = (150 - ((x + y + t) & 63)) as Pel;
                }
            }
            pic.poi = t as i32;
            pic
        };

        let run_w1 = |threads: usize, simd: bool| -> (Vec<u8>, Vec<Pel>) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 128;
            apply_preset_to_cfg(&mut cfg, Preset::Fast, Tune::Default);
            cfg.qp = 28;
            cfg.intra_period = 16;
            cfg.gop_size = 4;
            cfg.low_delay = false;
            cfg.rdoq_enable = true;
            cfg.smvd_enable = true;
            cfg.amvr_enable = true;
            cfg.patch_cols = 2;
            cfg.patch_rows = 1;
            cfg.threads = threads;

            let mut enc = Avs3Encoder::new(&cfg).expect("create w1 enc");
            let mut bs = Vec::new();
            let mut rec_y = Vec::new();
            let mut out = Vec::new();
            for t in 0..5 {
                let p = make_b_frame(t);
                if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                    if st.has_pkt {
                        bs.extend_from_slice(&out);
                    }
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_y.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                }
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => bs.extend_from_slice(&out),
                    _ => break,
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_y.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                }
            }
            while let Some(rec) = enc.pop_recon(true) {
                for y in 0..rec.height {
                    rec_y.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                }
            }
            set_simd_enabled(true);
            (bs, rec_y)
        };

        let (bs_s1, rec_s1) = run_w1(1, true);
        let (bs_s0, rec_s0) = run_w1(1, false);
        let (bs_t2, rec_t2) = run_w1(2, true);
        assert!(!bs_s1.is_empty());
        assert_eq!(bs_s1, bs_s0, "Wave 1 RDOQ+SMVD SIMD vs scalar bitstream mismatch");
        assert_eq!(rec_s1, rec_s0, "Wave 1 RDOQ+SMVD SIMD vs scalar recon mismatch");
        assert_eq!(bs_s1, bs_t2, "Wave 1 RDOQ+SMVD MT vs ST bitstream mismatch");
        assert_eq!(rec_s1, rec_t2, "Wave 1 RDOQ+SMVD MT vs ST recon mismatch");
    }

    #[test]
    fn test_m7_wave2_esao_alf_ealf_two_stage_determinism() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        let make_frame = |t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(256, 128, 128, 8, false);
            for y in 0..128 {
                let row = pic.y_row_mut(y as isize);
                for x in 0..256 {
                    let sx = (x + t * 5) as i32;
                    let sy = (y + t * 3) as i32;
                    row[x] = ((sx * 3 + sy * 5 + ((sx ^ sy) >> 2)) & 255) as Pel;
                }
            }
            for y in 0..64 {
                let u = pic.u_row_mut(y as isize);
                for x in 0..128 {
                    u[x] = (100 + ((x + y + t * 2) & 63)) as Pel;
                }
                let v = pic.v_row_mut(y as isize);
                for x in 0..128 {
                    v[x] = (150 - ((x + y + t) & 63)) as Pel;
                }
            }
            pic.poi = t as i32;
            pic
        };

        let run_w2 = |threads: usize, simd: bool, esao: bool, alf: bool, ealf: bool| -> (Vec<u8>, Vec<Pel>) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 128;
            apply_preset_to_cfg(&mut cfg, Preset::Fast, Tune::Default);
            cfg.qp = 28;
            cfg.intra_period = 16;
            cfg.gop_size = 4;
            cfg.low_delay = false;
            cfg.esao_enable = esao;
            cfg.alf_enable = alf;
            cfg.ealf_enable = ealf;
            cfg.rdoq_enable = true;
            cfg.smvd_enable = true;
            cfg.emit_md5 = true;
            cfg.patch_cols = 2;
            cfg.patch_rows = 1;
            cfg.threads = threads;

            let mut enc = Avs3Encoder::new(&cfg).expect("create w2 enc");
            let mut bs = Vec::new();
            let mut rec_y = Vec::new();
            let mut out = Vec::new();
            for t in 0..5 {
                let p = make_frame(t);
                if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                    if st.has_pkt {
                        bs.extend_from_slice(&out);
                    }
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_y.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                }
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => bs.extend_from_slice(&out),
                    _ => break,
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_y.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                }
            }
            while let Some(rec) = enc.pop_recon(true) {
                for y in 0..rec.height {
                    rec_y.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                }
            }
            set_simd_enabled(true);
            (bs, rec_y)
        };

        let (bs_none, rec_none) = run_w2(1, true, false, false, false);
        let (bs_t1, rec_t1) = run_w2(1, true, true, true, true);
        let (bs_t2, rec_t2) = run_w2(2, true, true, true, true);
        let (bs_s0, rec_s0) = run_w2(1, false, true, true, true);
        assert_ne!(bs_none, bs_t1, "ESAO+EALF must activate and modify bitstream");
        assert_ne!(rec_none, rec_t1, "ESAO+EALF must modify reconstructed samples");
        assert_eq!(bs_t1, bs_t2, "Wave 2 ESAO+EALF MT vs ST bitstream mismatch");
        assert_eq!(rec_t1, rec_t2, "Wave 2 ESAO+EALF MT vs ST recon mismatch");
        assert_eq!(bs_t1, bs_s0, "Wave 2 ESAO+EALF SIMD vs scalar bitstream mismatch");
        assert_eq!(rec_t1, rec_s0, "Wave 2 ESAO+EALF SIMD vs scalar recon mismatch");
    }

    #[test]
    fn test_m7_wave3_awp_affine_determinism() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        /* Synthetic rotating/zooming + diagonal split scene to trigger both AWP and Affine */
        let make_frame = |t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(256, 128, 128, 8, false);
            let angle = (t as f64) * 0.04;
            let cos_a = angle.cos();
            let sin_a = angle.sin();
            let scale = 1.0 + (t as f64) * 0.015;
            for y in 0..128 {
                let row = pic.y_row_mut(y as isize);
                for x in 0..256 {
                    let v = if x + y < 180 + t * 4 {
                        /* Region 1: mild rotation + zoom (favors Affine) */
                        let dx = (x as f64 - 64.0) * scale;
                        let dy = (y as f64 - 64.0) * scale;
                        let rx = (dx * cos_a - dy * sin_a) as i32;
                        let ry = (dx * sin_a + dy * cos_a) as i32;
                        ((rx * 3 + ry * 5 + ((rx ^ ry) & 31)) & 255) as Pel
                    } else {
                        /* Region 2: contrasting diagonal translation (favors AWP across boundary) */
                        let sx = (x as i32) - (t as i32) * 3;
                        let sy = (y as i32) + (t as i32) * 2;
                        (((sx * 7 - sy * 4) + 128) & 255) as Pel
                    };
                    row[x] = v;
                }
            }
            for y in 0..64 {
                let u = pic.u_row_mut(y as isize);
                for x in 0..128 {
                    u[x] = (100 + ((x + y + t * 2) & 63)) as Pel;
                }
                let v = pic.v_row_mut(y as isize);
                for x in 0..128 {
                    v[x] = (150 - ((x + y + t) & 63)) as Pel;
                }
            }
            pic.poi = t as i32;
            pic
        };

        let run_w3 = |threads: usize, simd: bool, awp: bool, affine: bool| -> (Vec<u8>, Vec<Pel>) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 128;
            apply_preset_to_cfg(&mut cfg, Preset::Medium, Tune::Default);
            cfg.qp = 28;
            cfg.intra_period = 16;
            cfg.gop_size = 4;
            cfg.low_delay = false;
            cfg.awp_enable = awp;
            cfg.affine_enable = affine;
            cfg.amvr_enable = true;
            cfg.umve_enable = true;
            cfg.rdoq_enable = true;
            cfg.smvd_enable = true;
            cfg.emit_md5 = true;
            cfg.patch_cols = 2;
            cfg.patch_rows = 1;
            cfg.threads = threads;

            let mut enc = Avs3Encoder::new(&cfg).expect("create w3 enc");
            let mut bs = Vec::new();
            let mut rec_y = Vec::new();
            let mut out = Vec::new();
            for t in 0..5 {
                let p = make_frame(t);
                if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                    if st.has_pkt {
                        bs.extend_from_slice(&out);
                    }
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_y.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                }
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => bs.extend_from_slice(&out),
                    _ => break,
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_y.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                }
            }
            while let Some(rec) = enc.pop_recon(true) {
                for y in 0..rec.height {
                    rec_y.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                }
            }
            set_simd_enabled(true);
            (bs, rec_y)
        };

        let (bs_base, _) = run_w3(1, true, false, false);
        let (bs_t1, rec_t1) = run_w3(1, true, true, true);
        let (bs_t2, rec_t2) = run_w3(2, true, true, true);
        let (bs_s0, rec_s0) = run_w3(1, false, true, true);
        assert_ne!(bs_base, bs_t1, "AWP+Affine must modify bitstream");
        assert_eq!(bs_t1, bs_t2, "Wave 3 AWP+Affine MT vs ST bitstream mismatch");
        assert_eq!(rec_t1, rec_t2, "Wave 3 AWP+Affine MT vs ST recon mismatch");
        assert_eq!(bs_t1, bs_s0, "Wave 3 AWP+Affine SIMD vs scalar bitstream mismatch");
        assert_eq!(rec_t1, rec_s0, "Wave 3 AWP+Affine SIMD vs scalar recon mismatch");
    }

    #[test]
    fn test_m8_wave1_ccsao_bgc_determinism() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        /* Brightness-ramping textured scene with luma-correlated chroma to exercise BGC & CCSAO */
        let make_frame = |t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(256, 128, 128, 8, false);
            let fade = (t as i32) * 14;
            for y in 0..128 {
                let row = pic.y_row_mut(y as isize);
                for x in 0..256 {
                    let sx = (x + t * 3) as i32;
                    let sy = (y + t * 2) as i32;
                    let base = 40 + ((sx * 3 + sy * 5 + ((sx ^ sy) & 31)) & 127);
                    row[x] = (base + fade).clamp(0, 255) as Pel;
                }
            }
            for y in 0..64 {
                let mut luma_row = [0i32; 128];
                {
                    let yr = pic.y_row((y * 2) as isize);
                    for x in 0..128 {
                        luma_row[x] = yr[x * 2] as i32;
                    }
                }
                {
                    let u = pic.u_row_mut(y as isize);
                    for x in 0..128 {
                        u[x] = (96 + ((luma_row[x] - 128) >> 2) + ((x as i32 + y as i32) & 15))
                            .clamp(0, 255) as Pel;
                    }
                }
                {
                    let v = pic.v_row_mut(y as isize);
                    for x in 0..128 {
                        v[x] = (160 - ((luma_row[x] - 128) >> 2) - ((x as i32) & 15))
                            .clamp(0, 255) as Pel;
                    }
                }
            }
            pic.poi = t as i32;
            pic
        };

        let run_w1 =
            |threads: usize, simd: bool, ccsao: bool, bgc: bool| -> (Vec<u8>, Vec<Pel>) {
                set_simd_enabled(simd);
                let mut cfg = Avs3Cfg::default();
                cfg.width = 256;
                cfg.height = 128;
                apply_preset_to_cfg(&mut cfg, Preset::Medium, Tune::Default);
                cfg.qp = 28;
                cfg.intra_period = 16;
                cfg.gop_size = 4;
                cfg.low_delay = false;
                cfg.ccsao_enable = ccsao;
                cfg.bgc_enable = bgc;
                cfg.esao_enable = true;
                cfg.alf_enable = true;
                cfg.ealf_enable = true;
                cfg.amvr_enable = true;
                cfg.umve_enable = true;
                cfg.rdoq_enable = true;
                cfg.smvd_enable = true;
                cfg.awp_enable = true;
                cfg.affine_enable = true;
                cfg.emit_md5 = true;
                cfg.patch_cols = 2;
                cfg.patch_rows = 1;
                cfg.threads = threads;

                let mut enc = Avs3Encoder::new(&cfg).expect("create m8w1 enc");
                let mut bs = Vec::new();
                let mut rec_all = Vec::new();
                let mut out = Vec::new();
                for t in 0..5 {
                    let p = make_frame(t);
                    if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                        if st.has_pkt {
                            bs.extend_from_slice(&out);
                        }
                    }
                    while let Some(rec) = enc.pop_recon(false) {
                        for y in 0..rec.height {
                            rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                        }
                        for y in 0..(rec.height >> 1) {
                            rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                            rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                        }
                    }
                }
                loop {
                    match enc.encode(None, &mut out).unwrap() {
                        Some(st) if st.has_pkt => bs.extend_from_slice(&out),
                        _ => break,
                    }
                    while let Some(rec) = enc.pop_recon(false) {
                        for y in 0..rec.height {
                            rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                        }
                        for y in 0..(rec.height >> 1) {
                            rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                            rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                        }
                    }
                }
                while let Some(rec) = enc.pop_recon(true) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                    for y in 0..(rec.height >> 1) {
                        rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                        rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                    }
                }
                set_simd_enabled(true);
                (bs, rec_all)
            };

        let (bs_base, rec_base) = run_w1(1, true, false, false);
        let (bs_t1, rec_t1) = run_w1(1, true, true, true);
        let (bs_t2, rec_t2) = run_w1(2, true, true, true);
        let (bs_s0, rec_s0) = run_w1(1, false, true, true);
        assert_ne!(bs_base, bs_t1, "CCSAO+BGC must activate and modify bitstream");
        assert_ne!(rec_base, rec_t1, "CCSAO+BGC must modify reconstructed samples");
        assert_eq!(bs_t1, bs_t2, "M8 Wave 1 CCSAO+BGC MT vs ST bitstream mismatch");
        assert_eq!(rec_t1, rec_t2, "M8 Wave 1 CCSAO+BGC MT vs ST recon mismatch");
        assert_eq!(bs_t1, bs_s0, "M8 Wave 1 CCSAO+BGC SIMD vs scalar bitstream mismatch");
        assert_eq!(rec_t1, rec_s0, "M8 Wave 1 CCSAO+BGC SIMD vs scalar recon mismatch");
    }

    #[test]
    fn test_m8_wave2_bio_dmvr_obmc_determinism() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        /* Smoothly moving textured scene with local acceleration & brightness drift
         * to trigger DMVR, BIO, OBMC, and BGC simultaneously across B-frames. */
        let make_frame = |t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(256, 128, 128, 8, false);
            let fade = (t as i32) * 10;
            for y in 0..128 {
                let row = pic.y_row_mut(y as isize);
                for x in 0..256 {
                    let dx = if x < 128 { t * 2 } else { t * 3 + (t * t) / 2 };
                    let dy = if y < 64 { t } else { t * 2 };
                    let sx = (x + dx) as i32;
                    let sy = (y + dy) as i32;
                    let base = 48 + ((sx * 3 + sy * 5 + ((sx ^ sy) & 31)) & 127);
                    row[x] = (base + fade).clamp(0, 255) as Pel;
                }
            }
            for y in 0..64 {
                let u = pic.u_row_mut(y as isize);
                for x in 0..128 {
                    u[x] = (104 + ((x + y + t * 2) & 47)) as Pel;
                }
                let v = pic.v_row_mut(y as isize);
                for x in 0..128 {
                    v[x] = (152 - ((x + y + t) & 47)) as Pel;
                }
            }
            pic.poi = t as i32;
            pic
        };

        let run_w2 = |threads: usize, simd: bool, bio: bool, dmvr: bool, obmc: bool| -> (Vec<u8>, Vec<Pel>) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 128;
            apply_preset_to_cfg(&mut cfg, Preset::Fast, Tune::Default);
            cfg.qp = 28;
            cfg.intra_period = 16;
            cfg.gop_size = 4;
            cfg.low_delay = false;
            cfg.bio_enable = bio;
            cfg.dmvr_enable = dmvr;
            cfg.obmc_enable = obmc;
            cfg.bgc_enable = true;
            cfg.amvr_enable = true;
            cfg.umve_enable = true;
            cfg.smvd_enable = true;
            cfg.emit_md5 = true;
            cfg.patch_cols = 2;
            cfg.patch_rows = 1;
            cfg.threads = threads;

            let mut enc = Avs3Encoder::new(&cfg).expect("create m8w2 enc");
            let mut bs = Vec::new();
            let mut rec_all = Vec::new();
            let mut out = Vec::new();
            for t in 0..5 {
                let p = make_frame(t);
                if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                    if st.has_pkt {
                        bs.extend_from_slice(&out);
                    }
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                    for y in 0..(rec.height >> 1) {
                        rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                        rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                    }
                }
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => bs.extend_from_slice(&out),
                    _ => break,
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                    for y in 0..(rec.height >> 1) {
                        rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                        rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                    }
                }
            }
            while let Some(rec) = enc.pop_recon(true) {
                for y in 0..rec.height {
                    rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                }
                for y in 0..(rec.height >> 1) {
                    rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                    rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                }
            }
            set_simd_enabled(true);
            (bs, rec_all)
        };

        let (bs_base, rec_base) = run_w2(1, true, false, false, false);
        let (bs_t1, rec_t1) = run_w2(1, true, true, true, true);
        let (bs_t2, rec_t2) = run_w2(2, true, true, true, true);
        let (bs_s0, rec_s0) = run_w2(1, false, true, true, true);
        assert_ne!(bs_base, bs_t1, "BIO+DMVR+OBMC must activate and modify bitstream");
        assert_ne!(rec_base, rec_t1, "BIO+DMVR+OBMC must modify reconstructed samples");
        assert_eq!(bs_t1, bs_t2, "M8 Wave 2 BIO+DMVR+OBMC MT vs ST bitstream mismatch");
        assert_eq!(rec_t1, rec_t2, "M8 Wave 2 BIO+DMVR+OBMC MT vs ST recon mismatch");
        assert_eq!(bs_t1, bs_s0, "M8 Wave 2 BIO+DMVR+OBMC SIMD vs scalar bitstream mismatch");
        assert_eq!(rec_t1, rec_s0, "M8 Wave 2 BIO+DMVR+OBMC SIMD vs scalar recon mismatch");
    }

    #[test]
    fn test_m8_wave3_isc_scc_determinism() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        /* Synthetic screen content with sharp repeating glyphs, UI bars, and horizontal copies
         * at varying offsets so ISC Ordinary String and IBC both activate heavily across patches. */
        let make_scc_frame = |t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(256, 128, 128, 8, false);
            for y in 0..128 {
                let row = pic.y_row_mut(y as isize);
                for x in 0..256 {
                    let gx = (x + t * 5) % 24;
                    let gy = (y + t * 2) % 16;
                    /* Sharp dark glyph strokes on clean light desktop background + UI color strip */
                    let val = if y < 16 {
                        if (x & 7) < 4 { 32 } else { 224 }
                    } else if (gx == 3 || gx == 11 || (gy == 4 && gx >= 3 && gx <= 11)
                        || (gy == 10 && gx >= 3 && gx <= 11))
                        && gy >= 2
                        && gy <= 13
                    {
                        24
                    } else if gx == 17 && (gy >= 3 && gy <= 12) {
                        180
                    } else {
                        240
                    };
                    row[x] = val as Pel;
                }
            }
            for y in 0..64 {
                {
                    let u = pic.u_row_mut(y as isize);
                    for x in 0..128 {
                        let bar = ((x + t * 3) / 16) & 1;
                        u[x] = if y < 8 { 160 } else if bar == 0 { 128 } else { 112 };
                    }
                }
                {
                    let v = pic.v_row_mut(y as isize);
                    for x in 0..128 {
                        let bar = ((x + t * 3) / 16) & 1;
                        v[x] = if y < 8 { 96 } else if bar == 0 { 128 } else { 144 };
                    }
                }
            }
            pic.poi = t as i32;
            pic
        };

        let run_isc = |threads: usize, simd: bool, isc: bool, ibc: bool, lf: bool, preset: Preset, tune: Tune| -> (Vec<u8>, Vec<Pel>) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 128;
            apply_preset_to_cfg(&mut cfg, preset, tune);
            cfg.qp = 26;
            cfg.intra_period = 16;
            cfg.gop_size = 1;
            cfg.low_delay = true;
            cfg.ibc_enable = ibc;
            cfg.isc_enable = isc;
            cfg.esao_enable = lf;
            cfg.ccsao_enable = lf;
            cfg.ealf_enable = lf;
            cfg.emit_md5 = true;
            cfg.patch_cols = 2;
            cfg.patch_rows = 1;
            cfg.threads = threads;

            let mut enc = Avs3Encoder::new(&cfg).expect("create m8w3 isc enc");
            let mut bs = Vec::new();
            let mut rec_all = Vec::new();
            let mut out = Vec::new();
            for t in 0..2 {
                let p = make_scc_frame(t);
                if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                    if st.has_pkt {
                        bs.extend_from_slice(&out);
                    }
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                    for y in 0..(rec.height >> 1) {
                        rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                        rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                    }
                }
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => bs.extend_from_slice(&out),
                    _ => break,
                }
            }
            while let Some(rec) = enc.pop_recon(true) {
                for y in 0..rec.height {
                    rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                }
                for y in 0..(rec.height >> 1) {
                    rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                    rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                }
            }
            set_simd_enabled(true);
            (bs, rec_all)
        };

        /* 1. RDO path with ISC + IBC + two-stage ESAO/CCSAO/EALF */
        let (bs_no_isc, rec_no_isc) = run_isc(1, true, false, false, false, Preset::Fast, Tune::Default);
        let (bs_isc_only, rec_isc_only) = run_isc(1, true, true, false, false, Preset::Fast, Tune::Default);
        assert_ne!(bs_no_isc, bs_isc_only, "ISC must activate on synthetic screen content");
        assert_ne!(rec_no_isc, rec_isc_only, "ISC must modify reconstructed pixels");
        assert!(
            bs_isc_only.len() < bs_no_isc.len(),
            "ISC should compress repeating screen content better: isc={} vs base={}",
            bs_isc_only.len(),
            bs_no_isc.len()
        );

        let (bs_t1, rec_t1) = run_isc(1, true, true, true, true, Preset::Fast, Tune::Scc);
        let (bs_t2, rec_t2) = run_isc(2, true, true, true, true, Preset::Fast, Tune::Scc);
        let (bs_s0, rec_s0) = run_isc(1, false, true, true, true, Preset::Fast, Tune::Scc);
        assert_eq!(bs_t1, bs_t2, "M8 Wave 3 ISC+IBC+LF MT vs ST bitstream mismatch");
        assert_eq!(rec_t1, rec_t2, "M8 Wave 3 ISC+IBC+LF MT vs ST recon mismatch");
        assert_eq!(bs_t1, bs_s0, "M8 Wave 3 ISC+IBC+LF SIMD vs scalar bitstream mismatch");
        assert_eq!(rec_t1, rec_s0, "M8 Wave 3 ISC+IBC+LF SIMD vs scalar recon mismatch");

        /* 2. Single-pass path (--preset zl-ultrafast --tune zl-scc) MT & SIMD determinism */
        let (bs_sp1, rec_sp1) = run_isc(1, true, true, true, false, Preset::ZlUltrafast, Tune::ZerolatencyScc);
        let (bs_sp2, rec_sp2) = run_isc(2, true, true, true, false, Preset::ZlUltrafast, Tune::ZerolatencyScc);
        assert_eq!(bs_sp1, bs_sp2, "M8 Wave 3 single-pass ISC MT vs ST bitstream mismatch");
        assert_eq!(rec_sp1, rec_sp2, "M8 Wave 3 single-pass ISC MT vs ST recon mismatch");
    }

    #[test]
    fn test_p0_bit_exact_tscpm_sbt_and_stage3_cabac_replay() {
        use crate::preset::{apply_preset_to_cfg, Tune};

        let make_tex_pic = |w: usize, h: usize, t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(w, h, 128, 8, false);
            for y in 0..h {
                let row = pic.y_row_mut(y as isize);
                for x in 0..w {
                    let sx = (x + t * 3) as i32;
                    let sy = (y + t * 2) as i32;
                    row[x] = ((36 + ((sx * 5 + sy * 7 + ((sx ^ sy) & 31)) & 159) + (t as i32) * 8)
                        .clamp(0, 255)) as Pel;
                }
            }
            for y in 0..(h >> 1) {
                {
                    let u = pic.u_row_mut(y as isize);
                    for x in 0..(w >> 1) {
                        u[x] = ((90 + ((x * 3 + y * 5 + t * 4) & 63)) as i32).clamp(0, 255) as Pel;
                    }
                }
                {
                    let v = pic.v_row_mut(y as isize);
                    for x in 0..(w >> 1) {
                        v[x] = ((166 - ((x * 5 + y * 3 + t * 3) & 63)) as i32).clamp(0, 255) as Pel;
                    }
                }
            }
            pic.poi = t as i32;
            pic_pad_border(&mut pic);
            pic
        };

        /* 1. P0-2: PrecomputedIntraLuma (TSCPM + RDOQ + IST + CUDQP) == fresh encode_and_commit_cu */
        {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 128;
            cfg.height = 128;
            apply_preset_to_cfg(&mut cfg, Preset::Medium, Tune::Default);
            cfg.qp = 26;
            cfg.tscpm_enable = true;
            cfg.ist_enable = true;
            cfg.cudqp_enable = true;
            cfg.rdoq_enable = true;
            let sqh = sqh_init(&cfg).unwrap();
            let dpb = dpb_init(sqh.max_dpb_size);
            let ph = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, cfg.qp);
            let pht = patch_hdr_init(&sqh, &ph, 0);
            let orig = make_tex_pic(128, 128, 0);
            let params = PresetParams::from_preset(cfg.preset, cfg.tune);
            let lambda_sse = calc_lambda_sse(ph.picture_qp as i32, PicType::I);
            let fw = FrameWork {
                sqh: &sqh,
                dpb: &dpb,
                ph: &ph,
                pht: &pht,
                orig_pic: &orig,
                patch_id: 0,
                lambda_sse,
                lambda_sad: lambda_sse.sqrt(),
                params,
                rdoq_enable: true,
                rdoq_mode: RdoqMode::Full,
                is_placebo: false,
                pir_force_intra: false,
                pir_max_ref_x: None,
                rc_lcu_qp_off: 0,
                cutree_qp_map: None,
                cutree_bw: 0,
                vaq_qp_map: None,
                vaq_bw: 0,
                orig_ac_prefix: None,
                orig_ac_pw: 0,
                psy_rd_scale: 0.0,
                psy_rdoq: 0.0,
                chroma_wt_cb: 1.0,
                chroma_wt_cr: 1.0,
                lcu_x0: 0,
                lcu_y0: 0,
            };

            for ist_flag in 0u8..2u8 {
                let mut rec_a = Avs3Pic::new(128, 128, 128, 8, true);
                rec_a.reset_patch_ids(u16::MAX);
                let mut rec_b = rec_a.clone();
                let mut ae_a = MaecEncoder::new_rdo(PicType::I);
                let mut ae_b = MaecEncoder::new_rdo(PicType::I);
                let mut st_a = TreeState::default();
                st_a.last_luma_cu_qp = pht.patch_qp as i32;
                let mut st_b = st_a.clone();
                let mut sc_a = EncScratch::new();
                let mut sc_b = EncScratch::new();

                let mut cand = CuInfo::default();
                cand.x = 0;
                cand.y = 0;
                cand.w = 16;
                cand.h = 16;
                cand.depth = 3;
                cand.tree_comp = TreeComp::LumaChroma;
                cand.cons_pred = ConsPred::None;
                cand.pred_mode = PredMode::Intra;
                cand.luma_mode = INTRA_PLANE;
                cand.chroma_mode = CHROMA_TSCPM;
                cand.mpm = derive_mpm(&rec_a, 0, 0, 0);
                cand.ist_tu_flag = ist_flag;
                cand.qp_delta = 1;

                let sse_a = encode_and_commit_cu(&fw, &mut ae_a, &mut st_a, &mut sc_a, &mut rec_a, &cand, &[]);

                // Precompute luma exactly as search_intra_cu does for TSCPM
                let mut cand_b = cand;
                derive_cu_qps(&fw, &st_b, &rec_b, &mut cand_b);
                let lref = get_luma_ref(&rec_b, 0, 0, 16, 16, 0);
                let orig_y = &orig.y_buf[orig.y_offset(0, 0)..];
                pred_luma_with_ref(&lref, cand_b.luma_mode, sqh.mipf_enable_flag != 0, &mut sc_b.pred_y[..256], 16);
                sub_block(orig_y, orig.stride_y, &sc_b.pred_y[..256], 16, &mut sc_b.res_in[..256], 16, 16, 16);
                let tr_type = if ist_flag != 0 { TrType::Dst7 } else { TrType::Dct2 };
                let parity = if ist_flag != 0 { ParityReq::IstDst7 } else { ParityReq::IstDct2 };
                let nnz_y = tq_block_parity(
                    &sc_b.res_in[..256], 16, &mut sc_b.coeff_y[..256], &mut sc_b.res_rec[..256], 16,
                    &mut sc_b.fwd_coeff, &mut sc_b.dq_coeff, 16, 16, cand_b.qp_y, 8, true, tr_type, tr_type,
                    parity, Some((&ae_b, calc_lambda_sse(cand_b.qp_y, PicType::I), true)),
                    &fw.ph.wq, fw.psy_rdoq,
                );
                if nnz_y > 0 {
                    recon_block(&sc_b.pred_y[..256], 16, &sc_b.res_rec[..256], 16, &mut sc_b.rec_y[..256], 16, 16, 16, 8);
                } else {
                    sc_b.rec_y[..256].copy_from_slice(&sc_b.pred_y[..256]);
                }
                write_y_block(&mut rec_b, 0, 0, 16, 16, &sc_b.rec_y[..256], 16);
                let sse_b = encode_and_commit_cu_ext(
                    &fw, &mut ae_b, &mut st_b, &mut sc_b, &mut rec_b, &cand_b, &[],
                    Some(PrecomputedIntraLuma { nnz_y, luma_ref: &lref }), None,
                );

                assert_eq!(sse_a, sse_b, "P0-2 TSCPM SSE mismatch ist={ist_flag}");
                assert_eq!(ae_a.bits_q8(), ae_b.bits_q8(), "P0-2 TSCPM bits mismatch ist={ist_flag}");
                assert_eq!(rec_a.y_buf, rec_b.y_buf, "P0-2 TSCPM Y recon mismatch ist={ist_flag}");
                assert_eq!(rec_a.u_buf, rec_b.u_buf, "P0-2 TSCPM U recon mismatch ist={ist_flag}");
                assert_eq!(rec_a.v_buf, rec_b.v_buf, "P0-2 TSCPM V recon mismatch ist={ist_flag}");
            }
        }

        /* 2. P0-3: eval_inter_luma_tq_only == full eval_inter_cand for Inter-IST & all 8 SBT modes */
        {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 128;
            cfg.height = 128;
            apply_preset_to_cfg(&mut cfg, Preset::Medium, Tune::Default);
            cfg.qp = 24;
            cfg.ist_enable = true;
            cfg.sbt_enable = true;
            cfg.bgc_enable = true;
            cfg.bio_enable = true;
            cfg.obmc_enable = true;
            cfg.cudqp_enable = true;
            cfg.rdoq_enable = true;
            cfg.low_delay = false;
            let sqh = sqh_init(&cfg).unwrap();
            let mut dpb = dpb_init(sqh.max_dpb_size);
            let mut ref0 = make_tex_pic(128, 128, 0);
            ref0.in_use = true;
            ref0.poi = 0;
            let mut ref1 = make_tex_pic(128, 128, 4);
            ref1.in_use = true;
            ref1.poi = 4;
            dpb.slots[0] = Some(ref0);
            dpb.slots[1] = Some(ref1);
            dpb.ref_list[0][0] = Some(0);
            dpb.ref_list[1][0] = Some(1);
            dpb.num_ref_active = [1, 1];

            let mut ph = pic_hdr_init(&sqh, &cfg, PicType::B, 2, 2, cfg.qp);
            ph.num_ref_active = [1, 1];
            let pht = patch_hdr_init(&sqh, &ph, 0);
            let orig = make_tex_pic(128, 128, 2);
            let params = PresetParams::from_preset(cfg.preset, cfg.tune);
            let lambda_sse = calc_lambda_sse(ph.picture_qp as i32, PicType::B);
            let fw = FrameWork {
                sqh: &sqh,
                dpb: &dpb,
                ph: &ph,
                pht: &pht,
                orig_pic: &orig,
                patch_id: 0,
                lambda_sse,
                lambda_sad: lambda_sse.sqrt(),
                params,
                rdoq_enable: true,
                rdoq_mode: RdoqMode::Full,
                is_placebo: false,
                pir_force_intra: false,
                pir_max_ref_x: None,
                rc_lcu_qp_off: 0,
                cutree_qp_map: None,
                cutree_bw: 0,
                vaq_qp_map: None,
                vaq_bw: 0,
                orig_ac_prefix: None,
                orig_ac_pw: 0,
                psy_rd_scale: 0.0,
                psy_rdoq: 0.0,
                chroma_wt_cb: 1.0,
                chroma_wt_cr: 1.0,
                lcu_x0: 0,
                lcu_y0: 0,
            };

            let mut rec_base = Avs3Pic::new(128, 128, 128, 8, true);
            rec_base.poi = 2;
            rec_base.reset_patch_ids(u16::MAX);
            let mut ae = MaecEncoder::new_rdo(PicType::B);
            let ae_mark = ae.rdo_checkpoint();
            let mut st = TreeState::default();
            st.last_luma_cu_qp = pht.patch_qp as i32;
            let st_saved = st.clone();
            let mut sc = EncScratch::new();

            let mut base_cu = CuInfo::default();
            base_cu.x = 16;
            base_cu.y = 16;
            base_cu.w = 16;
            base_cu.h = 16;
            base_cu.depth = 3;
            base_cu.tree_comp = TreeComp::LumaChroma;
            base_cu.cons_pred = ConsPred::None;
            base_cu.pred_mode = PredMode::Inter;
            base_cu.inter_dir = InterDir::Bi;
            base_cu.ref_idx = [0, 0];
            base_cu.mv = [Mv::new(4, -4), Mv::new(-4, 4)];
            base_cu.bgc_flag = 1;
            base_cu.bgc_idx = 1;
            base_cu.qp_delta = -1;

            let _ = eval_inter_cand(&fw, &mut ae, &ae_mark, &mut st, &st_saved, &mut sc, &mut rec_base, &base_cu);
            ae.rdo_rollback(ae_mark);
            assert_ne!(sc.last_cu.cbf[0], 0, "base Inter CU must have non-zero luma CBF");
            snapshot_sbt_base(&mut sc, 16, 16, true);
            let orig_y = &orig.y_buf[orig.y_offset(16, 16)..];
            sub_block(orig_y, orig.stride_y, &sc.sbt_base.pred_y[..256], 16, &mut sc.res_in[..256], 16, 16, 16);

            let mut trials = vec![(1u8, 0u8)]; // Inter-IST
            for quad in 0u8..2u8 {
                for dir in 0u8..2u8 {
                    for pos in 0u8..2u8 {
                        trials.push((0u8, sbt_info_pack(quad, dir, pos)));
                    }
                }
            }
            for (ist, sinfo) in trials {
                let mut rec_fast = rec_base.clone();
                let mut rec_full = rec_base.clone();
                let mut ae_fast = MaecEncoder::new_rdo(PicType::B);
                let mut ae_full = MaecEncoder::new_rdo(PicType::B);
                let mf = ae_fast.rdo_checkpoint();
                let mu = ae_full.rdo_checkpoint();
                let mut st_fast = st_saved.clone();
                let mut st_full = st_saved.clone();
                let mut sc_full = EncScratch::new();

                let (c_fast, d_fast) = eval_inter_luma_tq_only(
                    &fw, &mut ae_fast, &mf, &mut st_fast, &st_saved, &mut sc, &mut rec_fast, ist, sinfo,
                );
                let mut cand = base_cu;
                cand.ist_tu_flag = ist;
                cand.sbt_info = sinfo;
                let (c_full, d_full) = eval_inter_cand(
                    &fw, &mut ae_full, &mu, &mut st_full, &st_saved, &mut sc_full, &mut rec_full, &cand,
                );
                ae_fast.rdo_commit(mf);
                ae_full.rdo_commit(mu);
                assert_eq!(d_fast, d_full, "P0-3 SBT/IST SSE mismatch ist={ist} sbt={sinfo}");
                assert_eq!(ae_fast.bits_q8(), ae_full.bits_q8(), "P0-3 SBT/IST bits mismatch ist={ist} sbt={sinfo}");
                assert_eq!(c_fast.to_bits(), c_full.to_bits(), "P0-3 SBT/IST cost mismatch ist={ist} sbt={sinfo}");
                assert_eq!(rec_fast.y_buf, rec_full.y_buf, "P0-3 SBT/IST Y recon mismatch ist={ist} sbt={sinfo}");
                assert_eq!(rec_fast.u_buf, rec_full.u_buf, "P0-3 SBT/IST U recon mismatch ist={ist} sbt={sinfo}");
                assert_eq!(rec_fast.v_buf, rec_full.v_buf, "P0-3 SBT/IST V recon mismatch ist={ist} sbt={sinfo}");
                assert_eq!(rec_fast.scu_hot, rec_full.scu_hot);
            }
        }

        /* 3. P0-4: CABAC-only Stage-3 replay == full Stage-3 replay_tree_node (0B exact, 2-patch, ESAO+CCSAO+EALF+CUDQP+SBT+IST+IBC+ISC) */
        {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 128;
            apply_preset_to_cfg(&mut cfg, Preset::Fast, Tune::Scc);
            cfg.qp = 28;
            cfg.low_delay = true;
            cfg.esao_enable = true;
            cfg.ccsao_enable = true;
            cfg.alf_enable = true;
            cfg.ealf_enable = true;
            cfg.cudqp_enable = true;
            cfg.ist_enable = true;
            cfg.sbt_enable = true;
            cfg.ibc_enable = true;
            cfg.isc_enable = true;
            cfg.rdoq_enable = true;
            cfg.patch_cols = 2;
            cfg.patch_rows = 1;
            let sqh = sqh_init(&cfg).unwrap();
            let dpb = dpb_init(sqh.max_dpb_size);
            let mut ph = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, cfg.qp);
            let orig = make_tex_pic(256, 128, 0);
            let params = PresetParams::from_preset(cfg.preset, cfg.tune);
            let lambda_sse = calc_lambda_sse(ph.picture_qp as i32, PicType::I);
            let lambda_sad = lambda_sse.sqrt();
            let rc = RateControl::new_with_crf(&sqh, 0, None, 0, 0, 32, false, false, false, cfg.qp);

            let num_patches = sqh.num_patch_cols * sqh.num_patch_rows;
            let patch_hdrs: Vec<Avs3PatchHdr> = (0..num_patches)
                .map(|p| patch_hdr_init(&sqh, &ph, p))
                .collect();
            let mut rec_pic = Avs3Pic::new(256, 128, 128, 8, true);
            rec_pic.reset_patch_ids(u16::MAX);
            let mut plans: Vec<PatchPlanBuf> = (0..num_patches).map(|_| PatchPlanBuf::default()).collect();
            let mut bs_tmp = Bitstream::with_capacity(16384);
            let mut ae_real = MaecEncoder::new(PicType::I, 16384);
            let mut ae_rdo = MaecEncoder::new_rdo(PicType::I);
            let mut state = TreeState::default();
            let mut arena = PlanArena::new();
            let mut scratch = EncScratch::new();

            for p in 0..num_patches {
                encode_single_patch(
                    &sqh, &dpb, &ph, &patch_hdrs[p], &orig, p as u16, lambda_sse, lambda_sad,
                    params, RdoqMode::Full, false, None, &rc, None, 0, None, 0, None, 0, 0.0, 0.0,
                    1.0, 1.0, &mut bs_tmp, &mut ae_real, &mut ae_rdo, &mut state, &mut arena,
                    &mut scratch, &mut rec_pic, Some(&mut plans[p]), false,
                );
            }
            deblock_pic(&mut rec_pic, &sqh, &ph, Some(&dpb));
            let dbf_snap = rec_pic.clone();
            esao_encode_picture(&orig, &mut rec_pic, &sqh, &mut ph, lambda_sse);
            ccsao_encode_picture(&orig, &dbf_snap, &mut rec_pic, &sqh, &mut ph, lambda_sse);
            alf_encode_picture(&orig, &mut rec_pic, &sqh, &mut ph, lambda_sse);

            let mut rp_fast = Avs3Pic::new(256, 128, 128, 8, true);
            rp_fast.reset_patch_ids(u16::MAX);
            let mut rp_full = Avs3Pic::new(256, 128, 128, 8, true);
            rp_full.reset_patch_ids(u16::MAX);
            let mut bs_fast = Bitstream::with_capacity(16384);
            let mut bs_full = Bitstream::with_capacity(16384);

            for p in 0..num_patches {
                bs_fast.reset();
                replay_single_patch_with_lf(
                    &sqh, &ph, &patch_hdrs[p], p as u16, &plans[p],
                    &mut bs_fast, &mut ae_real, &mut state, &mut rp_fast, false,
                );

                // Reference full Stage-3 replay via replay_tree_node (recomputing MC/Intra/TQ/RDOQ)
                bs_full.reset();
                write_patch_hdr(&mut bs_full, &sqh, &ph, &patch_hdrs[p]);
                ae_real.reset(ph.pic_type);
                state.next_cu_id = (p as u32) << 20;
                state.last_luma_cu_qp = patch_hdrs[p].patch_qp as i32;
                let mut prev_dq = 0i32;
                let pht = &patch_hdrs[p];
                let fw = FrameWork {
                    sqh: &sqh, dpb: &dpb, ph: &ph, pht, orig_pic: &orig, patch_id: p as u16,
                    lambda_sse, lambda_sad, params, rdoq_enable: true, rdoq_mode: RdoqMode::Full,
                    is_placebo: false, pir_force_intra: false, pir_max_ref_x: None,
                    rc_lcu_qp_off: 0, cutree_qp_map: None, cutree_bw: 0, vaq_qp_map: None, vaq_bw: 0,
                    orig_ac_prefix: None, orig_ac_pw: 0, psy_rd_scale: 0.0, psy_rdoq: 0.0,
                    chroma_wt_cb: 1.0, chroma_wt_cr: 1.0,
                    lcu_x0: 0, lcu_y0: 0,
                };
                // Relocate ISC offsets inside a local PlanRec copy for reference replay_tree_node
                let mut ref_recs = plans[p].recs.clone();
                let mut ci = 0usize;
                for rec in &mut ref_recs {
                    if !rec.is_split {
                        if rec.cu.pred_mode == PredMode::Isc {
                            rec.cu.isc_parts_start = plans[p].cu_logs[ci].cu.isc_parts_start;
                            rec.cu.isc_parts_len = plans[p].cu_logs[ci].cu.isc_parts_len;
                        }
                        ci += 1;
                    }
                }
                let total_lcus = pht.lcu_w * pht.lcu_h;
                let mut lcu_done = 0usize;
                for ly in pht.lcu_y..(pht.lcu_y + pht.lcu_h) {
                    state.hmvp.reset(sqh.num_of_hmvp_cand as usize);
                    state.intra_hmvp.reset(sqh.num_of_intra_hmvp_cand as usize);
                    for lx in pht.lcu_x..(pht.lcu_x + pht.lcu_w) {
                        let (rec_start, _) = plans[p].lcu_ranges[lcu_done];
                        lcu_done += 1;
                        let lcu_idx = ly * sqh.pic_width_in_lcu + lx;
                        cabac_encode_lcu_hdr(&mut ae_real, &sqh, &ph, Some(pht), 0, Some(&mut prev_dq), None, None, None);
                        cabac_encode_lcu_loop_filter_flags(&mut ae_real, &sqh, &ph, lcu_idx);
                        let mut cursor = rec_start;
                        replay_tree_node(
                            &fw, &mut ae_real, &mut state, &mut scratch, &mut rp_full,
                            lx * sqh.lcu_size, ly * sqh.lcu_size, sqh.lcu_size, sqh.lcu_size,
                            0, true, TreeComp::LumaChroma, ConsPred::None,
                            &ref_recs, &plans[p].isc_parts, &mut cursor, None,
                        );
                        cabac_encode_lcu_end(&mut ae_real, lcu_done == total_lcus);
                    }
                }
                ae_real.finish(&mut bs_full);
                write_patch_end(&mut bs_full);

                assert_eq!(
                    bs_fast.as_slice(),
                    bs_full.as_slice(),
                    "P0-4 Stage-3 CABAC-only replay != full replay_tree_node on patch {p}"
                );
            }
        }
    }

    #[test]
    fn test_p1_rdoq_modes_cu_cache_and_preset_ladder_determinism() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        let make_rab_frame = |t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(256, 128, 128, 8, false);
            for y in 0..128 {
                let row = pic.y_row_mut(y as isize);
                for x in 0..256 {
                    let sx = (x + t * 3) as i32;
                    let sy = (y + t * 2) as i32;
                    row[x] = ((40 + ((sx * 5 + sy * 3 + ((sx ^ sy) & 31)) & 159) + (t as i32) * 6)
                        .clamp(0, 255)) as Pel;
                }
            }
            for y in 0..64 {
                {
                    let u = pic.u_row_mut(y as isize);
                    for x in 0..128 {
                        u[x] = (96 + ((x + y + t * 2) & 47)) as Pel;
                    }
                }
                {
                    let v = pic.v_row_mut(y as isize);
                    for x in 0..128 {
                        v[x] = (156 - ((x + y + t) & 47)) as Pel;
                    }
                }
            }
            pic.poi = t as i32;
            pic
        };

        let run_rab = |preset: Preset, rdoq_en: bool, threads: usize, simd: bool| -> (Vec<u8>, Vec<Pel>) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 128;
            apply_preset_to_cfg(&mut cfg, preset, Tune::Default);
            cfg.qp = 28;
            cfg.intra_period = 16;
            cfg.gop_size = 4;
            cfg.low_delay = false;
            cfg.lookahead = 0;
            cfg.rdoq_enable = rdoq_en;
            cfg.emit_md5 = true;
            cfg.patch_cols = 2;
            cfg.patch_rows = 1;
            cfg.threads = threads;

            let mut enc = Avs3Encoder::new(&cfg).expect("create p1 enc");
            let mut bs = Vec::new();
            let mut rec_all = Vec::new();
            let mut out = Vec::new();
            for t in 0..5 {
                let p = make_rab_frame(t);
                if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                    if st.has_pkt {
                        bs.extend_from_slice(&out);
                    }
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                }
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => bs.extend_from_slice(&out),
                    _ => break,
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                }
            }
            while let Some(rec) = enc.pop_recon(true) {
                for y in 0..rec.height {
                    rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                }
            }
            set_simd_enabled(true);
            (bs, rec_all)
        };

        /* 1. Medium (RdoqMode::WinnerOnly + LcuSubCuCache + tree_prune_level=2): ST==MT & SIMD==scalar 0B exact */
        let (med_off, _) = run_rab(Preset::Medium, false, 1, true);
        let (med_t1, med_rec1) = run_rab(Preset::Medium, true, 1, true);
        let (med_t2, med_rec2) = run_rab(Preset::Medium, true, 2, true);
        let (med_s0, med_recs) = run_rab(Preset::Medium, true, 1, false);
        assert_ne!(med_off, med_t1, "Medium WinnerOnly RDOQ must modify bitstream vs --rdoq 0");
        assert_eq!(med_t1, med_t2, "P1 Medium MT vs ST bitstream mismatch");
        assert_eq!(med_rec1, med_rec2, "P1 Medium MT vs ST recon mismatch");
        assert_eq!(med_t1, med_s0, "P1 Medium SIMD vs scalar bitstream mismatch");
        assert_eq!(med_rec1, med_recs, "P1 Medium SIMD vs scalar recon mismatch");

        /* 2. Slow (RdoqMode::Top2 + LcuSubCuCache + tree_prune_level=2): ST==MT & SIMD==scalar 0B exact */
        let (slow_t1, slow_rec1) = run_rab(Preset::Slow, true, 1, true);
        let (slow_t2, slow_rec2) = run_rab(Preset::Slow, true, 2, true);
        let (slow_s0, slow_recs) = run_rab(Preset::Slow, true, 1, false);
        assert_ne!(slow_t1, med_t1, "Slow (Top2+EALF+min4) should differ from Medium");
        assert_eq!(slow_t1, slow_t2, "P1 Slow MT vs ST bitstream mismatch");
        assert_eq!(slow_rec1, slow_rec2, "P1 Slow MT vs ST recon mismatch");
        assert_eq!(slow_t1, slow_s0, "P1 Slow SIMD vs scalar bitstream mismatch");
        assert_eq!(slow_rec1, slow_recs, "P1 Slow SIMD vs scalar recon mismatch");

        /* 3. Fast smoke of Superfast, ZlSuperfast, ZlVeryfast, ZlMedium */
        for (preset, tune) in [
            (Preset::Superfast, Tune::Default),
            (Preset::ZlSuperfast, Tune::Zerolatency),
            (Preset::ZlVeryfast, Tune::Zerolatency),
            (Preset::ZlMedium, Tune::Zerolatency),
        ] {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 128;
            cfg.height = 128;
            apply_preset_to_cfg(&mut cfg, preset, tune);
            cfg.lookahead = 0;
            cfg.low_delay = true;
            cfg.gop_size = 1;
            cfg.intra_period = 8;
            cfg.threads = 1;
            let mut enc = Avs3Encoder::new(&cfg).expect("create preset smoke enc");
            let mut out = Vec::new();
            for t in 0..2 {
                let p = make_pattern_pic(128, 128, 8, t * 3);
                let mut p_in = p;
                p_in.poi = t as i32;
                let st = enc.encode(Some(&p_in), &mut out).unwrap().unwrap();
                assert!(st.has_pkt && !out.is_empty());
                let _ = enc.pop_recon(false).unwrap();
            }
        }
    }

    #[test]
    fn test_p2_rab_fpp_gop4_and_gop8_1x1_and_2x2_bit_exact() {
        use crate::preset::{apply_preset_to_cfg, Tune};

        #[allow(clippy::too_many_arguments)]
        fn run_fpp_case(
            w: usize,
            h: usize,
            lcu_size: usize,
            bd: i32,
            gop_size: i32,
            intra_period: i32,
            n_frames: usize,
            patch_cols: usize,
            patch_rows: usize,
            max_dpb: usize,
            crf: Option<f32>,
            lookahead: usize,
            with_lf: bool,
            preset: Preset,
            threads: usize,
        ) -> (Vec<u8>, Vec<Vec<u8>>, Vec<(i32, i32, i32, PicType)>, Vec<Pel>) {
            let mut cfg = Avs3Cfg::default();
            cfg.width = w;
            cfg.height = h;
            cfg.lcu_size = lcu_size;
            cfg.bit_depth = bd;
            cfg.sample_precision = bd;
            cfg.profile_id = if bd == 10 {
                AVS3_PROFILE_HIGH_10
            } else {
                AVS3_PROFILE_HIGH_8
            };
            apply_preset_to_cfg(&mut cfg, preset, Tune::Default);
            cfg.qp = 32;
            cfg.crf = crf;
            cfg.lookahead = lookahead;
            cfg.cutree = lookahead > 0;
            cfg.cudqp_enable = lookahead > 0;
            cfg.low_delay = false;
            cfg.gop_size = gop_size;
            cfg.intra_period = intra_period;
            cfg.patch_cols = patch_cols;
            cfg.patch_rows = patch_rows;
            cfg.max_dpb_size = max_dpb;
            cfg.threads = threads;
            cfg.dbf_enable = true;
            cfg.emit_md5 = true;
            cfg.esao_enable = with_lf;
            cfg.ccsao_enable = with_lf;
            cfg.alf_enable = with_lf;
            cfg.ealf_enable = with_lf;
            cfg.smvd_enable = true;
            cfg.bgc_enable = true;
            cfg.bio_enable = true;
            cfg.dmvr_enable = true;
            cfg.obmc_enable = true;
            cfg.awp_enable = true;
            cfg.affine_enable = true;

            let mut enc = Avs3Encoder::new(&cfg).expect("create FPP encoder");
            let mut out = Vec::new();
            let mut bs = Vec::new();
            let mut patches = Vec::new();
            let mut stats = Vec::new();
            let mut recons = Vec::new();
            let mut rec_pois = Vec::new();

            let mut collect_rec = |e: &mut Avs3Encoder, force: bool| {
                while let Some(rec) = e.pop_recon(force) {
                    rec_pois.push(rec.poi);
                    for y in 0..rec.height {
                        recons.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                    for y in 0..(rec.height >> 1) {
                        recons.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                        recons.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                    }
                }
            };

            for f in 0..n_frames {
                let mut pic = make_pattern_pic(w, h, bd, f * 5 + 1);
                pic.poi = f as i32;
                if let Some(st) = enc
                    .encode_with_patch_cb(Some(&pic), &mut out, |_pidx, pbytes| {
                        patches.push(pbytes.to_vec());
                    })
                    .expect("encode frame")
                {
                    assert!(st.has_pkt);
                    bs.extend_from_slice(&out);
                    stats.push((st.doi, st.poi, st.qp, st.pic_type));
                }
                collect_rec(&mut enc, false);
            }
            loop {
                match enc
                    .encode_with_patch_cb(None, &mut out, |_pidx, pbytes| {
                        patches.push(pbytes.to_vec());
                    })
                    .expect("flush frame")
                {
                    Some(st) if st.has_pkt => {
                        bs.extend_from_slice(&out);
                        stats.push((st.doi, st.poi, st.qp, st.pic_type));
                    }
                    _ => break,
                }
                collect_rec(&mut enc, false);
            }
            collect_rec(&mut enc, true);

            assert_eq!(stats.len(), n_frames, "exact encoded packet count");
            let expected_pois: Vec<i32> = (0..n_frames as i32).collect();
            assert_eq!(rec_pois, expected_pois, "strict ascending display order recon POIs");
            (bs, patches, stats, recons)
        }

        /* Case 1: RA-B GOP-4, 1x1 patch (pure 2-way leaf FPP), 8-bit, full HP tools + ESAO/CCSAO/EALF */
        let (bs1, p1, st1, rec1) =
            run_fpp_case(128, 128, 64, 8, 4, 16, 11, 1, 1, 0, None, 0, true, Preset::Veryfast, 1);
        let (bs4, p4, st4, rec4) =
            run_fpp_case(128, 128, 64, 8, 4, 16, 11, 1, 1, 0, None, 0, true, Preset::Veryfast, 4);
        assert_eq!(st1, st4, "GOP-4 1x1 FPP stats mismatch");
        assert_eq!(p1, p4, "GOP-4 1x1 FPP on_patch mismatch");
        assert_eq!(bs1, bs4, "GOP-4 1x1 FPP 4T vs 1T bitstream mismatch");
        assert_eq!(rec1, rec4, "GOP-4 1x1 FPP 4T vs 1T recon mismatch");

        /* Case 2: RA-B GOP-8 level-order (Wave 2 {B2,B6} + Wave 3 {B1,B3,B5,B7}), 1x1 patch, 8-bit, CRF+LA+Cutree */
        let (bs1, p1, st1, rec1) = run_fpp_case(
            128, 128, 64, 8, 8, 32, 18, 1, 1, 0, Some(28.0), 8, false, Preset::Fast, 1,
        );
        let (bs4, p4, st4, rec4) = run_fpp_case(
            128, 128, 64, 8, 8, 32, 18, 1, 1, 0, Some(28.0), 8, false, Preset::Fast, 4,
        );
        assert_eq!(st1, st4, "GOP-8 1x1 CRF+LA FPP stats mismatch");
        assert_eq!(p1, p4, "GOP-8 1x1 CRF+LA FPP on_patch mismatch");
        assert_eq!(bs1, bs4, "GOP-8 1x1 CRF+LA FPP 4T vs 1T bitstream mismatch");
        assert_eq!(rec1, rec4, "GOP-8 1x1 CRF+LA FPP 4T vs 1T recon mismatch");

        /* Case 3: RA-B GOP-8 level-order, 2x2 patches + ESAO/CCSAO/EALF + 10-bit (4T & 8T vs 1T) */
        let (bs1, p1, st1, rec1) = run_fpp_case(
            256, 256, 64, 10, 8, 32, 10, 2, 2, 0, None, 0, true, Preset::Superfast, 1,
        );
        let (bs4, p4, st4, rec4) = run_fpp_case(
            256, 256, 64, 10, 8, 32, 10, 2, 2, 0, None, 0, true, Preset::Superfast, 4,
        );
        let (bs8, p8, st8, rec8) = run_fpp_case(
            256, 256, 64, 10, 8, 32, 10, 2, 2, 0, None, 0, true, Preset::Superfast, 8,
        );
        assert_eq!(st1, st4);
        assert_eq!(st1, st8);
        assert_eq!(p1, p4);
        assert_eq!(p1, p8);
        assert_eq!(bs1, bs4, "GOP-8 2x2 10-bit LF FPP 4T vs 1T bitstream mismatch");
        assert_eq!(bs1, bs8, "GOP-8 2x2 10-bit LF FPP 8T vs 1T bitstream mismatch");
        assert_eq!(rec1, rec4, "GOP-8 2x2 10-bit LF FPP 4T vs 1T recon mismatch");
        assert_eq!(rec1, rec8, "GOP-8 2x2 10-bit LF FPP 8T vs 1T recon mismatch");

        /* Case 4: Tight max_dpb_size=6 GOP-8 fallback + mid-wave intra_period=10 */
        let (bs1, _, st1, rec1) = run_fpp_case(
            128, 128, 64, 8, 8, 10, 17, 1, 1, 6, None, 0, false, Preset::Ultrafast, 1,
        );
        let (bs4, _, st4, rec4) = run_fpp_case(
            128, 128, 64, 8, 8, 10, 17, 1, 1, 6, None, 0, false, Preset::Ultrafast, 4,
        );
        assert_eq!(st1, st4, "Tight-DPB GOP-8 mid-wave I stats mismatch");
        assert_eq!(bs1, bs4, "Tight-DPB GOP-8 mid-wave I 4T vs 1T bitstream mismatch");
        assert_eq!(rec1, rec4, "Tight-DPB GOP-8 mid-wave I 4T vs 1T recon mismatch");
    }

    #[test]
    fn test_p2_persistent_pool_dbf_and_lf_multiframe_0b_exact() {
        use crate::preset::{apply_preset_to_cfg, Tune};

        for (bd, patch_cols, patch_rows, cplf) in [(8, 2, 2, false), (10, 1, 1, true)] {
            let run = |threads: usize| -> (Vec<u8>, Vec<Pel>) {
                let mut cfg = Avs3Cfg::default();
                cfg.width = 256;
                cfg.height = 256;
                cfg.lcu_size = 64;
                cfg.bit_depth = bd;
                cfg.sample_precision = bd;
                cfg.profile_id = if bd == 10 {
                    AVS3_PROFILE_HIGH_10
                } else {
                    AVS3_PROFILE_HIGH_8
                };
                apply_preset_to_cfg(&mut cfg, Preset::Veryfast, Tune::Default);
                cfg.qp = 30;
                cfg.low_delay = true;
                cfg.gop_size = 1;
                cfg.intra_period = 16;
                cfg.lookahead = 0;
                cfg.patch_cols = patch_cols;
                cfg.patch_rows = patch_rows;
                cfg.cross_patch_lf = cplf;
                cfg.dbf_enable = true;
                cfg.esao_enable = true;
                cfg.ccsao_enable = true;
                cfg.alf_enable = true;
                cfg.ealf_enable = true;
                cfg.emit_md5 = true;
                cfg.threads = threads;

                let mut enc = Avs3Encoder::new(&cfg).expect("create pool DBF/LF encoder");
                let mut out = Vec::new();
                let mut bs = Vec::new();
                let mut rec_all = Vec::new();
                for f in 0..4 {
                    let mut p = make_pattern_pic(256, 256, bd, f * 9);
                    p.poi = f as i32;
                    let st = enc.encode(Some(&p), &mut out).unwrap().unwrap();
                    assert!(st.has_pkt);
                    bs.extend_from_slice(&out);
                    let rec = enc.pop_recon(false).unwrap();
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                    for y in 0..(rec.height >> 1) {
                        rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                        rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                    }
                }
                (bs, rec_all)
            };

            let (bs1, r1) = run(1);
            let (bs4, r4) = run(4);
            let (bs8, r8) = run(8);
            assert_eq!(bs1, bs4, "Persistent pool DBF+LF 4T vs 1T bitstream mismatch (bd={bd})");
            assert_eq!(r1, r4, "Persistent pool DBF+LF 4T vs 1T recon mismatch (bd={bd})");
            assert_eq!(bs1, bs8, "Persistent pool DBF+LF 8T vs 1T bitstream mismatch (bd={bd})");
            assert_eq!(r1, r8, "Persistent pool DBF+LF 8T vs 1T recon mismatch (bd={bd})");
        }
    }

    #[test]
    fn test_p2_preset_curve_mtt_depth_and_maec_undo_parity() {
        use crate::preset::{apply_preset_to_cfg, Tune};

        /* Verify mtt_max_depth monotonic ladder and 0B ST == MT across key rebalanced presets */
        let ladder = [
            (Preset::Ultrafast, 0u8),
            (Preset::Superfast, 0u8),
            (Preset::Veryfast, 1u8),
            (Preset::Fast, 1u8),
            (Preset::Medium, 2u8),
            (Preset::Slow, 2u8),
            (Preset::Veryslow, 3u8),
            (Preset::Placebo, 6u8),
        ];
        for (preset, expected_mtt) in ladder {
            let p = PresetParams::from_preset(preset, Tune::Default);
            assert_eq!(p.mtt_max_depth, expected_mtt, "mtt_max_depth mismatch for {preset:?}");
        }

        for preset in [Preset::Ultrafast, Preset::Veryfast, Preset::Medium, Preset::Slow] {
            let run = |threads: usize| -> Vec<u8> {
                let mut cfg = Avs3Cfg::default();
                cfg.width = 128;
                cfg.height = 128;
                cfg.lcu_size = 64;
                apply_preset_to_cfg(&mut cfg, preset, Tune::Default);
                cfg.qp = 32;
                cfg.lookahead = 0;
                cfg.low_delay = false;
                cfg.gop_size = 4;
                cfg.intra_period = 16;
                cfg.patch_cols = 1;
                cfg.patch_rows = 1;
                cfg.threads = threads;
                let mut enc = Avs3Encoder::new(&cfg).expect("create preset enc");
                let mut out = Vec::new();
                let mut bs = Vec::new();
                for f in 0..5 {
                    let mut p = make_pattern_pic(128, 128, 8, f * 7);
                    p.poi = f as i32;
                    if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                        assert!(st.has_pkt);
                        bs.extend_from_slice(&out);
                    }
                    while enc.pop_recon(false).is_some() {}
                }
                while let Some(st) = enc.encode(None, &mut out).unwrap() {
                    assert!(st.has_pkt);
                    bs.extend_from_slice(&out);
                    while enc.pop_recon(false).is_some() {}
                }
                while enc.pop_recon(true).is_some() {}
                bs
            };
            let b1 = run(1);
            let b4 = run(4);
            assert!(!b1.is_empty());
            assert_eq!(b1, b4, "Preset {preset:?} 1x1 FPP 4T vs 1T bitstream mismatch");
        }
    }

    #[test]
    fn test_m9_wave1_weight_quant_and_emvr() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        /* Textured frame with alternating 16px horizontal motion bands with slight per-band
         * motion drift: spatial neighbors come from the opposite band (far MVP), Skip/Direct
         * HMVP is slightly off, while EMVR predicts from the matching-band HMVP entry + tiny MVD! */
        let make_emvr_frame = |w: usize, h: usize, bd: i32, t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(w, h, 128, bd, false);
            let max_v = (1i32 << bd) - 1;
            let sh = (bd - 8).max(0);
            for y in 0..h {
                let row = pic.y_row_mut(y as isize);
                let b = (y >> 4) as i32;
                let band = b & 1;
                let drift = b >> 1;
                let (vx, vy) = if band == 0 {
                    (6i32 + drift, 2i32)
                } else {
                    (-5i32, -3i32 - drift)
                };
                for x in 0..w {
                    let sx = (x as i32) + vx * (t as i32);
                    let sy = (y as i32) + vy * (t as i32);
                    let v8 = 28
                        + (((sx * 13 + sy * 7) ^ ((sx >> 1) * 5 - sy * 3)) & 127)
                        + (((sx * sx + sy * 17) >> 1) & 63)
                        + ((t as i32) * 3);
                    row[x] = ((v8 << sh).clamp(0, max_v)) as Pel;
                }
            }
            for y in 0..(h >> 1) {
                let b = (y >> 3) as i32;
                let band = b & 1;
                let vx = if band == 0 { 3i32 } else { -2i32 };
                {
                    let u = pic.u_row_mut(y as isize);
                    for x in 0..(w >> 1) {
                        let sx = (x as i32) + vx * (t as i32);
                        let v8 = 96 + (((sx * 5 + (y as i32) * 3) & 63));
                        u[x] = ((v8 << sh).clamp(0, max_v)) as Pel;
                    }
                }
                {
                    let v = pic.v_row_mut(y as isize);
                    for x in 0..(w >> 1) {
                        let sx = (x as i32) + vx * (t as i32);
                        let v8 = 160 - (((sx * 3 + (y as i32) * 7) & 63));
                        v[x] = ((v8 << sh).clamp(0, max_v)) as Pel;
                    }
                }
            }
            pic.poi = t as i32;
            pic
        };

        #[allow(clippy::too_many_arguments)]
        let run_seq = |bd: i32,
                       low_delay: bool,
                       gop_size: i32,
                       n_frames: usize,
                       patch_cols: usize,
                       wq_en: bool,
                       wq_data_idx: u8,
                       wq_param_idx: u8,
                       wq_model: u8,
                       wq_seq_custom: bool,
                       emvr_en: bool,
                       rdoq_en: bool,
                       threads: usize,
                       simd: bool|
         -> (Vec<u8>, Vec<Pel>) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 128;
            cfg.bit_depth = bd;
            cfg.sample_precision = bd;
            cfg.profile_id = if bd == 10 {
                AVS3_PROFILE_HIGH_10
            } else {
                AVS3_PROFILE_HIGH_8
            };
            apply_preset_to_cfg(&mut cfg, Preset::Medium, Tune::Default);
            cfg.qp = 26;
            cfg.intra_period = 16;
            cfg.gop_size = gop_size;
            cfg.low_delay = low_delay;
            cfg.lookahead = 0;
            cfg.num_hmvp_cand = 8;
            cfg.amvr_enable = true;
            cfg.emvr_enable = emvr_en;
            cfg.weight_quant_enable = wq_en;
            cfg.weight_quant_data_index = wq_data_idx;
            cfg.weight_quant_param_index = wq_param_idx;
            cfg.weight_quant_model = wq_model;
            cfg.load_seq_weight_quant_data = wq_seq_custom;
            cfg.rdoq_enable = rdoq_en;
            cfg.emit_md5 = true;
            cfg.patch_cols = patch_cols;
            cfg.patch_rows = 1;
            cfg.threads = threads;

            let mut enc = Avs3Encoder::new(&cfg).expect("create M9W1 encoder");
            let mut bs = Vec::new();
            let mut rec_all = Vec::new();
            let mut out = Vec::new();
            let mut drain_rec = |e: &mut Avs3Encoder, force: bool| {
                while let Some(rec) = e.pop_recon(force) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                    for y in 0..(rec.height >> 1) {
                        rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                        rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                    }
                }
            };
            for t in 0..n_frames {
                let p = make_emvr_frame(256, 128, bd, t);
                if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                    if st.has_pkt {
                        bs.extend_from_slice(&out);
                    }
                }
                drain_rec(&mut enc, false);
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => bs.extend_from_slice(&out),
                    _ => break,
                }
                drain_rec(&mut enc, false);
            }
            drain_rec(&mut enc, true);
            set_simd_enabled(true);
            (bs, rec_all)
        };

        /* 1. Weight Quant: data_index = 0 (default & SQH custom), 1 (parametric models 0/1/2), 2 (PicHdr custom)
         *    + 0B determinism across --simd 1 vs 0 and --threads 1 vs 2 (8-bit & 10-bit, RDOQ on/off). */
        let (bs_wq_off, _) = run_seq(8, true, 1, 2, 2, false, 0, 0, 0, false, false, true, 1, true);
        let (bs_wq0_t1, rec_wq0_t1) = run_seq(8, true, 1, 2, 2, true, 0, 0, 0, false, false, true, 1, true);
        let (bs_wq0_t2, rec_wq0_t2) = run_seq(8, true, 1, 2, 2, true, 0, 0, 0, false, false, true, 2, true);
        let (bs_wq0_s0, rec_wq0_s0) = run_seq(8, true, 1, 2, 2, true, 0, 0, 0, false, false, true, 1, false);
        assert_ne!(bs_wq_off, bs_wq0_t1, "WQ data_index=0 must differ from WQ off");
        assert_eq!(bs_wq0_t1, bs_wq0_t2, "WQ data_index=0 MT vs ST bitstream mismatch");
        assert_eq!(rec_wq0_t1, rec_wq0_t2, "WQ data_index=0 MT vs ST recon mismatch");
        assert_eq!(bs_wq0_t1, bs_wq0_s0, "WQ data_index=0 SIMD vs scalar bitstream mismatch");
        assert_eq!(rec_wq0_t1, rec_wq0_s0, "WQ data_index=0 SIMD vs scalar recon mismatch");

        let (bs_wq0_sqh, _) = run_seq(8, true, 1, 2, 2, true, 0, 0, 0, true, false, false, 1, true);
        assert_ne!(bs_wq0_sqh, bs_wq0_t1, "WQ SQH custom matrix must differ from default");

        for (pidx, model) in [(1u8, 0u8), (2u8, 1u8), (0u8, 2u8)] {
            let (bs_p, rec_p) = run_seq(8, true, 1, 2, 2, true, 1, pidx, model, false, false, true, 1, true);
            let (bs_p2, rec_p2) = run_seq(8, true, 1, 2, 2, true, 1, pidx, model, false, false, true, 2, true);
            assert_ne!(bs_p, bs_wq_off, "WQ parametric param={pidx} model={model} must differ from off");
            assert_eq!(bs_p, bs_p2, "WQ parametric param={pidx} model={model} MT vs ST mismatch");
            assert_eq!(rec_p, rec_p2);
        }

        let (bs_wq2_10b_t1, rec_wq2_10b_t1) =
            run_seq(10, true, 1, 2, 2, true, 2, 0, 0, false, false, true, 1, true);
        let (bs_wq2_10b_s0, rec_wq2_10b_s0) =
            run_seq(10, true, 1, 2, 2, true, 2, 0, 0, false, false, true, 1, false);
        assert!(!bs_wq2_10b_t1.is_empty());
        assert_eq!(bs_wq2_10b_t1, bs_wq2_10b_s0, "WQ data_index=2 10-bit SIMD vs scalar mismatch");
        assert_eq!(rec_wq2_10b_t1, rec_wq2_10b_s0);

        /* 2. EMVR: Verify at least one CU genuinely selects `extend_mvr_flag == 1` in RDO,
         *    and verify Stage-3 CABAC-only replay == full replay_tree_node with EMVR + WQ + LF! */
        {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 128;
            apply_preset_to_cfg(&mut cfg, Preset::Medium, Tune::Default);
            cfg.qp = 24;
            cfg.low_delay = true;
            cfg.num_hmvp_cand = 8;
            cfg.amvr_enable = true;
            cfg.emvr_enable = true;
            cfg.weight_quant_enable = true;
            cfg.weight_quant_data_index = 1;
            cfg.weight_quant_param_index = 1;
            cfg.weight_quant_model = 0;
            cfg.esao_enable = true;
            cfg.ccsao_enable = true;
            cfg.alf_enable = true;
            cfg.ealf_enable = true;
            cfg.rdoq_enable = true;
            cfg.patch_cols = 2;
            cfg.patch_rows = 1;
            let sqh = sqh_init(&cfg).unwrap();
            assert_eq!(sqh.emvr_enable_flag, 1);
            assert_eq!(sqh.weight_quant_enable_flag, 1);

            let mut dpb = dpb_init(sqh.max_dpb_size);
            let mut ref0 = make_emvr_frame(256, 128, 8, 0);
            pic_pad_coded_area(&mut ref0);
            pic_pad_border(&mut ref0);
            ref0.sync_y_u8();
            let ph0 = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, cfg.qp);
            dpb_update_before_pic(&mut dpb, &ph0);
            let (s0, _) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
            dpb_insert_pic(&mut dpb, s0, ref0, &ph0);

            let mut ph1 = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 1, cfg.qp);
            ph1.rpl[0] = dpb_build_rpl_ldp(&dpb, 1, 1, 1);
            ph1.num_ref_active = [1, 0];
            dpb_update_before_pic(&mut dpb, &ph1);
            let orig1 = make_emvr_frame(256, 128, 8, 1);

            let params = PresetParams::from_preset(cfg.preset, cfg.tune);
            let lambda_sse = calc_lambda_sse(ph1.picture_qp as i32, PicType::P);
            let lambda_sad = lambda_sse.sqrt();
            let rc = RateControl::new_with_crf(&sqh, 0, None, 0, 0, 32, false, false, false, cfg.qp);

            let num_patches = sqh.num_patch_cols * sqh.num_patch_rows;
            let patch_hdrs: Vec<Avs3PatchHdr> = (0..num_patches)
                .map(|p| patch_hdr_init(&sqh, &ph1, p))
                .collect();
            let mut rec_pic = Avs3Pic::new(256, 128, 128, 8, true);
            rec_pic.poi = 1;
            rec_pic.reset_patch_ids(u16::MAX);
            let mut plans: Vec<PatchPlanBuf> = (0..num_patches).map(|_| PatchPlanBuf::default()).collect();
            let mut bs_tmp = Bitstream::with_capacity(16384);
            let mut ae_real = MaecEncoder::new(PicType::P, 16384);
            let mut ae_rdo = MaecEncoder::new_rdo(PicType::P);
            let mut state = TreeState::default();
            let mut arena = PlanArena::new();
            let mut scratch = EncScratch::new();

            for p in 0..num_patches {
                encode_single_patch(
                    &sqh, &dpb, &ph1, &patch_hdrs[p], &orig1, p as u16, lambda_sse, lambda_sad,
                    params, RdoqMode::Top2, false, None, &rc, None, 0, None, 0, None, 0, 0.0, 0.0,
                    1.0, 1.0, &mut bs_tmp, &mut ae_real, &mut ae_rdo, &mut state, &mut arena,
                    &mut scratch, &mut rec_pic, Some(&mut plans[p]), false,
                );
            }

            let emvr_cu_count: usize = plans
                .iter()
                .map(|pb| pb.cu_logs.iter().filter(|l| l.cu.extend_mvr_flag != 0).count())
                .sum();
            assert!(
                emvr_cu_count > 0,
                "Expected at least one CU to select extend_mvr_flag == 1 under EMVR RDO"
            );

            /* Verify Stage-3 CABAC-only replay == full replay_tree_node with EMVR + WQ + LF */
            deblock_pic(&mut rec_pic, &sqh, &ph1, Some(&dpb));
            let dbf_snap = rec_pic.clone();
            esao_encode_picture(&orig1, &mut rec_pic, &sqh, &mut ph1, lambda_sse);
            ccsao_encode_picture(&orig1, &dbf_snap, &mut rec_pic, &sqh, &mut ph1, lambda_sse);
            alf_encode_picture(&orig1, &mut rec_pic, &sqh, &mut ph1, lambda_sse);

            let mut rp_fast = Avs3Pic::new(256, 128, 128, 8, true);
            rp_fast.poi = 1;
            rp_fast.reset_patch_ids(u16::MAX);
            let mut rp_full = Avs3Pic::new(256, 128, 128, 8, true);
            rp_full.poi = 1;
            rp_full.reset_patch_ids(u16::MAX);
            let mut bs_fast = Bitstream::with_capacity(16384);
            let mut bs_full = Bitstream::with_capacity(16384);

            for p in 0..num_patches {
                bs_fast.reset();
                replay_single_patch_with_lf(
                    &sqh, &ph1, &patch_hdrs[p], p as u16, &plans[p],
                    &mut bs_fast, &mut ae_real, &mut state, &mut rp_fast, false,
                );

                bs_full.reset();
                write_patch_hdr(&mut bs_full, &sqh, &ph1, &patch_hdrs[p]);
                ae_real.reset(ph1.pic_type);
                state.next_cu_id = (p as u32) << 20;
                state.last_luma_cu_qp = patch_hdrs[p].patch_qp as i32;
                let mut prev_dq = 0i32;
                let pht = &patch_hdrs[p];
                let fw = FrameWork {
                    sqh: &sqh, dpb: &dpb, ph: &ph1, pht, orig_pic: &orig1, patch_id: p as u16,
                    lambda_sse, lambda_sad, params, rdoq_enable: true, rdoq_mode: RdoqMode::Top2,
                    is_placebo: false, pir_force_intra: false, pir_max_ref_x: None,
                    rc_lcu_qp_off: 0, cutree_qp_map: None, cutree_bw: 0, vaq_qp_map: None, vaq_bw: 0,
                    orig_ac_prefix: None, orig_ac_pw: 0, psy_rd_scale: 0.0, psy_rdoq: 0.0,
                    chroma_wt_cb: 1.0, chroma_wt_cr: 1.0,
                    lcu_x0: 0, lcu_y0: 0,
                };
                let total_lcus = pht.lcu_w * pht.lcu_h;
                let mut lcu_done = 0usize;
                for ly in pht.lcu_y..(pht.lcu_y + pht.lcu_h) {
                    state.hmvp.reset(sqh.num_of_hmvp_cand as usize);
                    state.intra_hmvp.reset(sqh.num_of_intra_hmvp_cand as usize);
                    for lx in pht.lcu_x..(pht.lcu_x + pht.lcu_w) {
                        let (rec_start, _) = plans[p].lcu_ranges[lcu_done];
                        lcu_done += 1;
                        let lcu_idx = ly * sqh.pic_width_in_lcu + lx;
                        cabac_encode_lcu_hdr(&mut ae_real, &sqh, &ph1, Some(pht), 0, Some(&mut prev_dq), None, None, None);
                        cabac_encode_lcu_loop_filter_flags(&mut ae_real, &sqh, &ph1, lcu_idx);
                        let mut cursor = rec_start;
                        replay_tree_node(
                            &fw, &mut ae_real, &mut state, &mut scratch, &mut rp_full,
                            lx * sqh.lcu_size, ly * sqh.lcu_size, sqh.lcu_size, sqh.lcu_size,
                            0, true, TreeComp::LumaChroma, ConsPred::None,
                            &plans[p].recs, &plans[p].isc_parts, &mut cursor, None,
                        );
                        cabac_encode_lcu_end(&mut ae_real, lcu_done == total_lcus);
                    }
                }
                ae_real.finish(&mut bs_full);
                write_patch_end(&mut bs_full);

                assert_eq!(
                    bs_fast.as_slice(),
                    bs_full.as_slice(),
                    "Stage-3 CABAC-only replay != full replay_tree_node with EMVR+WQ+LF on patch {p}"
                );
            }
        }

        /* 3. EMVR + WQ combined RA-B GOP-4 (5 frames): EMVR on vs off, --simd 1 vs 0, --threads 1 vs 2 */
        let (bs_rab_no_emvr, _) = run_seq(8, false, 4, 5, 2, true, 0, 0, 0, false, false, true, 1, true);
        let (bs_rab_t1, rec_rab_t1) = run_seq(8, false, 4, 5, 2, true, 0, 0, 0, false, true, true, 1, true);
        let (bs_rab_t2, rec_rab_t2) = run_seq(8, false, 4, 5, 2, true, 0, 0, 0, false, true, true, 2, true);
        let (bs_rab_s0, rec_rab_s0) = run_seq(8, false, 4, 5, 2, true, 0, 0, 0, false, true, true, 1, false);
        assert_ne!(bs_rab_no_emvr, bs_rab_t1, "EMVR RA-B must differ from EMVR off");
        assert_eq!(bs_rab_t1, bs_rab_t2, "EMVR+WQ RA-B MT vs ST bitstream mismatch");
        assert_eq!(rec_rab_t1, rec_rab_t2, "EMVR+WQ RA-B MT vs ST recon mismatch");
        assert_eq!(bs_rab_t1, bs_rab_s0, "EMVR+WQ RA-B SIMD vs scalar bitstream mismatch");
        assert_eq!(rec_rab_t1, rec_rab_s0, "EMVR+WQ RA-B SIMD vs scalar recon mismatch");
    }

    #[test]
    fn test_m9_wave2_isc_evs_ubvs_encoder() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        /* Synthetic screen-content frame with crisp solid patches, stripes, and repeated colors */
        let make_scc_frame = |w: usize, h: usize, bd: i32| -> Avs3Pic {
            let mut pic = Avs3Pic::new(w, h, 128, bd, false);
            let sh = (bd - 8).max(0);
            let pal_y = [24u16, 220, 128, 60, 240, 16];
            let pal_u = [128u16, 96, 160, 110, 148, 128];
            let pal_v = [128u16, 152, 100, 140, 92, 128];
            for y in 0..h {
                let row = pic.y_row_mut(y as isize);
                for x in 0..w {
                    let ci = if (y & 3) == 0 && x < 128 {
                        0
                    } else {
                        ((x >> 4) + (y >> 4) * 3) % pal_y.len()
                    };
                    row[x] = pal_y[ci] << sh;
                }
            }
            for y in 0..(h >> 1) {
                {
                    let u = pic.u_row_mut(y as isize);
                    for x in 0..(w >> 1) {
                        let lx = x << 1;
                        let ly = y << 1;
                        let ci = if (ly & 3) == 0 && lx < 128 {
                            0
                        } else {
                            ((lx >> 4) + (ly >> 4) * 3) % pal_y.len()
                        };
                        u[x] = pal_u[ci] << sh;
                    }
                }
                {
                    let v = pic.v_row_mut(y as isize);
                    for x in 0..(w >> 1) {
                        let lx = x << 1;
                        let ly = y << 1;
                        let ci = if (ly & 3) == 0 && lx < 128 {
                            0
                        } else {
                            ((lx >> 4) + (ly >> 4) * 3) % pal_y.len()
                        };
                        v[x] = pal_v[ci] << sh;
                    }
                }
            }
            pic
        };

        let run_evs = |bd: i32,
                       preset: Preset,
                       with_lf: bool,
                       patch_cols: usize,
                       threads: usize,
                       simd: bool|
         -> (Vec<u8>, Vec<Pel>) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 128;
            cfg.bit_depth = bd;
            cfg.sample_precision = bd;
            cfg.profile_id = if bd == 10 {
                AVS3_PROFILE_HIGH_10
            } else {
                AVS3_PROFILE_HIGH_8
            };
            apply_preset_to_cfg(&mut cfg, preset, Tune::Scc);
            cfg.qp = 28;
            cfg.intra_period = 1;
            cfg.gop_size = 1;
            cfg.low_delay = true;
            cfg.lookahead = 0;
            cfg.isc_enable = true;
            cfg.isc_evs_enable = true;
            cfg.num_intra_hmvp_cand = 12;
            cfg.esao_enable = with_lf;
            cfg.ccsao_enable = with_lf;
            cfg.alf_enable = with_lf;
            cfg.ealf_enable = false;
            cfg.emit_md5 = true;
            cfg.patch_cols = patch_cols;
            cfg.patch_rows = 1;
            cfg.threads = threads;

            let mut enc = Avs3Encoder::new(&cfg).expect("create M9W2 EVS encoder");
            let orig = make_scc_frame(256, 128, bd);
            let mut out = Vec::new();
            let st = enc
                .encode(Some(&orig), &mut out)
                .unwrap()
                .or_else(|| enc.encode(None, &mut out).unwrap())
                .unwrap();
            assert!(st.has_pkt && !out.is_empty());
            let mut rec_all = Vec::new();
            let rec = enc.pop_recon(false).unwrap();
            for y in 0..rec.height {
                rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
            }
            for y in 0..(rec.height >> 1) {
                rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
            }
            set_simd_enabled(true);
            (out, rec_all)
        };

        /* 1. Verify at least one CU selects isc_subtype_flag == 1 and Stage-3 LF replay is 0B exact */
        {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 128;
            apply_preset_to_cfg(&mut cfg, Preset::Fast, Tune::Scc);
            cfg.qp = 28;
            cfg.intra_period = 1;
            cfg.low_delay = true;
            cfg.isc_enable = true;
            cfg.isc_evs_enable = true;
            cfg.num_intra_hmvp_cand = 12;
            cfg.esao_enable = true;
            cfg.ccsao_enable = true;
            cfg.alf_enable = true;
            cfg.patch_cols = 2;
            cfg.patch_rows = 1;
            let sqh = sqh_init(&cfg).unwrap();
            let dpb = dpb_init(sqh.max_dpb_size);
            let mut ph = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, cfg.qp);
            assert_eq!(ph.picture_isc_evs_ubvs_enable_flag, 1);
            let orig = make_scc_frame(256, 128, 8);
            let params = PresetParams::from_preset(cfg.preset, cfg.tune);
            let lambda_sse = calc_lambda_sse(ph.picture_qp as i32, PicType::I);
            let lambda_sad = lambda_sse.sqrt();
            let rc = RateControl::new_with_crf(&sqh, 0, None, 0, 0, 32, false, false, false, cfg.qp);

            let num_patches = sqh.num_patch_cols * sqh.num_patch_rows;
            let patch_hdrs: Vec<Avs3PatchHdr> = (0..num_patches)
                .map(|p| patch_hdr_init(&sqh, &ph, p))
                .collect();
            let mut rec_pic = Avs3Pic::new(256, 128, 128, 8, true);
            rec_pic.reset_patch_ids(u16::MAX);
            let mut plans: Vec<PatchPlanBuf> = (0..num_patches).map(|_| PatchPlanBuf::default()).collect();
            let mut bs_tmp = Bitstream::with_capacity(16384);
            let mut ae_real = MaecEncoder::new(PicType::I, 16384);
            let mut ae_rdo = MaecEncoder::new_rdo(PicType::I);
            let mut state = TreeState::default();
            let mut arena = PlanArena::new();
            let mut scratch = EncScratch::new();

            for p in 0..num_patches {
                encode_single_patch(
                    &sqh, &dpb, &ph, &patch_hdrs[p], &orig, p as u16, lambda_sse, lambda_sad,
                    params, RdoqMode::Off, false, None, &rc, None, 0, None, 0, None, 0, 0.0, 0.0,
                    1.0, 1.0, &mut bs_tmp, &mut ae_real, &mut ae_rdo, &mut state, &mut arena,
                    &mut scratch, &mut rec_pic, Some(&mut plans[p]), false,
                );
            }
            let evs_cu_cnt: usize = plans
                .iter()
                .map(|pb| {
                    pb.cu_logs
                        .iter()
                        .filter(|l| l.cu.pred_mode == PredMode::Isc && l.cu.isc_subtype_flag == 1)
                        .count()
                })
                .sum();
            assert!(evs_cu_cnt > 0, "Expected at least one ISC EVS/UBVS CU selected");

            deblock_pic(&mut rec_pic, &sqh, &ph, Some(&dpb));
            let dbf_snap = rec_pic.clone();
            esao_encode_picture(&orig, &mut rec_pic, &sqh, &mut ph, lambda_sse);
            ccsao_encode_picture(&orig, &dbf_snap, &mut rec_pic, &sqh, &mut ph, lambda_sse);
            alf_encode_picture(&orig, &mut rec_pic, &sqh, &mut ph, lambda_sse);

            let mut rp1 = Avs3Pic::new(256, 128, 128, 8, true);
            rp1.reset_patch_ids(u16::MAX);
            let mut rp2 = Avs3Pic::new(256, 128, 128, 8, true);
            rp2.reset_patch_ids(u16::MAX);
            let mut bs1 = Bitstream::with_capacity(16384);
            let mut bs2 = Bitstream::with_capacity(16384);
            for p in 0..num_patches {
                bs1.reset();
                replay_single_patch_with_lf(
                    &sqh, &ph, &patch_hdrs[p], p as u16, &plans[p], &mut bs1, &mut ae_real, &mut state, &mut rp1, false,
                );
                bs2.reset();
                replay_single_patch_with_lf(
                    &sqh, &ph, &patch_hdrs[p], p as u16, &plans[p], &mut bs2, &mut ae_real, &mut state, &mut rp2, false,
                );
                assert_eq!(bs1.as_slice(), bs2.as_slice(), "EVS Stage-3 replay not deterministic on patch {p}");
            }
        }

        /* 2. 8-bit & 10-bit --simd 1 vs 0 and --threads 1 vs 2 determinism (incl. LF & zl-ultrafast) */
        for bd in [8, 10] {
            let (b1, r1) = run_evs(bd, Preset::Fast, true, 2, 1, true);
            let (b2, r2) = run_evs(bd, Preset::Fast, true, 2, 2, true);
            let (bs, rs) = run_evs(bd, Preset::Fast, true, 2, 1, false);
            assert_eq!(b1, b2, "EVS {bd}-bit MT vs ST bitstream mismatch");
            assert_eq!(r1, r2, "EVS {bd}-bit MT vs ST recon mismatch");
            assert_eq!(b1, bs, "EVS {bd}-bit SIMD vs scalar bitstream mismatch");
            assert_eq!(r1, rs, "EVS {bd}-bit SIMD vs scalar recon mismatch");
        }
        let (zu1, zur1) = run_evs(8, Preset::ZlUltrafast, false, 2, 1, true);
        let (zu2, zur2) = run_evs(8, Preset::ZlUltrafast, false, 2, 2, true);
        assert_eq!(zu1, zu2, "EVS zl-ultrafast MT vs ST bitstream mismatch");
        assert_eq!(zur1, zur2, "EVS zl-ultrafast MT vs ST recon mismatch");
    }

    #[test]
    fn test_513_eipm_ang_order_bijection_and_intra_rmd_determinism() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        /* 1. Verify EIPM_ANG_ORDER <-> EIPM_ANG_POS is an exact 62-mode bijection,
         * and all 4 non-angular modes (DC, PLANE, BI, PCM) map to -1. */
        assert_eq!(EIPM_ANG_ORDER.len(), 62);
        assert_eq!(EIPM_ANG_POS[INTRA_DC as usize], -1);
        assert_eq!(EIPM_ANG_POS[INTRA_PLANE as usize], -1);
        assert_eq!(EIPM_ANG_POS[INTRA_BI as usize], -1);
        assert_eq!(EIPM_ANG_POS[INTRA_PCM as usize], -1);

        let mut seen = [false; NUM_INTRA_MODES];
        for (i, &m) in EIPM_ANG_ORDER.iter().enumerate() {
            let idx = m as usize;
            assert!(idx < NUM_INTRA_MODES, "mode {m} out of range");
            assert!(
                m != INTRA_DC && m != INTRA_PLANE && m != INTRA_BI && m != INTRA_PCM,
                "non-angular mode {m} found in EIPM_ANG_ORDER"
            );
            assert!(!seen[idx], "duplicate angular mode {m} in EIPM_ANG_ORDER");
            seen[idx] = true;
            assert_eq!(
                EIPM_ANG_POS[idx], i as i8,
                "EIPM_ANG_POS[{m}] inverse mismatch"
            );
        }
        for m in 0..NUM_INTRA_MODES {
            let mu8 = m as u8;
            let is_non_ang =
                mu8 == INTRA_DC || mu8 == INTRA_PLANE || mu8 == INTRA_BI || mu8 == INTRA_PCM;
            if is_non_ang {
                assert!(!seen[m]);
                assert_eq!(EIPM_ANG_POS[m], -1);
            } else {
                assert!(seen[m], "missing angular mode {m} in EIPM_ANG_ORDER");
                let p = EIPM_ANG_POS[m];
                assert!((0..62).contains(&p));
                assert_eq!(EIPM_ANG_ORDER[p as usize], mu8);
            }
        }

        /* 2. Verify 0B SIMD==scalar and ST==MT parity on medium/slow/veryslow AI
         * (exercises all 3 coarse-to-fine RMD tiers + IntraLumaModeCostCache). */
        let run_ai = |preset: Preset, threads: usize, simd: bool| -> Vec<u8> {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 128;
            cfg.height = 64;
            cfg.lcu_size = 64;
            apply_preset_to_cfg(&mut cfg, preset, Tune::Default);
            cfg.qp = 30;
            cfg.intra_period = 1;
            cfg.gop_size = 1;
            cfg.low_delay = true;
            cfg.lookahead = 0;
            cfg.patch_cols = 2;
            cfg.patch_rows = 1;
            cfg.threads = threads;
            let mut enc = Avs3Encoder::new(&cfg).expect("create 5.1.3 AI enc");
            let mut pic = make_pattern_pic(128, 64, 8, 7);
            pic.poi = 0;
            let mut out = Vec::new();
            let st = enc
                .encode(Some(&pic), &mut out)
                .unwrap()
                .or_else(|| enc.encode(None, &mut out).unwrap())
                .unwrap();
            assert!(st.has_pkt && !out.is_empty());
            set_simd_enabled(true);
            out
        };

        for preset in [Preset::Medium, Preset::Slow, Preset::Veryslow] {
            let b_st = run_ai(preset, 1, true);
            let b_mt = run_ai(preset, 2, true);
            let b_sc = run_ai(preset, 1, false);
            assert_eq!(b_st, b_mt, "5.1.3 {preset:?} AI MT vs ST mismatch");
            assert_eq!(b_st, b_sc, "5.1.3 {preset:?} AI SIMD vs scalar mismatch");
        }
    }

    #[test]
    fn test_521_scenecut_dynamic_minigop_and_gop16_fpp_determinism() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        /* 24-frame two-scene synthetic sequence with an abrupt scene cut at frame 11:
         * - Scene A (0..11): bright textured horizontal/diagonal bands drifting smoothly (+2, +1)
         * - Scene B (11..24): dark high-contrast vertical/checkerboard pattern drifting (-2, +1) */
        let make_two_scene_frame = |t: usize| -> Avs3Pic {
            let w = 128usize;
            let h = 128usize;
            let mut pic = Avs3Pic::new(w, h, 64, 8, false);
            if t < 11 {
                let dx = t * 2;
                let dy = t;
                for y in 0..h {
                    let row = pic.y_row_mut(y as isize);
                    let sy = (y + dy) & 127;
                    for x in 0..w {
                        let sx = (x + dx) & 127;
                        let band = if (sy / 16) % 2 == 0 { 195i32 } else { 145i32 };
                        let tex = (((sx * 3 + sy * 2) & 31) as i32) - 16;
                        let box_pat = if ((sx + 8) / 32 + sy / 32) % 2 == 0 { 22 } else { -22 };
                        row[x] = (band + tex + box_pat).clamp(16, 240) as Pel;
                    }
                }
                for y in 0..(h >> 1) {
                    pic.u_row_mut(y as isize)[..(w >> 1)].fill(112);
                    pic.v_row_mut(y as isize)[..(w >> 1)].fill(148);
                }
            } else {
                let k = t - 11;
                let dx = (128 - (k * 2) % 128) % 128;
                let dy = k;
                for y in 0..h {
                    let row = pic.y_row_mut(y as isize);
                    let sy = (y + dy) & 127;
                    for x in 0..w {
                        let sx = (x + dx) & 127;
                        let stripe = if (sx / 8) % 2 == 0 { 36i32 } else { 112i32 };
                        let chk = if ((sx / 16) ^ (sy / 16)) & 1 != 0 { 30 } else { -18 };
                        let wave = (((sx * 5) ^ (sy * 7)) & 31) as i32;
                        row[x] = (stripe + chk + wave).clamp(16, 235) as Pel;
                    }
                }
                for y in 0..(h >> 1) {
                    pic.u_row_mut(y as isize)[..(w >> 1)].fill(152);
                    pic.v_row_mut(y as isize)[..(w >> 1)].fill(104);
                }
            }
            pic.poi = t as i32;
            pic
        };

        #[allow(clippy::too_many_arguments)]
        let run_seq = |n_frames: usize,
                       gop_size: i32,
                       low_delay: bool,
                       sc_thresh: u32,
                       dynamic_gop: bool,
                       lookahead: usize,
                       threads: usize,
                       simd: bool,
                       use_two_scene: bool|
         -> (Vec<u8>, Vec<Pel>, Vec<i32>, Vec<i32>) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 128;
            cfg.height = 128;
            cfg.lcu_size = 64;
            apply_preset_to_cfg(&mut cfg, Preset::Veryfast, Tune::Default);
            cfg.qp = 28;
            cfg.intra_period = 60;
            cfg.gop_size = gop_size;
            cfg.low_delay = low_delay;
            cfg.scenecut_thresh = sc_thresh;
            cfg.dynamic_gop = dynamic_gop;
            cfg.lookahead = lookahead;
            cfg.cutree = lookahead > 0;
            cfg.cudqp_enable = lookahead > 0;
            cfg.dbf_enable = true;
            cfg.esao_enable = false;
            cfg.alf_enable = false;
            cfg.ccsao_enable = false;
            cfg.emit_md5 = true;
            cfg.patch_cols = 1;
            cfg.patch_rows = 1;
            cfg.threads = threads;

            let mut enc = Avs3Encoder::new(&cfg).expect("create 5.2.1 enc");
            let mut out = Vec::new();
            let mut bs = Vec::new();
            let mut recons = Vec::new();
            let mut recon_pois = Vec::new();
            let mut i_pois = Vec::new();

            let mut collect = |e: &mut Avs3Encoder, force: bool| {
                while let Some(rec) = e.pop_recon(force) {
                    recon_pois.push(rec.poi);
                    for y in 0..rec.height {
                        recons.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                }
            };

            for t in 0..n_frames {
                let p = if use_two_scene {
                    make_two_scene_frame(t)
                } else {
                    let mut mp = make_pattern_pic(128, 128, 8, t * 4 + 1);
                    mp.poi = t as i32;
                    mp
                };
                if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                    assert!(st.has_pkt && !out.is_empty());
                    bs.extend_from_slice(&out);
                    if st.pic_type == PicType::I {
                        i_pois.push(st.poi);
                    }
                }
                collect(&mut enc, false);
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => {
                        bs.extend_from_slice(&out);
                        if st.pic_type == PicType::I {
                            i_pois.push(st.poi);
                        }
                    }
                    _ => break,
                }
                collect(&mut enc, false);
            }
            collect(&mut enc, true);
            set_simd_enabled(true);
            (bs, recons, recon_pois, i_pois)
        };

        let expected_24: Vec<i32> = (0..24).collect();

        /* 1. Scenecut detection & dynamic Mini-GOP on RA-B (GOP-8 & GOP-16) and LD-P (LA=0 & LA=8) */
        for &(gop_size, low_delay, la) in &[
            (8i32, false, 8usize),
            (16i32, false, 8usize),
            (1i32, true, 0usize),
            (1i32, true, 8usize),
        ] {
            let (bs_off, _, pois_off, i_off) =
                run_seq(24, gop_size, low_delay, 0, true, la, 1, true, true);
            let (bs_on, _, pois_on, i_on) =
                run_seq(24, gop_size, low_delay, 40, true, la, 1, true, true);
            assert_eq!(pois_off, expected_24);
            assert_eq!(pois_on, expected_24);
            assert_eq!(
                i_off,
                vec![0],
                "scenecut=0 should only emit frame 0 as I (gop={gop_size}, ld={low_delay}, la={la})"
            );
            assert_eq!(
                i_on,
                vec![0, 11],
                "scenecut=40 must insert I-frame precisely at poi=11 (gop={gop_size}, ld={low_delay}, la={la})"
            );
            assert!(
                bs_on.len() < bs_off.len(),
                "scenecut=40 ({} B) should reduce total bytes vs scenecut=0 ({} B) on gop={gop_size}, ld={low_delay}, la={la}",
                bs_on.len(),
                bs_off.len()
            );
        }

        /* 2a. Full GOP-16 (8-way FPP wave) 0B parity: 1T vs 4T vs 8T and SIMD vs scalar */
        let (g16_t1, g16_r1, g16_p1, _) =
            run_seq(17, 16, false, 0, false, 0, 1, true, false);
        let (g16_t4, g16_r4, g16_p4, _) =
            run_seq(17, 16, false, 0, false, 0, 4, true, false);
        let (g16_t8, g16_r8, g16_p8, _) =
            run_seq(17, 16, false, 0, false, 0, 8, true, false);
        let (g16_sc, g16_rs, _, _) =
            run_seq(17, 16, false, 0, false, 0, 1, false, false);
        let expected_17: Vec<i32> = (0..17).collect();
        assert_eq!(g16_p1, expected_17);
        assert_eq!(g16_p4, expected_17);
        assert_eq!(g16_p8, expected_17);
        assert_eq!(g16_t1, g16_t4, "GOP-16 FPP 4T vs 1T bitstream mismatch");
        assert_eq!(g16_r1, g16_r4, "GOP-16 FPP 4T vs 1T recon mismatch");
        assert_eq!(g16_t1, g16_t8, "GOP-16 8-way FPP 8T vs 1T bitstream mismatch");
        assert_eq!(g16_r1, g16_r8, "GOP-16 8-way FPP 8T vs 1T recon mismatch");
        assert_eq!(g16_t1, g16_sc, "GOP-16 SIMD vs scalar bitstream mismatch");
        assert_eq!(g16_r1, g16_rs, "GOP-16 SIMD vs scalar recon mismatch");

        /* 2b. Scenecut + Dynamic Mini-GOP + Cutree 0B parity: 1T vs 4T vs 8T and SIMD vs scalar */
        let (sc_t1, sc_r1, _, sc_i1) =
            run_seq(24, 16, false, 40, true, 8, 1, true, true);
        let (sc_t4, sc_r4, _, sc_i4) =
            run_seq(24, 16, false, 40, true, 8, 4, true, true);
        let (sc_t8, sc_r8, _, sc_i8) =
            run_seq(24, 16, false, 40, true, 8, 8, true, true);
        let (sc_s0, sc_rs, _, sc_is) =
            run_seq(24, 16, false, 40, true, 8, 1, false, true);
        assert_eq!(sc_i1, vec![0, 11]);
        assert_eq!(sc_i4, vec![0, 11]);
        assert_eq!(sc_i8, vec![0, 11]);
        assert_eq!(sc_is, vec![0, 11]);
        assert_eq!(sc_t1, sc_t4, "Scenecut+DynGOP 4T vs 1T bitstream mismatch");
        assert_eq!(sc_r1, sc_r4, "Scenecut+DynGOP 4T vs 1T recon mismatch");
        assert_eq!(sc_t1, sc_t8, "Scenecut+DynGOP 8T vs 1T bitstream mismatch");
        assert_eq!(sc_r1, sc_r8, "Scenecut+DynGOP 8T vs 1T recon mismatch");
        assert_eq!(sc_t1, sc_s0, "Scenecut+DynGOP SIMD vs scalar bitstream mismatch");
        assert_eq!(sc_r1, sc_rs, "Scenecut+DynGOP SIMD vs scalar recon mismatch");
    }

    #[test]
    fn test_vaq_map_modes_and_bounds() {
        /* 1. Uniform bright picture -> all 0 offsets across Modes 1/2/3 */
        let mut flat = Avs3Pic::new(128, 128, 64, 8, false);
        for y in 0..128 {
            flat.y_row_mut(y as isize)[..128].fill(140);
        }
        for y in 0..64 {
            flat.u_row_mut(y as isize)[..64].fill(128);
            flat.v_row_mut(y as isize)[..64].fill(128);
        }
        pic_pad_coded_area(&mut flat);
        assert!(compute_vaq_qp_map(&flat, 0, 1.0, 8).is_none());
        assert!(compute_vaq_qp_map(&flat, 1, 0.0, 8).is_none());
        for mode in 1u8..=3u8 {
            let (m, bw) = compute_vaq_qp_map(&flat, mode, 1.0, 8).unwrap();
            assert_eq!(bw, 8);
            assert!(m.iter().all(|&v| v == 0), "uniform bright frame mode {mode} should be all 0");
        }

        /* 2. Synthetic frame with 3 distinct spatial regions (non-mod-16 height 104, like 1080p):
         * - Left-top (x < 64, y < 64): flat bright (Y = 180)
         * - Left-bottom (x < 64, y >= 64): flat dark (Y = 24)
         * - Right half (x >= 64): high-frequency checkerboard texture (Y = 30 / 230) */
        let make_synth = |bd: i32| -> Avs3Pic {
            let sh = (bd - 8).max(0);
            let mut pic = Avs3Pic::new(128, 104, 64, bd, false);
            for y in 0..104 {
                let row = pic.y_row_mut(y as isize);
                for x in 0..128 {
                    let v8 = if x >= 64 {
                        if ((x ^ y) & 1) != 0 { 230u16 } else { 30u16 }
                    } else if y < 64 {
                        180u16
                    } else {
                        24u16
                    };
                    row[x] = v8 << sh;
                }
            }
            for y in 0..52 {
                pic.u_row_mut(y as isize)[..64].fill(128u16 << sh);
                pic.v_row_mut(y as isize)[..64].fill(128u16 << sh);
            }
            pic_pad_coded_area(&mut pic);
            pic
        };

        let pic8 = make_synth(8);
        let pic10 = make_synth(10);

        let (m1, bw1) = compute_vaq_qp_map(&pic8, 1, 1.0, 8).unwrap();
        let (m2, bw2) = compute_vaq_qp_map(&pic8, 2, 1.0, 8).unwrap();
        let (m3, bw3) = compute_vaq_qp_map(&pic8, 3, 1.0, 8).unwrap();
        let (m3_10, bw3_10) = compute_vaq_qp_map(&pic10, 3, 1.0, 10).unwrap();
        assert_eq!((bw1, bw2, bw3, bw3_10), (8, 8, 8, 8));
        assert_eq!(m3.len(), 8 * 7);
        assert_eq!(m3.as_slice(), m3_10.as_slice(), "8-bit vs 10-bit VAQ scaling must match");

        for &v in m1.iter().chain(m2.iter()) {
            assert!((-6..=6).contains(&v), "Mode 1/2 VAQ offset {v} out of [-6, 6]");
        }
        for &v in m3.iter() {
            assert!((-8..=6).contains(&v), "Mode 3 VAQ offset {v} out of [-8, 6]");
        }

        /* Direction checks: flat bright < 0, textured > 0, dark block strictly lower in Mode 3 vs Mode 2 */
        let idx_flat_bright = 1 * bw1 + 1; // (16, 16)
        let idx_flat_dark = 5 * bw1 + 1;   // (16, 80)
        let idx_textured = 1 * bw1 + 5;    // (80, 16)
        assert!(m1[idx_flat_bright] < 0 && m1[idx_textured] > 0);
        assert!(m2[idx_flat_bright] < 0 && m2[idx_textured] > 0);
        assert!(
            m3[idx_flat_dark] < m2[idx_flat_dark],
            "Mode 3 dark bias ({}) must be strictly below Mode 2 ({})",
            m3[idx_flat_dark],
            m2[idx_flat_dark]
        );
    }

    #[test]
    fn test_psy_rd_orig_prefix_matches_direct() {
        for bd in [8i32, 10i32] {
            let mut pic = make_pattern_pic(192, 128, bd, 13);
            pic_pad_coded_area(&mut pic);
            let (prefix, pw) = compute_orig_ac_prefix(&pic);

            for &(x, y, w, h) in &[
                (0usize, 0usize, 4usize, 4usize),
                (4, 8, 8, 16),
                (16, 12, 16, 16),
                (32, 0, 32, 64),
                (64, 64, 64, 64),
                (12, 20, 48, 24),
                (0, 0, 192, 128),
            ] {
                let got = orig_ac_energy_rect(&prefix, pw, x, y, w, h);
                let expected = ac_energy_u16(
                    &pic.y_buf[pic.y_offset(x as isize, y as isize)..],
                    pic.stride_y,
                    w,
                    h,
                ) as u64;
                assert_eq!(
                    got, expected,
                    "2D AC prefix mismatch bd={bd} rect=({x},{y},{w},{h})"
                );
            }
        }
    }

    #[test]
    fn test_opt522_vaq_psy_determinism_st_mt() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        let make_frame = |t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(256, 128, 64, 8, false);
            for y in 0..128 {
                let row = pic.y_row_mut(y as isize);
                for x in 0..256 {
                    let v = if x < 128 {
                        /* Smooth dark gradient region */
                        (20 + ((x + y + t * 2) >> 3)).min(90) as Pel
                    } else {
                        /* High-frequency textured region */
                        let sx = (x + t * 3) as i32;
                        let sy = (y + t * 2) as i32;
                        (60 + (((sx * 7 + sy * 5) ^ (sx * 3)) & 159)) as Pel
                    };
                    row[x] = v;
                }
            }
            for y in 0..64 {
                pic.u_row_mut(y as isize)[..128].fill(116);
                pic.v_row_mut(y as isize)[..128].fill(140);
            }
            pic.poi = t as i32;
            pic
        };

        let run_vaq_psy = |aq_mode: u8, psy_rd: f32, psy_rdoq: f32, threads: usize, simd: bool| -> (Vec<u8>, Vec<Pel>) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 128;
            cfg.lcu_size = 64;
            apply_preset_to_cfg(&mut cfg, Preset::Medium, Tune::Default);
            cfg.qp = 30;
            cfg.intra_period = 16;
            cfg.gop_size = 4;
            cfg.low_delay = false;
            cfg.lookahead = 0;
            cfg.scenecut_thresh = 0;
            cfg.aq_mode = aq_mode;
            cfg.aq_strength = 1.0;
            cfg.psy_rd = psy_rd;
            cfg.psy_rdoq = psy_rdoq;
            cfg.cudqp_enable = aq_mode > 0;
            cfg.esao_enable = true;
            cfg.alf_enable = true;
            cfg.ccsao_enable = false;
            cfg.emit_md5 = true;
            cfg.patch_cols = 2;
            cfg.patch_rows = 1;
            cfg.threads = threads;

            let mut enc = Avs3Encoder::new(&cfg).expect("create 5.2.2 VAQ+Psy encoder");
            let mut bs = Vec::new();
            let mut rec_all = Vec::new();
            let mut out = Vec::new();
            for t in 0..5 {
                let p = make_frame(t);
                if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                    if st.has_pkt {
                        bs.extend_from_slice(&out);
                    }
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                }
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => bs.extend_from_slice(&out),
                    _ => break,
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                }
            }
            while let Some(rec) = enc.pop_recon(true) {
                for y in 0..rec.height {
                    rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                }
            }
            set_simd_enabled(true);
            (bs, rec_all)
        };

        let (bs_off, _) = run_vaq_psy(0, 0.0, 0.0, 1, true);
        let (bs_t1, rec_t1) = run_vaq_psy(3, 1.0, 0.8, 1, true);
        let (bs_t4, rec_t4) = run_vaq_psy(3, 1.0, 0.8, 4, true);
        let (bs_s0, rec_s0) = run_vaq_psy(3, 1.0, 0.8, 1, false);
        assert_ne!(bs_off, bs_t1, "VAQ-3 + Psy-RD + Psy-RDOQ must alter bitstream vs off");
        assert_eq!(bs_t1, bs_t4, "5.2.2 VAQ+Psy RA-B Multi-Patch+FPP 4T vs 1T bitstream mismatch");
        assert_eq!(rec_t1, rec_t4, "5.2.2 VAQ+Psy RA-B Multi-Patch+FPP 4T vs 1T recon mismatch");
        assert_eq!(bs_t1, bs_s0, "5.2.2 VAQ+Psy SIMD vs scalar bitstream mismatch");
        assert_eq!(rec_t1, rec_s0, "5.2.2 VAQ+Psy SIMD vs scalar recon mismatch");
    }

    #[test]
    fn test_adaptive_chroma_qp_saturation_response() {
        let make_chroma_pic = |bd: i32, u_val8: u16, v_val8: u16, u_alt8: u16, v_alt8: u16| -> Avs3Pic {
            let sh = (bd - 8).max(0);
            let mut pic = Avs3Pic::new(128, 128, 64, bd, false);
            for y in 0..128 {
                pic.y_row_mut(y as isize)[..128].fill(128u16 << sh);
            }
            for y in 0..64 {
                {
                    let u = pic.u_row_mut(y as isize);
                    for x in 0..64 {
                        u[x] = (if ((x + y) & 1) == 0 { u_val8 } else { u_alt8 }) << sh;
                    }
                }
                {
                    let v = pic.v_row_mut(y as isize);
                    for x in 0..64 {
                        v[x] = (if ((x + y) & 1) == 0 { v_val8 } else { v_alt8 }) << sh;
                    }
                }
            }
            pic
        };

        for bd in [8i32, 10i32] {
            /* 1. Monochrome / neutral gray -> +2 on both planes */
            let gray = make_chroma_pic(bd, 128, 128, 128, 128);
            assert_eq!(compute_adaptive_chroma_qp_deltas(&gray, bd, 0, 0), (2, 2));

            /* 2. Moderate natural chroma (|c - 128| = 20, std = 0 -> score = 13.0 in [10, 22)) -> 0 */
            let nat = make_chroma_pic(bd, 148, 108, 148, 108);
            assert_eq!(compute_adaptive_chroma_qp_deltas(&nat, bd, 0, 0), (0, 0));

            /* 3. High-saturation red (Cb neutral, Cr heavily saturated) -> independent per-plane */
            let red = make_chroma_pic(bd, 128, 224, 128, 224);
            let (cb_r, cr_r) = compute_adaptive_chroma_qp_deltas(&red, bd, 0, 0);
            assert_eq!(cb_r, 2);
            assert!(cr_r <= -2 && cr_r >= -4, "expected negative Cr delta for saturated red, got {cr_r}");

            /* 4. High-saturation blue (Cb heavily saturated with high std, Cr neutral) */
            let blue = make_chroma_pic(bd, 236, 128, 212, 128);
            let (cb_b, cr_b) = compute_adaptive_chroma_qp_deltas(&blue, bd, 0, 0);
            assert!(cb_b <= -3 && cb_b >= -4, "expected strong negative Cb delta for saturated blue, got {cb_b}");
            assert_eq!(cr_b, 2);

            /* 5. Clamping strictly within [-16, 16] */
            assert_eq!(compute_adaptive_chroma_qp_deltas(&blue, bd, -15, 15), (-16, 16));
        }

        /* 6. Exact 8-bit == 10-bit parity */
        let p8 = make_chroma_pic(8, 210, 80, 190, 96);
        let p10 = make_chroma_pic(10, 210, 80, 190, 96);
        assert_eq!(
            compute_adaptive_chroma_qp_deltas(&p8, 8, -1, 1),
            compute_adaptive_chroma_qp_deltas(&p10, 10, -1, 1)
        );
    }

    #[test]
    fn test_opt523_2pass_and_chroma_determinism() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        let make_frame = |t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(192, 128, 64, 8, false);
            let hi = t >= 9;
            for y in 0..128 {
                let row = pic.y_row_mut(y as isize);
                for x in 0..192 {
                    row[x] = if hi {
                        let sx = (x + t * 5) as i32;
                        let sy = (y + t * 3) as i32;
                        (40 + (((sx * 7 + sy * 11) ^ (sx * 3)) & 175)) as Pel
                    } else {
                        (100 + (((x + y + t * 2) >> 2) & 31)) as Pel
                    };
                }
            }
            for y in 0..64 {
                let u_val = if hi { 205 } else { 128 };
                let v_val = if hi { 80 } else { 128 };
                pic.u_row_mut(y as isize)[..96].fill(u_val);
                pic.v_row_mut(y as isize)[..96].fill(v_val);
            }
            pic.poi = t as i32;
            pic
        };

        let run_pass = |pass: u8, stats_path: &str, threads: usize, simd: bool| -> (Vec<u8>, Vec<Pel>) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 192;
            cfg.height = 128;
            cfg.lcu_size = 64;
            cfg.fps = 30;
            apply_preset_to_cfg(&mut cfg, Preset::Veryfast, Tune::Default);
            cfg.qp = 30;
            cfg.intra_period = 32;
            cfg.gop_size = 4;
            cfg.low_delay = false;
            cfg.lookahead = 0;
            cfg.scenecut_thresh = 0;
            cfg.bitrate_kbps = 300;
            cfg.vbv_maxrate_kbps = 300;
            cfg.vbv_bufsize_kbits = 300;
            cfg.bbv_delay_enable = true;
            cfg.pass = pass;
            cfg.stats_path = Some(stats_path.to_string());
            cfg.qcomp = 0.60;
            cfg.chroma_qp_adapt = true;
            cfg.esao_enable = false;
            cfg.alf_enable = false;
            cfg.emit_md5 = true;
            cfg.patch_cols = 2;
            cfg.patch_rows = 1;
            cfg.threads = threads;

            let mut enc = Avs3Encoder::new(&cfg).expect("create 5.2.3 encoder");
            let mut bs = Vec::new();
            let mut rec_all = Vec::new();
            let mut out = Vec::new();
            for t in 0..17 {
                let p = make_frame(t);
                if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                    if st.has_pkt {
                        bs.extend_from_slice(&out);
                    }
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                }
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => bs.extend_from_slice(&out),
                    _ => break,
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                }
            }
            while let Some(rec) = enc.pop_recon(true) {
                for y in 0..rec.height {
                    rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                }
            }
            if pass == 1 {
                enc.write_pass1_stats().expect("write pass1 stats");
            }
            set_simd_enabled(true);
            (bs, rec_all)
        };

        let tmp_dir = std::env::temp_dir();
        let st1_path = tmp_dir
            .join(format!("avs3_523_p1_t1_{}.log", std::process::id()))
            .to_string_lossy()
            .into_owned();
        let st4_path = tmp_dir
            .join(format!("avs3_523_p1_t4_{}.log", std::process::id()))
            .to_string_lossy()
            .into_owned();

        let (p1_b1, p1_r1) = run_pass(1, &st1_path, 1, true);
        let (p1_b4, p1_r4) = run_pass(1, &st4_path, 4, true);
        assert_eq!(p1_b1, p1_b4, "Pass-1 4T vs 1T bitstream mismatch");
        assert_eq!(p1_r1, p1_r4, "Pass-1 4T vs 1T recon mismatch");
        let log1 = std::fs::read_to_string(&st1_path).expect("read p1 t1 log");
        let log4 = std::fs::read_to_string(&st4_path).expect("read p1 t4 log");
        assert_eq!(log1, log4, "Pass-1 stats file must be 0B identical between 1T and 4T");

        let (p2_b1, p2_r1) = run_pass(2, &st1_path, 1, true);
        let (p2_b4, p2_r4) = run_pass(2, &st1_path, 4, true);
        let (p2_sc, p2_rs) = run_pass(2, &st1_path, 1, false);
        assert!(!p2_b1.is_empty());
        assert_eq!(p2_b1, p2_b4, "Pass-2 4T vs 1T bitstream mismatch");
        assert_eq!(p2_r1, p2_r4, "Pass-2 4T vs 1T recon mismatch");
        assert_eq!(p2_b1, p2_sc, "Pass-2 SIMD vs scalar bitstream mismatch");
        assert_eq!(p2_r1, p2_rs, "Pass-2 SIMD vs scalar recon mismatch");

        let _ = std::fs::remove_file(&st1_path);
        let _ = std::fs::remove_file(&st4_path);
    }

    #[test]
    fn test_opt524_alf_history_st_mt_fpp_0b_exact() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        let make_frame = |t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(256, 256, 64, 8, false);
            for y in 0..256 {
                let row = pic.y_row_mut(y as isize);
                for x in 0..256 {
                    let sx = (x + t * 3) as i32;
                    let sy = (y + t * 2) as i32;
                    let edge = if ((sx / 16) ^ (sy / 16)) & 1 != 0 { 170 } else { 85 };
                    let tex = (((sx * 5 + sy * 3) & 31) as i32) - 16;
                    row[x] = (edge + tex).clamp(16, 240) as Pel;
                }
            }
            for y in 0..128 {
                {
                    let u = pic.u_row_mut(y as isize);
                    for x in 0..128 {
                        u[x] = (110 + (((x + y + t) & 31) as u16)) as Pel;
                    }
                }
                {
                    let v = pic.v_row_mut(y as isize);
                    for x in 0..128 {
                        v[x] = (146 - (((x + y + t) & 31) as u16)) as Pel;
                    }
                }
            }
            pic.poi = t as i32;
            pic
        };

        let run_case = |patch_cols: usize, patch_rows: usize, threads: usize, simd: bool| -> (Vec<u8>, Vec<Pel>) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 256;
            cfg.lcu_size = 64;
            apply_preset_to_cfg(&mut cfg, Preset::Fast, Tune::Default);
            cfg.qp = 32;
            cfg.intra_period = 32;
            cfg.gop_size = 8;
            cfg.low_delay = false;
            cfg.lookahead = 0;
            cfg.scenecut_thresh = 0;
            cfg.dbf_enable = true;
            cfg.esao_enable = true;
            cfg.ccsao_enable = true;
            cfg.alf_enable = true;
            cfg.ealf_enable = true;
            cfg.chroma_qp_adapt = true;
            cfg.emit_md5 = true;
            cfg.patch_cols = patch_cols;
            cfg.patch_rows = patch_rows;
            cfg.threads = threads;

            let mut enc = Avs3Encoder::new(&cfg).expect("create 5.2.4 EALF+history encoder");
            let mut bs = Vec::new();
            let mut rec_all = Vec::new();
            let mut out = Vec::new();
            for t in 0..10 {
                let p = make_frame(t);
                if let Some(st) = enc.encode(Some(&p), &mut out).unwrap() {
                    if st.has_pkt {
                        bs.extend_from_slice(&out);
                    }
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                    for y in 0..(rec.height >> 1) {
                        rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                        rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                    }
                }
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => bs.extend_from_slice(&out),
                    _ => break,
                }
                while let Some(rec) = enc.pop_recon(false) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                    for y in 0..(rec.height >> 1) {
                        rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                        rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                    }
                }
            }
            while let Some(rec) = enc.pop_recon(true) {
                for y in 0..rec.height {
                    rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                }
                for y in 0..(rec.height >> 1) {
                    rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                    rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                }
            }
            set_simd_enabled(true);
            (bs, rec_all)
        };

        /* 1. Pure 1x1 FPP (RA-B GOP-8, EALF+ESAO+CCSAO+AlfHistory): 1T == 4T and SIMD == scalar */
        let (b1_1x1, r1_1x1) = run_case(1, 1, 1, true);
        let (b4_1x1, r4_1x1) = run_case(1, 1, 4, true);
        let (bs_1x1, rs_1x1) = run_case(1, 1, 1, false);
        assert!(!b1_1x1.is_empty());
        assert_eq!(b1_1x1, b4_1x1, "5.2.4 1x1 FPP 4T vs 1T bitstream mismatch");
        assert_eq!(r1_1x1, r4_1x1, "5.2.4 1x1 FPP 4T vs 1T recon mismatch");
        assert_eq!(b1_1x1, bs_1x1, "5.2.4 1x1 SIMD vs scalar bitstream mismatch");
        assert_eq!(r1_1x1, rs_1x1, "5.2.4 1x1 SIMD vs scalar recon mismatch");

        /* 2. 2x2 Multi-Patch + FPP (RA-B GOP-8, EALF+ESAO+CCSAO+AlfHistory): 1T == 4T */
        let (b1_2x2, r1_2x2) = run_case(2, 2, 1, true);
        let (b4_2x2, r4_2x2) = run_case(2, 2, 4, true);
        assert_eq!(b1_2x2, b4_2x2, "5.2.4 2x2 Multi-Patch+FPP 4T vs 1T bitstream mismatch");
        assert_eq!(r1_2x2, r4_2x2, "5.2.4 2x2 Multi-Patch+FPP 4T vs 1T recon mismatch");
    }

    #[test]
    fn test_opt531_row_mt_0b_exact_ldp_ai_rab() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        let make_natural_frame = |t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(256, 256, 64, 8, false);
            for y in 0..256 {
                let row = pic.y_row_mut(y as isize);
                for x in 0..256 {
                    let sx = (x + t * 5) as i32;
                    let sy = (y + t * 3) as i32;
                    let base = if x < 128 {
                        40 + ((sx + sy) & 63)
                    } else {
                        110 + (((sx * 7 + sy * 5) ^ (sx >> 2)) & 95)
                    };
                    row[x] = base.clamp(16, 240) as Pel;
                }
            }
            for y in 0..128 {
                {
                    let u = pic.u_row_mut(y as isize);
                    for x in 0..128 {
                        u[x] = (108 + (((x * 3 + y + t * 2) & 31) as u16)) as Pel;
                    }
                }
                {
                    let v = pic.v_row_mut(y as isize);
                    for x in 0..128 {
                        v[x] = (148 - (((x + y * 2 + t) & 31) as u16)) as Pel;
                    }
                }
            }
            pic.poi = t as i32;
            pic
        };

        let make_scc_frame = |t: usize| -> Avs3Pic {
            let mut pic = Avs3Pic::new(256, 256, 64, 8, false);
            for y in 0..256 {
                let row = pic.y_row_mut(y as isize);
                for x in 0..256 {
                    /* Repeating 16x16 UI-like glyph tiles + flat palette runs for IBC/ISC-OS/ISC-EVS */
                    let tx = (x + t * 4) & 15;
                    let ty = (y + t * 2) & 15;
                    let val = if tx == 0 || ty == 0 {
                        220
                    } else if (tx == ty || tx + ty == 15) && (tx > 2 && tx < 13) {
                        36
                    } else if y & 32 != 0 {
                        184
                    } else {
                        64 + (((tx >> 2) + (ty >> 2)) * 28)
                    };
                    row[x] = val as Pel;
                }
            }
            for y in 0..128 {
                {
                    let u = pic.u_row_mut(y as isize);
                    for x in 0..128 {
                        u[x] = if ((x >> 3) ^ (y >> 3)) & 1 == 0 { 112 } else { 144 };
                    }
                }
                {
                    let v = pic.v_row_mut(y as isize);
                    for x in 0..128 {
                        v[x] = if (x >> 4) & 1 == 0 { 120 } else { 136 };
                    }
                }
            }
            pic.poi = t as i32;
            pic
        };

        let run_seq = |cfg_base: &Avs3Cfg, frames: &[Avs3Pic], threads: usize, simd: bool| -> (Vec<u8>, Vec<Pel>) {
            set_simd_enabled(simd);
            let mut cfg = cfg_base.clone();
            cfg.threads = threads;
            let mut enc = Avs3Encoder::new(&cfg).expect("create 5.3.1 Row-MT encoder");
            let mut bs = Vec::new();
            let mut rec_all = Vec::new();
            let mut out = Vec::new();

            let drain_recon = |enc: &mut Avs3Encoder, rec_all: &mut Vec<Pel>, force_all: bool| {
                while let Some(rec) = enc.pop_recon(force_all) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                    for y in 0..(rec.height >> 1) {
                        rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                        rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                    }
                }
            };

            for p in frames {
                if let Some(st) = enc.encode(Some(p), &mut out).unwrap() {
                    if st.has_pkt {
                        bs.extend_from_slice(&out);
                    }
                }
                drain_recon(&mut enc, &mut rec_all, false);
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => bs.extend_from_slice(&out),
                    _ => break,
                }
                drain_recon(&mut enc, &mut rec_all, false);
            }
            drain_recon(&mut enc, &mut rec_all, true);
            set_simd_enabled(true);
            (bs, rec_all)
        };

        let nat4: Vec<Avs3Pic> = (0..4).map(make_natural_frame).collect();
        let nat10: Vec<Avs3Pic> = (0..10).map(make_natural_frame).collect();
        let scc2: Vec<Avs3Pic> = (0..2).map(make_scc_frame).collect();

        /* Case 1: LD-P 256x256 lcu=64 with ESAO+CCSAO+EALF+CUDQP+VAQ3+Psy-RD (Row-MT two-stage) */
        {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 256;
            cfg.lcu_size = 64;
            apply_preset_to_cfg(&mut cfg, Preset::Fast, Tune::Default);
            cfg.qp = 30;
            cfg.intra_period = 16;
            cfg.gop_size = 1;
            cfg.low_delay = true;
            cfg.lookahead = 0;
            cfg.scenecut_thresh = 0;
            cfg.patch_cols = 1;
            cfg.patch_rows = 1;
            cfg.row_mt = true;
            cfg.esao_enable = true;
            cfg.ccsao_enable = true;
            cfg.alf_enable = true;
            cfg.ealf_enable = true;
            cfg.cudqp_enable = true;
            cfg.cu_qp_group_size_log2 = 6;
            cfg.aq_mode = 3;
            cfg.aq_strength = 1.0;
            cfg.psy_rd = 0.8;
            cfg.emit_md5 = true;

            let (b1, r1) = run_seq(&cfg, &nat4, 1, true);
            let (b4, r4) = run_seq(&cfg, &nat4, 4, true);
            let (bs, rs) = run_seq(&cfg, &nat4, 1, false);
            assert!(!b1.is_empty());
            assert_eq!(b1, b4, "5.3.1 Case 1 LD-P Row-MT 4T vs 1T bitstream mismatch");
            assert_eq!(r1, r4, "5.3.1 Case 1 LD-P Row-MT 4T vs 1T recon mismatch");
            assert_eq!(b1, bs, "5.3.1 Case 1 LD-P Row-MT SIMD vs scalar bitstream mismatch");
            assert_eq!(r1, rs, "5.3.1 Case 1 LD-P Row-MT SIMD vs scalar recon mismatch");
        }

        /* Case 2: LD-P 256x256 lcu=64 with CBR+CUDQP+BBV (Row-MT direct !two_stage_lf path) */
        {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 256;
            cfg.lcu_size = 64;
            apply_preset_to_cfg(&mut cfg, Preset::Fast, Tune::Default);
            cfg.intra_period = 16;
            cfg.gop_size = 1;
            cfg.low_delay = true;
            cfg.lookahead = 0;
            cfg.scenecut_thresh = 0;
            cfg.patch_cols = 1;
            cfg.patch_rows = 1;
            cfg.row_mt = true;
            cfg.esao_enable = false;
            cfg.ccsao_enable = false;
            cfg.alf_enable = false;
            cfg.ealf_enable = false;
            cfg.cudqp_enable = true;
            cfg.cu_qp_group_size_log2 = 6;
            cfg.bitrate_kbps = 350;
            cfg.vbv_maxrate_kbps = 350;
            cfg.vbv_bufsize_kbits = 350;
            cfg.bbv_delay_enable = true;
            cfg.emit_md5 = true;

            let (b1, r1) = run_seq(&cfg, &nat4, 1, true);
            let (b4, r4) = run_seq(&cfg, &nat4, 4, true);
            let (bs, rs) = run_seq(&cfg, &nat4, 1, false);
            assert!(!b1.is_empty());
            assert_eq!(b1, b4, "5.3.1 Case 2 LD-P CBR+BBV Row-MT 4T vs 1T bitstream mismatch");
            assert_eq!(r1, r4, "5.3.1 Case 2 LD-P CBR+BBV Row-MT 4T vs 1T recon mismatch");
            assert_eq!(b1, bs, "5.3.1 Case 2 LD-P CBR+BBV Row-MT SIMD vs scalar bitstream mismatch");
            assert_eq!(r1, rs, "5.3.1 Case 2 LD-P CBR+BBV Row-MT SIMD vs scalar recon mismatch");
        }

        /* Case 3: AI 256x256 lcu=64 with IBC+ISC OS+ISC EVS+ESAO+ALF (Row-MT direct on AI!) */
        {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 256;
            cfg.lcu_size = 64;
            apply_preset_to_cfg(&mut cfg, Preset::Fast, Tune::Scc);
            cfg.qp = 28;
            cfg.intra_period = 1;
            cfg.gop_size = 1;
            cfg.low_delay = true;
            cfg.lookahead = 0;
            cfg.patch_cols = 1;
            cfg.patch_rows = 1;
            cfg.row_mt = true;
            cfg.frame_threads = false; // Force encode_single_patch_row_mt on AI!
            cfg.ibc_enable = true;
            cfg.isc_enable = true;
            cfg.isc_evs_enable = true;
            cfg.num_intra_hmvp_cand = 12;
            cfg.esao_enable = true;
            cfg.ccsao_enable = false;
            cfg.alf_enable = true;
            cfg.ealf_enable = false;
            cfg.emit_md5 = true;

            let (b1, r1) = run_seq(&cfg, &scc2, 1, true);
            let (b4, r4) = run_seq(&cfg, &scc2, 4, true);
            let (bs, rs) = run_seq(&cfg, &scc2, 1, false);
            assert!(!b1.is_empty());
            assert_eq!(b1, b4, "5.3.1 Case 3 AI IBC+ISC+EVS Row-MT 4T vs 1T bitstream mismatch");
            assert_eq!(r1, r4, "5.3.1 Case 3 AI IBC+ISC+EVS Row-MT 4T vs 1T recon mismatch");
            assert_eq!(b1, bs, "5.3.1 Case 3 AI IBC+ISC+EVS Row-MT SIMD vs scalar bitstream mismatch");
            assert_eq!(r1, rs, "5.3.1 Case 3 AI IBC+ISC+EVS Row-MT SIMD vs scalar recon mismatch");
        }

        /* Case 4: RA-B GOP-8 256x256 lcu=64 with Row-MT + FPP (1x1) */
        {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 256;
            cfg.lcu_size = 64;
            apply_preset_to_cfg(&mut cfg, Preset::Fast, Tune::Default);
            cfg.qp = 32;
            cfg.intra_period = 32;
            cfg.gop_size = 8;
            cfg.low_delay = false;
            cfg.lookahead = 0;
            cfg.scenecut_thresh = 0;
            cfg.patch_cols = 1;
            cfg.patch_rows = 1;
            cfg.row_mt = true;
            cfg.frame_threads = true;
            cfg.esao_enable = true;
            cfg.alf_enable = true;
            cfg.ealf_enable = false;
            cfg.emit_md5 = true;

            let (b1, r1) = run_seq(&cfg, &nat10, 1, true);
            let (b4, r4) = run_seq(&cfg, &nat10, 4, true);
            let (bs, rs) = run_seq(&cfg, &nat10, 1, false);
            assert!(!b1.is_empty());
            assert_eq!(b1, b4, "5.3.1 Case 4 RA-B Row-MT+FPP 4T vs 1T bitstream mismatch");
            assert_eq!(r1, r4, "5.3.1 Case 4 RA-B Row-MT+FPP 4T vs 1T recon mismatch");
            assert_eq!(b1, bs, "5.3.1 Case 4 RA-B Row-MT+FPP SIMD vs scalar bitstream mismatch");
            assert_eq!(r1, rs, "5.3.1 Case 4 RA-B Row-MT+FPP SIMD vs scalar recon mismatch");
        }
    }

    #[test]
    fn test_opt531_ai_frame_threads_0b_exact() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        let frames: Vec<Avs3Pic> = (0..10)
            .map(|t| {
                let mut pic = Avs3Pic::new(256, 128, 64, 8, false);
                for y in 0..128 {
                    let row = pic.y_row_mut(y as isize);
                    for x in 0..256 {
                        let sx = (x + t * 7) as i32;
                        let sy = (y + t * 5) as i32;
                        let v = (32 + (((sx * 3 + sy * 5) ^ (t as i32 * 13)) & 191)) as Pel;
                        row[x] = v;
                    }
                }
                for y in 0..64 {
                    {
                        let u = pic.u_row_mut(y as isize);
                        for x in 0..128 {
                            u[x] = (104 + (((x + y + t * 3) & 47) as u16)) as Pel;
                        }
                    }
                    {
                        let v = pic.v_row_mut(y as isize);
                        for x in 0..128 {
                            v[x] = (152 - (((x * 2 + y + t) & 47) as u16)) as Pel;
                        }
                    }
                }
                pic.poi = t as i32;
                pic
            })
            .collect();

        let run_ai = |preset: Preset,
                      patch_cols: usize,
                      patch_rows: usize,
                      with_lf: bool,
                      repeat_hdr: bool,
                      threads: usize,
                      simd: bool|
         -> (Vec<u8>, Vec<Pel>, usize) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 128;
            cfg.lcu_size = 64;
            apply_preset_to_cfg(&mut cfg, preset, Tune::Default);
            cfg.qp = 30;
            cfg.intra_period = 1;
            cfg.gop_size = 1;
            cfg.low_delay = true;
            cfg.lookahead = 0;
            cfg.patch_cols = patch_cols;
            cfg.patch_rows = patch_rows;
            cfg.frame_threads = true;
            cfg.esao_enable = with_lf;
            cfg.ccsao_enable = false;
            cfg.alf_enable = with_lf;
            cfg.ealf_enable = false;
            cfg.repeat_headers = repeat_hdr;
            cfg.emit_md5 = true;
            cfg.threads = threads;

            let mut enc = Avs3Encoder::new(&cfg).expect("create 5.3.1 AI Frame-MT encoder");
            let mut bs = Vec::new();
            let mut rec_all = Vec::new();
            let mut out = Vec::new();
            let mut n_pkts = 0usize;
            let mut n_recs = 0usize;

            let drain_recon = |enc: &mut Avs3Encoder,
                               rec_all: &mut Vec<Pel>,
                               n_recs: &mut usize,
                               force_all: bool| {
                while let Some(rec) = enc.pop_recon(force_all) {
                    assert_eq!(rec.poi, *n_recs as i32, "AI recon POI order mismatch");
                    *n_recs += 1;
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                    for y in 0..(rec.height >> 1) {
                        rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                        rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                    }
                }
            };

            for p in &frames {
                if let Some(st) = enc.encode(Some(p), &mut out).unwrap() {
                    assert!(st.has_pkt);
                    assert_eq!(st.doi, n_pkts as i32);
                    assert_eq!(st.poi, n_pkts as i32);
                    bs.extend_from_slice(&out);
                    n_pkts += 1;
                }
                drain_recon(&mut enc, &mut rec_all, &mut n_recs, false);
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => {
                        assert_eq!(st.doi, n_pkts as i32);
                        assert_eq!(st.poi, n_pkts as i32);
                        bs.extend_from_slice(&out);
                        n_pkts += 1;
                    }
                    _ => break,
                }
                drain_recon(&mut enc, &mut rec_all, &mut n_recs, false);
            }
            drain_recon(&mut enc, &mut rec_all, &mut n_recs, true);
            assert_eq!(n_pkts, 10, "expected 10 AI packets");
            assert_eq!(n_recs, 10, "expected 10 AI recons");
            set_simd_enabled(true);
            (bs, rec_all, n_pkts)
        };

        /* 1. 1x1 AI 10f with --frame-threads 1 --row-mt 1 --esao 1 --alf 1: 1T == 4T == scalar */
        let (b1, r1, _) = run_ai(Preset::Fast, 1, 1, true, false, 1, true);
        let (b4, r4, _) = run_ai(Preset::Fast, 1, 1, true, false, 4, true);
        let (bs, rs, _) = run_ai(Preset::Fast, 1, 1, true, false, 1, false);
        assert_eq!(b1, b4, "5.3.1 AI 1x1 LF Frame-MT 4T vs 1T bitstream mismatch");
        assert_eq!(r1, r4, "5.3.1 AI 1x1 LF Frame-MT 4T vs 1T recon mismatch");
        assert_eq!(b1, bs, "5.3.1 AI 1x1 LF Frame-MT SIMD vs scalar bitstream mismatch");
        assert_eq!(r1, rs, "5.3.1 AI 1x1 LF Frame-MT SIMD vs scalar recon mismatch");

        /* 2. 2x2 Multi-Patch AI 10f with repeat_headers + ESAO + ALF: 1T == 4T */
        let (b1_2x2, r1_2x2, _) = run_ai(Preset::Fast, 2, 2, true, true, 1, true);
        let (b4_2x2, r4_2x2, _) = run_ai(Preset::Fast, 2, 2, true, true, 4, true);
        assert_eq!(b1_2x2, b4_2x2, "5.3.1 AI 2x2 LF+RH Frame-MT 4T vs 1T bitstream mismatch");
        assert_eq!(r1_2x2, r4_2x2, "5.3.1 AI 2x2 LF+RH Frame-MT 4T vs 1T recon mismatch");

        /* 3. Ultrafast single-pass AI 10f (!two_stage_lf): 1T == 4T */
        let (b1_uf, r1_uf, _) = run_ai(Preset::Ultrafast, 1, 1, false, false, 1, true);
        let (b4_uf, r4_uf, _) = run_ai(Preset::Ultrafast, 1, 1, false, false, 4, true);
        assert_eq!(b1_uf, b4_uf, "5.3.1 AI Ultrafast single-pass Frame-MT 4T vs 1T bitstream mismatch");
        assert_eq!(r1_uf, r4_uf, "5.3.1 AI Ultrafast single-pass Frame-MT 4T vs 1T recon mismatch");
    }

    #[test]
    fn test_opt532_parallel_lookahead_0b_exact() {
        use crate::preset::{apply_preset_to_cfg, Tune};
        use crate::simd::set_simd_enabled;

        let make_scene_frame = |w: usize, h: usize, bd: i32, t: usize, scene2: bool| -> Avs3Pic {
            let mut pic = Avs3Pic::new(w, h, 64, bd, false);
            let max_v = ((1u32 << bd) - 1) as Pel;
            let shift = (bd - 8) as u32;
            for y in 0..h {
                let row = pic.y_row_mut(y as isize);
                for x in 0..w {
                    let v8 = if !scene2 {
                        let sx = (x + t * 8) as i32;
                        let sy = (y + t * 4) as i32;
                        let checker = if ((sx / 24) ^ (sy / 24)) & 1 != 0 { 176 } else { 64 };
                        (checker + (((sx * 3 + sy * 5) & 31) - 16)).clamp(16, 240) as u32
                    } else {
                        let sx = (x + t * 6) as i32;
                        let sy = (y + t * 10) as i32;
                        let stripes = if ((sx + sy) / 12) & 1 != 0 { 220 } else { 28 };
                        (stripes + (((sx * 7 ^ sy * 11) & 15) - 8)).clamp(16, 240) as u32
                    };
                    row[x] = ((v8 << shift) as Pel).min(max_v);
                }
            }
            for y in 0..(h >> 1) {
                {
                    let u = pic.u_row_mut(y as isize);
                    for x in 0..(w >> 1) {
                        let u8v = if !scene2 { 112 + ((x + y + t) & 15) } else { 148 - ((x + y) & 15) };
                        u[x] = (((u8v as u32) << shift) as Pel).min(max_v);
                    }
                }
                {
                    let v = pic.v_row_mut(y as isize);
                    for x in 0..(w >> 1) {
                        let v8v = if !scene2 { 140 - ((x + t) & 15) } else { 104 + ((y + t) & 15) };
                        v[x] = (((v8v as u32) << shift) as Pel).min(max_v);
                    }
                }
            }
            pic.poi = t as i32;
            pic
        };

        /* 1. Direct HalfResAnalyzer 0-LSB check (640x384, 8-bit & 10-bit, 1T vs 4T & SIMD vs Scalar) */
        let pool4 = Avs3ThreadPool::new(4).expect("pool4");
        for bd in [8, 10] {
            let seq: Vec<Arc<Avs3Pic>> = (0..6)
                .map(|t| Arc::new(make_scene_frame(640, 384, bd, t, t >= 3)))
                .collect();

            let run_an = |use_pool: bool, simd: bool| -> Vec<(ScenecutStats, u64, Vec<u32>, Vec<u32>, Vec<i16>, Vec<i16>)> {
                set_simd_enabled(simd);
                let mut an = HalfResAnalyzer::new(640, 384, true);
                let nb = an.bw * an.bh;
                let mut out = Vec::with_capacity(seq.len());
                for p in &seq {
                    let mut ic = vec![0u32; nb];
                    let mut inter = vec![0u32; nb];
                    let mut mvx = vec![0i16; nb];
                    let mut mvy = vec![0i16; nb];
                    let (st, cplx) = an.analyze_frame(
                        p,
                        Some(&mut ic),
                        Some(&mut inter),
                        Some(&mut mvx),
                        Some(&mut mvy),
                        if use_pool { Some(&pool4) } else { None },
                    );
                    out.push((st, cplx.to_bits(), ic, inter, mvx, mvy));
                }
                set_simd_enabled(true);
                out
            };

            let r_1t = run_an(false, true);
            let r_4t = run_an(true, true);
            let r_sc = run_an(false, false);
            assert_eq!(r_1t, r_4t, "5.3.2 HalfResAnalyzer {bd}b 4T vs 1T 0-LSB mismatch");
            assert_eq!(r_1t, r_sc, "5.3.2 HalfResAnalyzer {bd}b SIMD vs scalar 0-LSB mismatch");
            assert!(
                r_1t[1].4.iter().any(|&v| v != 0) || r_1t[1].5.iter().any(|&v| v != 0),
                "5.3.2 HalfResAnalyzer {bd}b expected non-zero half-res MVs on moving frame"
            );
            assert!(
                eval_scenecut(r_1t[3].0, 3, 32, 40),
                "5.3.2 HalfResAnalyzer {bd}b expected scenecut detection at frame 3"
            );
        }

        /* 2. End-to-end --crf 26 --cutree 1 --lookahead 8 --scenecut 40 --gop 8: 1T == 4T == scalar + pic_pool reuse */
        let e2e_frames: Vec<Avs3Pic> = (0..14)
            .map(|t| make_scene_frame(256, 192, 8, t, t >= 7))
            .collect();

        let run_e2e = |threads: usize, simd: bool| -> (Vec<u8>, Vec<Pel>, usize) {
            set_simd_enabled(simd);
            let mut cfg = Avs3Cfg::default();
            cfg.width = 256;
            cfg.height = 192;
            cfg.lcu_size = 64;
            apply_preset_to_cfg(&mut cfg, Preset::Veryfast, Tune::Default);
            cfg.crf = Some(26.0);
            cfg.cutree = true;
            cfg.cudqp_enable = true;
            cfg.lookahead = 8;
            cfg.scenecut_thresh = 40;
            cfg.dynamic_gop = true;
            cfg.gop_size = 8;
            cfg.intra_period = 32;
            cfg.low_delay = false;
            cfg.patch_cols = 1;
            cfg.patch_rows = 1;
            cfg.emit_md5 = true;
            cfg.threads = threads;

            let mut enc = Avs3Encoder::new(&cfg).expect("create 5.3.2 parallel lookahead encoder");
            let mut bs = Vec::new();
            let mut rec_all = Vec::new();
            let mut out = Vec::new();

            let drain_recon = |enc: &mut Avs3Encoder, rec_all: &mut Vec<Pel>, force_all: bool| {
                while let Some(rec) = enc.pop_recon(force_all) {
                    for y in 0..rec.height {
                        rec_all.extend_from_slice(&rec.y_row(y as isize)[..rec.width]);
                    }
                    for y in 0..(rec.height >> 1) {
                        rec_all.extend_from_slice(&rec.u_row(y as isize)[..(rec.width >> 1)]);
                        rec_all.extend_from_slice(&rec.v_row(y as isize)[..(rec.width >> 1)]);
                    }
                }
            };

            for p in &e2e_frames {
                if let Some(st) = enc.encode(Some(p), &mut out).unwrap() {
                    if st.has_pkt {
                        bs.extend_from_slice(&out);
                    }
                }
                drain_recon(&mut enc, &mut rec_all, false);
            }
            loop {
                match enc.encode(None, &mut out).unwrap() {
                    Some(st) if st.has_pkt => bs.extend_from_slice(&out),
                    _ => break,
                }
                drain_recon(&mut enc, &mut rec_all, false);
            }
            drain_recon(&mut enc, &mut rec_all, true);
            let pool_len = enc.la_queue.pic_pool.len();
            set_simd_enabled(true);
            (bs, rec_all, pool_len)
        };

        let (b1, r1, p1) = run_e2e(1, true);
        let (b4, r4, p4) = run_e2e(4, true);
        let (bs, rs, _) = run_e2e(1, false);
        assert!(!b1.is_empty());
        assert!(p1 > 0 && p4 > 0, "5.3.2 expected LookaheadQueue::pic_pool reuse (p1={p1}, p4={p4})");
        assert_eq!(b1, b4, "5.3.2 E2E parallel lookahead 4T vs 1T bitstream mismatch");
        assert_eq!(r1, r4, "5.3.2 E2E parallel lookahead 4T vs 1T recon mismatch");
        assert_eq!(b1, bs, "5.3.2 E2E parallel lookahead SIMD vs scalar bitstream mismatch");
        assert_eq!(r1, rs, "5.3.2 E2E parallel lookahead SIMD vs scalar recon mismatch");
    }
}
