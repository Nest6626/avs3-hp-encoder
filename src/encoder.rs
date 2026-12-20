//! Top-level AVS3 High Profile Encoder Pipeline (T/AI 109.2-2021):
//! - All-Intra (`0x30` 8-bit & `0x32` 10-bit), Low-Delay P (LD-P), and Random-Access B (RA-B)
//! - Normative Coding Tree RDO Search (QT / BT / EQT / `CHROMA_NOT_SPLIT` / `CONS_PRED`)
//! - Two-phase deterministic LCU encoding (Phase 1 RDO plan -> Phase 2 exact replay commit)
//! - Multi-patch support, CUDQP support, In-Loop Deblocking Filter, and DPB/RPL management.

use std::collections::VecDeque;

use crate::bitstream::Bitstream;
use crate::cabac_syntax::{
    awp_index_max_val, cabac_encode_cu_with_isc, cabac_encode_intra_chroma_mode,
    cabac_encode_intra_luma_mode, cabac_encode_lcu_end, cabac_encode_lcu_hdr,
    cabac_encode_lcu_loop_filter_flags, cabac_encode_split, child_size_occur4, cudqp_on_node,
    get_allowed_splits, need_cons_pred_mode, sbt_dir, sbt_info_pack, sbt_is_enabled, sbt_pos,
    sbt_quad, smvd_apply_flag, CudqpState,
};
use crate::deblock::deblock_pic;
use crate::loop_filter::{alf_encode_picture, ccsao_encode_picture, esao_encode_picture};
use crate::dpb::{
    dpb_build_rpl_ldp, dpb_build_rpl_rab, dpb_init, dpb_insert_pic, dpb_pop_output,
    dpb_take_free_slot, dpb_update_before_pic,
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
    is_isc_cu_valid, isc_fill_scu_sv_map, isc_os_predict_cu, isc_os_search_cu_into,
    isc_update_intra_hmvp, IscSearchScratch,
};
use crate::inter_mc::{
    apply_bgc_block, apply_bio_block, apply_obmc_block, awp_blend_chroma, awp_blend_luma,
    awp_derive_weights_into, inter_pred_cu_scratch, mc_affine_block, mc_affine_block_bgc,
    mc_chroma_uni_with_tmp, mc_dmvr_block, mc_luma_bio_grad, mc_luma_uni_with_tmp,
    me_refine_bi_fast, me_search_smvd_fast, me_search_uni_fast, mv_respects_max_ref_x,
    refs_dmvr_symmetric, refs_opposite_sides, MeScratch,
};
use crate::intra_pred::{
    chroma_mode_to_syntax, derive_mpm, get_chroma_ref, get_luma_ref, pred_chroma_with_ref,
    pred_luma_with_ref, IntraRef,
};
use crate::maec::{MaecEncoder, MaecRdoState};
use crate::md5::md5_pic_coded_u16;
use crate::mvp::{
    affine_amvr_shift, apply_umve_offset, awp_effective_index, check_affine_cand_memory_access,
    check_affine_memory_access, derive_affine_merge_cands, derive_affine_mvp,
    derive_affine_subblock_mvs, derive_awp_cand_list, derive_mvp, derive_mvp_with_amvr,
    derive_obmc_neighbor_motions, derive_skip_direct_cand_at, derive_skip_direct_cands,
    derive_umve_bases, derive_umve_cand, resolve_awp_pair, store_cu_motion,
    store_cu_motion_affine, store_cu_motion_awp, AwpMotion, HmvpTable, MotionCand, ObmcUniMotion,
};
use crate::preset::{resolve_threads, Preset, PresetParams};
use crate::quant::{
    dequant_block, quant_block, quant_block_rdoq, recon_block, satd, sse, sub_block, tq_block,
};
use crate::rc::RateControl;
use crate::simd::{sad_u16, sad_u8};
use crate::tables::derive_chroma_qp;
use crate::transform::{fwd_trans_2d, inv_trans_2d, TrType};
use crate::types::{
    clip3, clip_pel, is_inter_mode, is_intra_like, rounding_shift, AlfPicParam, Avs3Cfg,
    Avs3PatchHdr, Avs3Pic, Avs3PicHdr, Avs3Sqh, CcsaoPicParam, Coeff, ConsPred, CuInfo, Dpb,
    EncStat, EsaoPicParam, InterDir, IscPart, Mv, Pel, PicType, PredMode, Res, SplitMode, TreeComp,
    AVS3_MAX_LCU_SIZE, CHROMA_BI, CHROMA_DC, CHROMA_DM, CHROMA_HOR, CHROMA_TSCPM, CHROMA_TSCPM_L,
    CHROMA_TSCPM_LT, CHROMA_TSCPM_T, CHROMA_VER, COMP_U, COMP_V, INTRA_BI, INTRA_DC, INTRA_HOR,
    INTRA_PCM, INTRA_PLANE, INTRA_VER, NUM_INTRA_MODES,
};
use crate::yuv_io::{pic_pad_border, pic_pad_coded_area};

const MAX_GOP_BUF: usize = 16;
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
    pic: Avs3Pic,
    poi: i32,
    temporal_id: u8,
    pic_type: PicType,
    qp_offset: i32,
    lookahead_cplx: Option<f64>,
    cutree_qp_off: Vec<i8>,
}

impl GopSlot {
    fn new(width: usize, height: usize, lcu_size: usize, bit_depth: i32) -> Self {
        Self {
            pic: Avs3Pic::new(width, height, lcu_size, bit_depth, false),
            poi: 0,
            temporal_id: 0,
            pic_type: PicType::I,
            qp_offset: 0,
            lookahead_cplx: None,
            cutree_qp_off: Vec::new(),
        }
    }
}

/// Half-resolution frame entry buffered in `LookaheadQueue` for CRF complexity
/// estimation and backward Cutree temporal propagation.
struct LookaheadFrame {
    pic: Avs3Pic,
    poi: i32,
    half_y: Vec<u8>,
    intra_cost: Vec<u32>,
    inter_cost: Vec<u32>,
    mv_x: Vec<i16>,
    mv_y: Vec<i16>,
    frame_cplx: f64,
    cutree_qp_off: Vec<i8>,
}

struct LookaheadQueue {
    depth: usize,
    cutree_enable: bool,
    hw: usize,
    hh: usize,
    bw: usize,
    bh: usize,
    queue: VecDeque<LookaheadFrame>,
    prev_half_y: Vec<u8>,
    has_prev_half: bool,
    prop_scratch: Vec<Vec<f64>>,
}

impl LookaheadQueue {
    fn new(depth: usize, cutree_enable: bool, coded_w: usize, coded_h: usize) -> Self {
        let hw = (coded_w >> 1).max(16);
        let hh = (coded_h >> 1).max(16);
        let bw = (coded_w + 31) >> 5;
        let bh = (coded_h + 31) >> 5;
        Self {
            depth,
            cutree_enable,
            hw,
            hh,
            bw,
            bh,
            queue: VecDeque::with_capacity(depth + 2),
            prev_half_y: vec![0u8; hw * hh],
            has_prev_half: false,
            prop_scratch: Vec::new(),
        }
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

    fn downsample_half_y(&self, src: &Avs3Pic, dst: &mut [u8]) {
        let shift = (src.bit_depth - 8).max(0) as u32;
        let y_orig = src.y_origin;
        let stride = src.stride_y;
        let y_buf = &src.y_buf;
        for hy in 0..self.hh {
            let r0 = y_orig + (hy << 1) * stride;
            let r1 = r0 + stride;
            let d0 = hy * self.hw;
            for hx in 0..self.hw {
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

    fn push_frame(&mut self, src: &Avs3Pic, lcu_size: usize) {
        let mut pic = Avs3Pic::new(src.width, src.height, lcu_size, src.bit_depth, false);
        copy_pic_pixels(&mut pic, src);
        pic.poi = src.poi;

        let mut half_y = vec![0u8; self.hw * self.hh];
        self.downsample_half_y(&pic, &mut half_y);

        let nb = self.bw * self.bh;
        let mut intra_cost = vec![0u32; nb];
        let mut inter_cost = vec![0u32; nb];
        let mut mv_x = vec![0i16; nb];
        let mut mv_y = vec![0i16; nb];

        let mut sum_cost = 0u64;
        for by in 0..self.bh {
            let cy = by * 16;
            let bh_px = (self.hh - cy).min(16);
            for bx in 0..self.bw {
                let cx = bx * 16;
                let bw_px = (self.hw - cx).min(16);
                let idx = by * self.bw + bx;

                /* Fast half-res Intra cost: min(DC, Hor, Ver) SAD */
                let dc_val: i32 = if bx == 0 && by == 0 {
                    128
                } else {
                    let mut acc = 0u32;
                    let mut cnt = 0u32;
                    if by > 0 {
                        let r = (cy - 1) * self.hw + cx;
                        for i in 0..bw_px {
                            acc += half_y[r + i] as u32;
                        }
                        cnt += bw_px as u32;
                    }
                    if bx > 0 {
                        for j in 0..bh_px {
                            acc += half_y[(cy + j) * self.hw + (cx - 1)] as u32;
                        }
                        cnt += bh_px as u32;
                    }
                    ((acc + (cnt >> 1)) / cnt.max(1)) as i32
                };

                let mut sad_dc = 0u32;
                let mut sad_h = 0u32;
                let mut sad_v = 0u32;
                for j in 0..bh_px {
                    let r = (cy + j) * self.hw + cx;
                    let left_p = if bx > 0 {
                        half_y[(cy + j) * self.hw + (cx - 1)] as i32
                    } else {
                        dc_val
                    };
                    for i in 0..bw_px {
                        let p = half_y[r + i] as i32;
                        let top_p = if by > 0 {
                            half_y[(cy - 1) * self.hw + cx + i] as i32
                        } else {
                            dc_val
                        };
                        sad_dc += (p - dc_val).unsigned_abs();
                        sad_h += (p - left_p).unsigned_abs();
                        sad_v += (p - top_p).unsigned_abs();
                    }
                }
                let ic = sad_dc.min(sad_h).min(sad_v).max(16);
                intra_cost[idx] = ic;

                if self.has_prev_half {
                    /* Fast coarse diamond ME vs previous half-res frame (range +/-16 half-pel = +/-32 full) */
                    let mut best_dx = 0i32;
                    let mut best_dy = 0i32;
                    let mut best_sad = Self::half_sad_16x16(
                        &half_y,
                        &self.prev_half_y,
                        self.hw,
                        cx,
                        cy,
                        cx,
                        cy,
                        bw_px,
                        bh_px,
                    );
                    let max_rx = (self.hw - bw_px) as i32;
                    let max_ry = (self.hh - bh_px) as i32;
                    for &step in &[8i32, 4, 2, 1] {
                        let c_dx = best_dx;
                        let c_dy = best_dy;
                        for &(ox, oy) in &[(-step, 0), (step, 0), (0, -step), (0, step)] {
                            let ndx = (c_dx + ox).clamp(-16, 16);
                            let ndy = (c_dy + oy).clamp(-16, 16);
                            let rx = (cx as i32 + ndx).clamp(0, max_rx);
                            let ry = (cy as i32 + ndy).clamp(0, max_ry);
                            let adx = rx - cx as i32;
                            let ady = ry - cy as i32;
                            let s = Self::half_sad_16x16(
                                &half_y,
                                &self.prev_half_y,
                                self.hw,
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
                    inter_cost[idx] = best_sad;
                    mv_x[idx] = best_dx as i16;
                    mv_y[idx] = best_dy as i16;
                    sum_cost += best_sad.min(ic) as u64;
                } else {
                    inter_cost[idx] = ic;
                    sum_cost += ic as u64;
                }
            }
        }

        let frame_cplx = (sum_cost as f64) / (nb.max(1) as f64);
        self.prev_half_y.copy_from_slice(&half_y);
        self.has_prev_half = true;

        self.queue.push_back(LookaheadFrame {
            pic,
            poi: src.poi,
            half_y,
            intra_cost,
            inter_cost,
            mv_x,
            mv_y,
            frame_cplx,
            cutree_qp_off: Vec::new(),
        });
    }

    /// Run backward Cutree temporal propagation across the current lookahead window
    /// and pop the front analyzed frame ready for encoding.
    fn pop_analyzed(&mut self) -> Option<LookaheadFrame> {
        let qlen = self.queue.len();
        if qlen == 0 {
            return None;
        }
        let nb = self.bw * self.bh;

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

            /* Backward propagation along coarse half-res MVs from tail to head */
            for t in (1..qlen).rev() {
                let f = &self.queue[t];
                for by in 0..self.bh {
                    for bx in 0..self.bw {
                        let idx = by * self.bw + bx;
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
                        let rx_c = rx.clamp(0, ((self.bw as i32) - 1) * 16);
                        let ry_c = ry.clamp(0, ((self.bh as i32) - 1) * 16);
                        let bx0 = (rx_c >> 4) as usize;
                        let by0 = (ry_c >> 4) as usize;
                        let ox = (rx_c & 15) as f64 / 16.0;
                        let oy = (ry_c & 15) as f64 / 16.0;
                        let bx1 = (bx0 + 1).min(self.bw - 1);
                        let by1 = (by0 + 1).min(self.bh - 1);

                        let w00 = (1.0 - ox) * (1.0 - oy);
                        let w10 = ox * (1.0 - oy);
                        let w01 = (1.0 - ox) * oy;
                        let w11 = ox * oy;

                        let dst = &mut self.prop_scratch[t - 1];
                        dst[by0 * self.bw + bx0] += amount * w00;
                        dst[by0 * self.bw + bx1] += amount * w10;
                        dst[by1 * self.bw + bx0] += amount * w01;
                        dst[by1 * self.bw + bx1] += amount * w11;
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
                front.cutree_qp_off = q_offs;
            }
        }

        let _ = &self.queue.front().map(|f| f.half_y.len());
        self.queue.pop_front()
    }
}

#[derive(Clone)]
struct TreeState {
    hmvp: HmvpTable,
    intra_hmvp: IntraHmvpTable,
    cudqp: CudqpState,
    next_cu_id: u32,
    last_luma_cu_qp: i32,
}

impl Default for TreeState {
    fn default() -> Self {
        Self {
            hmvp: HmvpTable::default(),
            intra_hmvp: IntraHmvpTable::default(),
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
    awp_w_y: Vec<u8>,
    awp_w_uv: Vec<u8>,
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
            awp_w_y: vec![0; 64 * 64],
            awp_w_uv: vec![0; 32 * 32],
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
        }
    }
}

/// Saved per-LCU finalized coding-tree plan for two-stage ESAO/ALF/EALF picture packaging.
#[derive(Default)]
struct PatchPlanBuf {
    recs: Vec<PlanRec>,
    lcu_ranges: Vec<(usize, usize)>,
    isc_parts: Vec<IscPart>,
}

/// Per-worker reusable resources for deterministic multi-patch `std::thread::scope` execution.
struct PatchWorker {
    ae_real: MaecEncoder,
    ae_rdo: MaecEncoder,
    state: TreeState,
    arena: PlanArena,
    scratch: EncScratch,
    rec_pic: Avs3Pic,
    patch_bs: Vec<(usize, Bitstream)>,
    patch_plans: Vec<(usize, PatchPlanBuf)>,
}

impl PatchWorker {
    fn new(sqh: &Avs3Sqh) -> Self {
        Self {
            ae_real: MaecEncoder::new(PicType::I, 32768),
            ae_rdo: MaecEncoder::new_rdo(PicType::I),
            state: TreeState::default(),
            arena: PlanArena::new(),
            scratch: EncScratch::new(),
            rec_pic: Avs3Pic::new(
                sqh.horizontal_size as usize,
                sqh.vertical_size as usize,
                sqh.lcu_size,
                sqh.bit_depth,
                true,
            ),
            patch_bs: Vec::new(),
            patch_plans: Vec::new(),
        }
    }
}

/// Immutable per-patch context shared across tree search, replay, and CU coding.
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
    is_placebo: bool,
    pir_force_intra: bool,
    pir_max_ref_x: Option<i32>,
    rc_lcu_qp_off: i32,
    cutree_qp_map: Option<&'a [i8]>,
    cutree_bw: usize,
}

/// Core frame encoder state kept separate from GOP reordering queues so that
/// `&self.gop_buf[i].pic` / `&self.ready_q[i].pic` and `&mut self.core` can
/// be borrowed simultaneously with zero extra frame copies.
struct EncCore {
    cfg: Avs3Cfg,
    sqh: Avs3Sqh,
    params: PresetParams,
    is_placebo: bool,
    eff_threads: usize,
    rc: RateControl,
    dpb: Dpb,
    bs: Bitstream,
    ae_real: MaecEncoder,
    ae_rdo: MaecEncoder,
    state: TreeState,
    last_coded_doi: i32,
    has_coded_pic: bool,
    seq_hdr_emitted: bool,
    arena: PlanArena,
    scratch: EncScratch,
    replay_pic: Option<Avs3Pic>,
    ccsao_dbf_pic: Option<Avs3Pic>,
    st_patch_plans: Vec<PatchPlanBuf>,
    workers: Vec<PatchWorker>,
}

pub struct Avs3Encoder {
    core: EncCore,
    next_doi: i32,
    gop_buf: Vec<GopSlot>,
    gop_cnt: usize,
    ready_q: Vec<GopSlot>,
    ready_head: usize,
    ready_cnt: usize,
    la_queue: LookaheadQueue,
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
    for sy in sy0..sy1 {
        let row = sy * pic.scu_w;
        for sx in sx0..sx1 {
            let idx = row + sx;
            pic.coded_flag[idx] = 0;
            pic.cu_id[idx] = 0;
            pic.affine_flag[idx] = 0;
            pic.bgc_flag[idx] = 0;
            pic.bgc_idx[idx] = 0;
            pic.isc_cbvp_ok[idx] = 0;
            pic.cu_pos_size[idx] = (0, 0, 0, 0);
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
            if pic.coded_flag[l_scu] != 0 && pic.patch_id[l_scu] == patch_id {
                return pic.qp_map[l_scu] as i32;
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
            cu.qp_y = pic.qp_map[br_y * pic.scu_w + br_x] as i32;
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
) -> usize {
    let n = w * h;
    let fwd = &mut fwd_coeff[..n];
    let dq = &mut dq_coeff[..n];

    fwd_trans_2d(res_in, res_in_stride, fwd, w, h, tr_h, tr_v);
    let mut nnz = if let Some((ae_ro, lambda_sse, srcc_is_intra)) = rdoq_ctx {
        quant_block_rdoq(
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
        )
    } else {
        quant_block(fwd, qcoeff, w, h, qp, is_intra)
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

    dequant_block(qcoeff, dq, w, h, qp, bit_depth);
    inv_trans_2d(dq, res_rec, res_rec_stride, w, h, bit_depth, tr_h, tr_v);
    nnz
}

/// Chroma DCT-II TQ helper using SRCC-coupled RDOQ when `rdoq_ctx` is `Some`,
/// or dead-zone `tq_block` otherwise (zero overhead on fast presets).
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
) -> usize {
    if let Some((ae_ro, lambda_sse, srcc_is_intra)) = rdoq_ctx {
        let n = cw * ch;
        let fwd = &mut fwd_coeff[..n];
        let dq = &mut dq_coeff[..n];
        fwd_trans_2d(res_in, cw, fwd, cw, ch, TrType::Dct2, TrType::Dct2);
        let nnz = quant_block_rdoq(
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
        );
        if nnz == 0 {
            res_rec[..n].fill(0);
            return 0;
        }
        dequant_block(qcoeff, dq, cw, ch, qp, bit_depth);
        inv_trans_2d(dq, res_rec, cw, cw, ch, bit_depth, TrType::Dct2, TrType::Dct2);
        nnz
    } else {
        tq_block(
            res_in,
            cw,
            qcoeff,
            Some((res_rec, cw)),
            cw,
            ch,
            qp,
            bit_depth,
            is_intra,
            TrType::Dct2,
            TrType::Dct2,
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

/// Spatial-variance adaptive CU delta QP for CUDQP (`cu_delta_qp_flag == 1`, Section 9.5.2).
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

    let n = (w * h) as u64;
    let mut sum = 0u64;
    let mut sum_sq = 0u64;
    for j in 0..h {
        let off = fw.orig_pic.y_offset(x as isize, (y + j) as isize);
        let row = &fw.orig_pic.y_buf[off..off + w];
        for &p in row {
            let v = p as u64;
            sum += v;
            sum_sq += v * v;
        }
    }
    let mean = sum / n;
    let var = (sum_sq / n).saturating_sub(mean * mean);
    let bd_shift = 2 * (fw.sqh.bit_depth - 8).max(0) as u32;
    let var8 = var >> bd_shift;

    /* Classic variance-based AQ offset around PatchQp in [-2, +2] */
    let target_off = if var8 < 64 {
        -2
    } else if var8 < 256 {
        -1
    } else if var8 < 1024 {
        0
    } else if var8 < 3072 {
        1
    } else {
        2
    };

    let cutree_off = fw.cutree_qp_map.map_or(0, |m| {
        if fw.cutree_bw == 0 {
            return 0;
        }
        let bx = (x + (w >> 1)) >> 5;
        let by = (y + (h >> 1)) >> 5;
        m.get(by * fw.cutree_bw + bx).copied().unwrap_or(0) as i32
    });

    let max_qp = 63 + 8 * (fw.sqh.bit_depth - 8);
    let target_qp = clip3(
        0,
        max_qp,
        fw.pht.patch_qp as i32 + target_off + fw.rc_lcu_qp_off + cutree_off,
    );
    let prev_qp = get_prev_cu_qp(state, rec_pic, fw.pht, x, y, fw.patch_id);
    let delta_lim = if fw.cutree_qp_map.is_some() { 6 } else { 4 };
    clip3(-delta_lim, delta_lim, target_qp - prev_qp)
}

/* =========================================================================
 * Deterministic CU Reconstruction, SCU Commit & Entropy Encoding
 * Used identically for both RDO replay and final bitstream commit!
 * ========================================================================= */

#[allow(clippy::too_many_arguments)]
fn encode_and_commit_cu(
    fw: &FrameWork<'_>,
    ae: &mut MaecEncoder,
    state: &mut TreeState,
    scratch: &mut EncScratch,
    rec_pic: &mut Avs3Pic,
    cu_in: &CuInfo,
    isc_pool: &[IscPart],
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
        let br_pm = rec_pic.pred_mode[br_scu];
        let is_intra = is_intra_like(br_pm);
        cu.ctp_zero_flag = 0;
        cu.sbtmvp_flag = 0;
        cu.smvd_flag = false;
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
                rec_pic.intra_mode[br_scu]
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
            cu.mv[0] = rec_pic.mv[0][br_scu];
            cu.mv[1] = rec_pic.mv[1][br_scu];
            cu.ref_idx[0] = rec_pic.ref_idx[0][br_scu];
            cu.ref_idx[1] = rec_pic.ref_idx[1][br_scu];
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

        sse_total += sse(orig_u, fw.orig_pic.stride_c, &scratch.rec_u[..area_c], cw, cw, ch);
        sse_total += sse(orig_v, fw.orig_pic.stride_c, &scratch.rec_v[..area_c], cw, cw, ch);

        cabac_encode_cu_with_isc(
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
        );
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

    if cu.pred_mode == PredMode::Intra {
        cu.ctp_zero_flag = 0;
        cu.awp_flag = false;
        cu.affine_flag = false;
        cu.sbtmvp_flag = 0;
        cu.smvd_flag = false;
        cu.awp_flag = false;
        cu.affine_flag = false;
        cu.sbt_info = 0;
        cu.umve_flag = 0;
        cu.amvr_idx = 0;
        cu.smvd_flag = false;
        cu.bgc_flag = 0;
        cu.bgc_idx = 0;
        cu.mpm = derive_mpm(rec_pic, x, y, fw.patch_id);

        let luma_ref = get_luma_ref(rec_pic, x, y, w, h, fw.patch_id);
        pred_luma_with_ref(&luma_ref, cu.luma_mode, mipf, &mut scratch.pred_y[..area_y], w);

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
        );
        cu.smvd_flag = false;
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

        if has_chroma {
            let ref_u = get_chroma_ref(rec_pic, COMP_U, cx, cy, cw, ch, fw.patch_id);
            let ref_v = get_chroma_ref(rec_pic, COMP_V, cx, cy, cw, ch, fw.patch_id);
            pred_chroma_with_ref(
                &ref_u,
                Some(&luma_ref),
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
                Some(&luma_ref),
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
            sse_total += sse(orig_u, fw.orig_pic.stride_c, &scratch.rec_u[..area_c], cw, cw, ch);
            sse_total += sse(orig_v, fw.orig_pic.stride_c, &scratch.rec_v[..area_c], cw, cw, ch);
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
            sse_total += sse(orig_u, fw.orig_pic.stride_c, &scratch.rec_u[..area_c], cw, cw, ch);
            sse_total += sse(orig_v, fw.orig_pic.stride_c, &scratch.rec_v[..area_c], cw, cw, ch);
        }

        /* Table 35 p.74: IBC with LumaChroma and all-zero CBF signals ctp_zero_flag = 1 */
        if has_chroma && cu.cbf == [0, 0, 0] {
            cu.ctp_zero_flag = 1;
        }
    } else if cu.pred_mode == PredMode::Isc {
        /* Section 7.1.11 / 9.5.6.5 / 9.7.3: Intra String Copy (ISC) Ordinary String (no residual) */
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
        cu.bgc_flag = 0;
        cu.bgc_idx = 0;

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

        write_y_block(rec_pic, x, y, w, h, &scratch.rec_y[..area_y], w);
        sse_total += sse(orig_y, fw.orig_pic.stride_y, &scratch.rec_y[..area_y], w, w, h);

        if has_chroma {
            let orig_u = &fw.orig_pic.u_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
            let orig_v = &fw.orig_pic.v_buf[fw.orig_pic.c_offset(cx as isize, cy as isize)..];
            write_u_block(rec_pic, cx, cy, cw, ch, &scratch.rec_u[..area_c], cw);
            write_v_block(rec_pic, cx, cy, cw, ch, &scratch.rec_v[..area_c], cw);
            sse_total += sse(orig_u, fw.orig_pic.stride_c, &scratch.rec_u[..area_c], cw, cw, ch);
            sse_total += sse(orig_v, fw.orig_pic.stride_c, &scratch.rec_v[..area_c], cw, cw, ch);
        }
    } else {
        /* Inter / Skip / Direct (including Enhanced UMVE, AMVR, SMVD, AWP & Affine) */
        if cu.pred_mode == PredMode::Skip || cu.pred_mode == PredMode::Direct {
            cu.amvr_idx = 0;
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

                awp_derive_weights_into(
                    awp_eff,
                    w,
                    h,
                    fw.ph.pic_type,
                    fw.ph.picture_awp_refine_index,
                    &mut scratch.awp_w_y[..area_y],
                    &mut scratch.awp_w_uv[..area_c],
                );
                awp_blend_luma(
                    &scratch.awp_p0_y[..area_y],
                    w,
                    &scratch.awp_p1_y[..area_y],
                    w,
                    &mut scratch.pred_y[..area_y],
                    w,
                    &scratch.awp_w_y[..area_y],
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
                        &scratch.awp_w_uv[..area_c],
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
                        &scratch.awp_w_uv[..area_c],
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
            /* PredMode::Inter: derive exact AMVR-rounded spatial MVP & shifted MVD (incl. SMVD) */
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

            let use_smvd = cu.smvd_flag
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
                if cu.inter_dir == InterDir::L0 || cu.inter_dir == InterDir::Bi {
                    cu.mvp[0] = derive_mvp_with_amvr(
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
                    );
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
                    cu.mvp[1] = derive_mvp_with_amvr(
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
                    );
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
                sse_total += sse(orig_u, fw.orig_pic.stride_c, &scratch.rec_u[..area_c], cw, cw, ch);
                sse_total += sse(orig_v, fw.orig_pic.stride_c, &scratch.rec_v[..area_c], cw, cw, ch);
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
                sse_total += sse(orig_u, fw.orig_pic.stride_c, &scratch.rec_u[..area_c], cw, cw, ch);
                sse_total += sse(orig_v, fw.orig_pic.stride_c, &scratch.rec_v[..area_c], cw, cw, ch);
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
    let isc_parts_opt = if cu.pred_mode == PredMode::Isc {
        let p0 = cu.isc_parts_start as usize;
        let plen = cu.isc_parts_len as usize;
        Some(&isc_pool[p0..p0 + plen])
    } else {
        None
    };
    cabac_encode_cu_with_isc(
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
    );

    /* Commit SCU metadata maps across all 4x4 SCUs of this CU */
    state.next_cu_id += 1;
    let cid = state.next_cu_id;
    let cbf_any = u8::from(cu.cbf[0] != 0 || cu.cbf[1] != 0 || cu.cbf[2] != 0);
    let sx0 = x >> 2;
    let sy0 = y >> 2;
    let sw = w >> 2;
    let sh = h >> 2;

    for dy in 0..sh {
        let row = (sy0 + dy) * rec_pic.scu_w + sx0;
        for dx in 0..sw {
            let idx = row + dx;
            rec_pic.coded_flag[idx] = 1;
            rec_pic.cu_id[idx] = cid;
            rec_pic.patch_id[idx] = fw.patch_id;
            rec_pic.qp_map[idx] = cu.qp_y as u8;
            rec_pic.cbf_y[idx] = cbf_any;
            rec_pic.isc_cbvp_ok[idx] = 0;
            if cu.pred_mode == PredMode::Intra {
                rec_pic.intra_mode[idx] = cu.luma_mode;
            } else if matches!(cu.pred_mode, PredMode::Ibc | PredMode::Isc) {
                rec_pic.intra_mode[idx] = INTRA_DC;
            }
        }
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
    state.last_luma_cu_qp = cu.qp_y;

    /* Section 9.5.6.4.4 / 9.5.6.5.3 / 9.5.7.9: Update Intra-HMVP for IBC/ISC, Inter-HMVP for regular Inter (NOT SbTMVP/AWP/Affine!) */
    if cu.pred_mode == PredMode::Isc {
        let parts = isc_parts_opt.expect("isc_parts required for PredMode::Isc");
        isc_fill_scu_sv_map(rec_pic, x, y, w, h, parts);
        isc_update_intra_hmvp(&mut state.intra_hmvp, x, y, w, parts);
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
        encode_and_commit_cu(fw, ae, state, scratch, rec_pic, &cu_rec.cu, isc_pool);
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
                child_cons, plan, isc_pool, cursor,
            );
            if x0 + hw < pic_w {
                replay_tree_node(
                    fw, ae, state, scratch, rec_pic, x0 + hw, y0, hw, hh, depth + 1, true,
                    child_comp, child_cons, plan, isc_pool, cursor,
                );
            }
            if y0 + hh < pic_h {
                replay_tree_node(
                    fw, ae, state, scratch, rec_pic, x0, y0 + hh, hw, hh, depth + 1, true,
                    child_comp, child_cons, plan, isc_pool, cursor,
                );
            }
            if x0 + hw < pic_w && y0 + hh < pic_h {
                replay_tree_node(
                    fw, ae, state, scratch, rec_pic, x0 + hw, y0 + hh, hw, hh, depth + 1, true,
                    child_comp, child_cons, plan, isc_pool, cursor,
                );
            }
        }
        SplitMode::BtVer => {
            let hw = w >> 1;
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0, y0, hw, h, depth + 1, false, child_comp,
                child_cons, plan, isc_pool, cursor,
            );
            if x0 + hw < pic_w {
                replay_tree_node(
                    fw, ae, state, scratch, rec_pic, x0 + hw, y0, hw, h, depth + 1, false,
                    child_comp, child_cons, plan, isc_pool, cursor,
                );
            }
        }
        SplitMode::BtHor => {
            let hh = h >> 1;
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0, y0, w, hh, depth + 1, false, child_comp,
                child_cons, plan, isc_pool, cursor,
            );
            if y0 + hh < pic_h {
                replay_tree_node(
                    fw, ae, state, scratch, rec_pic, x0, y0 + hh, w, hh, depth + 1, false,
                    child_comp, child_cons, plan, isc_pool, cursor,
                );
            }
        }
        SplitMode::EqtVer => {
            let qw = w >> 2;
            let hw = w >> 1;
            let hh = h >> 1;
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0, y0, qw, h, depth + 1, false, child_comp,
                child_cons, plan, isc_pool, cursor,
            );
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0 + qw, y0, hw, hh, depth + 1, false, child_comp,
                child_cons, plan, isc_pool, cursor,
            );
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0 + qw, y0 + hh, hw, hh, depth + 1, false,
                child_comp, child_cons, plan, isc_pool, cursor,
            );
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0 + 3 * qw, y0, qw, h, depth + 1, false,
                child_comp, child_cons, plan, isc_pool, cursor,
            );
        }
        SplitMode::EqtHor => {
            let qh = h >> 2;
            let hw = w >> 1;
            let hh = h >> 1;
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0, y0, w, qh, depth + 1, false, child_comp,
                child_cons, plan, isc_pool, cursor,
            );
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0, y0 + qh, hw, hh, depth + 1, false, child_comp,
                child_cons, plan, isc_pool, cursor,
            );
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0 + hw, y0 + qh, hw, hh, depth + 1, false,
                child_comp, child_cons, plan, isc_pool, cursor,
            );
            replay_tree_node(
                fw, ae, state, scratch, rec_pic, x0, y0 + 3 * qh, w, qh, depth + 1, false,
                child_comp, child_cons, plan, isc_pool, cursor,
            );
        }
        SplitMode::None => unreachable!(),
    }

    if emit_chroma {
        let ch_rec = plan[*cursor];
        *cursor += 1;
        debug_assert!(!ch_rec.is_split);
        encode_and_commit_cu(fw, ae, state, scratch, rec_pic, &ch_rec.cu, isc_pool);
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
    let mut st_saved = MaecRdoState::default();
    if !fast_bits {
        ae_rdo.save_rdo(&mut st_saved);
    }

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

        let dist = (satd(orig_u, fw.orig_pic.stride_c, &scratch.pred_u[..area_c], cw, cw, ch)
            as u64)
            + (satd(orig_v, fw.orig_pic.stride_c, &scratch.pred_v[..area_c], cw, cw, ch) as u64);

        let bits = if fast_bits {
            if m == CHROMA_DM {
                1.0
            } else if m >= CHROMA_TSCPM {
                2.5
            } else {
                3.0
            }
        } else {
            ae_rdo.load_rdo(&st_saved);
            let b0 = ae_rdo.bits_q8();
            cabac_encode_intra_chroma_mode(ae_rdo, sqh, m, dm_luma_mode);
            (ae_rdo.bits_q8() - b0) as f64 * (1.0 / 256.0)
        };
        let cost = dist as f64 + fw.lambda_sad * bits;

        if cost < best_cost {
            best_cost = cost;
            best_mode = m;
        }
    }

    if !fast_bits {
        ae_rdo.load_rdo(&st_saved);
    }
    best_mode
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
) -> (CuInfo, f64, u64, u32, bool) {
    let sqh = fw.sqh;
    let area_y = w * h;
    let mipf = sqh.mipf_enable_flag != 0;
    let orig_y = &fw.orig_pic.y_buf[fw.orig_pic.y_offset(x as isize, y as isize)..];

    let luma_ref = get_luma_ref(rec_pic, x, y, w, h, fw.patch_id);
    let mpm = derive_mpm(rec_pic, x, y, fw.patch_id);

    /* Stage 1: Rough Mode Decision (RMD) via SATD + mode bits across preset EIPM modes */
    const MAX_RMD_CAP: usize = 8;
    let max_rmd = fw.params.intra_rdo_top_k.clamp(1, MAX_RMD_CAP);
    let mut top_modes = [0u8; MAX_RMD_CAP];
    let mut top_costs = [1e30_f64; MAX_RMD_CAP];
    let mut top_cnt = 0usize;

    let mut st_base = MaecRdoState::default();
    ae_rdo.save_rdo(&mut st_base);

    let mut rmd_modes = [0u8; NUM_INTRA_MODES];
    let n_rmd = build_rmd_mode_list(fw.params.intra_rmd_modes, area_y, mpm, &mut rmd_modes);
    let fast_bits = fw.params.fast_rmd_bits;

    for &mode in &rmd_modes[..n_rmd] {
        pred_luma_with_ref(&luma_ref, mode, mipf, &mut scratch.pred_y[..area_y], w);
        let d = satd(orig_y, fw.orig_pic.stride_y, &scratch.pred_y[..area_y], w, w, h);

        let bits = if fast_bits {
            if mode == mpm[0] {
                1.5
            } else if mode == mpm[1] {
                2.5
            } else {
                6.0
            }
        } else {
            ae_rdo.load_rdo(&st_base);
            let b0 = ae_rdo.bits_q8();
            cabac_encode_intra_luma_mode(ae_rdo, sqh, mode, mpm);
            (ae_rdo.bits_q8() - b0) as f64 * (1.0 / 256.0)
        };
        let cost = d as f64 + fw.lambda_sad * bits;

        if top_cnt < max_rmd || cost < top_costs[top_cnt - 1] {
            let mut pos = if top_cnt < max_rmd {
                let p = top_cnt;
                top_cnt += 1;
                p
            } else {
                max_rmd - 1
            };
            top_modes[pos] = mode;
            top_costs[pos] = cost;
            while pos > 0 && top_costs[pos] < top_costs[pos - 1] {
                top_costs.swap(pos, pos - 1);
                top_modes.swap(pos, pos - 1);
                pos -= 1;
            }
        }
    }

    if !fast_bits {
        ae_rdo.load_rdo(&st_base);
    }

    /* Ensure MPM[0] is always checked in Stage 2 when K >= 2 */
    if max_rmd >= 2 && top_cnt == max_rmd && !top_modes[..top_cnt].contains(&mpm[0]) {
        top_modes[max_rmd - 1] = mpm[0];
    }

    /* Stage 2: Full RDO (TQ + exact SRCC + chroma mode + IST + CUDQP) on top K candidates */
    let state_saved = state.clone();
    let cu_qp_delta = calc_cudqp_delta(fw, &state_saved, rec_pic, x, y, w, h);
    let ist_elig = sqh.ist_enable_flag != 0 && w < 64 && h < 64;

    let mut best_cost = 1e30_f64;
    let mut best_cu = CuInfo::default();
    let mut best_is_last = false;
    let mut best_dist = 0u64;
    let mut best_bits_q8 = 0u32;

    for (ci, &luma_mode) in top_modes[..top_cnt].iter().enumerate() {
        let try_ist_cnt = if ist_elig && ci < fw.params.try_ist_top_k {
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
                ae_rdo.load_rdo(&st_base);
                *state = state_saved.clone();
                clear_scu_region(rec_pic, x, y, w, h);
            }

            if tree_comp == TreeComp::LumaChroma {
                /* If TSCPM enabled, reconstruct Y once first so TSCPM sees exact Y */
                if sqh.tscpm_enable_flag != 0 {
                    derive_cu_qps(fw, state, rec_pic, &mut cand);
                    pred_luma_with_ref(
                        &luma_ref,
                        cand.luma_mode,
                        mipf,
                        &mut scratch.pred_y[..area_y],
                        w,
                    );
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
                        if fw.rdoq_enable {
                            Some((ae_rdo, calc_lambda_sse(cand.qp_y, fw.ph.pic_type), true))
                        } else {
                            None
                        },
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
                }
                cand.chroma_mode = select_chroma_intra_mode(
                    fw,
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
            let dist = encode_and_commit_cu(fw, ae_rdo, state, scratch, rec_pic, &cand, isc_pool);
            let dbits = ae_rdo.bits_q8() - b0;
            let bits = dbits as f64 * (1.0 / 256.0);
            let cost = dist as f64 + fw.lambda_sse * bits;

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

    /* Stage 2b: Intra Block Copy (IBC) RDO when enabled & CU <= 64x64 */
    if fw.ph.picture_ibc_enable_flag != 0
        && w <= 64
        && h <= 64
        && matches!(cons_pred, ConsPred::None | ConsPred::Intra)
    {
        /* Restore pre-CU baseline so current CU SCUs are uncoded during IBC search */
        ae_rdo.load_rdo(&st_base);
        *state = state_saved.clone();
        clear_scu_region(rec_pic, x, y, w, h);
        best_is_last = false;

        let (n_ibc, ibc_cands) = ibc_search_cu(
            sqh,
            fw.pht,
            fw.orig_pic,
            rec_pic,
            &state_saved.intra_hmvp,
            fw.ph.pic_type,
            x,
            y,
            w,
            h,
            fw.patch_id,
            fw.lambda_sad,
            fw.params.ibc_search_range,
            fw.params.ibc_rdo_top_k,
        );

        for (ii, ic) in ibc_cands[..n_ibc].iter().enumerate() {
            if ii > 0 {
                ae_rdo.load_rdo(&st_base);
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
            let dist = encode_and_commit_cu(fw, ae_rdo, state, scratch, rec_pic, &cand, isc_pool);
            let dbits = ae_rdo.bits_q8() - b0;
            let bits = dbits as f64 * (1.0 / 256.0);
            let cost = dist as f64 + fw.lambda_sse * bits;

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
    if fw.ph.picture_isc_os_enable_flag != 0
        && w <= 32
        && h <= 32
        && matches!(cons_pred, ConsPred::None | ConsPred::Intra)
    {
        /* Restore pre-CU baseline so current CU SCUs are uncoded during ISC search */
        ae_rdo.load_rdo(&st_base);
        *state = state_saved.clone();
        clear_scu_region(rec_pic, x, y, w, h);
        best_is_last = false;

        let has_chroma = tree_comp == TreeComp::LumaChroma;
        let cw = w >> 1;
        let ch = h >> 1;
        let area_c = cw * ch;
        let isc_opt = isc_os_search_cu_into(
            fw.orig_pic,
            rec_pic,
            sqh,
            fw.pht,
            &state_saved.intra_hmvp,
            &mut scratch.isc_search,
            x,
            y,
            w,
            h,
            has_chroma,
            fw.patch_id,
            fw.lambda_sse,
            best_cost * 1.15,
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
            cand.isc_parts_start = stats.parts_start;
            cand.isc_parts_len = stats.parts_len;
            cand.qp_delta = cu_qp_delta;

            let b0 = ae_rdo.bits_q8();
            let dist = encode_and_commit_cu(fw, ae_rdo, state, scratch, rec_pic, &cand, isc_pool);
            let dbits = ae_rdo.bits_q8() - b0;
            let bits = dbits as f64 * (1.0 / 256.0);
            let cost = dist as f64 + fw.lambda_sse * bits;

            if cost < best_cost {
                best_cost = cost;
                best_cu = cand;
                best_is_last = true;
                best_dist = dist;
                best_bits_q8 = dbits;
            } else {
                isc_pool.truncate(stats.parts_start as usize);
                best_is_last = false;
            }
        }
    }

    if !best_is_last {
        /* Restore state to pre-CU baseline; caller will commit winning CU */
        ae_rdo.load_rdo(&st_base);
        *state = state_saved;
        clear_scu_region(rec_pic, x, y, w, h);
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

#[inline]
fn awp_blended_sad(
    orig: &[Pel],
    orig_stride: usize,
    p0: &[Pel],
    p1: &[Pel],
    w_y: &[u8],
    w: usize,
    h: usize,
) -> u64 {
    let mut sum = 0u64;
    for j in 0..h {
        let orow = j * orig_stride;
        let prow = j * w;
        for i in 0..w {
            let wt = i32::from(w_y[prow + i]);
            let pred = ((i32::from(p0[prow + i]) * wt
                + i32::from(p1[prow + i]) * (8 - wt)
                + 4)
                >> 3) as i32;
            sum += (i32::from(orig[orow + i]) - pred).unsigned_abs() as u64;
        }
    }
    sum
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
    let scales: &[i32] = if mvr >= 4 {
        &[2 * step, step]
    } else if mvr == 2 {
        &[4 * step, 2 * step, step]
    } else {
        &[4 * step, 2 * step, step]
    };
    const OFFSETS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

    for &d in scales {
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
                }
            }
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
        (top_cnt, top)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_inter_cand(
    fw: &FrameWork<'_>,
    ae_rdo: &mut MaecEncoder,
    st_base: &MaecRdoState,
    state: &mut TreeState,
    state_saved: &TreeState,
    scratch: &mut EncScratch,
    rec_pic: &mut Avs3Pic,
    cand: &CuInfo,
) -> (f64, u64) {
    ae_rdo.load_rdo(st_base);
    *state = state_saved.clone();
    clear_scu_region(rec_pic, cand.x, cand.y, cand.w, cand.h);
    let b0 = ae_rdo.bits_q8();
    let dist = encode_and_commit_cu(fw, ae_rdo, state, scratch, rec_pic, cand, &[]);
    let bits = (ae_rdo.bits_q8() - b0) as f64 * (1.0 / 256.0);
    (dist as f64 + fw.lambda_sse * bits, dist)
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
        );
    }

    let mut st_base = MaecRdoState::default();
    ae_rdo.save_rdo(&mut st_base);
    let state_saved = state.clone();
    let cu_qp_delta = calc_cudqp_delta(fw, &state_saved, rec_pic, x, y, w, h);

    let mut best_cost = 1e30_f64;
    let mut best_inter_sse = u64::MAX;
    let mut best_bits_q8 = 0u32;
    let mut best_is_last = false;
    let mut has_valid_inter = false;
    let mut best_cu = CuInfo::default();
    let mut best_res_inter: Option<(CuInfo, f64)> = None;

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
        let mut tested_skip = 0usize;
        let skip_cap = fw.params.skip_top_k.max(1);
        for s in 0..num_skip {
            if tested_skip >= skip_cap {
                break;
            }
            if !cand_respects_pir(x, w, &skip_cands[s], fw.pir_max_ref_x) {
                continue;
            }
            tested_skip += 1;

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

            let b0 = st_base.frac_bits_q8;
            let (cost, dist) = eval_inter_cand(
                fw,
                ae_rdo,
                &st_base,
                state,
                &state_saved,
                scratch,
                rec_pic,
                &cand,
            );
            let dbits = ae_rdo.bits_q8() - b0;
            has_valid_skip = true;
            has_valid_inter = true;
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
                ae_rdo.load_rdo(&st_base);
                *state = state_saved;
                clear_scu_region(rec_pic, x, y, w, h);
            }
            return (best_cu, best_cost, best_inter_sse, best_bits_q8, best_is_last);
        }

        /* 1b. Enhanced UMVE screening & RDO (Section 9.5.7.8.5) */
        if sqh.umve_enable_flag != 0 {
            let umve_bases = derive_umve_bases(sqh, fw.ph, rec_pic, fw.dpb, x, y, w, h, fw.patch_id);
            let max_steps_norm = if fw.ph.picture_umve_step_set_index != 0 {
                8usize
            } else {
                5usize
            };
            let step_cap = max_steps_norm.min(fw.params.umve_max_steps.max(1));
            let umve_rdo_k = if fw.params.umve_max_steps >= 5 { 2usize } else { 1usize };

            let o_base = fw.orig_pic.y_origin + y * fw.orig_pic.stride_y + x;
            let o_stride = fw.orig_pic.stride_y;

            let mut top_umve = [(0u8, 0u8, 0u8); 2];
            let mut top_umve_cost = [1e30_f64; 2];
            let mut top_umve_cnt = 0usize;

            for mv_idx in 0..2 {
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

                let b0 = st_base.frac_bits_q8;
                let (cost, dist) = eval_inter_cand(
                    fw,
                    ae_rdo,
                    &st_base,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    &cand,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                has_valid_inter = true;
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

                    let b0 = st_base.frac_bits_q8;
                    let (cost, dist) = eval_inter_cand(
                        fw,
                        ae_rdo,
                        &st_base,
                        state,
                        &state_saved,
                        scratch,
                        rec_pic,
                        &cand,
                    );
                    let dbits = ae_rdo.bits_q8() - b0;
                    if best_res_inter.is_none_or(|(_, bc)| cost < bc) {
                        best_res_inter = Some((cand, cost));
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

            let b0 = st_base.frac_bits_q8;
            let (cost, dist) = eval_inter_cand(
                fw,
                ae_rdo,
                &st_base,
                state,
                &state_saved,
                scratch,
                rec_pic,
                &cand,
            );
            let dbits = ae_rdo.bits_q8() - b0;
            if best_res_inter.is_none_or(|(_, bc)| cost < bc) {
                best_res_inter = Some((cand, cost));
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
                let pair_k = if fw.is_placebo || fw.params.umve_max_steps >= 5 {
                    n_valid.min(4)
                } else {
                    n_valid.min(3)
                };
                let max_awp = awp_index_max_val(fw.ph.pic_type, w, h);
                let awp_step = if fw.ph.pic_type == PicType::P || fw.is_placebo {
                    1usize
                } else if fw.params.umve_max_steps >= 5 {
                    2usize
                } else {
                    4usize
                };
                let awp_rdo_k = if fw.params.umve_max_steps >= 5 {
                    2usize
                } else {
                    1usize
                };
                let mut top_awp = [(0u8, 0u8, 1u8); 2];
                let mut top_awp_cost = [1e30_f64; 2];
                let mut top_awp_cnt = 0usize;

                let mut coded_idx = 0usize;
                while coded_idx < max_awp {
                    let awp_eff = awp_effective_index(fw.ph.pic_type, w, h, coded_idx as u8);
                    awp_derive_weights_into(
                        awp_eff,
                        w,
                        h,
                        fw.ph.pic_type,
                        fw.ph.picture_awp_refine_index,
                        &mut scratch.awp_w_y[..area],
                        &mut scratch.awp_w_uv[..area >> 2],
                    );
                    let w_y = &scratch.awp_w_y[..area];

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

                    let b0 = st_base.frac_bits_q8;
                    let (cost, dist) = eval_inter_cand(
                        fw,
                        ae_rdo,
                        &st_base,
                        state,
                        &state_saved,
                        scratch,
                        rec_pic,
                        &cand,
                    );
                    let dbits = ae_rdo.bits_q8() - b0;
                    has_valid_inter = true;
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

                        let b0 = st_base.frac_bits_q8;
                        let (cost, dist) = eval_inter_cand(
                            fw,
                            ae_rdo,
                            &st_base,
                            state,
                            &state_saved,
                            scratch,
                            rec_pic,
                            &cand,
                        );
                        let dbits = ae_rdo.bits_q8() - b0;
                        if best_res_inter.is_none_or(|(_, bc)| cost < bc) {
                            best_res_inter = Some((cand, cost));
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

                let b0 = st_base.frac_bits_q8;
                let (cost, dist) = eval_inter_cand(
                    fw,
                    ae_rdo,
                    &st_base,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    &cand,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                has_valid_inter = true;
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

                    let b0 = st_base.frac_bits_q8;
                    let (cost, dist) = eval_inter_cand(
                        fw,
                        ae_rdo,
                        &st_base,
                        state,
                        &state_saved,
                        scratch,
                        rec_pic,
                        &cand,
                    );
                    let dbits = ae_rdo.bits_q8() - b0;
                    if best_res_inter.is_none_or(|(_, bc)| cost < bc) {
                        best_res_inter = Some((cand, cost));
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

    if num_act0 > 0
        && fw.dpb.ref_pic(0, best_r0).is_some()
        && mv_respects_max_ref_x(x, w, best_mv0, fw.pir_max_ref_x)
    {
        let (n_amvr, amvr_cands) = screen_amvr_cands(
            fw,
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

            let b0 = st_base.frac_bits_q8;
            let (cost, dist) = eval_inter_cand(
                fw,
                ae_rdo,
                &st_base,
                state,
                &state_saved,
                scratch,
                rec_pic,
                &cand,
            );
            let dbits = ae_rdo.bits_q8() - b0;
            has_valid_inter = true;
            if !side_gt_64 && best_res_inter.is_none_or(|(_, bc)| cost < bc) {
                best_res_inter = Some((cand, cost));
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

    let mut best_r1: usize = 0;
    let mut best_mv1 = Mv::ZERO;
    let mut best_me1 = u64::MAX;
    let num_act1 = if is_b {
        fw.dpb.num_ref_active[1].min(fw.params.max_refs_l1.max(1))
    } else {
        0
    };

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

    if is_b
        && num_act1 > 0
        && fw.dpb.ref_pic(1, best_r1).is_some()
        && mv_respects_max_ref_x(x, w, best_mv1, fw.pir_max_ref_x)
    {
        let (n_amvr, amvr_cands) = screen_amvr_cands(
            fw,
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

            let b0 = st_base.frac_bits_q8;
            let (cost, dist) = eval_inter_cand(
                fw,
                ae_rdo,
                &st_base,
                state,
                &state_saved,
                scratch,
                rec_pic,
                &cand,
            );
            let dbits = ae_rdo.bits_q8() - b0;
            has_valid_inter = true;
            if !side_gt_64 && best_res_inter.is_none_or(|(_, bc)| cost < bc) {
                best_res_inter = Some((cand, cost));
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
            }
            bi_seed0 = bi0;
            bi_seed1 = bi1;

            let (n_amvr, amvr_cands) = screen_amvr_cands(
                fw,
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

                let b0 = st_base.frac_bits_q8;
                let (cost, dist) = eval_inter_cand(
                    fw,
                    ae_rdo,
                    &st_base,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    &cand,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                has_valid_inter = true;
                if best_bi_amvp.is_none_or(|(_, bc)| cost < bc) {
                    best_bi_amvp = Some((cand, cost));
                }
                if !side_gt_64 && best_res_inter.is_none_or(|(_, bc)| cost < bc) {
                    best_res_inter = Some((cand, cost));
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
            /* BGC (Bi-directional Gradient Correction, Sec 9.8.4.2) RDO on best Bi AMVP CU */
            if sqh.bgc_enable_flag != 0 && area >= 256 {
                if let Some((base_bi, _)) = best_bi_amvp {
                    for bgc_idx in 0u8..2u8 {
                        let mut cand = base_bi;
                        cand.bgc_flag = 1;
                        cand.bgc_idx = bgc_idx;
                        let b0 = st_base.frac_bits_q8;
                        let (cost, dist) = eval_inter_cand(
                            fw,
                            ae_rdo,
                            &st_base,
                            state,
                            &state_saved,
                            scratch,
                            rec_pic,
                            &cand,
                        );
                        let dbits = ae_rdo.bits_q8() - b0;
                        if !side_gt_64 && best_res_inter.is_none_or(|(_, bc)| cost < bc) {
                            best_res_inter = Some((cand, cost));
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

                let b0 = st_base.frac_bits_q8;
                let (cost, dist) = eval_inter_cand(
                    fw,
                    ae_rdo,
                    &st_base,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    &cand,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                has_valid_inter = true;
                if best_smvd.is_none_or(|(_, bc)| cost < bc) {
                    best_smvd = Some((cand, cost));
                }
                if !side_gt_64 && best_res_inter.is_none_or(|(_, bc)| cost < bc) {
                    best_res_inter = Some((cand, cost));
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
                    for bgc_idx in 0u8..2u8 {
                        let mut cand = base_smvd;
                        cand.bgc_flag = 1;
                        cand.bgc_idx = bgc_idx;
                        let b0 = st_base.frac_bits_q8;
                        let (cost, dist) = eval_inter_cand(
                            fw,
                            ae_rdo,
                            &st_base,
                            state,
                            &state_saved,
                            scratch,
                            rec_pic,
                            &cand,
                        );
                        let dbits = ae_rdo.bits_q8() - b0;
                        if !side_gt_64 && best_res_inter.is_none_or(|(_, bc)| cost < bc) {
                            best_res_inter = Some((cand, cost));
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

    /* 2a-aff. Affine Inter AMVP (4-Parameter L0/L1/Bi, requires W >= 16 && H >= 16) */
    if sqh.affine_enable_flag != 0 && w >= 16 && h >= 16 {
        let aff_amvr_modes: &[u8] = if sqh.amvr_enable_flag == 0 {
            &[0u8]
        } else if fw.params.amvr_max_modes >= 5 {
            &[0u8, 1, 2]
        } else if fw.params.amvr_max_modes >= 3 {
            &[0u8, 2]
        } else {
            &[0u8]
        };

        let mut best_aff_l0: Option<(u8, [[i32; 2]; 2], f64)> = None;
        if num_act0 > 0 && fw.dpb.ref_pic(0, best_r0).is_some() {
            for &amvr_i in aff_amvr_modes {
                if let Some((cp, sc)) = search_affine_inter_uni(
                    fw,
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

                let b0 = st_base.frac_bits_q8;
                let (cost, dist) = eval_inter_cand(
                    fw,
                    ae_rdo,
                    &st_base,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    &cand,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                has_valid_inter = true;
                if !side_gt_64 && best_res_inter.is_none_or(|(_, bc)| cost < bc) {
                    best_res_inter = Some((cand, cost));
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
            for &amvr_i in aff_amvr_modes {
                if let Some((cp, sc)) = search_affine_inter_uni(
                    fw,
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

                let b0 = st_base.frac_bits_q8;
                let (cost, dist) = eval_inter_cand(
                    fw,
                    ae_rdo,
                    &st_base,
                    state,
                    &state_saved,
                    scratch,
                    rec_pic,
                    &cand,
                );
                let dbits = ae_rdo.bits_q8() - b0;
                has_valid_inter = true;
                if !side_gt_64 && best_res_inter.is_none_or(|(_, bc)| cost < bc) {
                    best_res_inter = Some((cand, cost));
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

                        let bgc_trials: &[(u8, u8)] =
                            if sqh.bgc_enable_flag != 0 && area >= 256 {
                                &[(0, 0), (1, 0), (1, 1)]
                            } else {
                                &[(0, 0)]
                            };
                        for &(bf, bi) in bgc_trials {
                            let mut cand = base_aff_bi;
                            cand.bgc_flag = bf;
                            cand.bgc_idx = bi;
                            let b0 = st_base.frac_bits_q8;
                            let (cost, dist) = eval_inter_cand(
                                fw,
                                ae_rdo,
                                &st_base,
                                state,
                                &state_saved,
                                scratch,
                                rec_pic,
                                &cand,
                            );
                            let dbits = ae_rdo.bits_q8() - b0;
                            has_valid_inter = true;
                            if !side_gt_64 && best_res_inter.is_none_or(|(_, bc)| cost < bc) {
                                best_res_inter = Some((cand, cost));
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

    /* 2b. Inter IST (DST-VII) & SBT (Sub-Block Transform) RDO on best residual-capable Inter CU */
    if let Some((base_inter, _)) = best_res_inter {
        if sqh.ist_enable_flag != 0
            && fw.params.try_ist_top_k > 0
            && !side_gt_64
            && w < 32
            && h < 32
        {
            let mut cand = base_inter;
            cand.sbt_info = 0;
            cand.ist_tu_flag = 1;
            let b0 = st_base.frac_bits_q8;
            let (cost, dist) = eval_inter_cand(
                fw,
                ae_rdo,
                &st_base,
                state,
                &state_saved,
                scratch,
                rec_pic,
                &cand,
            );
            let dbits = ae_rdo.bits_q8() - b0;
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

        if sqh.sbt_enable_flag != 0
            && fw.params.try_sbt
            && !side_gt_64
            && w <= 64
            && h <= 64
            && (w > 4 || h > 4)
        {
            let max_ratio = sqh.max_part_ratio as usize;
            let sbt_ver_half = w >= 8 && h * 2 <= w * max_ratio;
            let sbt_ver_quad = w >= 16 && h * 4 <= w * max_ratio;
            let sbt_hor_half = h >= 8 && w * 2 <= h * max_ratio;
            let sbt_hor_quad = h >= 16 && w * 4 <= h * max_ratio;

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
                    let mut cand = base_inter;
                    cand.ist_tu_flag = 0;
                    cand.sbt_info = sbt_info_pack(quad, dir, pos);
                    let b0 = st_base.frac_bits_q8;
                    let (cost, dist) = eval_inter_cand(
                        fw,
                        ae_rdo,
                        &st_base,
                        state,
                        &state_saved,
                        scratch,
                        rec_pic,
                        &cand,
                    );
                    let dbits = ae_rdo.bits_q8() - b0;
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

    /* 3. Intra fallback (only if side <= 64, cons_pred != ConsPred::Inter, and threshold allows) */
    let skip_intra_fast = !fw.is_placebo
        && has_valid_inter
        && fw.params.intra_in_inter_thresh > 0.0
        && (best_inter_sse as f64)
            <= fw.params.intra_in_inter_thresh * fw.lambda_sse * ((area as f64) * 0.35);

    if !side_gt_64 && cons_pred != ConsPred::Inter && !skip_intra_fast {
        ae_rdo.load_rdo(&st_base);
        *state = state_saved.clone();
        clear_scu_region(rec_pic, x, y, w, h);

        let (intra_cu, intra_cost, intra_dist, intra_bits_q8, intra_committed) = search_intra_cu(
            fw, ae_rdo, state, scratch, rec_pic, isc_pool, x, y, w, h, depth, tree_comp, cons_pred,
        );
        if intra_cost < best_cost {
            best_cost = intra_cost;
            best_inter_sse = intra_dist;
            best_bits_q8 = intra_bits_q8;
            best_cu = intra_cu;
            best_is_last = intra_committed;
        } else {
            best_is_last = false;
        }
    }

    if !best_is_last {
        /* Restore baseline state before returning (caller commits winning CU) */
        ae_rdo.load_rdo(&st_base);
        *state = state_saved;
        clear_scu_region(rec_pic, x, y, w, h);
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
) -> f64 {
    let sqh = fw.sqh;
    let pic_w = sqh.pic_width_in_luma;
    let pic_h = sqh.pic_height_in_luma;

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
        let bt_max_depth = if p.max_rdo_depth >= 6 {
            p.max_rdo_depth
        } else {
            (p.max_rdo_depth - 1).max(2)
        };
        let eqt_max_depth = if p.max_rdo_depth >= 6 {
            p.max_rdo_depth - 1
        } else {
            2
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
                    && depth < bt_max_depth)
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
                    && depth < bt_max_depth)
                    || num_splits == 0)
            {
                cand_splits[num_splits] = SplitMode::BtVer;
                num_splits += 1;
            }
            if allow.allow_eqt_hor
                && p.allow_eqt
                && w <= p.max_eqt_size
                && h <= p.max_eqt_size
                && (h >> 2) >= p.min_cu_size_rdo.min(4)
                && depth <= eqt_max_depth
            {
                cand_splits[num_splits] = SplitMode::EqtHor;
                num_splits += 1;
            }
            if allow.allow_eqt_ver
                && p.allow_eqt
                && w <= p.max_eqt_size
                && h <= p.max_eqt_size
                && (w >> 2) >= p.min_cu_size_rdo.min(4)
                && depth <= eqt_max_depth
            {
                cand_splits[num_splits] = SplitMode::EqtVer;
                num_splits += 1;
            }
        }
    }

    /* Save baseline state at entry to this node (skip when only 1 split option exists) */
    let mut st_entry = MaecRdoState::default();
    let state_entry = if num_splits > 1 {
        ae_rdo.save_rdo(&mut st_entry);
        Some(state.clone())
    } else {
        None
    };
    let plan_start = arena.cur_plan_len;

    let mut best_cost = 1e30_f64;
    let mut best_len = 0usize;
    let mut best_idx = 0usize;
    let mut early_stop = false;
    let slot_d = (depth.max(0) as usize).min(MAX_PLAN_DEPTH - 1);

    for (si, &sp) in cand_splits[..num_splits].iter().enumerate() {
        if early_stop {
            break;
        }

        /* Restore entry state for each split attempt (skip restore on first attempt) */
        if si > 0 {
            ae_rdo.load_rdo(&st_entry);
            *state = state_entry.as_ref().unwrap().clone();
            clear_scu_region(rec_pic, x0, y0, w, h);
        }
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

        if sp == SplitMode::None {
            let (best_leaf, _leaf_cost, leaf_dist, leaf_bits_q8, already_committed) =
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
                total_cost += leaf_dist as f64 + fw.lambda_sse * (leaf_bits_q8 as f64 * (1.0 / 256.0));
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
                total_cost += d as f64 + fw.lambda_sse * cbits;
                d
            };
            if fw.ph.picture_isc_os_enable_flag != 0 && tree_comp != TreeComp::Chroma {
                scratch.isc_search.index_cu(rec_pic, x0, y0, w, h);
            }

            /* Fast early termination on clean zero-residual flat/skip blocks (disabled on placebo) */
            if !fw.is_placebo {
                let area_f = (w * h) as f64;
                let thr_per_pel = 0.25 * (1u32 << (2 * (sqh.bit_depth - 8))) as f64;
                let scu0 = (y0 >> 2) * rec_pic.scu_w + (x0 >> 2);
                if rec_pic.cbf_y[scu0] == 0 && (csse as f64) <= thr_per_pel * area_f {
                    early_stop = true;
                } else if fw.params.skip_early_exit_scale > 0.0
                    && best_leaf.pred_mode == PredMode::Skip
                    && (csse as f64)
                        <= fw.params.skip_early_exit_scale * fw.lambda_sse * (area_f * 0.25)
                {
                    early_stop = true;
                }
            }
        } else {
            let occur4 = child_size_occur4(w, h, sp);
            let emit_chroma = occur4 && tree_comp == TreeComp::LumaChroma;
            let child_comp = if emit_chroma {
                TreeComp::Luma
            } else {
                tree_comp
            };

            let mut pruned = false;
            match sp {
                SplitMode::Qt => {
                    let hw = w >> 1;
                    let hh = h >> 1;
                    total_cost += search_tree_node(
                        fw, ae_rdo, state, arena, scratch, rec_pic, x0, y0, hw, hh, depth + 1,
                        true, child_comp, child_cons,
                    );
                    if total_cost >= best_cost {
                        pruned = true;
                    }
                    if !pruned && x0 + hw < pic_w {
                        total_cost += search_tree_node(
                            fw, ae_rdo, state, arena, scratch, rec_pic, x0 + hw, y0, hw, hh,
                            depth + 1, true, child_comp, child_cons,
                        );
                        if total_cost >= best_cost {
                            pruned = true;
                        }
                    }
                    if !pruned && y0 + hh < pic_h {
                        total_cost += search_tree_node(
                            fw, ae_rdo, state, arena, scratch, rec_pic, x0, y0 + hh, hw, hh,
                            depth + 1, true, child_comp, child_cons,
                        );
                        if total_cost >= best_cost {
                            pruned = true;
                        }
                    }
                    if !pruned && x0 + hw < pic_w && y0 + hh < pic_h {
                        total_cost += search_tree_node(
                            fw, ae_rdo, state, arena, scratch, rec_pic, x0 + hw, y0 + hh, hw, hh,
                            depth + 1, true, child_comp, child_cons,
                        );
                    }
                }
                SplitMode::BtVer => {
                    let hw = w >> 1;
                    total_cost += search_tree_node(
                        fw, ae_rdo, state, arena, scratch, rec_pic, x0, y0, hw, h, depth + 1,
                        false, child_comp, child_cons,
                    );
                    if total_cost >= best_cost {
                        pruned = true;
                    }
                    if !pruned && x0 + hw < pic_w {
                        total_cost += search_tree_node(
                            fw, ae_rdo, state, arena, scratch, rec_pic, x0 + hw, y0, hw, h,
                            depth + 1, false, child_comp, child_cons,
                        );
                    }
                }
                SplitMode::BtHor => {
                    let hh = h >> 1;
                    total_cost += search_tree_node(
                        fw, ae_rdo, state, arena, scratch, rec_pic, x0, y0, w, hh, depth + 1,
                        false, child_comp, child_cons,
                    );
                    if total_cost >= best_cost {
                        pruned = true;
                    }
                    if !pruned && y0 + hh < pic_h {
                        total_cost += search_tree_node(
                            fw, ae_rdo, state, arena, scratch, rec_pic, x0, y0 + hh, w, hh,
                            depth + 1, false, child_comp, child_cons,
                        );
                    }
                }
                SplitMode::EqtVer => {
                    let qw = w >> 2;
                    let hw = w >> 1;
                    let hh = h >> 1;
                    total_cost += search_tree_node(
                        fw, ae_rdo, state, arena, scratch, rec_pic, x0, y0, qw, h, depth + 1,
                        false, child_comp, child_cons,
                    );
                    if total_cost >= best_cost {
                        pruned = true;
                    }
                    if !pruned {
                        total_cost += search_tree_node(
                            fw, ae_rdo, state, arena, scratch, rec_pic, x0 + qw, y0, hw, hh,
                            depth + 1, false, child_comp, child_cons,
                        );
                        if total_cost >= best_cost {
                            pruned = true;
                        }
                    }
                    if !pruned {
                        total_cost += search_tree_node(
                            fw, ae_rdo, state, arena, scratch, rec_pic, x0 + qw, y0 + hh, hw, hh,
                            depth + 1, false, child_comp, child_cons,
                        );
                        if total_cost >= best_cost {
                            pruned = true;
                        }
                    }
                    if !pruned {
                        total_cost += search_tree_node(
                            fw, ae_rdo, state, arena, scratch, rec_pic, x0 + 3 * qw, y0, qw, h,
                            depth + 1, false, child_comp, child_cons,
                        );
                    }
                }
                SplitMode::EqtHor => {
                    let qh = h >> 2;
                    let hw = w >> 1;
                    let hh = h >> 1;
                    total_cost += search_tree_node(
                        fw, ae_rdo, state, arena, scratch, rec_pic, x0, y0, w, qh, depth + 1,
                        false, child_comp, child_cons,
                    );
                    if total_cost >= best_cost {
                        pruned = true;
                    }
                    if !pruned {
                        total_cost += search_tree_node(
                            fw, ae_rdo, state, arena, scratch, rec_pic, x0, y0 + qh, hw, hh,
                            depth + 1, false, child_comp, child_cons,
                        );
                        if total_cost >= best_cost {
                            pruned = true;
                        }
                    }
                    if !pruned {
                        total_cost += search_tree_node(
                            fw, ae_rdo, state, arena, scratch, rec_pic, x0 + hw, y0 + qh, hw, hh,
                            depth + 1, false, child_comp, child_cons,
                        );
                        if total_cost >= best_cost {
                            pruned = true;
                        }
                    }
                    if !pruned {
                        total_cost += search_tree_node(
                            fw, ae_rdo, state, arena, scratch, rec_pic, x0, y0 + 3 * qh, w, qh,
                            depth + 1, false, child_comp, child_cons,
                        );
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
                let br_pm = rec_pic.pred_mode[br_scu];
                if is_intra_like(br_pm) {
                    ch_cu.pred_mode = PredMode::Intra;
                    let dm_luma = if br_pm == PredMode::Ibc as u8 || br_pm == PredMode::Isc as u8 {
                        INTRA_DC
                    } else {
                        rec_pic.intra_mode[br_scu]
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
                total_cost += csse as f64 + fw.lambda_sse * cbits;
            }
        }

        if total_cost < best_cost {
            best_cost = total_cost;
            best_idx = si;
            best_len = arena.cur_plan_len - plan_start;
            if num_splits > 1 {
                arena.best_plan[slot_d][..best_len]
                    .copy_from_slice(&arena.cur_plan[plan_start..plan_start + best_len]);
            }
        }
    }

    /* If the winning split was NOT the final tested split, restore & replay it into RDO state */
    if num_splits > 1 {
        arena.cur_plan[plan_start..plan_start + best_len]
            .copy_from_slice(&arena.best_plan[slot_d][..best_len]);
        arena.cur_plan_len = plan_start + best_len;

        let last_tested = if early_stop { 0 } else { num_splits - 1 };
        if best_idx != last_tested {
            ae_rdo.load_rdo(&st_entry);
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
            );
            if fw.ph.picture_isc_os_enable_flag != 0 && tree_comp != TreeComp::Chroma {
                let iw = w.min(rec_pic.coded_w.saturating_sub(x0));
                let ih = h.min(rec_pic.coded_h.saturating_sub(y0));
                scratch.isc_search.index_cu(rec_pic, x0, y0, iw, ih);
            }
        }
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
                    best_cu.isc_parts_start = stats.parts_start;
                    best_cu.isc_parts_len = stats.parts_len;
                    best_cu.umve_flag = 0;
                    best_cu.sbtmvp_flag = 0;
                    best_cu.amvr_idx = 0;
                    best_cu.bgc_flag = 0;
                    best_cu.bgc_idx = 0;
                    best_cu.ctp_zero_flag = 0;
                } else {
                    isc_pool.truncate(stats.parts_start as usize);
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
        let cbf_bonus = if rec_pic.cbf_y[scu0] != 0 {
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
        let br_pm = rec_pic.pred_mode[br_scu];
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

/// Copy reconstructed Y/U/V pixels and all 4x4 SCU metadata maps for one patch
/// from a parallel worker's local `Avs3Pic` into the master reconstructed picture.
fn copy_patch_region(dst: &mut Avs3Pic, src: &Avs3Pic, pht: &Avs3PatchHdr, lcu_size: usize) {
    let px0 = pht.lcu_x * lcu_size;
    let py0 = pht.lcu_y * lcu_size;
    let px1 = ((pht.lcu_x + pht.lcu_w) * lcu_size).min(dst.coded_w);
    let py1 = ((pht.lcu_y + pht.lcu_h) * lcu_size).min(dst.coded_h);
    let pw = px1 - px0;
    let ph = py1 - py0;

    for j in 0..ph {
        let s0 = src.y_offset(px0 as isize, (py0 + j) as isize);
        let d0 = dst.y_offset(px0 as isize, (py0 + j) as isize);
        dst.y_buf[d0..d0 + pw].copy_from_slice(&src.y_buf[s0..s0 + pw]);
    }

    let cx0 = px0 >> 1;
    let cy0 = py0 >> 1;
    let cw = pw >> 1;
    let ch = ph >> 1;
    for j in 0..ch {
        let s0 = src.c_offset(cx0 as isize, (cy0 + j) as isize);
        let d0 = dst.c_offset(cx0 as isize, (cy0 + j) as isize);
        dst.u_buf[d0..d0 + cw].copy_from_slice(&src.u_buf[s0..s0 + cw]);
        dst.v_buf[d0..d0 + cw].copy_from_slice(&src.v_buf[s0..s0 + cw]);
    }

    let sx0 = px0 >> 2;
    let sy0 = py0 >> 2;
    let sw = pw >> 2;
    let sh = ph >> 2;
    for j in 0..sh {
        let row_s = (sy0 + j) * src.scu_w + sx0;
        let row_d = (sy0 + j) * dst.scu_w + sx0;
        dst.coded_flag[row_d..row_d + sw].copy_from_slice(&src.coded_flag[row_s..row_s + sw]);
        dst.cu_id[row_d..row_d + sw].copy_from_slice(&src.cu_id[row_s..row_s + sw]);
        dst.patch_id[row_d..row_d + sw].copy_from_slice(&src.patch_id[row_s..row_s + sw]);
        dst.qp_map[row_d..row_d + sw].copy_from_slice(&src.qp_map[row_s..row_s + sw]);
        dst.cbf_y[row_d..row_d + sw].copy_from_slice(&src.cbf_y[row_s..row_s + sw]);
        dst.intra_mode[row_d..row_d + sw].copy_from_slice(&src.intra_mode[row_s..row_s + sw]);
        dst.pred_mode[row_d..row_d + sw].copy_from_slice(&src.pred_mode[row_s..row_s + sw]);
        dst.mv[0][row_d..row_d + sw].copy_from_slice(&src.mv[0][row_s..row_s + sw]);
        dst.mv[1][row_d..row_d + sw].copy_from_slice(&src.mv[1][row_s..row_s + sw]);
        dst.ref_idx[0][row_d..row_d + sw].copy_from_slice(&src.ref_idx[0][row_s..row_s + sw]);
        dst.ref_idx[1][row_d..row_d + sw].copy_from_slice(&src.ref_idx[1][row_s..row_s + sw]);
        dst.bv[row_d..row_d + sw].copy_from_slice(&src.bv[row_s..row_s + sw]);
        dst.affine_flag[row_d..row_d + sw].copy_from_slice(&src.affine_flag[row_s..row_s + sw]);
        dst.bgc_flag[row_d..row_d + sw].copy_from_slice(&src.bgc_flag[row_s..row_s + sw]);
        dst.bgc_idx[row_d..row_d + sw].copy_from_slice(&src.bgc_idx[row_s..row_s + sw]);
        dst.isc_cbvp_ok[row_d..row_d + sw].copy_from_slice(&src.isc_cbvp_ok[row_s..row_s + sw]);
        dst.cu_pos_size[row_d..row_d + sw].copy_from_slice(&src.cu_pos_size[row_s..row_s + sw]);
    }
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
    rdoq_enable: bool,
    is_placebo: bool,
    pir_refresh_col: Option<usize>,
    rc: &RateControl,
    cutree_qp_map: Option<&[i8]>,
    cutree_bw: usize,
    bs: &mut Bitstream,
    ae_real: &mut MaecEncoder,
    ae_rdo: &mut MaecEncoder,
    state: &mut TreeState,
    arena: &mut PlanArena,
    scratch: &mut EncScratch,
    rec_pic: &mut Avs3Pic,
    mut save_plan: Option<&mut PatchPlanBuf>,
) {
    let lcu_size = sqh.lcu_size;
    let emit_bs = save_plan.is_none();
    let use_single_pass = params.single_pass_commit && emit_bs;
    if emit_bs {
        write_patch_hdr(bs, sqh, ph, pht);
    } else if let Some(pb) = save_plan.as_deref_mut() {
        pb.recs.clear();
        pb.lcu_ranges.clear();
        pb.isc_parts.clear();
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
    let mut lcu_done = 0usize;
    let mut patch_bits_est = 0u64;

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
        rdoq_enable,
        is_placebo,
        pir_force_intra: false,
        pir_max_ref_x: None,
        rc_lcu_qp_off: 0,
        cutree_qp_map,
        cutree_bw,
    };

    for ly in pht.lcu_y..(pht.lcu_y + pht.lcu_h) {
        /* Section 9.4 Step 1: Reset Inter-HMVP and Intra-HMVP at start of every LCU row in patch */
        state.hmvp.reset(sqh.num_of_hmvp_cand as usize);
        state.intra_hmvp.reset(sqh.num_of_intra_hmvp_cand as usize);
        if ph.picture_isc_os_enable_flag != 0 {
            scratch.isc_search.reset_lcu_row();
        }

        for lx in pht.lcu_x..(pht.lcu_x + pht.lcu_w) {
            let x0 = lx * lcu_size;
            let y0 = ly * lcu_size;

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

            /* Deterministic patch-local CBR QP nudge when CUDQP is active */
            fw.rc_lcu_qp_off = if rc.enabled && ph.cu_delta_qp_flag != 0 {
                rc.patch_row_qp_offset(patch_area_frac, lcu_done, total_lcus, patch_bits_est)
            } else {
                0
            };

            lcu_done += 1;
            let is_last_lcu = lcu_done == total_lcus;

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
                );
                patch_bits_est += (ae_rdo.bits_q8().saturating_sub(b_lcu_start) >> 8) as u64;

                if let Some(pb) = save_plan.as_deref_mut() {
                    let start = pb.recs.len();
                    pb.recs.extend_from_slice(&arena.cur_plan[..arena.cur_plan_len]);
                    for rec in &mut pb.recs[start..] {
                        if !rec.is_split && rec.cu.pred_mode == PredMode::Isc {
                            let s0 = rec.cu.isc_parts_start as usize;
                            let slen = rec.cu.isc_parts_len as usize;
                            let d0 = pb.isc_parts.len();
                            pb.isc_parts.extend_from_slice(&arena.isc_pool[s0..s0 + slen]);
                            rec.cu.isc_parts_start = d0 as u32;
                        }
                    }
                    pb.lcu_ranges.push((start, arena.cur_plan_len));
                }

                /* Phase 2: Deterministic commit into real MAEC & rec_pic */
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
                );
                if ph.picture_isc_os_enable_flag != 0 {
                    let iw = lcu_size.min(rec_pic.coded_w.saturating_sub(x0));
                    let ih = lcu_size.min(rec_pic.coded_h.saturating_sub(y0));
                    scratch.isc_search.index_cu(rec_pic, x0, y0, iw, ih);
                }
            }

            cabac_encode_lcu_end(ae_real, is_last_lcu);
        }
    }

    if emit_bs {
        ae_real.finish(bs);
        write_patch_end(bs);
    }
}

/// Stage 3 deterministic patch emission for two-stage ESAO/ALF/EALF picture packaging.
/// Emits exact LCU loop-filter enable flags (`CTX_ESAO_LCU_ENABLE=398`, `CTX_ALF_LCU_ENABLE=9`,
/// disjoint from all CU/SRCC contexts) right before replaying each saved LCU `PlanRec` tree into
/// `replay_pic` (keeping post-DBF/ESAO/ALF `rec_pic` intact for MD5 and DPB).
#[allow(clippy::too_many_arguments)]
fn replay_single_patch_with_lf(
    sqh: &Avs3Sqh,
    dpb: &Dpb,
    ph: &Avs3PicHdr,
    pht: &Avs3PatchHdr,
    orig_pic: &Avs3Pic,
    patch_id: u16,
    lambda_sse: f64,
    lambda_sad: f64,
    params: PresetParams,
    rdoq_enable: bool,
    is_placebo: bool,
    plan_buf: &PatchPlanBuf,
    bs: &mut Bitstream,
    ae_real: &mut MaecEncoder,
    state: &mut TreeState,
    scratch: &mut EncScratch,
    replay_pic: &mut Avs3Pic,
) {
    let lcu_size = sqh.lcu_size;
    write_patch_hdr(bs, sqh, ph, pht);
    if replay_pic.bit_depth == 8 && replay_pic.y_buf_u8.len() == replay_pic.y_buf.len() {
        replay_pic.y_u8_valid = true;
    }

    ae_real.reset(ph.pic_type);
    state.next_cu_id = (patch_id as u32) << 20;
    state.last_luma_cu_qp = pht.patch_qp as i32;
    let mut prev_delta_qp = 0i32;

    let total_lcus = pht.lcu_w * pht.lcu_h;
    let mut lcu_done = 0usize;

    let fw = FrameWork {
        sqh,
        dpb,
        ph,
        pht,
        orig_pic,
        patch_id,
        lambda_sse,
        lambda_sad,
        params,
        rdoq_enable,
        is_placebo,
        pir_force_intra: false,
        pir_max_ref_x: None,
        rc_lcu_qp_off: 0,
        cutree_qp_map: None,
        cutree_bw: 0,
    };

    for ly in pht.lcu_y..(pht.lcu_y + pht.lcu_h) {
        state.hmvp.reset(sqh.num_of_hmvp_cand as usize);
        state.intra_hmvp.reset(sqh.num_of_intra_hmvp_cand as usize);

        for lx in pht.lcu_x..(pht.lcu_x + pht.lcu_w) {
            let x0 = lx * lcu_size;
            let y0 = ly * lcu_size;
            let lcu_idx = ly * sqh.pic_width_in_lcu + lx;
            let (start, _len) = plan_buf.lcu_ranges[lcu_done];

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

            let mut cursor = start;
            replay_tree_node(
                &fw,
                ae_real,
                state,
                scratch,
                replay_pic,
                x0,
                y0,
                lcu_size,
                lcu_size,
                0,
                true,
                TreeComp::LumaChroma,
                ConsPred::None,
                &plan_buf.recs,
                &plan_buf.isc_parts,
                &mut cursor,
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

impl EncCore {
    #[allow(clippy::too_many_arguments)]
    fn encode_frame<F: FnMut(usize, &[u8])>(
        &mut self,
        orig_pic: &Avs3Pic,
        pic_type: PicType,
        doi: i32,
        poi: i32,
        temporal_id: u8,
        qp: i32,
        lookahead_cplx: Option<f64>,
        cutree_qp_map: Option<&[i8]>,
        cutree_bw: usize,
        out_buf: &mut Vec<u8>,
        mut on_patch: F,
    ) -> Result<EncStat, String> {
        /* Frame-level CBR/CRF/BBV QP selection (no-op in CQP mode) */
        let eff_qp = self
            .rc
            .choose_frame_qp_with_cplx(pic_type, temporal_id, qp, lookahead_cplx);

        /* Prepare Picture Header */
        let mut ph = pic_hdr_init(&self.sqh, &self.cfg, pic_type, doi, poi, eff_qp);
        ph.temporal_id = temporal_id;

        /* Build RPL0 / RPL1 before updating DPB (respecting preset max_refs_l0 / l1) */
        match pic_type {
            PicType::P => {
                let dpb_cap = self.sqh.max_dpb_size.saturating_sub(1).max(1);
                let max_refs = self.params.max_refs_l0.max(1).min(dpb_cap).min(4);
                ph.rpl[0] = dpb_build_rpl_ldp(&self.dpb, doi, poi, max_refs);
                ph.num_ref_active[0] = self
                    .params
                    .max_refs_l0
                    .max(1)
                    .min(ph.rpl[0].num_ref_pic)
                    .max(1);
                ph.num_ref_active[1] = 0;
                ph.num_ref_active_override_flag = u8::from(
                    ph.num_ref_active[0] != (self.sqh.num_ref_default_active_minus1[0] + 1),
                );
                ph.num_ref_active_minus1[0] = ph.num_ref_active[0] - 1;
                ph.num_ref_active_minus1[1] = 0;
            }
            PicType::B => {
                let dpb_cap = self.sqh.max_dpb_size.saturating_sub(1).max(1);
                let max_refs = self
                    .params
                    .max_refs_l0
                    .max(self.params.max_refs_l1)
                    .max(2)
                    .min(dpb_cap)
                    .min(4);
                let (rpl0, rpl1) = dpb_build_rpl_rab(&self.dpb, doi, poi, max_refs);
                ph.rpl[0] = rpl0;
                ph.rpl[1] = rpl1;
                ph.num_ref_active[0] = self
                    .params
                    .max_refs_l0
                    .max(1)
                    .min(ph.rpl[0].num_ref_pic)
                    .max(1);
                ph.num_ref_active[1] = self
                    .params
                    .max_refs_l1
                    .max(1)
                    .min(ph.rpl[1].num_ref_pic)
                    .max(1);
                let def0 = self.sqh.num_ref_default_active_minus1[0] + 1;
                let def1 = self.sqh.num_ref_default_active_minus1[1] + 1;
                ph.num_ref_active_override_flag =
                    u8::from(ph.num_ref_active[0] != def0 || ph.num_ref_active[1] != def1);
                ph.num_ref_active_minus1[0] = ph.num_ref_active[0] - 1;
                ph.num_ref_active_minus1[1] = ph.num_ref_active[1] - 1;
            }
            PicType::I => {
                ph.num_ref_active = [0, 0];
            }
        }

        /* Section 9.2.2, 9.2.4, 9.2.5: Update DPB & construct ref_list[0/1] */
        dpb_update_before_pic(&mut self.dpb, &ph);

        /* Take free reconstructed picture slot out of DPB */
        let (slot_idx, mut rec_pic) = dpb_take_free_slot(&mut self.dpb, &self.sqh)
            .ok_or_else(|| "DPB has no free picture slot".to_string())?;
        rec_pic.doi = doi;
        rec_pic.doi_mod = ph.decode_order_index as i32;
        rec_pic.poi = poi;
        rec_pic.temporal_id = temporal_id;
        rec_pic.pic_type = pic_type;
        rec_pic.qp = ph.picture_qp as i32;
        rec_pic.cu_delta_qp_flag = ph.cu_delta_qp_flag;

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
            ph.bbv_delay = self.rc.compute_bbv_delay(sqh_prefix_bytes);
        }

        let mut after_pic_hdr_len = 0usize;
        let mut patch_ranges: Vec<(usize, usize)> = Vec::with_capacity(num_patches);
        let two_stage_lf = self.sqh.esao_enable_flag != 0
            || self.sqh.ccsao_enable_flag != 0
            || self.sqh.alf_enable_flag != 0;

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
                rec_pic.clear_maps();
                rec_pic.patch_id.fill(u16::MAX);
                ph.esao = EsaoPicParam::default();
                ph.ccsao = CcsaoPicParam::default();
                ph.alf = AlfPicParam::default();
                ph.alf.is_ealf = self.sqh.ealf_enable_flag != 0;
                ph.alf.luma_filter_num = 1;
                ph.picture_alf_enable_flag = [0; 3];
            }
            rec_pic.qp = ph.picture_qp as i32;
            rec_pic.cu_delta_qp_flag = ph.cu_delta_qp_flag;
            let lambda_sse = calc_lambda_sse(ph.picture_qp as i32, pic_type);
            let lambda_sad = lambda_sse.sqrt();
            let rdoq_enable = self.cfg.rdoq_enable && (!self.params.single_pass_commit || two_stage_lf);

            if !two_stage_lf {
                /* Direct zero-overhead path (ESAO & ALF/EALF disabled) */
                if pic_type == PicType::I {
                    write_intra_pic_hdr(&mut self.bs, &self.sqh, &ph);
                } else {
                    write_inter_pic_hdr(&mut self.bs, &self.sqh, &ph);
                }
                after_pic_hdr_len = self.bs.byte_count();
                patch_ranges.clear();

                if num_patches <= 1 || self.eff_threads <= 1 {
                    for p in 0..num_patches {
                        let pht = patch_hdr_init(&self.sqh, &ph, p);
                        let p_start = self.bs.byte_count();
                        encode_single_patch(
                            &self.sqh,
                            &self.dpb,
                            &ph,
                            &pht,
                            orig_pic,
                            p as u16,
                            lambda_sse,
                            lambda_sad,
                            self.params,
                            rdoq_enable,
                            self.is_placebo,
                            pir_refresh_col,
                            &self.rc,
                            cutree_qp_map,
                            cutree_bw,
                            &mut self.bs,
                            &mut self.ae_real,
                            &mut self.ae_rdo,
                            &mut self.state,
                            &mut self.arena,
                            &mut self.scratch,
                            &mut rec_pic,
                            None,
                        );
                        let p_end = self.bs.byte_count();
                        patch_ranges.push((p_start, p_end));
                    }
                } else {
                    let num_workers = self.eff_threads.min(num_patches);
                    while self.workers.len() < num_workers {
                        self.workers.push(PatchWorker::new(&self.sqh));
                    }
                    let patch_hdrs: Vec<Avs3PatchHdr> = (0..num_patches)
                        .map(|p| patch_hdr_init(&self.sqh, &ph, p))
                        .collect();

                    let sqh_ref = &self.sqh;
                    let dpb_ref = &self.dpb;
                    let ph_ref = &ph;
                    let patch_hdrs_ref = &patch_hdrs;
                    let rc_ref = &self.rc;
                    let params = self.params;
                    let is_placebo = self.is_placebo;

                    std::thread::scope(|scope| {
                        for (wid, worker) in self.workers[..num_workers].iter_mut().enumerate() {
                            worker.rec_pic.doi = doi;
                            worker.rec_pic.doi_mod = ph_ref.decode_order_index as i32;
                            worker.rec_pic.poi = poi;
                            worker.rec_pic.temporal_id = temporal_id;
                            worker.rec_pic.pic_type = pic_type;
                            worker.rec_pic.qp = ph_ref.picture_qp as i32;
                            worker.rec_pic.cu_delta_qp_flag = ph_ref.cu_delta_qp_flag;
                            worker.rec_pic.coded_flag.fill(0);
                            worker.rec_pic.patch_id.fill(u16::MAX);

                            scope.spawn(move || {
                                let mut p = wid;
                                let mut slot = 0usize;
                                while p < num_patches {
                                    if slot >= worker.patch_bs.len() {
                                        worker.patch_bs.push((p, Bitstream::with_capacity(16384)));
                                    }
                                    worker.patch_bs[slot].0 = p;
                                    worker.patch_bs[slot].1.reset();
                                    encode_single_patch(
                                        sqh_ref,
                                        dpb_ref,
                                        ph_ref,
                                        &patch_hdrs_ref[p],
                                        orig_pic,
                                        p as u16,
                                        lambda_sse,
                                        lambda_sad,
                                        params,
                                        rdoq_enable,
                                        is_placebo,
                                        pir_refresh_col,
                                        rc_ref,
                                        cutree_qp_map,
                                        cutree_bw,
                                        &mut worker.patch_bs[slot].1,
                                        &mut worker.ae_real,
                                        &mut worker.ae_rdo,
                                        &mut worker.state,
                                        &mut worker.arena,
                                        &mut worker.scratch,
                                        &mut worker.rec_pic,
                                        None,
                                    );
                                    p += num_workers;
                                    slot += 1;
                                }
                            });
                        }
                    });

                    for p in 0..num_patches {
                        let wid = p % num_workers;
                        let slot = p / num_workers;
                        let (pid, ref pbs) = self.workers[wid].patch_bs[slot];
                        debug_assert_eq!(pid, p);
                        let slice = pbs.as_slice();
                        let p_start = self.bs.byte_count();
                        self.bs.write_raw_bytes(slice);
                        let p_end = self.bs.byte_count();
                        patch_ranges.push((p_start, p_end));
                        copy_patch_region(
                            &mut rec_pic,
                            &self.workers[wid].rec_pic,
                            &patch_hdrs[p],
                            lcu_size,
                        );
                    }
                }
            } else {
                /* Two-Stage Picture Packaging for ESAO + ALF/EALF:
                 * Stage 1: Encode all patches (saving per-LCU PlanRecs) & merge rec_pic
                 * Stage 1.5/2: Run DBF -> ESAO -> ALF/EALF on rec_pic & populate ph.{esao,alf}
                 * Stage 3: Emit PicHdr with final LF params + replay patches with LCU LF flags */
                let patch_hdrs: Vec<Avs3PatchHdr> = (0..num_patches)
                    .map(|p| patch_hdr_init(&self.sqh, &ph, p))
                    .collect();

                if num_patches <= 1 || self.eff_threads <= 1 {
                    while self.st_patch_plans.len() < num_patches {
                        self.st_patch_plans.push(PatchPlanBuf::default());
                    }
                    for p in 0..num_patches {
                        encode_single_patch(
                            &self.sqh,
                            &self.dpb,
                            &ph,
                            &patch_hdrs[p],
                            orig_pic,
                            p as u16,
                            lambda_sse,
                            lambda_sad,
                            self.params,
                            rdoq_enable,
                            self.is_placebo,
                            pir_refresh_col,
                            &self.rc,
                            cutree_qp_map,
                            cutree_bw,
                            &mut self.bs,
                            &mut self.ae_real,
                            &mut self.ae_rdo,
                            &mut self.state,
                            &mut self.arena,
                            &mut self.scratch,
                            &mut rec_pic,
                            Some(&mut self.st_patch_plans[p]),
                        );
                    }
                } else {
                    let num_workers = self.eff_threads.min(num_patches);
                    while self.workers.len() < num_workers {
                        self.workers.push(PatchWorker::new(&self.sqh));
                    }
                    let sqh_ref = &self.sqh;
                    let dpb_ref = &self.dpb;
                    let ph_ref = &ph;
                    let patch_hdrs_ref = &patch_hdrs;
                    let rc_ref = &self.rc;
                    let params = self.params;
                    let is_placebo = self.is_placebo;

                    std::thread::scope(|scope| {
                        for (wid, worker) in self.workers[..num_workers].iter_mut().enumerate() {
                            worker.rec_pic.doi = doi;
                            worker.rec_pic.doi_mod = ph_ref.decode_order_index as i32;
                            worker.rec_pic.poi = poi;
                            worker.rec_pic.temporal_id = temporal_id;
                            worker.rec_pic.pic_type = pic_type;
                            worker.rec_pic.qp = ph_ref.picture_qp as i32;
                            worker.rec_pic.cu_delta_qp_flag = ph_ref.cu_delta_qp_flag;
                            worker.rec_pic.coded_flag.fill(0);
                            worker.rec_pic.patch_id.fill(u16::MAX);

                            scope.spawn(move || {
                                let mut p = wid;
                                let mut slot = 0usize;
                                while p < num_patches {
                                    if slot >= worker.patch_bs.len() {
                                        worker.patch_bs.push((p, Bitstream::with_capacity(16384)));
                                    }
                                    if slot >= worker.patch_plans.len() {
                                        worker.patch_plans.push((p, PatchPlanBuf::default()));
                                    }
                                    worker.patch_bs[slot].0 = p;
                                    worker.patch_plans[slot].0 = p;
                                    encode_single_patch(
                                        sqh_ref,
                                        dpb_ref,
                                        ph_ref,
                                        &patch_hdrs_ref[p],
                                        orig_pic,
                                        p as u16,
                                        lambda_sse,
                                        lambda_sad,
                                        params,
                                        rdoq_enable,
                                        is_placebo,
                                        pir_refresh_col,
                                        rc_ref,
                                        cutree_qp_map,
                                        cutree_bw,
                                        &mut worker.patch_bs[slot].1,
                                        &mut worker.ae_real,
                                        &mut worker.ae_rdo,
                                        &mut worker.state,
                                        &mut worker.arena,
                                        &mut worker.scratch,
                                        &mut worker.rec_pic,
                                        Some(&mut worker.patch_plans[slot].1),
                                    );
                                    p += num_workers;
                                    slot += 1;
                                }
                            });
                        }
                    });

                    for p in 0..num_patches {
                        let wid = p % num_workers;
                        copy_patch_region(
                            &mut rec_pic,
                            &self.workers[wid].rec_pic,
                            &patch_hdrs[p],
                            lcu_size,
                        );
                    }
                }

                /* Stage 1.5: In-Loop Deblocking Filter (Sec 9.10) */
                deblock_pic(&mut rec_pic, &self.sqh, &ph, Some(&self.dpb));

                /* Stage 2: Solve & Apply ESAO (Sec 9.11.2) -> CCSAO (Sec 9.11.3) -> ALF/EALF (Sec 9.12) */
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
                    dbf_pic.y_buf.copy_from_slice(&rec_pic.y_buf);
                    dbf_pic.u_buf.copy_from_slice(&rec_pic.u_buf);
                    dbf_pic.v_buf.copy_from_slice(&rec_pic.v_buf);
                }
                if self.sqh.esao_enable_flag != 0 {
                    esao_encode_picture(orig_pic, &mut rec_pic, &self.sqh, &mut ph, lambda_sse);
                }
                if self.sqh.ccsao_enable_flag != 0 {
                    let dbf_ref = self
                        .ccsao_dbf_pic
                        .as_ref()
                        .expect("ccsao_dbf_pic snapshot initialized");
                    ccsao_encode_picture(
                        orig_pic,
                        dbf_ref,
                        &mut rec_pic,
                        &self.sqh,
                        &mut ph,
                        lambda_sse,
                    );
                }
                if self.sqh.alf_enable_flag != 0 {
                    alf_encode_picture(orig_pic, &mut rec_pic, &self.sqh, &mut ph, lambda_sse);
                }

                /* Stage 3: Emit Final PicHdr (with solved ESAO/ALF params) + Patch Replay */
                self.bs.reset();
                if emit_sqh {
                    write_sqh(&mut self.bs, &self.sqh);
                }
                if pic_type == PicType::I {
                    write_intra_pic_hdr(&mut self.bs, &self.sqh, &ph);
                } else {
                    write_inter_pic_hdr(&mut self.bs, &self.sqh, &ph);
                }
                after_pic_hdr_len = self.bs.byte_count();
                patch_ranges.clear();

                if num_patches <= 1 || self.eff_threads <= 1 {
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
                    replay_pic.doi_mod = ph.decode_order_index as i32;
                    replay_pic.poi = poi;
                    replay_pic.temporal_id = temporal_id;
                    replay_pic.pic_type = pic_type;
                    replay_pic.qp = ph.picture_qp as i32;
                    replay_pic.cu_delta_qp_flag = ph.cu_delta_qp_flag;
                    replay_pic.clear_maps();
                    replay_pic.patch_id.fill(u16::MAX);

                    for p in 0..num_patches {
                        let p_start = self.bs.byte_count();
                        replay_single_patch_with_lf(
                            &self.sqh,
                            &self.dpb,
                            &ph,
                            &patch_hdrs[p],
                            orig_pic,
                            p as u16,
                            lambda_sse,
                            lambda_sad,
                            self.params,
                            rdoq_enable,
                            self.is_placebo,
                            &self.st_patch_plans[p],
                            &mut self.bs,
                            &mut self.ae_real,
                            &mut self.state,
                            &mut self.scratch,
                            replay_pic,
                        );
                        let p_end = self.bs.byte_count();
                        patch_ranges.push((p_start, p_end));
                    }
                } else {
                    let num_workers = self.eff_threads.min(num_patches);
                    let sqh_ref = &self.sqh;
                    let dpb_ref = &self.dpb;
                    let ph_ref = &ph;
                    let patch_hdrs_ref = &patch_hdrs;
                    let params = self.params;
                    let is_placebo = self.is_placebo;

                    std::thread::scope(|scope| {
                        for (wid, worker) in self.workers[..num_workers].iter_mut().enumerate() {
                            worker.rec_pic.clear_maps();
                            worker.rec_pic.patch_id.fill(u16::MAX);

                            scope.spawn(move || {
                                let mut p = wid;
                                let mut slot = 0usize;
                                while p < num_patches {
                                    debug_assert_eq!(worker.patch_plans[slot].0, p);
                                    worker.patch_bs[slot].0 = p;
                                    worker.patch_bs[slot].1.reset();
                                    replay_single_patch_with_lf(
                                        sqh_ref,
                                        dpb_ref,
                                        ph_ref,
                                        &patch_hdrs_ref[p],
                                        orig_pic,
                                        p as u16,
                                        lambda_sse,
                                        lambda_sad,
                                        params,
                                        rdoq_enable,
                                        is_placebo,
                                        &worker.patch_plans[slot].1,
                                        &mut worker.patch_bs[slot].1,
                                        &mut worker.ae_real,
                                        &mut worker.state,
                                        &mut worker.scratch,
                                        &mut worker.rec_pic,
                                    );
                                    p += num_workers;
                                    slot += 1;
                                }
                            });
                        }
                    });

                    for p in 0..num_patches {
                        let wid = p % num_workers;
                        let slot = p / num_workers;
                        let (pid, ref pbs) = self.workers[wid].patch_bs[slot];
                        debug_assert_eq!(pid, p);
                        let slice = pbs.as_slice();
                        let p_start = self.bs.byte_count();
                        self.bs.write_raw_bytes(slice);
                        let p_end = self.bs.byte_count();
                        patch_ranges.push((p_start, p_end));
                    }
                }
            }

            /* Check CBR/VBV BBV underflow guard before committing */
            if attempt + 1 < max_attempts && (ph.picture_qp as i32) < max_qp {
                let body_bits =
                    ((self.bs.byte_count().saturating_sub(sqh_prefix_bytes + 4)) * 8) as f64;
                let budget_bits = self.rc.current_bbv_budget_bits();
                if body_bits > 0.88 * budget_bits {
                    let ratio = (body_bits / (budget_bits * 0.80).max(256.0)).max(1.1);
                    let bump = (8.0 * ratio.log2()).ceil().max(4.0) as i32;
                    ph.picture_qp = clip3(0, max_qp, ph.picture_qp as i32 + bump) as u8;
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

        /* Section 9.10: In-loop Deblocking Filter (already ran in Stage 1.5 if two_stage_lf) */
        if !two_stage_lf {
            deblock_pic(&mut rec_pic, &self.sqh, &ph, Some(&self.dpb));
        }

        /* Table 13 extension_and_user_data(1): Picture MD5 user_data (0xB2) */
        let md5_user_data = if self.cfg.emit_md5 {
            let digest = md5_pic_coded_u16(&rec_pic);
            let mut ubs = Bitstream::with_capacity(32);
            write_pic_md5_user_data(&mut ubs, &digest);
            Some(ubs)
        } else {
            None
        };

        /* Pad border margins for subsequent Inter MC and refresh 8-bit u8 shadow plane */
        pic_pad_border(&mut rec_pic);
        rec_pic.sync_y_u8();

        /* Insert reconstructed picture back into DPB */
        dpb_insert_pic(&mut self.dpb, slot_idx, rec_pic, &ph);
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
        self.rc.update_after_frame_with_sc(
            pic_type,
            ph.picture_qp as i32,
            out_buf.len(),
            pic_after_sc_bytes,
        );

        Ok(EncStat {
            has_pkt: true,
            pkt_bytes: out_buf.len(),
            pic_type,
            doi,
            poi,
            qp: ph.picture_qp as i32,
        })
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
        let rc = RateControl::new_with_crf(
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
        let eff_la_depth = if cfg.lookahead == 0 || params.is_zerolatency || cfg.intra_period == 1 {
            0
        } else {
            cfg.lookahead.min(40)
        };
        let eff_cutree = cfg.cutree && eff_la_depth > 0 && cfg.cudqp_enable;
        let la_queue = LookaheadQueue::new(
            eff_la_depth,
            eff_cutree,
            sqh.pic_width_in_luma,
            sqh.pic_height_in_luma,
        );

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
            (0..num_slots)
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
        let num_patches = sqh.num_patch_cols * sqh.num_patch_rows;
        let workers = if num_patches > 1 && eff_threads > 1 {
            let nw = eff_threads.min(num_patches);
            (0..nw).map(|_| PatchWorker::new(&sqh)).collect()
        } else {
            Vec::new()
        };

        Ok(Self {
            core: EncCore {
                cfg: cfg.clone(),
                sqh,
                params,
                is_placebo,
                eff_threads,
                rc,
                dpb,
                bs: Bitstream::with_capacity(init_bs_cap),
                ae_real: MaecEncoder::new(PicType::I, 65536),
                ae_rdo: MaecEncoder::new_rdo(PicType::I),
                state: TreeState::default(),
                last_coded_doi: 0,
                has_coded_pic: false,
                seq_hdr_emitted: false,
                arena: PlanArena::new(),
                scratch: EncScratch::new(),
                replay_pic: None,
                ccsao_dbf_pic: None,
                st_patch_plans: Vec::new(),
                workers,
            },
            next_doi: 0,
            gop_buf,
            gop_cnt: 0,
            ready_q,
            ready_head: 0,
            ready_cnt: 0,
            la_queue,
        })
    }

    pub fn sqh(&self) -> &Avs3Sqh {
        &self.core.sqh
    }

    fn enqueue_ready_from_gop(
        &mut self,
        gop_idx: usize,
        pic_type: PicType,
        temporal_id: u8,
        qp_offset: i32,
    ) {
        let pos = (self.ready_head + self.ready_cnt) % MAX_GOP_BUF;
        let dst = &mut self.ready_q[pos];
        let src = &mut self.gop_buf[gop_idx];

        /* Swap pixel buffers in O(1) to avoid full frame memcpy */
        std::mem::swap(&mut dst.pic, &mut src.pic);
        std::mem::swap(&mut dst.cutree_qp_off, &mut src.cutree_qp_off);

        dst.poi = src.poi;
        dst.temporal_id = temporal_id;
        dst.pic_type = pic_type;
        dst.qp_offset = qp_offset;
        dst.lookahead_cplx = src.lookahead_cplx;
        self.ready_cnt += 1;
    }

    fn schedule_gop_buffer(&mut self) {
        let n = self.gop_cnt;
        if n == 0 {
            return;
        }
        let ip = self.core.cfg.intra_period;

        if n == 4 {
            /* Hierarchical GOP-4 coding order: [3 (T0), 1 (T1), 0 (T2), 2 (T2)] */
            const ORD4: [usize; 4] = [3, 1, 0, 2];
            const TID4: [u8; 4] = [0, 1, 2, 2];
            const QPO4: [i32; 4] = [1, 2, 3, 3];
            for i in 0..4 {
                let gi = ORD4[i];
                let p_poi = self.gop_buf[gi].poi;
                let pt = if ip > 0 && (p_poi % ip) == 0 {
                    PicType::I
                } else {
                    PicType::B
                };
                let qpo = if pt == PicType::I { 0 } else { QPO4[i] };
                self.enqueue_ready_from_gop(gi, pt, TID4[i], qpo);
            }
        } else if n == 8 {
            /* Hierarchical GOP-8 coding order: [7, 3, 1, 0, 2, 5, 4, 6] */
            const ORD8: [usize; 8] = [7, 3, 1, 0, 2, 5, 4, 6];
            const TID8: [u8; 8] = [0, 1, 2, 3, 3, 2, 3, 3];
            const QPO8: [i32; 8] = [1, 2, 3, 4, 4, 3, 4, 4];
            for i in 0..8 {
                let gi = ORD8[i];
                let p_poi = self.gop_buf[gi].poi;
                let pt = if ip > 0 && (p_poi % ip) == 0 {
                    PicType::I
                } else {
                    PicType::B
                };
                let qpo = if pt == PicType::I { 0 } else { QPO8[i] };
                self.enqueue_ready_from_gop(gi, pt, TID8[i], qpo);
            }
        } else {
            /* Partial trailing GOP: encode last frame first as anchor, then remaining in display order */
            let last = n - 1;
            let last_poi = self.gop_buf[last].poi;
            let lpt = if ip > 0 && (last_poi % ip) == 0 {
                PicType::I
            } else {
                PicType::B
            };
            self.enqueue_ready_from_gop(last, lpt, 0, if lpt == PicType::I { 0 } else { 1 });
            for i in 0..last {
                let p_poi = self.gop_buf[i].poi;
                let pt = if ip > 0 && (p_poi % ip) == 0 {
                    PicType::I
                } else {
                    PicType::B
                };
                self.enqueue_ready_from_gop(i, pt, 1, if pt == PicType::I { 0 } else { 2 });
            }
        }

        self.gop_cnt = 0;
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
            let (mut la_frame_opt, direct_pic_opt) = if self.la_queue.is_active() {
                if let Some(pic) = in_pic {
                    self.la_queue.push_frame(pic, self.core.sqh.lcu_size);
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

            let (poi, la_cplx, cutree_slice): (i32, Option<f64>, Option<&[i8]>) =
                if let Some(ref mut lf) = la_frame_opt {
                    std::mem::swap(&mut self.gop_buf[0].pic, &mut lf.pic);
                    let ct = if lf.cutree_qp_off.is_empty() {
                        None
                    } else {
                        Some(lf.cutree_qp_off.as_slice())
                    };
                    (lf.poi, Some(lf.frame_cplx), ct)
                } else if let Some(pic) = direct_pic_opt {
                    copy_pic_pixels(&mut self.gop_buf[0].pic, pic);
                    (pic.poi, None, None)
                } else {
                    return Ok(None);
                };

            let doi = self.next_doi;
            self.next_doi += 1;
            let ip = self.core.cfg.intra_period;
            let pt = if doi == 0 {
                PicType::I
            } else if self.core.cfg.intra_refresh {
                /* Periodic Intra Refresh: Frame 0 is I, all subsequent frames are P with rolling intra column */
                PicType::P
            } else if ip == 1 || (ip > 1 && (poi % ip) == 0) {
                PicType::I
            } else {
                PicType::P
            };
            let qp = self.core.cfg.qp + if pt == PicType::P { 1 } else { 0 };
            let stat = self.core.encode_frame(
                &self.gop_buf[0].pic,
                pt,
                doi,
                poi,
                0,
                qp,
                la_cplx,
                cutree_slice,
                self.la_queue.bw,
                out_buf,
                on_patch,
            )?;
            return Ok(Some(stat));
        }

        /* RA-B Reordering Path (with optional LookaheadQueue prefix) */
        let gop_size = match self.core.cfg.gop_size {
            4 => 4usize,
            8 => 8usize,
            _ => 4usize,
        };

        if self.la_queue.is_active() {
            if let Some(pic) = in_pic {
                self.la_queue.push_frame(pic, self.core.sqh.lcu_size);
                if self.la_queue.len() > self.la_queue.depth {
                    if let Some(mut lf) = self.la_queue.pop_analyzed() {
                        if self.next_doi == 0 && self.gop_cnt == 0 && self.ready_cnt == 0 {
                            std::mem::swap(&mut self.gop_buf[0].pic, &mut lf.pic);
                            let doi = self.next_doi;
                            self.next_doi += 1;
                            let qp = self.core.cfg.qp;
                            let ct = if lf.cutree_qp_off.is_empty() {
                                None
                            } else {
                                Some(lf.cutree_qp_off.as_slice())
                            };
                            let stat = self.core.encode_frame(
                                &self.gop_buf[0].pic,
                                PicType::I,
                                doi,
                                lf.poi,
                                0,
                                qp,
                                Some(lf.frame_cplx),
                                ct,
                                self.la_queue.bw,
                                out_buf,
                                on_patch,
                            )?;
                            return Ok(Some(stat));
                        }
                        let slot = &mut self.gop_buf[self.gop_cnt];
                        std::mem::swap(&mut slot.pic, &mut lf.pic);
                        slot.poi = lf.poi;
                        slot.lookahead_cplx = Some(lf.frame_cplx);
                        slot.cutree_qp_off = lf.cutree_qp_off;
                        self.gop_cnt += 1;
                        if self.gop_cnt >= gop_size {
                            self.schedule_gop_buffer();
                        }
                    }
                }
            } else if self.ready_cnt == 0 {
                /* Flush: drain remaining la_queue frames into gop_buf, then schedule */
                while self.gop_cnt < gop_size && !self.la_queue.is_empty() {
                    if let Some(mut lf) = self.la_queue.pop_analyzed() {
                        if self.next_doi == 0 && self.gop_cnt == 0 {
                            std::mem::swap(&mut self.gop_buf[0].pic, &mut lf.pic);
                            let doi = self.next_doi;
                            self.next_doi += 1;
                            let qp = self.core.cfg.qp;
                            let ct = if lf.cutree_qp_off.is_empty() {
                                None
                            } else {
                                Some(lf.cutree_qp_off.as_slice())
                            };
                            let stat = self.core.encode_frame(
                                &self.gop_buf[0].pic,
                                PicType::I,
                                doi,
                                lf.poi,
                                0,
                                qp,
                                Some(lf.frame_cplx),
                                ct,
                                self.la_queue.bw,
                                out_buf,
                                on_patch,
                            )?;
                            return Ok(Some(stat));
                        }
                        let slot = &mut self.gop_buf[self.gop_cnt];
                        std::mem::swap(&mut slot.pic, &mut lf.pic);
                        slot.poi = lf.poi;
                        slot.lookahead_cplx = Some(lf.frame_cplx);
                        slot.cutree_qp_off = lf.cutree_qp_off;
                        self.gop_cnt += 1;
                    }
                }
                if self.gop_cnt > 0 {
                    self.schedule_gop_buffer();
                }
            }
        } else if let Some(pic) = in_pic {
            if self.next_doi == 0 && self.gop_cnt == 0 && self.ready_cnt == 0 {
                /* Frame 0: encode immediately as I-frame */
                copy_pic_pixels(&mut self.gop_buf[0].pic, pic);
                let doi = self.next_doi;
                self.next_doi += 1;
                let qp = self.core.cfg.qp;
                let stat = self.core.encode_frame(
                    &self.gop_buf[0].pic,
                    PicType::I,
                    doi,
                    pic.poi,
                    0,
                    qp,
                    None,
                    None,
                    0,
                    out_buf,
                    on_patch,
                )?;
                return Ok(Some(stat));
            }

            /* Buffer incoming frame into current GOP */
            copy_pic_pixels(&mut self.gop_buf[self.gop_cnt].pic, pic);
            self.gop_buf[self.gop_cnt].poi = pic.poi;
            self.gop_buf[self.gop_cnt].lookahead_cplx = None;
            self.gop_buf[self.gop_cnt].cutree_qp_off.clear();
            self.gop_cnt += 1;

            if self.gop_cnt >= gop_size {
                self.schedule_gop_buffer();
            }
        } else {
            /* Flush: schedule any partial trailing GOP */
            if self.ready_cnt == 0 && self.gop_cnt > 0 {
                self.schedule_gop_buffer();
            }
        }

        if self.ready_cnt == 0 {
            return Ok(None);
        }

        let slot = &self.ready_q[self.ready_head];
        let doi = self.next_doi;
        self.next_doi += 1;
        let max_qp = 63 + 8 * (self.core.sqh.bit_depth - 8);
        let qp = clip3(0, max_qp, self.core.cfg.qp + slot.qp_offset);
        let ct = if slot.cutree_qp_off.is_empty() {
            None
        } else {
            Some(slot.cutree_qp_off.as_slice())
        };

        let stat = self.core.encode_frame(
            &slot.pic,
            slot.pic_type,
            doi,
            slot.poi,
            slot.temporal_id,
            qp,
            slot.lookahead_cplx,
            ct,
            self.la_queue.bw,
            out_buf,
            on_patch,
        )?;
        self.ready_head = (self.ready_head + 1) % MAX_GOP_BUF;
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
        dpb_pop_output(&mut self.core.dpb, max_output_poi, force_all)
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

        for &(gop_size, low_delay) in &[(1i32, true), (4i32, false), (8i32, false)] {
            for &n_frames in &[1usize, 2, 4, 5, 6, 9, 10] {
                let mut cfg = Avs3Cfg::default();
                cfg.width = 64;
                cfg.height = 64;
                cfg.lcu_size = 64;
                apply_preset_to_cfg(&mut cfg, Preset::Ultrafast, Tune::Default);
                cfg.intra_period = 32;
                cfg.gop_size = gop_size;
                cfg.low_delay = low_delay;
                cfg.crf = Some(28.0);
                cfg.cutree = true;
                cfg.lookahead = 8;
                cfg.cudqp_enable = true;
                cfg.threads = 1;

                let mut enc = Avs3Encoder::new(&cfg).expect("create lookahead flush enc");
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
                    "encoded frame count mismatch for gop={gop_size} low_delay={low_delay} N={n_frames}"
                );
                let expected_pois: Vec<i32> = (0..n_frames as i32).collect();
                assert_eq!(
                    recon_pois, expected_pois,
                    "recon POI sequence mismatch for gop={gop_size} low_delay={low_delay} N={n_frames}"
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
}
