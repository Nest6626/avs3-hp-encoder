//! High-Level Syntax (HLS) initialization and writers strictly following
//! T/AI 109.2-2021 (Table 14 SQH, Table 15 RPL, Tables 29 & 30 PicHdr,
//! Table 33 PatchHdr, Table 19 UserData, Appendix A & Appendix B).

use crate::bitstream::Bitstream;
use crate::tables::{
    build_wq_parametric_matrices, find_level_by_id, fps_to_frame_rate_code,
    frame_rate_code_to_fps, level_max_dpb, select_level_id_with_bbv, AVS3_ESAO_TABLE_UV,
    AVS3_WQ_DEFAULT_4X4, AVS3_WQ_DEFAULT_8X8,
};
use crate::types::{
    align_up, avs3_log2, clip3, AlfPicParam, Avs3Cfg, Avs3PatchHdr, Avs3PicHdr, Avs3Sqh,
    CcsaoPicParam, EsaoPicParam, PicType, Rpl, WeightQuantPicParam, AVS3_MAX_DPB_SIZE,
    AVS3_MAX_HMVP_CAND, AVS3_MAX_INTRA_HMVP_CAND, AVS3_MAX_PATCHES, AVS3_MINI_SIZE,
    AVS3_MIN_CU_SIZE, AVS3_PROFILE_HIGH_10, AVS3_PROFILE_HIGH_8, AVS3_SC_INTER_PIC,
    AVS3_SC_INTRA_PIC, AVS3_SC_PATCH_END, AVS3_SC_SEQ_END, AVS3_SC_SEQ_START, AVS3_SC_USER_DATA,
};

/* =========================================================================
 * Header Initialization
 * ========================================================================= */

/// Computes `(patch_cols, patch_rows)` request values for multi-patch threading.
/// Strictly obeys T/AI 109.2-2021 Appendix B (`patch_width >= min(2, pic_w_lcu)` and
/// `num_patches <= min(128, max_patches)`), matching the exact uniform-grid division
/// applied inside `sqh_init()`.
pub fn compute_auto_patch_grid(
    pic_w_lcu: usize,
    pic_h_lcu: usize,
    threads: usize,
    max_patches: usize,
) -> (usize, usize) {
    if pic_w_lcu == 0 || pic_h_lcu == 0 || threads <= 1 {
        return (1, 1);
    }
    let limit = max_patches.clamp(1, AVS3_MAX_PATCHES);
    let min_pw = pic_w_lcu.min(2).max(1);
    let max_req_cols = (pic_w_lcu / min_pw).max(1);
    let max_req_rows = pic_h_lcu.max(1);

    let mut max_achievable = 1usize;
    let mut candidates = Vec::new();
    for req_cols in 1..=max_req_cols {
        let pw = (pic_w_lcu / req_cols).clamp(min_pw, pic_w_lcu);
        let actual_cols = (pic_w_lcu / pw).max(1);
        for req_rows in 1..=max_req_rows {
            let ph = (pic_h_lcu / req_rows).clamp(1, pic_h_lcu);
            let actual_rows = ((pic_h_lcu + ph - 1) / ph).max(1);
            let actual_patches = actual_cols * actual_rows;
            if actual_patches <= limit {
                if actual_patches > max_achievable {
                    max_achievable = actual_patches;
                }
                candidates.push((req_cols, req_rows, actual_cols, actual_rows, actual_patches));
            }
        }
    }

    let target = threads.clamp(1, max_achievable);
    let mut best = (1usize, 1usize);
    let mut best_key: Option<(bool, usize, usize, bool)> = None;

    for (req_cols, req_rows, actual_cols, actual_rows, actual_patches) in candidates {
        let meets = actual_patches >= target;
        let dist = if meets {
            actual_patches - target
        } else {
            target - actual_patches
        };
        let exact = actual_cols == req_cols && actual_rows == req_rows;
        // Order: meets (true > false), smallest dist, fewest cols, exact match (true > false)
        let key = (!meets, dist, actual_cols, !exact);
        if best_key.map_or(true, |bk| key < bk) {
            best_key = Some(key);
            best = (req_cols, req_rows);
        }
    }

    best
}

pub fn sqh_init(cfg: &Avs3Cfg) -> Result<Avs3Sqh, String> {
    if cfg.width == 0 || cfg.height == 0 {
        return Err("width and height must be positive".to_string());
    }
    if (cfg.width & 1) != 0 || (cfg.height & 1) != 0 {
        return Err("4:2:0 requires even width and height".to_string());
    }
    if cfg.bit_depth != 8 && cfg.bit_depth != 10 {
        return Err(format!("unsupported bit_depth {}", cfg.bit_depth));
    }

    let sample_bd = if cfg.sample_precision != 0 {
        cfg.sample_precision
    } else {
        cfg.bit_depth
    };
    if sample_bd != 8 && sample_bd != 10 {
        return Err(format!("unsupported sample_precision {sample_bd}"));
    }
    if cfg.bit_depth < sample_bd {
        return Err("encoding bit_depth must be >= sample_precision".to_string());
    }

    let profile = if cfg.profile_id != 0 {
        cfg.profile_id
    } else if cfg.bit_depth == 10 || sample_bd == 10 {
        AVS3_PROFILE_HIGH_10
    } else {
        AVS3_PROFILE_HIGH_8
    };
    if profile != AVS3_PROFILE_HIGH_8 && profile != AVS3_PROFILE_HIGH_10 {
        return Err(format!(
            "unsupported profile_id 0x{profile:02x} (expected 0x30 or 0x32)"
        ));
    }
    if profile == AVS3_PROFILE_HIGH_8 && (cfg.bit_depth != 8 || sample_bd != 8) {
        return Err("High 8-bit profile (0x30) requires 8-bit precision".to_string());
    }

    let mut sqh = Avs3Sqh::default();
    sqh.profile_id = profile;
    sqh.progressive_sequence = 1;
    sqh.field_coded_sequence = 0;
    sqh.library_stream_flag = 0;
    sqh.library_picture_enable_flag = 0;
    sqh.horizontal_size = cfg.width as u16;
    sqh.vertical_size = cfg.height as u16;
    sqh.chroma_format = 1; // 4:2:0
    sqh.sample_precision = if sample_bd == 10 { 2 } else { 1 };
    sqh.encoding_precision = if cfg.bit_depth == 10 { 2 } else { 1 };
    sqh.bit_depth = cfg.bit_depth;
    sqh.sample_bit_depth = sample_bd;
    sqh.aspect_ratio = 1; // SAR 1.0

    let req_fps = if cfg.fps > 0 { cfg.fps } else { 30 };
    sqh.frame_rate_code = if cfg.frame_rate_code > 0 {
        cfg.frame_rate_code
    } else {
        fps_to_frame_rate_code(req_fps)
    };
    let fps = frame_rate_code_to_fps(sqh.frame_rate_code);

    /* Partitioning parameters (Appendix B High Profile compliant) */
    let lcu_size = match cfg.lcu_size {
        32 | 64 | 128 => cfg.lcu_size,
        _ => 128,
    };
    let lcu_log2 = avs3_log2(lcu_size);
    sqh.log2_lcu_size_minus2 = (lcu_log2 - 2) as u8;
    sqh.log2_min_cu_size_minus2 = 0; // 4
    sqh.log2_max_part_ratio_minus2 = 1; // MaxPartRatio = 8
    sqh.max_split_times_minus6 = 0; // MaxSplitTimes = 6
    sqh.log2_min_qt_size_minus2 = 1; // MinQtSize = 8
    sqh.log2_max_bt_size_minus2 = if lcu_size >= 128 { 5 } else { 4 };
    sqh.log2_max_eqt_size_minus3 = 3; // MaxEqtSize = 64

    sqh.lcu_size = lcu_size;
    sqh.lcu_size_log2 = lcu_log2;
    sqh.min_cu_size = 4;
    sqh.min_qt_size = 1usize << (sqh.log2_min_qt_size_minus2 + 2);
    sqh.max_bt_size = 1usize << (sqh.log2_max_bt_size_minus2 + 2);
    sqh.max_eqt_size = 1usize << (sqh.log2_max_eqt_size_minus3 + 3);
    sqh.max_split_times = 6;
    sqh.max_part_ratio = 8;

    sqh.pic_width_in_luma = align_up(cfg.width, AVS3_MINI_SIZE);
    sqh.pic_height_in_luma = align_up(cfg.height, AVS3_MINI_SIZE);
    sqh.pic_width_in_lcu = (cfg.width + lcu_size - 1) / lcu_size;
    sqh.pic_height_in_lcu = (cfg.height + lcu_size - 1) / lcu_size;
    sqh.pic_width_in_scu = sqh.pic_width_in_luma / AVS3_MIN_CU_SIZE;
    sqh.pic_height_in_scu = sqh.pic_height_in_luma / AVS3_MIN_CU_SIZE;

    /* Uniform Patch Layout (Section 7.2.2.2) */
    sqh.cross_patch_loop_filter_enable_flag = if cfg.cross_patch_lf { 1 } else { 0 };
    sqh.ref_colocated_patch_flag = 0; // Mandatory 0 in High Profile
    sqh.stable_patch_flag = 1; // Mandatory 1 in High Profile
    sqh.uniform_patch_flag = 1; // Mandatory 1 in High Profile

    let req_cols = cfg.patch_cols.max(1);
    let req_rows = cfg.patch_rows.max(1);
    let min_pw = sqh.pic_width_in_lcu.min(2);
    let mut pw = sqh.pic_width_in_lcu / req_cols;
    if pw < min_pw {
        pw = min_pw;
    }
    if pw > sqh.pic_width_in_lcu {
        pw = sqh.pic_width_in_lcu;
    }
    let mut ph_lcu = sqh.pic_height_in_lcu / req_rows;
    if ph_lcu < 1 {
        ph_lcu = 1;
    }
    if ph_lcu > sqh.pic_height_in_lcu {
        ph_lcu = sqh.pic_height_in_lcu;
    }

    sqh.patch_width_minus1 = (pw - 1) as u16;
    sqh.patch_height_minus1 = (ph_lcu - 1) as u16;

    /* Exact normative patch grid derivation (Section 7.2.2.2) */
    let num_cols = sqh.pic_width_in_lcu / pw;
    let num_rows = sqh.pic_height_in_lcu / ph_lcu;
    let rem_h = sqh.pic_height_in_lcu % ph_lcu;
    let rem_w = sqh.pic_width_in_lcu % pw;

    let total_rows = num_rows + usize::from(rem_h > 0);
    if num_cols * total_rows > AVS3_MAX_PATCHES {
        return Err("patch count exceeds AVS3_MAX_PATCHES (128)".to_string());
    }
    sqh.num_patch_cols = num_cols;
    sqh.num_patch_rows = total_rows;

    for r in 0..num_rows {
        for c in 0..num_cols {
            let idx = r * num_cols + c;
            sqh.patch_lcu_x[idx] = c * pw;
            sqh.patch_lcu_y[idx] = r * ph_lcu;
            sqh.patch_lcu_w[idx] = pw;
            sqh.patch_lcu_h[idx] = ph_lcu;
        }
    }
    if rem_h > 0 {
        for c in 0..num_cols {
            let idx = num_rows * num_cols + c;
            sqh.patch_lcu_x[idx] = c * pw;
            sqh.patch_lcu_y[idx] = num_rows * ph_lcu;
            sqh.patch_lcu_w[idx] = pw;
            sqh.patch_lcu_h[idx] = rem_h;
        }
    }
    if rem_w > 0 {
        for r in 0..total_rows {
            let idx = r * num_cols + (num_cols - 1);
            sqh.patch_lcu_w[idx] += rem_w;
        }
    }

    let num_patches = sqh.num_patch_cols * sqh.num_patch_rows;

    /* Level selection & BBV/bitrate/DPB parameters */
    let target_bps = (u64::from(cfg.bitrate_kbps.max(cfg.vbv_maxrate_kbps))) * 1000;
    let req_bbv_bits = cfg.vbv_bufsize_kbits.saturating_mul(1000);
    let level_id = if cfg.level_id != 0 {
        cfg.level_id
    } else {
        select_level_id_with_bbv(
            cfg.width,
            cfg.height,
            fps,
            num_patches,
            target_bps,
            req_bbv_bits,
        )
    };
    let lvl = find_level_by_id(level_id)
        .ok_or_else(|| format!("invalid level_id 0x{level_id:02x}"))?;
    if num_patches > lvl.max_patches {
        return Err(format!(
            "patch count {} exceeds level 0x{:02x} ({}) max_patches ({})",
            num_patches, lvl.level_id, lvl.name, lvl.max_patches
        ));
    }
    sqh.level_id = lvl.level_id;

    let max_br_units = (1u64 << 30) - 1;
    let lvl_max_br_units = (lvl.max_bit_rate / 400).max(1).min(max_br_units);
    let br_units = if target_bps > 0 {
        ((target_bps + 399) / 400).clamp(1, lvl_max_br_units)
    } else {
        lvl_max_br_units
    };
    sqh.bit_rate = br_units as u32;

    let max_bbv_units = (1u32 << 18) - 1;
    let lvl_max_bbv_units = (lvl.bbv_buffer_bits / 16384).max(1).min(max_bbv_units);
    let bbv_units = if cfg.vbv_bufsize_kbits > 0 {
        let req_units = ((u64::from(cfg.vbv_bufsize_kbits) * 1000 + 16383) / 16384) as u32;
        req_units.clamp(1, lvl_max_bbv_units)
    } else {
        lvl_max_bbv_units
    };
    sqh.bbv_buffer_size = bbv_units;

    let lvl_max_dpb = level_max_dpb(lvl, sqh.pic_width_in_luma, sqh.pic_height_in_luma);
    let mut req_dpb = if cfg.max_dpb_size > 0 {
        cfg.max_dpb_size
    } else {
        lvl_max_dpb
    };
    req_dpb = req_dpb.min(lvl_max_dpb).min(AVS3_MAX_DPB_SIZE).max(2);
    sqh.max_dpb_minus1 = (req_dpb - 1) as u8;
    sqh.max_dpb_size = req_dpb;

    /* Reorder / RPL defaults */
    sqh.low_delay = if cfg.low_delay { 1 } else { 0 };
    sqh.temporal_id_enable_flag = 0;
    sqh.output_reorder_delay = if sqh.low_delay != 0 {
        0
    } else if cfg.gop_size >= 16 && sqh.max_dpb_size >= 11 {
        8
    } else {
        4
    };
    sqh.rpl1_index_exist_flag = if sqh.low_delay != 0 { 0 } else { 1 };
    sqh.rpl1_same_as_rpl0_flag = if sqh.low_delay != 0 { 1 } else { 0 };
    sqh.num_rpl_set = [0, 0];
    sqh.num_ref_default_active_minus1 = [0, 0];

    /* High Profile Mandatory Implicit Tools (Table 14) */
    sqh.eipm_enable_flag = 1;
    sqh.mipf_enable_flag = 1;
    sqh.sbtmvp_enable_flag = 1;
    sqh.srcc_enable_flag = 1;
    sqh.maec_enable_flag = 1;

    /* Optional Tools (configurable via Avs3Cfg; all 0 in M1 default) */
    sqh.smvd_enable_flag = u8::from(cfg.smvd_enable);
    sqh.affine_enable_flag = u8::from(cfg.affine_enable);
    sqh.asr_enable_flag = 0;
    sqh.awp_enable_flag = u8::from(cfg.awp_enable);
    sqh.affine_umve_enable_flag = sqh.affine_enable_flag; // Mandatory 1 in HP when Affine enabled (Table 14 p.36)
    sqh.amvr_enable_flag = u8::from(cfg.amvr_enable);
    sqh.num_of_hmvp_cand = cfg.num_hmvp_cand.min(AVS3_MAX_HMVP_CAND) as u8;
    sqh.umve_enable_flag = u8::from(cfg.umve_enable);
    sqh.umve_enhancement_enable_flag = sqh.umve_enable_flag; // Mandatory 1 in HP when UMVE enabled (Table 14)
    sqh.emvr_enable_flag = u8::from(
        cfg.emvr_enable && sqh.num_of_hmvp_cand != 0 && sqh.amvr_enable_flag != 0,
    );
    sqh.weight_quant_enable_flag = u8::from(cfg.weight_quant_enable);
    sqh.load_seq_weight_quant_data_flag =
        u8::from(cfg.weight_quant_enable && cfg.load_seq_weight_quant_data);
    if sqh.load_seq_weight_quant_data_flag != 0 {
        for r in 0..4 {
            for c in 0..4 {
                let d = if r == 0 && c == 0 { 0 } else { 2 };
                sqh.seq_wqm_4x4[r][c] = AVS3_WQ_DEFAULT_4X4[r][c].saturating_add(d).clamp(1, 255);
            }
        }
        for r in 0..8 {
            for c in 0..8 {
                let d = if r == 0 && c == 0 { 0 } else { 2 };
                sqh.seq_wqm_8x8[r][c] = AVS3_WQ_DEFAULT_8X8[r][c].saturating_add(d).clamp(1, 255);
            }
        }
    } else {
        sqh.seq_wqm_4x4 = AVS3_WQ_DEFAULT_4X4;
        sqh.seq_wqm_8x8 = AVS3_WQ_DEFAULT_8X8;
    }
    sqh.tscpm_enable_flag = u8::from(cfg.tscpm_enable);
    sqh.enhanced_tscpm_enable_flag = sqh.tscpm_enable_flag;
    sqh.ist_enable_flag = u8::from(cfg.ist_enable);
    sqh.sbt_enable_flag = u8::from(cfg.sbt_enable);
    sqh.esao_enable_flag = u8::from(cfg.esao_enable);
    sqh.ccsao_enable_flag = u8::from(cfg.ccsao_enable);
    sqh.bgc_enable_flag = u8::from(cfg.bgc_enable);
    sqh.bio_enable_flag = u8::from(cfg.bio_enable);
    sqh.dmvr_enable_flag = u8::from(cfg.dmvr_enable);
    sqh.obmc_enable_flag = u8::from(cfg.obmc_enable);
    sqh.sao_enable_flag = 0; // Mutually exclusive with ESAO
    sqh.alf_enable_flag = u8::from(cfg.alf_enable || cfg.ealf_enable);
    sqh.ealf_enable_flag = u8::from(cfg.ealf_enable);
    sqh.ibc_enable_flag = u8::from(cfg.ibc_enable);
    sqh.isc_enable_flag = u8::from(cfg.isc_enable);
    sqh.num_of_intra_hmvp_cand = if cfg.ibc_enable || cfg.isc_enable {
        cfg.num_intra_hmvp_cand.min(AVS3_MAX_INTRA_HMVP_CAND) as u8
    } else {
        0
    };
    sqh.nn_tools_set_hook = 0x00;

    Ok(sqh)
}

pub fn pic_hdr_init(
    sqh: &Avs3Sqh,
    cfg: &Avs3Cfg,
    pic_type: PicType,
    doi: i32,
    poi: i32,
    qp: i32,
) -> Avs3PicHdr {
    let mut ph = Avs3PicHdr::default();
    let max_qp = 63 + 8 * (sqh.bit_depth - 8);
    let clamped_qp = clip3(0, max_qp, qp);

    ph.pic_type = pic_type;
    ph.random_access_decodable_flag = 1;
    ph.bbv_delay = 0xFFFF_FFFF;
    ph.time_code_flag = 0;
    ph.doi = doi;
    ph.poi = poi;
    ph.decode_order_index = (doi & 0xFF) as u8;
    ph.temporal_id = 0;
    ph.bbv_check_times = 0;
    if sqh.low_delay != 0 {
        ph.picture_output_delay = 0;
    } else {
        let pod = poi + (sqh.output_reorder_delay as i32) - doi;
        ph.picture_output_delay = if pod > 0 { pod as u32 } else { 0 };
    }

    ph.progressive_frame = 1;
    ph.picture_structure = 1;
    ph.top_field_first = 0;
    ph.repeat_first_field = 0;

    /* Inline RPL by default (ref_pic_list_set_flag = 0) */
    ph.ref_pic_list_set_flag = [0, 0];

    ph.fixed_picture_qp_flag = if cfg.cudqp_enable { 0 } else { 1 };
    ph.picture_qp = clamped_qp as u8;
    ph.cu_delta_qp_flag = u8::from(cfg.cudqp_enable);
    let grp_log2 = clip3(3, 6, cfg.cu_qp_group_size_log2);
    ph.cu_qp_group_size_log2_minus3 = (grp_log2 - 3) as u8;
    ph.cu_qp_group_area = 1usize << ((grp_log2 * 2) as usize);

    ph.deblocking_filter_disable_flag = if cfg.dbf_enable { 0 } else { 1 };
    ph.deblocking_filter_type = if cfg.dbf_type != 0 { 1 } else { 0 };
    ph.alpha_c_offset = clip3(-8, 8, cfg.alpha_c_offset) as i8;
    ph.beta_offset = clip3(-8, 8, cfg.beta_offset) as i8;
    ph.deblocking_filter_parameter_flag =
        u8::from(ph.alpha_c_offset != 0 || ph.beta_offset != 0);

    ph.chroma_quant_param_delta_cb = clip3(-16, 16, cfg.cb_qp_delta) as i8;
    ph.chroma_quant_param_delta_cr = clip3(-16, 16, cfg.cr_qp_delta) as i8;
    ph.chroma_quant_param_disable_flag =
        u8::from(ph.chroma_quant_param_delta_cb == 0 && ph.chroma_quant_param_delta_cr == 0);

    /* Note: PictureTsEnableFlag enables Transform Skip (Sec 9.6.3.5) and
     * enhanced_ts_flag syntax (Table 35), NOT IST/SBT (which use IstEnableFlag
     * / SbtEnableFlag directly). Keep 0 unless Transform Skip is used. */
    ph.wq = WeightQuantPicParam::default();
    if sqh.weight_quant_enable_flag != 0 {
        ph.wq.pic_enable = true;
        ph.wq.data_index = cfg.weight_quant_data_index.min(2);
        ph.wq.param_index = cfg.weight_quant_param_index.min(2);
        ph.wq.model = cfg.weight_quant_model.min(2);
        match ph.wq.data_index {
            0 => {
                if sqh.load_seq_weight_quant_data_flag != 0 {
                    ph.wq.active_4x4 = sqh.seq_wqm_4x4;
                    ph.wq.active_8x8 = sqh.seq_wqm_8x8;
                } else {
                    ph.wq.active_4x4 = AVS3_WQ_DEFAULT_4X4;
                    ph.wq.active_8x8 = AVS3_WQ_DEFAULT_8X8;
                }
            }
            1 => {
                if ph.wq.param_index == 1 {
                    ph.wq.delta1 = [0, -4, -2, 0, 2, 4];
                } else if ph.wq.param_index == 2 {
                    ph.wq.delta2 = [0, 2, 2, 4, 4, 6];
                }
                let (m4, m8) = build_wq_parametric_matrices(
                    ph.wq.param_index,
                    ph.wq.model,
                    &ph.wq.delta1,
                    &ph.wq.delta2,
                );
                ph.wq.active_4x4 = m4;
                ph.wq.active_8x8 = m8;
            }
            _ => {
                ph.wq.custom_4x4 = AVS3_WQ_DEFAULT_4X4;
                ph.wq.custom_8x8 = AVS3_WQ_DEFAULT_8X8;
                ph.wq.active_4x4 = ph.wq.custom_4x4;
                ph.wq.active_8x8 = ph.wq.custom_8x8;
            }
        }
        ph.wq.active = true;
        ph.picture_weight_quant_enable_flag = 1;
    } else {
        ph.picture_weight_quant_enable_flag = 0;
    }

    ph.picture_ts_enable_flag = 0;
    ph.affine_subblock_size_flag = 0; // 0 = 4x4 uni-pred / 8x8 bi-pred
    ph.picture_awp_refine_index = 0;
    ph.picture_obmc_blending_set_index = 0; // 0 = Table 118, 1 = Table 119
    ph.esao = EsaoPicParam::default();
    ph.ccsao = CcsaoPicParam::default();
    ph.alf = AlfPicParam::default();
    ph.alf.is_ealf = sqh.ealf_enable_flag != 0;
    ph.alf.luma_filter_num = 1;
    ph.picture_ibc_enable_flag = sqh.ibc_enable_flag;
    ph.picture_isc_os_enable_flag = sqh.isc_enable_flag;
    ph.picture_isc_evs_ubvs_enable_flag =
        u8::from(sqh.isc_enable_flag != 0 && cfg.isc_evs_enable);
    ph.picture_umve_step_set_index = if sqh.umve_enhancement_enable_flag != 0 {
        cfg.umve_step_set.min(1)
    } else {
        0
    };

    ph
}

pub fn patch_hdr_init(sqh: &Avs3Sqh, ph: &Avs3PicHdr, patch_idx: usize) -> Avs3PatchHdr {
    Avs3PatchHdr {
        patch_idx: patch_idx as u8,
        lcu_x: sqh.patch_lcu_x[patch_idx],
        lcu_y: sqh.patch_lcu_y[patch_idx],
        lcu_w: sqh.patch_lcu_w[patch_idx],
        lcu_h: sqh.patch_lcu_h[patch_idx],
        fixed_patch_qp_flag: if ph.cu_delta_qp_flag != 0 { 0 } else { 1 },
        patch_qp: ph.picture_qp,
        patch_sao_enable_flag: [0; 3],
    }
}

/* =========================================================================
 * Internal Helper: Table 15 reference_picture_list_set()
 * ========================================================================= */

fn write_rpl(bs: &mut Bitstream, rpl: &Rpl, lib_pic_enable: bool) {
    if lib_pic_enable {
        bs.write1(u32::from(rpl.ref_to_lib_enable));
    }
    bs.write_ue(rpl.num_ref_pic as u32);
    for i in 0..rpl.num_ref_pic {
        if lib_pic_enable && rpl.ref_to_lib_enable {
            bs.write1(u32::from(rpl.lib_idx_flag[i] != 0));
        }
        if lib_pic_enable && rpl.ref_to_lib_enable && rpl.lib_idx_flag[i] != 0 {
            bs.write_ue(rpl.delta_doi[i] as u32);
        } else {
            let d = rpl.delta_doi[i];
            let abs_d = d.unsigned_abs();
            bs.write_ue(abs_d);
            if abs_d > 0 {
                /* sign_delta_doi: 0 -> +abs_d, 1 -> -abs_d */
                bs.write1(u32::from(d < 0));
            }
        }
    }
}

/* =========================================================================
 * Sequence Header Writer (Table 14) — NO anti-emulation per Appendix A
 * ========================================================================= */

pub fn write_sqh(bs: &mut Bitstream, sqh: &Avs3Sqh) {
    bs.write_start_code(AVS3_SC_SEQ_START);
    bs.set_emul_prevent(false);

    bs.write_bits(sqh.profile_id as u32, 8);
    bs.write_bits(sqh.level_id as u32, 8);
    bs.write1(sqh.progressive_sequence as u32);
    bs.write1(sqh.field_coded_sequence as u32);
    bs.write1(sqh.library_stream_flag as u32);
    if sqh.library_stream_flag == 0 {
        bs.write1(sqh.library_picture_enable_flag as u32);
        if sqh.library_picture_enable_flag != 0 {
            bs.write1(sqh.duplicate_sequence_header_flag as u32);
        }
    }

    bs.write1(1); // marker_bit
    bs.write_bits(sqh.horizontal_size as u32, 14);
    bs.write1(1); // marker_bit
    bs.write_bits(sqh.vertical_size as u32, 14);

    bs.write_bits(sqh.chroma_format as u32, 2);
    bs.write_bits(sqh.sample_precision as u32, 3);
    if sqh.profile_id == 0x22 || sqh.profile_id == AVS3_PROFILE_HIGH_10 {
        bs.write_bits(sqh.encoding_precision as u32, 3);
    }

    bs.write1(1); // marker_bit
    bs.write_bits(sqh.aspect_ratio as u32, 4);
    bs.write_bits(sqh.frame_rate_code as u32, 4);
    bs.write1(1); // marker_bit
    bs.write_bits(sqh.bit_rate & 0x3_FFFF, 18);
    bs.write1(1); // marker_bit
    bs.write_bits((sqh.bit_rate >> 18) & 0xFFF, 12);

    bs.write1(sqh.low_delay as u32);
    bs.write1(sqh.temporal_id_enable_flag as u32);
    bs.write1(1); // marker_bit
    bs.write_bits(sqh.bbv_buffer_size & 0x3_FFFF, 18);
    bs.write1(1); // marker_bit
    bs.write_bits((sqh.max_dpb_minus1 & 0xF) as u32, 4);

    bs.write1(sqh.rpl1_index_exist_flag as u32);
    bs.write1(sqh.rpl1_same_as_rpl0_flag as u32);
    bs.write1(1); // marker_bit

    let lib_en = sqh.library_picture_enable_flag != 0;
    bs.write_ue(sqh.num_rpl_set[0] as u32);
    for j in 0..sqh.num_rpl_set[0] {
        write_rpl(bs, &sqh.rpl_set[0][j], lib_en);
    }
    if sqh.rpl1_same_as_rpl0_flag == 0 {
        bs.write_ue(sqh.num_rpl_set[1] as u32);
        for j in 0..sqh.num_rpl_set[1] {
            write_rpl(bs, &sqh.rpl_set[1][j], lib_en);
        }
    }

    bs.write_ue(sqh.num_ref_default_active_minus1[0] as u32);
    bs.write_ue(sqh.num_ref_default_active_minus1[1] as u32);

    bs.write_bits(sqh.log2_lcu_size_minus2 as u32, 3);
    bs.write_bits(sqh.log2_min_cu_size_minus2 as u32, 2);
    bs.write_bits(sqh.log2_max_part_ratio_minus2 as u32, 2);
    bs.write_bits(sqh.max_split_times_minus6 as u32, 3);
    bs.write_bits(sqh.log2_min_qt_size_minus2 as u32, 3);
    bs.write_bits(sqh.log2_max_bt_size_minus2 as u32, 3);
    bs.write_bits(sqh.log2_max_eqt_size_minus3 as u32, 2);

    bs.write1(1); // marker_bit
    bs.write1(sqh.weight_quant_enable_flag as u32);
    if sqh.weight_quant_enable_flag != 0 {
        bs.write1(sqh.load_seq_weight_quant_data_flag as u32);
        if sqh.load_seq_weight_quant_data_flag != 0 {
            write_weight_quant_matrix(bs, &sqh.seq_wqm_4x4, &sqh.seq_wqm_8x8);
        }
    }

    bs.write1(sqh.st_enable_flag as u32);
    bs.write1(sqh.sao_enable_flag as u32);
    bs.write1(sqh.alf_enable_flag as u32);
    bs.write1(sqh.affine_enable_flag as u32);
    bs.write1(sqh.smvd_enable_flag as u32);
    bs.write1(sqh.ipcm_enable_flag as u32);
    bs.write1(sqh.amvr_enable_flag as u32);
    bs.write_bits((sqh.num_of_hmvp_cand & 0xF) as u32, 4);
    bs.write1(sqh.umve_enable_flag as u32);
    if sqh.num_of_hmvp_cand != 0 && sqh.amvr_enable_flag != 0 {
        bs.write1(sqh.emvr_enable_flag as u32);
    }
    bs.write1(sqh.intra_pf_enable_flag as u32);
    bs.write1(sqh.tscpm_enable_flag as u32);

    bs.write1(1); // marker_bit
    bs.write1(sqh.dt_enable_flag as u32);
    if sqh.dt_enable_flag != 0 {
        bs.write_bits(sqh.log2_max_dt_size_minus4 as u32, 2);
    }
    bs.write1(sqh.pbt_enable_flag as u32);

    if sqh.profile_id == AVS3_PROFILE_HIGH_8 || sqh.profile_id == AVS3_PROFILE_HIGH_10 {
        bs.write1(sqh.pmc_enable_flag as u32);
        bs.write1(sqh.iip_enable_flag as u32);
        bs.write1(sqh.sawp_enable_flag as u32);
        if sqh.affine_enable_flag != 0 {
            bs.write1(sqh.asr_enable_flag as u32);
        }
        bs.write1(sqh.awp_enable_flag as u32);
        bs.write1(sqh.etmvp_mvap_enable_flag as u32);
        bs.write1(sqh.dmvr_enable_flag as u32);
        bs.write1(sqh.bio_enable_flag as u32);
        bs.write1(sqh.bgc_enable_flag as u32);
        bs.write1(sqh.inter_pf_enable_flag as u32);
        bs.write1(sqh.inter_pc_enable_flag as u32);
        bs.write1(sqh.obmc_enable_flag as u32);
        bs.write1(sqh.sbt_enable_flag as u32);
        bs.write1(sqh.ist_enable_flag as u32);
        bs.write1(sqh.esao_enable_flag as u32);
        bs.write1(sqh.ccsao_enable_flag as u32);
        if sqh.alf_enable_flag != 0 {
            bs.write1(sqh.ealf_enable_flag as u32);
        }
        bs.write1(sqh.ibc_enable_flag as u32);
        bs.write1(1); // marker_bit
        bs.write1(sqh.isc_enable_flag as u32);
        if sqh.ibc_enable_flag != 0 || sqh.isc_enable_flag != 0 {
            bs.write_bits((sqh.num_of_intra_hmvp_cand & 0xF) as u32, 4);
        }
        bs.write1(sqh.fimc_enable_flag as u32);
        bs.write_bits(sqh.nn_tools_set_hook as u32, 8);
        if (sqh.nn_tools_set_hook & 0x01) != 0 {
            bs.write_ue(sqh.num_of_nn_filter_minus1 as u32);
        }
        bs.write1(1); // marker_bit
    }

    if sqh.low_delay == 0 {
        bs.write_bits((sqh.output_reorder_delay & 0x1F) as u32, 5);
    }

    bs.write1(sqh.cross_patch_loop_filter_enable_flag as u32);
    bs.write1(sqh.ref_colocated_patch_flag as u32);
    bs.write1(sqh.stable_patch_flag as u32);
    if sqh.stable_patch_flag != 0 {
        bs.write1(sqh.uniform_patch_flag as u32);
        if sqh.uniform_patch_flag != 0 {
            bs.write1(1); // marker_bit
            bs.write_ue(sqh.patch_width_minus1 as u32);
            bs.write_ue(sqh.patch_height_minus1 as u32);
        }
    }

    bs.write_bits(0, 2); // reserved_bits r(2)
    bs.write_next_start_code();
}

/* =========================================================================
 * Common Picture Header Helpers (RPL, DBF, Chroma QP, Loop Filters)
 * ========================================================================= */

fn write_pic_rpl(bs: &mut Bitstream, sqh: &Avs3Sqh, ph: &Avs3PicHdr) {
    let lib_en = sqh.library_picture_enable_flag != 0;
    let num_rpl1 = if sqh.rpl1_same_as_rpl0_flag != 0 {
        sqh.num_rpl_set[0]
    } else {
        sqh.num_rpl_set[1]
    };

    bs.write1(ph.ref_pic_list_set_flag[0] as u32);
    if ph.ref_pic_list_set_flag[0] != 0 {
        if sqh.num_rpl_set[0] > 1 {
            bs.write_ue(ph.ref_pic_list_set_index[0] as u32);
        }
    } else {
        write_rpl(bs, &ph.rpl[0], lib_en);
    }

    if sqh.rpl1_index_exist_flag != 0 {
        bs.write1(ph.ref_pic_list_set_flag[1] as u32);
    }
    let rpl1_flag = if sqh.rpl1_index_exist_flag != 0 {
        ph.ref_pic_list_set_flag[1]
    } else {
        ph.ref_pic_list_set_flag[0]
    };
    if rpl1_flag != 0 {
        if sqh.rpl1_index_exist_flag != 0 && num_rpl1 > 1 {
            bs.write_ue(ph.ref_pic_list_set_index[1] as u32);
        }
    } else {
        write_rpl(bs, &ph.rpl[1], lib_en);
    }
}

pub fn write_esao_pic_hdr(bs: &mut Bitstream, ph: &Avs3PicHdr) {
    for comp in 0..3 {
        let en = ph.esao.pic_enable[comp];
        bs.write1(u32::from(en));
        if en {
            let lcu_ctrl = ph.esao.lcu_ctrl[comp];
            bs.write1(u32::from(lcu_ctrl));
            let set_num = if lcu_ctrl {
                let sn = ph.esao.set_num[comp].clamp(1, 2);
                bs.write1(u32::from(sn - 1));
                sn as usize
            } else {
                1
            };
            for s in 0..set_num {
                let (start_idx, num_coeff) = if comp == 0 {
                    let param_m1 = ph.esao.luma_param_minus1[s].min(15);
                    let luma_type = ph.esao.luma_type[s] & 1;
                    bs.write_bits(u32::from(param_m1), 4);
                    bs.write1(u32::from(luma_type));
                    let classes = if luma_type != 0 { 9usize } else { 17usize };
                    (0usize, classes * ((param_m1 as usize) + 1))
                } else {
                    let cidx = comp - 1;
                    let param_idx = ph.esao.chroma_param_idx[cidx][s].min(95);
                    let band_mode = ph.esao.chroma_band_mode[cidx][s];
                    bs.write_bits(u32::from(param_idx), 7);
                    bs.write1(u32::from(band_mode));
                    if band_mode {
                        let start_b = ph.esao.chroma_start_band[cidx][s];
                        let band_n = ph.esao.chroma_band_num[cidx][s];
                        bs.write_ue(u32::from(start_b));
                        bs.write_ue(u32::from(band_n));
                        (start_b as usize, band_n as usize)
                    } else {
                        (0usize, AVS3_ESAO_TABLE_UV[param_idx as usize])
                    }
                };
                for i in start_idx..(start_idx + num_coeff) {
                    bs.write_se(i32::from(ph.esao.coeff[comp][s][i]));
                }
            }
        }
    }
}

pub fn write_ccsao_pic_hdr(bs: &mut Bitstream, ph: &Avs3PicHdr) {
    for cidx in 0..2 {
        let en = ph.ccsao.pic_enable[cidx];
        bs.write1(u32::from(en));
        if en {
            let lcu_ctrl = ph.ccsao.lcu_ctrl[cidx];
            bs.write1(u32::from(lcu_ctrl));
            let set_num = if lcu_ctrl {
                let sn = ph.ccsao.set_num[cidx].clamp(1, 4);
                bs.write_bits(u32::from(sn - 1), 2);
                sn as usize
            } else {
                1
            };
            for s in 0..set_num {
                let mode = ph.ccsao.mode[cidx][s] & 1;
                bs.write1(u32::from(mode));
                if mode != 0 {
                    let edge_type = ph.ccsao.edge_type[cidx][s].min(3);
                    let edge_band_idx = ph.ccsao.edge_band_idx[cidx][s].min(3);
                    let edge_thr_idx = ph.ccsao.edge_thr_idx[cidx][s].min(7);
                    bs.write_bits(u32::from(edge_type), 2);
                    bs.write_bits(u32::from(edge_band_idx), 2);
                    bs.write_bits(u32::from(edge_thr_idx), 3);
                } else {
                    let cand_idx = ph.ccsao.cand_idx[cidx][s].min(8);
                    let luma_band_m1 = ph.ccsao.luma_band_minus1[cidx][s].min(15);
                    let chroma_band_m1 = ph.ccsao.chroma_band_minus1[cidx][s].min(1);
                    bs.write_bits(u32::from(cand_idx), 4);
                    bs.write_bits(u32::from(luma_band_m1), 4);
                    bs.write1(u32::from(chroma_band_m1));
                }
                let class_num = ph.ccsao.class_num(cidx, s);
                for i in 0..class_num {
                    let off = i32::from(ph.ccsao.offset[cidx][s][i].clamp(-15, 15));
                    bs.write_se(off);
                }
            }
        }
    }
}

pub fn write_alf_pic_hdr(bs: &mut Bitstream, sqh: &Avs3Sqh, ph: &Avs3PicHdr) {
    let en0 = ph.alf.pic_enable[0] || ph.picture_alf_enable_flag[0] != 0;
    let en1 = ph.alf.pic_enable[1] || ph.picture_alf_enable_flag[1] != 0;
    let en2 = ph.alf.pic_enable[2] || ph.picture_alf_enable_flag[2] != 0;
    bs.write1(u32::from(en0));
    bs.write1(u32::from(en1));
    bs.write1(u32::from(en2));
    if en0 || en1 || en2 {
        let is_ealf = sqh.ealf_enable_flag != 0;
        let coeff_num = if is_ealf { 15usize } else { 9usize };
        let max_filters = if is_ealf { 64usize } else { 16usize };
        if en0 {
            let f_num = ph.alf.luma_filter_num.clamp(1, max_filters);
            let f_num_m1 = f_num - 1;
            bs.write_ue(f_num_m1 as u32);
            if is_ealf {
                bs.write_bits(u32::from(ph.alf.region_order_index & 0x3), 2);
            }
            for i in 0..f_num {
                if i > 0 && f_num_m1 != (max_filters - 1) {
                    bs.write_ue(u32::from(ph.alf.region_distance[i]));
                }
                for j in 0..coeff_num {
                    bs.write_se(i32::from(ph.alf.luma_coeff[i][j]));
                }
                if is_ealf {
                    bs.write_se(i32::from(ph.alf.luma_shift_minus6[i].clamp(-1, 1)));
                }
            }
        }
        if en1 {
            for j in 0..coeff_num {
                bs.write_se(i32::from(ph.alf.chroma_coeff[0][j]));
            }
            if is_ealf {
                bs.write_se(i32::from(ph.alf.chroma_shift_minus6[0].clamp(-1, 1)));
            }
        }
        if en2 {
            for j in 0..coeff_num {
                bs.write_se(i32::from(ph.alf.chroma_coeff[1][j]));
            }
            if is_ealf {
                bs.write_se(i32::from(ph.alf.chroma_shift_minus6[1].clamp(-1, 1)));
            }
        }
    }
}

pub fn write_weight_quant_matrix(
    bs: &mut Bitstream,
    m4x4: &[[u8; 4]; 4],
    m8x8: &[[u8; 8]; 8],
) {
    for row in m4x4 {
        for &coeff in row {
            bs.write_ue(u32::from(coeff.max(1)));
        }
    }
    for row in m8x8 {
        for &coeff in row {
            bs.write_ue(u32::from(coeff.max(1)));
        }
    }
}

pub fn write_pic_weight_quant(bs: &mut Bitstream, sqh: &Avs3Sqh, ph: &Avs3PicHdr) {
    if sqh.weight_quant_enable_flag == 0 {
        return;
    }
    let en = ph.wq.pic_enable || ph.picture_weight_quant_enable_flag != 0;
    bs.write1(u32::from(en));
    if en {
        let data_idx = ph.wq.data_index.min(2);
        bs.write_bits(u32::from(data_idx), 2);
        if data_idx == 1 {
            bs.write1(0); // reserved_bits r(1)
            let param_idx = ph.wq.param_index.min(2);
            let model = ph.wq.model.min(2);
            bs.write_bits(u32::from(param_idx), 2);
            bs.write_bits(u32::from(model), 2);
            if param_idx == 1 {
                for &d in &ph.wq.delta1 {
                    bs.write_se(i32::from(d));
                }
            } else if param_idx == 2 {
                for &d in &ph.wq.delta2 {
                    bs.write_se(i32::from(d));
                }
            }
        } else if data_idx == 2 {
            write_weight_quant_matrix(bs, &ph.wq.custom_4x4, &ph.wq.custom_8x8);
        }
    }
}

fn write_pic_dbf_and_chroma_qp(bs: &mut Bitstream, sqh: &Avs3Sqh, ph: &Avs3PicHdr) {
    let is_hp = sqh.profile_id == AVS3_PROFILE_HIGH_8 || sqh.profile_id == AVS3_PROFILE_HIGH_10;

    bs.write1(ph.deblocking_filter_disable_flag as u32);
    if ph.deblocking_filter_disable_flag == 0 {
        if is_hp {
            bs.write1(ph.deblocking_filter_type as u32);
        }
        bs.write1(ph.deblocking_filter_parameter_flag as u32);
        if ph.deblocking_filter_parameter_flag != 0 {
            bs.write_se(ph.alpha_c_offset as i32);
            bs.write_se(ph.beta_offset as i32);
        }
        if is_hp {
            bs.write1(ph.picture_dbr_v_enable_flag as u32);
            bs.write1(ph.picture_alt_dbr_v_enable_flag as u32);
            bs.write1(ph.picture_dbr_h_enable_flag as u32);
            bs.write1(ph.picture_alt_dbr_h_enable_flag as u32);
        }
    }

    bs.write1(ph.chroma_quant_param_disable_flag as u32);
    if ph.chroma_quant_param_disable_flag == 0 {
        bs.write_se(ph.chroma_quant_param_delta_cb as i32);
        bs.write_se(ph.chroma_quant_param_delta_cr as i32);
    }

    write_pic_weight_quant(bs, sqh, ph);
    if sqh.esao_enable_flag != 0 {
        write_esao_pic_hdr(bs, ph);
    }
    if sqh.ccsao_enable_flag != 0 {
        write_ccsao_pic_hdr(bs, ph);
    }
    if sqh.alf_enable_flag != 0 {
        write_alf_pic_hdr(bs, sqh, ph);
    }
}

/* =========================================================================
 * I-Picture Header Writer (Table 29) — WITH Appendix A anti-emulation
 * ========================================================================= */

pub fn write_intra_pic_hdr(bs: &mut Bitstream, sqh: &Avs3Sqh, ph: &Avs3PicHdr) {
    let is_hp = sqh.profile_id == AVS3_PROFILE_HIGH_8 || sqh.profile_id == AVS3_PROFILE_HIGH_10;

    bs.write_start_code(AVS3_SC_INTRA_PIC);
    bs.set_emul_prevent(true);

    bs.write_bits(ph.bbv_delay, 32);
    bs.write1(ph.time_code_flag as u32);
    if ph.time_code_flag != 0 {
        bs.write_bits(ph.time_code, 24);
    }
    bs.write_bits(ph.decode_order_index as u32, 8);
    if sqh.library_stream_flag != 0 {
        bs.write_ue(0);
    }
    if sqh.temporal_id_enable_flag != 0 {
        bs.write_bits((ph.temporal_id & 0x7) as u32, 3);
    }
    if sqh.low_delay == 0 {
        bs.write_ue(ph.picture_output_delay);
    }
    if sqh.low_delay == 1 {
        bs.write_ue(ph.bbv_check_times);
    }

    bs.write1(ph.progressive_frame as u32);
    if ph.progressive_frame == 0 {
        bs.write1(ph.picture_structure as u32);
    }
    bs.write1(ph.top_field_first as u32);
    bs.write1(ph.repeat_first_field as u32);
    if sqh.field_coded_sequence != 0 {
        bs.write1(ph.top_field_picture_flag as u32);
        bs.write1(0); // reserved_bits r(1)
    }

    write_pic_rpl(bs, sqh, ph);

    bs.write1(ph.fixed_picture_qp_flag as u32);
    bs.write_bits((ph.picture_qp & 0x7F) as u32, 7);
    if ph.fixed_picture_qp_flag == 0 && is_hp {
        bs.write1(ph.cu_delta_qp_flag as u32);
        if ph.cu_delta_qp_flag != 0 {
            bs.write_bits((ph.cu_qp_group_size_log2_minus3 & 0x3) as u32, 2);
        }
    }

    write_pic_dbf_and_chroma_qp(bs, sqh, ph);

    if sqh.pmc_enable_flag != 0 {
        bs.write1(ph.picture_pmc_param_index as u32);
    }
    if sqh.sawp_enable_flag != 0 {
        bs.write1(ph.picture_awp_refine_index as u32);
    }
    if sqh.ibc_enable_flag != 0 {
        bs.write1(ph.picture_ibc_enable_flag as u32);
    }
    if sqh.isc_enable_flag != 0 {
        bs.write1(ph.picture_isc_os_enable_flag as u32);
        bs.write1(ph.picture_isc_evs_ubvs_enable_flag as u32);
    }
    if sqh.fimc_enable_flag != 0 {
        bs.write1(ph.picture_fimc_enable_flag as u32);
    }
    if sqh.ist_enable_flag != 0 {
        bs.write1(ph.picture_ts_enable_flag as u32);
    }

    bs.write_next_start_code();
    bs.set_emul_prevent(false);
}

/* =========================================================================
 * Inter-Picture Header Writer (Table 30) — WITH Appendix A anti-emulation
 * ========================================================================= */

pub fn write_inter_pic_hdr(bs: &mut Bitstream, sqh: &Avs3Sqh, ph: &Avs3PicHdr) {
    let is_hp = sqh.profile_id == AVS3_PROFILE_HIGH_8 || sqh.profile_id == AVS3_PROFILE_HIGH_10;
    let coding_type: u32 = if ph.pic_type == PicType::B { 2 } else { 1 };
    let pic_struct = if ph.progressive_frame != 0 {
        1
    } else {
        ph.picture_structure
    };

    bs.write_start_code(AVS3_SC_INTER_PIC);
    bs.set_emul_prevent(true);

    bs.write1(ph.random_access_decodable_flag as u32);
    bs.write_bits(ph.bbv_delay, 32);
    bs.write_bits(coding_type, 2);
    bs.write_bits(ph.decode_order_index as u32, 8);
    if sqh.temporal_id_enable_flag != 0 {
        bs.write_bits((ph.temporal_id & 0x7) as u32, 3);
    }
    if sqh.low_delay == 0 {
        bs.write_ue(ph.picture_output_delay);
    }
    if sqh.low_delay == 1 {
        bs.write_ue(ph.bbv_check_times);
    }

    bs.write1(ph.progressive_frame as u32);
    if ph.progressive_frame == 0 {
        bs.write1(ph.picture_structure as u32);
    }
    bs.write1(ph.top_field_first as u32);
    bs.write1(ph.repeat_first_field as u32);
    if sqh.field_coded_sequence != 0 {
        bs.write1(ph.top_field_picture_flag as u32);
        bs.write1(0); // reserved_bits r(1)
    }

    write_pic_rpl(bs, sqh, ph);

    bs.write1(ph.num_ref_active_override_flag as u32);
    if ph.num_ref_active_override_flag != 0 {
        bs.write_ue(ph.num_ref_active_minus1[0] as u32);
        if coding_type == 2 {
            bs.write_ue(ph.num_ref_active_minus1[1] as u32);
        }
    }

    bs.write1(ph.fixed_picture_qp_flag as u32);
    bs.write_bits((ph.picture_qp & 0x7F) as u32, 7);
    if ph.fixed_picture_qp_flag == 0 && is_hp {
        bs.write1(ph.cu_delta_qp_flag as u32);
        if ph.cu_delta_qp_flag != 0 {
            bs.write_bits((ph.cu_qp_group_size_log2_minus3 & 0x3) as u32, 2);
        }
    }

    /* Table 30: if (!((picture_coding_type == '10') && (PictureStructure == 1))) */
    if !(coding_type == 2 && pic_struct == 1) {
        bs.write1(0); // reserved_bits r(1)
    }

    write_pic_dbf_and_chroma_qp(bs, sqh, ph);

    if sqh.affine_enable_flag != 0 {
        bs.write1(ph.affine_subblock_size_flag as u32);
    }
    if sqh.pmc_enable_flag != 0 {
        bs.write1(ph.picture_pmc_param_index as u32);
    }
    if (sqh.awp_enable_flag != 0 && ph.pic_type == PicType::B) || sqh.sawp_enable_flag != 0 {
        bs.write1(ph.picture_awp_refine_index as u32);
    }
    if sqh.umve_enhancement_enable_flag != 0 {
        bs.write1(ph.picture_umve_step_set_index as u32);
    }
    if sqh.obmc_enable_flag != 0 && ph.pic_type == PicType::B {
        bs.write1(ph.picture_obmc_blending_set_index as u32);
    }
    if sqh.inter_pc_enable_flag != 0 {
        bs.write1(ph.picture_inter_pc_skip_flag as u32);
    }
    if sqh.ibc_enable_flag != 0 {
        bs.write1(ph.picture_ibc_enable_flag as u32);
    }
    if sqh.isc_enable_flag != 0 {
        bs.write1(ph.picture_isc_os_enable_flag as u32);
        bs.write1(ph.picture_isc_evs_ubvs_enable_flag as u32);
    }
    if sqh.fimc_enable_flag != 0 {
        bs.write1(ph.picture_fimc_enable_flag as u32);
    }
    if sqh.ist_enable_flag != 0 || sqh.sbt_enable_flag != 0 {
        bs.write1(ph.picture_ts_enable_flag as u32);
    }

    bs.write_next_start_code();
    bs.set_emul_prevent(false);
}

/* =========================================================================
 * Patch Header (Table 33), Patch End, Sequence End, User Data
 * ========================================================================= */

pub fn write_patch_hdr(bs: &mut Bitstream, sqh: &Avs3Sqh, ph: &Avs3PicHdr, pht: &Avs3PatchHdr) {
    bs.write_start_code(pht.patch_idx);
    bs.set_emul_prevent(true);

    if ph.fixed_picture_qp_flag == 0 {
        bs.write1(pht.fixed_patch_qp_flag as u32);
        bs.write_bits((pht.patch_qp & 0x7F) as u32, 7);
    }
    if sqh.sao_enable_flag != 0 {
        for c in 0..3 {
            bs.write1(pht.patch_sao_enable_flag[c] as u32);
        }
    }
    bs.byte_align_ones();
}

pub fn write_patch_end(bs: &mut Bitstream) {
    bs.set_emul_prevent(false);
    bs.write_start_code(AVS3_SC_PATCH_END);
}

pub fn write_seq_end(bs: &mut Bitstream) {
    bs.set_emul_prevent(false);
    bs.write_start_code(AVS3_SC_SEQ_END);
}

pub fn write_user_data(bs: &mut Bitstream, payload: &[u8]) {
    /* Table 19 & Appendix A: NO anti-emulation on user_data */
    bs.write_start_code(AVS3_SC_USER_DATA);
    bs.set_emul_prevent(false);
    bs.write_raw_bytes(payload);
}

/// Emit normative picture MD5 signature user_data (`00 00 01 B2`, type `0x10`):
/// - `0x10` (8 bits)
/// - 8 × (`u16` big-endian digest chunk + `marker_bit` `'1'`) = 136 bits
/// - `0xFF` (8 bits)
/// Marker bits every 16 bits prevent pseudo start codes without Appendix A stuffing.
pub fn write_pic_md5_user_data(bs: &mut Bitstream, digest: &[u8; 16]) {
    bs.write_start_code(AVS3_SC_USER_DATA);
    bs.set_emul_prevent(false);
    bs.write_bits(0x10, 8);
    for i in 0..8 {
        let word = ((digest[2 * i] as u32) << 8) | (digest[2 * i + 1] as u32);
        bs.write_bits(word, 16);
        bs.write1(1);
    }
    bs.write_bits(0xFF, 8);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::derive_chroma_qp;

    #[test]
    fn test_sqh_and_headers_m1() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.bit_depth = 8;
        cfg.sample_precision = 8;
        let sqh = sqh_init(&cfg).expect("sqh_init 8-bit");
        assert_eq!(sqh.profile_id, 0x30);
        assert_eq!(sqh.level_id, 0x12);
        assert_eq!(sqh.num_patch_cols, 1);
        assert_eq!(sqh.num_patch_rows, 1);

        let mut bs = Bitstream::new();
        write_sqh(&mut bs, &sqh);
        assert_eq!(&bs.as_slice()[0..6], &[0x00, 0x00, 0x01, 0xB0, 0x30, 0x12]);
        assert_eq!(bs.byte_count(), 30);

        let mut cfg10 = Avs3Cfg::default();
        cfg10.width = 256;
        cfg10.height = 128;
        cfg10.bit_depth = 10;
        cfg10.sample_precision = 10;
        cfg10.dbf_enable = false;
        let sqh10 = sqh_init(&cfg10).expect("sqh_init 10-bit");
        assert_eq!(sqh10.profile_id, 0x32);
        assert_eq!(sqh10.sample_precision, 2);
        assert_eq!(sqh10.encoding_precision, 2);

        let ph = pic_hdr_init(&sqh10, &cfg10, PicType::I, 0, 0, 28);
        let pht = patch_hdr_init(&sqh10, &ph, 0);

        bs.reset();
        write_sqh(&mut bs, &sqh10);
        let p1 = bs.byte_count();
        assert_eq!(p1, 30);
        write_intra_pic_hdr(&mut bs, &sqh10, &ph);
        let p2 = bs.byte_count();
        assert_eq!(p2 - p1, 12);
        assert_eq!(&bs.as_slice()[p1..p1 + 4], &[0x00, 0x00, 0x01, 0xB3]);
        write_patch_hdr(&mut bs, &sqh10, &ph, &pht);
        assert!(bs.is_byte_aligned());
        write_patch_end(&mut bs);
        write_seq_end(&mut bs);
        assert_eq!(bs.byte_count(), 54);
    }

    #[test]
    fn test_multipatch_and_chroma_qp() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 512;
        cfg.height = 256;
        cfg.patch_cols = 2;
        let sqh = sqh_init(&cfg).expect("sqh_init 512x256");
        assert_eq!(sqh.level_id, 0x20); // 4.0.30
        assert_eq!(sqh.num_patch_cols, 2);
        assert_eq!(sqh.num_patch_rows, 1);
        assert_eq!(sqh.patch_lcu_x[0], 0);
        assert_eq!(sqh.patch_lcu_w[0], 2);
        assert_eq!(sqh.patch_lcu_x[1], 2);
        assert_eq!(sqh.patch_lcu_w[1], 2);

        assert_eq!(derive_chroma_qp(32, 0, 8), 32);
        assert_eq!(derive_chroma_qp(43, 0, 8), 42);
        assert_eq!(derive_chroma_qp(63, 0, 8), 51);
        assert_eq!(derive_chroma_qp(63 + 16, 0, 10), 51 + 16);
    }

    #[test]
    fn test_pic_md5_user_data_layout() {
        let mut bs = Bitstream::new();
        let digest = [0u8; 16];
        write_pic_md5_user_data(&mut bs, &digest);
        let bytes = bs.as_slice();
        assert_eq!(bytes.len(), 23);
        assert_eq!(&bytes[0..5], &[0x00, 0x00, 0x01, 0xB2, 0x10]);
        assert_eq!(bytes[22], 0xFF);
        assert!(bs.is_byte_aligned());
        assert!(!bytes[4..].windows(3).any(|w| w == [0x00, 0x00, 0x01]));
    }

    #[test]
    fn test_auto_patch_grid_and_cbr_bbv() {
        // 720p (10x6 LCUs), 4 threads -> 4+ patches, patch_width >= 2
        let (cols4, rows4) = compute_auto_patch_grid(10, 6, 4, 64);
        let mut cfg = Avs3Cfg::default();
        cfg.width = 1280;
        cfg.height = 720;
        cfg.patch_cols = cols4;
        cfg.patch_rows = rows4;
        cfg.bitrate_kbps = 2500;
        cfg.vbv_bufsize_kbits = 2500;
        let sqh = sqh_init(&cfg).expect("sqh_init 720p auto patch + CBR/BBV");
        assert!(sqh.num_patch_cols * sqh.num_patch_rows >= 4);
        assert!(sqh.patch_width_minus1 + 1 >= 2);
        assert_eq!(sqh.bit_rate, (2_500_000 + 399) / 400);
        assert_eq!(sqh.bbv_buffer_size, ((2_500_000 + 16383) / 16384) as u32);

        // Small width (3x3 LCUs = CIF) with 8 threads -> max_cols=1 (min_pw=2), rows=3
        let (cols_sm, rows_sm) = compute_auto_patch_grid(3, 3, 8, 16);
        let mut cfg_sm = Avs3Cfg::default();
        cfg_sm.width = 352;
        cfg_sm.height = 288;
        cfg_sm.patch_cols = cols_sm;
        cfg_sm.patch_rows = rows_sm;
        let sqh_sm = sqh_init(&cfg_sm).expect("sqh_init CIF auto patch");
        assert_eq!(sqh_sm.num_patch_cols, 1);
        assert!(sqh_sm.patch_width_minus1 + 1 >= 2);
        assert!(sqh_sm.num_patch_cols * sqh_sm.num_patch_rows <= 16);
    }

    #[test]
    fn test_m5_ibc_amvr_umve_hls_flags() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 128;
        cfg.amvr_enable = true;
        cfg.umve_enable = true;
        cfg.umve_step_set = 1;
        cfg.ibc_enable = true;
        cfg.num_intra_hmvp_cand = 12;
        cfg.num_hmvp_cand = 8;

        let sqh = sqh_init(&cfg).expect("sqh_init M5 flags");
        assert_eq!(sqh.amvr_enable_flag, 1);
        assert_eq!(sqh.umve_enable_flag, 1);
        assert_eq!(sqh.umve_enhancement_enable_flag, 1);
        assert_eq!(sqh.emvr_enable_flag, 0);
        assert_eq!(sqh.ibc_enable_flag, 1);
        assert_eq!(sqh.num_of_intra_hmvp_cand, 12);

        let ph_i = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 28);
        assert_eq!(ph_i.picture_ibc_enable_flag, 1);
        assert_eq!(ph_i.picture_umve_step_set_index, 1);

        let ph_p = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 1, 28);
        assert_eq!(ph_p.picture_ibc_enable_flag, 1);
        assert_eq!(ph_p.picture_umve_step_set_index, 1);

        let mut bs = Bitstream::new();
        write_sqh(&mut bs, &sqh);
        let sqh_len = bs.byte_count();
        assert_eq!(&bs.as_slice()[0..4], &[0x00, 0x00, 0x01, 0xB0]);
        write_intra_pic_hdr(&mut bs, &sqh, &ph_i);
        assert_eq!(&bs.as_slice()[sqh_len..sqh_len + 4], &[0x00, 0x00, 0x01, 0xB3]);
        let p_off = bs.byte_count();
        write_inter_pic_hdr(&mut bs, &sqh, &ph_p);
        assert_eq!(&bs.as_slice()[p_off..p_off + 4], &[0x00, 0x00, 0x01, 0xB6]);
    }

    #[test]
    fn test_m6_vbv_capped_sqh_and_bbv_delay_hdr() {
        // VBV-capped CRF SQH (bitrate_kbps == 0, vbv_maxrate_kbps > 0, vbv_bufsize_kbits > 0)
        let mut cfg = Avs3Cfg::default();
        cfg.width = 640;
        cfg.height = 360;
        cfg.crf = Some(26.0);
        cfg.bitrate_kbps = 0;
        cfg.vbv_maxrate_kbps = 2000;
        cfg.vbv_bufsize_kbits = 1000;
        cfg.bbv_delay_enable = true;

        let sqh = sqh_init(&cfg).expect("sqh_init VBV-capped CRF");
        assert_eq!(sqh.bit_rate, (2_000_000 + 399) / 400);
        assert_eq!(sqh.bbv_buffer_size, ((1_000_000 + 16383) / 16384) as u32);
        assert_eq!(sqh.temporal_id_enable_flag, 0);

        let mut ph_i = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 26);
        assert_eq!(ph_i.bbv_delay, 0xFFFF_FFFF);
        let test_delay_i = 0x0000_AFC8u32; // 45000 (0.5s at 90kHz)
        ph_i.bbv_delay = test_delay_i;

        let mut bs = Bitstream::new();
        write_intra_pic_hdr(&mut bs, &sqh, &ph_i);
        let bytes_i = bs.as_slice();
        assert_eq!(&bytes_i[0..4], &[0x00, 0x00, 0x01, 0xB3]);
        // In 0xB3 Intra PicHdr, bbv_delay is the first 32 bits after start code (anti-emulation safe here)
        let parsed_delay_i = u32::from_be_bytes([bytes_i[4], bytes_i[5], bytes_i[6], bytes_i[7]]);
        assert_eq!(parsed_delay_i, test_delay_i);

        let mut ph_p = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 1, 26);
        let test_delay_p = 0x0001_5F90u32; // 90000 (1.0s at 90kHz)
        ph_p.bbv_delay = test_delay_p;

        bs.reset();
        write_inter_pic_hdr(&mut bs, &sqh, &ph_p);
        let bytes_p = bs.as_slice();
        assert_eq!(&bytes_p[0..4], &[0x00, 0x00, 0x01, 0xB6]);
        // In 0xB6 Inter PicHdr, random_access_decodable_flag (1 bit, =1) precedes 32-bit bbv_delay
        let w = u64::from_be_bytes([
            bytes_p[4], bytes_p[5], bytes_p[6], bytes_p[7], bytes_p[8], 0, 0, 0,
        ]);
        let parsed_delay_p = ((w >> 31) & 0xFFFF_FFFF) as u32;
        assert_eq!((w >> 63) & 1, 1);
        assert_eq!(parsed_delay_p, test_delay_p);
    }

    #[test]
    fn test_m7_smvd_sqh_flag() {
        let mut cfg_off = Avs3Cfg::default();
        cfg_off.width = 256;
        cfg_off.height = 128;
        let sqh_off = sqh_init(&cfg_off).expect("sqh_init default smvd=0");
        assert_eq!(sqh_off.smvd_enable_flag, 0);

        let mut cfg_on = cfg_off.clone();
        cfg_on.low_delay = false;
        cfg_on.smvd_enable = true;
        let sqh_on = sqh_init(&cfg_on).expect("sqh_init smvd=1");
        assert_eq!(sqh_on.smvd_enable_flag, 1);
    }

    #[test]
    fn test_m7_wave2_esao_alf_ealf_hls() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 128;
        cfg.esao_enable = true;
        cfg.ealf_enable = true; // Must imply alf_enable_flag = 1
        let sqh = sqh_init(&cfg).expect("sqh_init esao + ealf");
        assert_eq!(sqh.sao_enable_flag, 0);
        assert_eq!(sqh.esao_enable_flag, 1);
        assert_eq!(sqh.alf_enable_flag, 1);
        assert_eq!(sqh.ealf_enable_flag, 1);

        let mut ph = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 28);
        assert!(ph.alf.is_ealf);
        ph.esao.pic_enable = [true, true, false];
        ph.esao.lcu_ctrl = [true, false, false];
        ph.esao.set_num[0] = 1;
        ph.esao.luma_param_minus1[0] = 1; // param = 2
        ph.esao.luma_type[0] = 1; // 9 classes -> 18 coeffs
        ph.esao.coeff[0][0][0] = 3;
        ph.esao.coeff[0][0][17] = -2;
        ph.esao.chroma_param_idx[0][0] = 0; // EsaoTableUV[0] = 2 coeffs
        ph.esao.coeff[1][0][0] = 1;
        ph.esao.coeff[1][0][1] = -1;

        ph.alf.pic_enable = [true, true, true];
        ph.alf.luma_filter_num = 2;
        ph.alf.region_order_index = 2;
        ph.alf.region_distance[1] = 8;
        ph.alf.luma_coeff[0][14] = 64;
        ph.alf.luma_shift_minus6[0] = 1;
        ph.alf.luma_coeff[1][14] = 64;
        ph.alf.luma_shift_minus6[1] = -1;
        ph.alf.chroma_coeff[0][14] = 64;
        ph.alf.chroma_coeff[1][14] = 64;

        let mut bs = Bitstream::new();
        write_intra_pic_hdr(&mut bs, &sqh, &ph);
        assert_eq!(&bs.as_slice()[0..4], &[0x00, 0x00, 0x01, 0xB3]);
        assert!(bs.byte_count() > 16);

        // Non-EALF 9-tap ALF path
        let mut cfg_alf = cfg.clone();
        cfg_alf.ealf_enable = false;
        cfg_alf.alf_enable = true;
        cfg_alf.low_delay = false;
        let sqh_alf = sqh_init(&cfg_alf).expect("sqh_init esao + alf");
        assert_eq!(sqh_alf.alf_enable_flag, 1);
        assert_eq!(sqh_alf.ealf_enable_flag, 0);
        let mut ph_p = pic_hdr_init(&sqh_alf, &cfg_alf, PicType::P, 1, 1, 28);
        ph_p.alf.pic_enable = [true, false, false];
        ph_p.alf.luma_filter_num = 1;
        ph_p.alf.luma_coeff[0][8] = 64;
        bs.reset();
        write_inter_pic_hdr(&mut bs, &sqh_alf, &ph_p);
        assert_eq!(&bs.as_slice()[0..4], &[0x00, 0x00, 0x01, 0xB6]);
    }

    #[test]
    fn test_m7_wave3_awp_affine_hls_and_tables() {
        use crate::tables::{
            AVS3_AWP_IDX_P, AVS3_AWP_MAX_VAL_P, AVS3_CHROMA_FILTER_32, AVS3_LUMA_FILTER_16,
        };

        for wi in 0..4 {
            for hi in 0..4 {
                assert_eq!(AVS3_AWP_IDX_P[wi][hi].len(), AVS3_AWP_MAX_VAL_P[wi][hi] as usize);
            }
        }
        for row in AVS3_LUMA_FILTER_16 {
            assert_eq!(row.iter().sum::<i32>(), 64);
        }
        for row in AVS3_CHROMA_FILTER_32 {
            assert_eq!(row.iter().sum::<i32>(), 64);
        }

        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 128;
        cfg.low_delay = false;
        cfg.awp_enable = true;
        cfg.affine_enable = true;
        let sqh = sqh_init(&cfg).expect("sqh_init awp + affine");
        assert_eq!(sqh.awp_enable_flag, 1);
        assert_eq!(sqh.affine_enable_flag, 1);
        assert_eq!(sqh.asr_enable_flag, 0);
        assert_eq!(sqh.affine_umve_enable_flag, 1);

        let ph_p = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 1, 28);
        let ph_b = pic_hdr_init(&sqh, &cfg, PicType::B, 2, 1, 28);
        let mut bs_p = Bitstream::new();
        write_inter_pic_hdr(&mut bs_p, &sqh, &ph_p);
        let mut bs_b = Bitstream::new();
        write_inter_pic_hdr(&mut bs_b, &sqh, &ph_b);
        // P pic omits picture_awp_refine_index while B pic emits it (+1 bit)
        assert_eq!(bs_p.as_slice()[0..4], [0x00, 0x00, 0x01, 0xB6]);
        assert_eq!(bs_b.as_slice()[0..4], [0x00, 0x00, 0x01, 0xB6]);
    }

    #[test]
    fn test_m8_wave1_ccsao_bgc_hls() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 128;
        cfg.low_delay = false;
        cfg.ccsao_enable = true;
        cfg.bgc_enable = true;
        cfg.esao_enable = true;
        cfg.ealf_enable = true;

        let sqh = sqh_init(&cfg).expect("sqh_init ccsao + bgc");
        assert_eq!(sqh.ccsao_enable_flag, 1);
        assert_eq!(sqh.bgc_enable_flag, 1);
        assert_eq!(sqh.esao_enable_flag, 1);
        assert_eq!(sqh.alf_enable_flag, 1);
        assert_eq!(sqh.ealf_enable_flag, 1);

        let mut ph = pic_hdr_init(&sqh, &cfg, PicType::B, 2, 1, 28);
        // Cb: Mode 0 (Band), 2 sets with lcu_ctrl=true -> set0: 8*2=16 classes, set1: 4*1=4 classes
        ph.ccsao.pic_enable[0] = true;
        ph.ccsao.lcu_ctrl[0] = true;
        ph.ccsao.set_num[0] = 2;
        ph.ccsao.mode[0][0] = 0;
        ph.ccsao.cand_idx[0][0] = 4;
        ph.ccsao.luma_band_minus1[0][0] = 7;
        ph.ccsao.chroma_band_minus1[0][0] = 1;
        ph.ccsao.offset[0][0][0] = 5;
        ph.ccsao.offset[0][0][15] = -7;
        ph.ccsao.mode[0][1] = 0;
        ph.ccsao.cand_idx[0][1] = 0;
        ph.ccsao.luma_band_minus1[0][1] = 3;
        ph.ccsao.chroma_band_minus1[0][1] = 0;
        ph.ccsao.offset[0][1][2] = -3;

        // Cr: Mode 1 (Edge), 1 set, lcu_ctrl=false, edge_band_idx=3 -> band_num=2 -> 32 classes
        ph.ccsao.pic_enable[1] = true;
        ph.ccsao.lcu_ctrl[1] = false;
        ph.ccsao.set_num[1] = 1;
        ph.ccsao.mode[1][0] = 1;
        ph.ccsao.edge_type[1][0] = 2;
        ph.ccsao.edge_band_idx[1][0] = 3;
        ph.ccsao.edge_thr_idx[1][0] = 5;
        ph.ccsao.offset[1][0][0] = 15;
        ph.ccsao.offset[1][0][31] = -15;

        assert_eq!(ph.ccsao.class_num(0, 0), 16);
        assert_eq!(ph.ccsao.class_num(0, 1), 4);
        assert_eq!(ph.ccsao.class_num(1, 0), 32);

        // Exact bit-count verification of write_ccsao_pic_hdr (no anti-emulation)
        let mut bs_raw = Bitstream::new();
        bs_raw.set_emul_prevent(false);
        write_ccsao_pic_hdr(&mut bs_raw, &ph);
        // Cb: 1(en) + 1(lcu_ctrl) + 2(set_num_m1) = 4
        //   set0: 1(mode=0) + 4(cand) + 4(luma_m1) + 1(chroma_m1) + se(5)[7b] + 14*se(0)[1b] + se(-7)[7b] = 38
        //   set1: 1(mode=0) + 4(cand) + 4(luma_m1) + 1(chroma_m1) + 2*se(0)[1b] + se(-3)[5b] + se(0)[1b] = 18
        // Cr: 1(en) + 1(lcu_ctrl=0) = 2
        //   set0: 1(mode=1) + 2(edge_type) + 2(band_idx) + 3(thr_idx) + se(15)[9b] + 30*se(0)[1b] + se(-15)[9b] = 56
        // Total = 4 + 38 + 18 + 2 + 56 = 118 bits
        assert_eq!(bs_raw.bit_count(), 118);

        let mut bs_i = Bitstream::new();
        write_intra_pic_hdr(&mut bs_i, &sqh, &ph);
        assert_eq!(&bs_i.as_slice()[0..4], &[0x00, 0x00, 0x01, 0xB3]);
        assert!(bs_i.byte_count() > 24);

        let mut bs_b = Bitstream::new();
        write_inter_pic_hdr(&mut bs_b, &sqh, &ph);
        assert_eq!(&bs_b.as_slice()[0..4], &[0x00, 0x00, 0x01, 0xB6]);
        assert!(bs_b.byte_count() > 24);
    }

    #[test]
    fn test_m8_wave2_bio_dmvr_obmc_hls_and_tables() {
        use crate::tables::{
            obmc_weight_table, AVS3_DMVR_SEARCH_POS, AVS3_OBMC_WEIGHT_TAB0, AVS3_OBMC_WEIGHT_TAB1,
        };

        // Table 110: 21 unique points in [-2, 2]^2 excluding corners (+-2, +-2)
        assert_eq!(AVS3_DMVR_SEARCH_POS[0], (0, 0));
        for i in 0..21 {
            let (x, y) = AVS3_DMVR_SEARCH_POS[i];
            assert!(x.abs() <= 2 && y.abs() <= 2 && !(x.abs() == 2 && y.abs() == 2));
            for j in (i + 1)..21 {
                assert_ne!(AVS3_DMVR_SEARCH_POS[i], AVS3_DMVR_SEARCH_POS[j]);
            }
        }
        // Tables 118 & 119: sizes 2..=64, monotonic non-decreasing up to <= 64
        for (idx, sz) in [2usize, 4, 8, 16, 32, 64].iter().enumerate() {
            let w0 = AVS3_OBMC_WEIGHT_TAB0[idx];
            let w1 = AVS3_OBMC_WEIGHT_TAB1[idx];
            assert_eq!(w0.len(), *sz);
            assert_eq!(w1.len(), *sz);
            assert_eq!(obmc_weight_table(0, *sz), w0);
            assert_eq!(obmc_weight_table(1, *sz), w1);
            assert!(w0.windows(2).all(|p| p[0] <= p[1]));
            assert!(w1.windows(2).all(|p| p[0] <= p[1]));
            assert!(*w0.last().unwrap() <= 64 && *w1.last().unwrap() <= 64);
        }

        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 128;
        cfg.low_delay = false;
        cfg.bio_enable = true;
        cfg.dmvr_enable = true;
        cfg.obmc_enable = true;
        let sqh = sqh_init(&cfg).expect("sqh_init bio + dmvr + obmc");
        assert_eq!(sqh.bio_enable_flag, 1);
        assert_eq!(sqh.dmvr_enable_flag, 1);
        assert_eq!(sqh.obmc_enable_flag, 1);

        let ph_p = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 1, 28);
        let mut ph_b0 = pic_hdr_init(&sqh, &cfg, PicType::B, 2, 1, 28);
        ph_b0.picture_obmc_blending_set_index = 0;
        let mut ph_b1 = ph_b0.clone();
        ph_b1.picture_obmc_blending_set_index = 1;

        let mut bs_p = Bitstream::new();
        write_inter_pic_hdr(&mut bs_p, &sqh, &ph_p);
        let mut bs_b0 = Bitstream::new();
        write_inter_pic_hdr(&mut bs_b0, &sqh, &ph_b0);
        let mut bs_b1 = Bitstream::new();
        write_inter_pic_hdr(&mut bs_b1, &sqh, &ph_b1);

        assert_eq!(&bs_p.as_slice()[0..4], &[0x00, 0x00, 0x01, 0xB6]);
        assert_eq!(&bs_b0.as_slice()[0..4], &[0x00, 0x00, 0x01, 0xB6]);
        assert_eq!(&bs_b1.as_slice()[0..4], &[0x00, 0x00, 0x01, 0xB6]);
        // B pic emits picture_obmc_blending_set_index so set 0 and set 1 differ
        assert_ne!(bs_b0.as_slice(), bs_b1.as_slice());

        // Verify OBMC flag off omits the B-pic bit (exact 1-bit difference in pre-stuffing bits)
        let mut sqh_no_obmc = sqh.clone();
        sqh_no_obmc.obmc_enable_flag = 0;
        let mut bs_no_obmc = Bitstream::new();
        write_inter_pic_hdr(&mut bs_no_obmc, &sqh_no_obmc, &ph_b0);
        assert_ne!(bs_b0.as_slice(), bs_no_obmc.as_slice());
    }

    #[test]
    fn test_m8_wave3_isc_hls_flags() {
        // ISC-only (ibc_enable == false): SQH must emit isc_enable_flag=1 and num_of_intra_hmvp_cand
        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 128;
        cfg.ibc_enable = false;
        cfg.isc_enable = true;
        cfg.num_intra_hmvp_cand = 12;

        let sqh = sqh_init(&cfg).expect("sqh_init isc-only");
        assert_eq!(sqh.ibc_enable_flag, 0);
        assert_eq!(sqh.isc_enable_flag, 1);
        assert_eq!(sqh.num_of_intra_hmvp_cand, 12);

        let ph_i = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 28);
        assert_eq!(ph_i.picture_ibc_enable_flag, 0);
        assert_eq!(ph_i.picture_isc_os_enable_flag, 1);
        assert_eq!(ph_i.picture_isc_evs_ubvs_enable_flag, 0);

        let ph_p = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 1, 28);
        assert_eq!(ph_p.picture_isc_os_enable_flag, 1);
        assert_eq!(ph_p.picture_isc_evs_ubvs_enable_flag, 0);

        // Compare SQH & PicHdr bitstreams vs isc_enable=0
        let mut cfg_off = cfg.clone();
        cfg_off.isc_enable = false;
        let sqh_off = sqh_init(&cfg_off).expect("sqh_init isc-off");
        assert_eq!(sqh_off.num_of_intra_hmvp_cand, 0);
        let ph_i_off = pic_hdr_init(&sqh_off, &cfg_off, PicType::I, 0, 0, 28);
        let ph_p_off = pic_hdr_init(&sqh_off, &cfg_off, PicType::P, 1, 1, 28);

        let mut bs_sqh_on = Bitstream::new();
        write_sqh(&mut bs_sqh_on, &sqh);
        let mut bs_sqh_off = Bitstream::new();
        write_sqh(&mut bs_sqh_off, &sqh_off);
        assert_eq!(&bs_sqh_on.as_slice()[0..4], &[0x00, 0x00, 0x01, 0xB0]);
        assert_ne!(bs_sqh_on.as_slice(), bs_sqh_off.as_slice());

        let mut bs_i_on = Bitstream::new();
        write_intra_pic_hdr(&mut bs_i_on, &sqh, &ph_i);
        let mut bs_i_off = Bitstream::new();
        write_intra_pic_hdr(&mut bs_i_off, &sqh_off, &ph_i_off);
        assert_eq!(&bs_i_on.as_slice()[0..4], &[0x00, 0x00, 0x01, 0xB3]);
        assert_ne!(bs_i_on.as_slice(), bs_i_off.as_slice());

        let mut bs_p_on = Bitstream::new();
        write_inter_pic_hdr(&mut bs_p_on, &sqh, &ph_p);
        let mut bs_p_off = Bitstream::new();
        write_inter_pic_hdr(&mut bs_p_off, &sqh_off, &ph_p_off);
        assert_eq!(&bs_p_on.as_slice()[0..4], &[0x00, 0x00, 0x01, 0xB6]);
        assert_ne!(bs_p_on.as_slice(), bs_p_off.as_slice());

        // IBC + ISC combined
        let mut cfg_both = cfg.clone();
        cfg_both.ibc_enable = true;
        let sqh_both = sqh_init(&cfg_both).expect("sqh_init ibc+isc");
        assert_eq!(sqh_both.ibc_enable_flag, 1);
        assert_eq!(sqh_both.isc_enable_flag, 1);
        assert_eq!(sqh_both.num_of_intra_hmvp_cand, 12);
    }

    #[test]
    fn test_m9_wave1_emvr_and_weight_quant_hls() {
        use crate::tables::{AVS3_WQ_DEFAULT_4X4, AVS3_WQ_DEFAULT_8X8, AVS3_WQ_PARAM_DEFAULT};

        // 1. EMVR SQH gating: requires num_of_hmvp_cand != 0 && amvr_enable_flag != 0
        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 128;
        cfg.emvr_enable = true;
        cfg.amvr_enable = false;
        cfg.num_hmvp_cand = 8;
        assert_eq!(sqh_init(&cfg).unwrap().emvr_enable_flag, 0);

        cfg.amvr_enable = true;
        cfg.num_hmvp_cand = 0;
        assert_eq!(sqh_init(&cfg).unwrap().emvr_enable_flag, 0);

        cfg.num_hmvp_cand = 8;
        let sqh_emvr = sqh_init(&cfg).unwrap();
        assert_eq!(sqh_emvr.emvr_enable_flag, 1);
        let mut cfg_no_emvr = cfg.clone();
        cfg_no_emvr.emvr_enable = false;
        let sqh_no_emvr = sqh_init(&cfg_no_emvr).unwrap();
        let mut bs_emvr = Bitstream::new();
        write_sqh(&mut bs_emvr, &sqh_emvr);
        let mut bs_no_emvr = Bitstream::new();
        write_sqh(&mut bs_no_emvr, &sqh_no_emvr);
        assert_ne!(bs_emvr.as_slice(), bs_no_emvr.as_slice());

        // 2. Weight Quant data_index = 0 (default Appendix D vs SQH custom)
        let mut cfg_wq0 = Avs3Cfg::default();
        cfg_wq0.width = 256;
        cfg_wq0.height = 128;
        cfg_wq0.weight_quant_enable = true;
        cfg_wq0.weight_quant_data_index = 0;
        cfg_wq0.load_seq_weight_quant_data = false;
        let sqh_wq0 = sqh_init(&cfg_wq0).unwrap();
        assert_eq!(sqh_wq0.weight_quant_enable_flag, 1);
        assert_eq!(sqh_wq0.load_seq_weight_quant_data_flag, 0);
        let ph_wq0 = pic_hdr_init(&sqh_wq0, &cfg_wq0, PicType::I, 0, 0, 28);
        assert!(ph_wq0.wq.active);
        assert_eq!(ph_wq0.wq.active_4x4, AVS3_WQ_DEFAULT_4X4);
        assert_eq!(ph_wq0.wq.active_8x8, AVS3_WQ_DEFAULT_8X8);
        assert_eq!(ph_wq0.wq.wqm_entry(4, 4, 3, 3), 96);
        assert_eq!(ph_wq0.wq.wqm_entry(8, 8, 7, 7), 216);
        assert_eq!(ph_wq0.wq.wqm_entry(16, 16, 14, 14), 216);
        assert_eq!(ph_wq0.wq.wqm_entry(64, 64, 31, 31), 80); // 31>>3=3, [3][3]=80
        assert_eq!(ph_wq0.wq.wqm_entry(64, 64, 32, 0), 0); // Sec 9.2.7.4 zero-out
        assert_eq!(ph_wq0.wq.wqm_entry(64, 64, 0, 32), 0);

        let mut cfg_wq0_seq = cfg_wq0.clone();
        cfg_wq0_seq.load_seq_weight_quant_data = true;
        let sqh_wq0_seq = sqh_init(&cfg_wq0_seq).unwrap();
        assert_eq!(sqh_wq0_seq.load_seq_weight_quant_data_flag, 1);
        assert_eq!(sqh_wq0_seq.seq_wqm_4x4[0][0], 64);
        assert_eq!(sqh_wq0_seq.seq_wqm_4x4[3][3], 98);
        assert_eq!(sqh_wq0_seq.seq_wqm_8x8[7][7], 218);
        let ph_wq0_seq = pic_hdr_init(&sqh_wq0_seq, &cfg_wq0_seq, PicType::P, 1, 1, 28);
        assert_eq!(ph_wq0_seq.wq.active_4x4, sqh_wq0_seq.seq_wqm_4x4);
        assert_eq!(ph_wq0_seq.wq.active_8x8, sqh_wq0_seq.seq_wqm_8x8);

        let mut bs_sqh_def = Bitstream::new();
        write_sqh(&mut bs_sqh_def, &sqh_wq0);
        let mut bs_sqh_seq = Bitstream::new();
        write_sqh(&mut bs_sqh_seq, &sqh_wq0_seq);
        assert!(bs_sqh_seq.byte_count() > bs_sqh_def.byte_count());

        // 3. Weight Quant data_index = 1 (parametric), all models (0/1/2) & param_index (0/1/2)
        for model in 0..=2u8 {
            for param_idx in 0..=2u8 {
                let mut c = cfg_wq0.clone();
                c.weight_quant_data_index = 1;
                c.weight_quant_model = model;
                c.weight_quant_param_index = param_idx;
                let s = sqh_init(&c).unwrap();
                let ph_i = pic_hdr_init(&s, &c, PicType::I, 0, 0, 28);
                let ph_p = pic_hdr_init(&s, &c, PicType::P, 1, 1, 28);
                assert!(ph_i.wq.active);
                if param_idx == 0 {
                    assert_eq!(ph_i.wq.active_4x4[0][0], AVS3_WQ_PARAM_DEFAULT[0]);
                    assert_eq!(ph_i.wq.active_4x4[3][3], AVS3_WQ_PARAM_DEFAULT[5]);
                    assert_eq!(ph_i.wq.active_8x8[0][0], AVS3_WQ_PARAM_DEFAULT[0]);
                    assert_eq!(ph_i.wq.active_8x8[7][7], AVS3_WQ_PARAM_DEFAULT[5]);
                }
                let mut bs_i = Bitstream::new();
                write_intra_pic_hdr(&mut bs_i, &s, &ph_i);
                let mut bs_p = Bitstream::new();
                write_inter_pic_hdr(&mut bs_p, &s, &ph_p);
                assert_eq!(&bs_i.as_slice()[0..4], &[0x00, 0x00, 0x01, 0xB3]);
                assert_eq!(&bs_p.as_slice()[0..4], &[0x00, 0x00, 0x01, 0xB6]);
            }
        }
        // Verify model 0, 1, 2 produce distinct 4x4/8x8 matrices for param_idx = 0
        let (m4_0, m8_0) = build_wq_parametric_matrices(0, 0, &[0; 6], &[0; 6]);
        let (m4_1, m8_1) = build_wq_parametric_matrices(0, 1, &[0; 6], &[0; 6]);
        let (m4_2, m8_2) = build_wq_parametric_matrices(0, 2, &[0; 6], &[0; 6]);
        assert_ne!(m4_0, m4_1);
        assert_ne!(m4_0, m4_2);
        assert_ne!(m4_1, m4_2);
        assert_ne!(m8_0, m8_1);
        assert_ne!(m8_0, m8_2);
        assert_ne!(m8_1, m8_2);

        // 4. Weight Quant data_index = 2 (PicHdr custom matrix)
        let mut cfg_wq2 = cfg_wq0.clone();
        cfg_wq2.weight_quant_data_index = 2;
        let sqh_wq2 = sqh_init(&cfg_wq2).unwrap();
        let ph_wq2_i = pic_hdr_init(&sqh_wq2, &cfg_wq2, PicType::I, 0, 0, 28);
        let ph_wq2_p = pic_hdr_init(&sqh_wq2, &cfg_wq2, PicType::P, 1, 1, 28);
        assert_eq!(ph_wq2_i.wq.active_4x4, AVS3_WQ_DEFAULT_4X4);
        assert_eq!(ph_wq2_i.wq.active_8x8, AVS3_WQ_DEFAULT_8X8);
        let mut bs_wq0_i = Bitstream::new();
        write_intra_pic_hdr(&mut bs_wq0_i, &sqh_wq0, &ph_wq0);
        let mut bs_wq2_i = Bitstream::new();
        write_intra_pic_hdr(&mut bs_wq2_i, &sqh_wq2, &ph_wq2_i);
        let mut bs_wq2_p = Bitstream::new();
        write_inter_pic_hdr(&mut bs_wq2_p, &sqh_wq2, &ph_wq2_p);
        assert!(bs_wq2_i.byte_count() > bs_wq0_i.byte_count());
        assert!(bs_wq2_p.byte_count() > 20);
    }

    #[test]
    fn test_m9_wave2_isc_evs_pic_hdr_flag() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 128;
        cfg.isc_enable = true;
        cfg.isc_evs_enable = true;
        cfg.num_intra_hmvp_cand = 12;

        let sqh = sqh_init(&cfg).unwrap();
        let ph_i = pic_hdr_init(&sqh, &cfg, PicType::I, 0, 0, 28);
        let ph_p = pic_hdr_init(&sqh, &cfg, PicType::P, 1, 1, 28);
        assert_eq!(ph_i.picture_isc_os_enable_flag, 1);
        assert_eq!(ph_i.picture_isc_evs_ubvs_enable_flag, 1);
        assert_eq!(ph_p.picture_isc_evs_ubvs_enable_flag, 1);

        let mut cfg_off = cfg.clone();
        cfg_off.isc_evs_enable = false;
        let ph_i_off = pic_hdr_init(&sqh, &cfg_off, PicType::I, 0, 0, 28);
        let ph_p_off = pic_hdr_init(&sqh, &cfg_off, PicType::P, 1, 1, 28);
        assert_eq!(ph_i_off.picture_isc_evs_ubvs_enable_flag, 0);

        let mut bs_i_on = Bitstream::new();
        write_intra_pic_hdr(&mut bs_i_on, &sqh, &ph_i);
        let mut bs_i_off = Bitstream::new();
        write_intra_pic_hdr(&mut bs_i_off, &sqh, &ph_i_off);
        assert_ne!(bs_i_on.as_slice(), bs_i_off.as_slice());

        let mut bs_p_on = Bitstream::new();
        write_inter_pic_hdr(&mut bs_p_on, &sqh, &ph_p);
        let mut bs_p_off = Bitstream::new();
        write_inter_pic_hdr(&mut bs_p_off, &sqh, &ph_p_off);
        assert_ne!(bs_p_on.as_slice(), bs_p_off.as_slice());

        // Gated on sqh.isc_enable_flag != 0
        let mut cfg_no_isc = cfg.clone();
        cfg_no_isc.isc_enable = false;
        let sqh_no_isc = sqh_init(&cfg_no_isc).unwrap();
        let ph_no_isc = pic_hdr_init(&sqh_no_isc, &cfg_no_isc, PicType::I, 0, 0, 28);
        assert_eq!(ph_no_isc.picture_isc_evs_ubvs_enable_flag, 0);
    }

    #[test]
    fn test_521_gop16_output_reorder_delay() {
        // Low-delay -> 0 regardless of gop_size
        let mut cfg_ld = Avs3Cfg::default();
        cfg_ld.width = 256;
        cfg_ld.height = 128;
        cfg_ld.low_delay = true;
        cfg_ld.gop_size = 16;
        cfg_ld.max_dpb_size = 16;
        assert_eq!(sqh_init(&cfg_ld).unwrap().output_reorder_delay, 0);

        // RA-B GOP-16 with max_dpb_size >= 11 -> 8
        let mut cfg16 = cfg_ld.clone();
        cfg16.low_delay = false;
        cfg16.max_dpb_size = 11;
        let sqh16 = sqh_init(&cfg16).unwrap();
        assert!(sqh16.max_dpb_size >= 11);
        assert_eq!(sqh16.output_reorder_delay, 8);

        // RA-B GOP-16 with max_dpb_size < 11 -> fallback 4
        let mut cfg16_small = cfg16.clone();
        cfg16_small.max_dpb_size = 8;
        let sqh16_small = sqh_init(&cfg16_small).unwrap();
        assert_eq!(sqh16_small.max_dpb_size, 8);
        assert_eq!(sqh16_small.output_reorder_delay, 4);

        // RA-B GOP-8 -> 4
        let mut cfg8 = cfg16.clone();
        cfg8.gop_size = 8;
        assert_eq!(sqh_init(&cfg8).unwrap().output_reorder_delay, 4);
    }
}
