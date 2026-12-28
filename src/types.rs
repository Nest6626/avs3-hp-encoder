//! Core normative types, enums, headers, and picture buffers for AVS3 High Profile
//! (T/AI 109.2-2021, profiles 0x30 8-bit and 0x32 10-bit).

use crate::preset::{Preset, Tune};
use crate::simd::AlignedVec;

/* =========================================================================
 * Normative Constants (T/AI 109.2-2021 High Profile 0x30 / 0x32)
 * ========================================================================= */

pub const AVS3_PROFILE_HIGH_8: u8 = 0x30;
pub const AVS3_PROFILE_HIGH_10: u8 = 0x32;

/* Start Code Values (Table 12) */
pub const AVS3_SC_PATCH_MAX: u8 = 0x7F;
pub const AVS3_SC_PATCH_END: u8 = 0x8F;
pub const AVS3_SC_SEQ_START: u8 = 0xB0;
pub const AVS3_SC_SEQ_END: u8 = 0xB1;
pub const AVS3_SC_USER_DATA: u8 = 0xB2;
pub const AVS3_SC_INTRA_PIC: u8 = 0xB3;
pub const AVS3_SC_EXT: u8 = 0xB5;
pub const AVS3_SC_INTER_PIC: u8 = 0xB6;
pub const AVS3_SC_VIDEO_EDIT: u8 = 0xB7;

/* Block & Buffer Limits (Appendix B High Profile) */
pub const AVS3_MINI_SIZE: usize = 8;
pub const AVS3_MIN_CU_SIZE: usize = 4;
pub const AVS3_MIN_CU_LOG2: usize = 2;
pub const AVS3_MAX_LCU_SIZE: usize = 128;
pub const AVS3_MAX_LCU_LOG2: usize = 7;
pub const AVS3_MAX_TU_SIZE: usize = 64;
pub const AVS3_MAX_TU_LOG2: usize = 6;
pub const AVS3_MAX_SPLIT_TIMES: i32 = 6;
pub const AVS3_MAX_PART_RATIO: i32 = 8;
pub const AVS3_MAX_DPB_SIZE: usize = 16;
pub const AVS3_MAX_RPL_SETS: usize = 64;
pub const AVS3_MAX_REFS: usize = 15;
pub const AVS3_MAX_HMVP_CAND: usize = 8;
pub const AVS3_MAX_INTRA_HMVP_CAND: usize = 12;
pub const AVS3_MAX_PATCHES: usize = 128;
pub const AVS3_PIC_MARGIN: usize = 64;

/* =========================================================================
 * Core Pixel / Residual / MV Aliases & Utility Helpers
 * ========================================================================= */

/// Unified pixel type for both 8-bit [0..255] and 10-bit [0..1023].
pub type Pel = u16;
/// Transform coefficients / quantized levels.
pub type Coeff = i16;
/// Prediction residual samples.
pub type Res = i16;

#[inline]
pub const fn clip3(lo: i32, hi: i32, v: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline]
pub const fn clip3_i64(lo: i64, hi: i64, v: i64) -> i64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline]
pub const fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) / a * a
}

#[inline]
pub const fn avs3_log2(x: usize) -> usize {
    if x <= 1 {
        0
    } else {
        (usize::BITS - 1 - x.leading_zeros()) as usize
    }
}

#[inline]
pub const fn clip_pel(val: i32, bit_depth: i32) -> Pel {
    let max_val = (1i32 << bit_depth) - 1;
    clip3(0, max_val, val) as Pel
}

/// Normative symmetric rounding right-shift (T/AI 109.2-2021 Eq. 12):
/// `Sign(x) * ((Abs(x) + (1 << (s - 1))) >> s)` for `s >= 1`, `x` for `s == 0`.
#[inline]
pub const fn rounding_shift(x: i32, s: u8) -> i32 {
    if s == 0 {
        x
    } else {
        let sign = if x >= 0 { 1 } else { -1 };
        let abs_x = x.unsigned_abs();
        let rounded = ((abs_x + (1u32 << (s - 1))) >> s) as i32;
        sign * rounded
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Mv {
    pub x: i16, // 1/4-pel luma units
    pub y: i16, // 1/4-pel luma units
}

impl Mv {
    pub const ZERO: Self = Self { x: 0, y: 0 };

    #[inline]
    pub const fn new(x: i16, y: i16) -> Self {
        Self { x, y }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HmvpEntry {
    pub mv: [Mv; 2],
    pub ref_idx: [i8; 2], // -1 if list unused
}

impl Default for HmvpEntry {
    fn default() -> Self {
        Self {
            mv: [Mv::ZERO; 2],
            ref_idx: [-1, -1],
        }
    }
}

/* =========================================================================
 * Normative Enums (Sections 7.1, 7.2, 9.5, 9.7)
 * ========================================================================= */

pub const COMP_Y: usize = 0;
pub const COMP_U: usize = 1;
pub const COMP_V: usize = 2;
pub const NUM_COMP: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum PicType {
    #[default]
    I = 0,
    P = 1,
    B = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum SplitMode {
    #[default]
    None = 0,
    Qt = 1,
    BtHor = 2,
    BtVer = 3,
    EqtHor = 4,
    EqtVer = 5,
}

/// Component mode for coding_unit_tree (Section 9.5.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum TreeComp {
    #[default]
    LumaChroma = 0, // Both luma & chroma
    Luma = 1,       // Luma only (CHROMA_NOT_SPLIT)
    Chroma = 2,     // Chroma only
}

/// Prediction mode constraint (Section 7.1.5 / 7.2.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum ConsPred {
    #[default]
    None = 0,  // PRED_No_Constraint
    Intra = 1, // PRED_Intra_Only
    Inter = 2, // PRED_Inter_Only
}

/// CU prediction mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum PredMode {
    Skip = 0,
    Direct = 1,
    Inter = 2,
    #[default]
    Intra = 3,
    Ibc = 4,
    Isc = 5,
}

#[inline]
pub const fn is_intra_like(pm: u8) -> bool {
    pm == PredMode::Intra as u8 || pm == PredMode::Ibc as u8 || pm == PredMode::Isc as u8
}

#[inline]
pub const fn is_inter_mode(pm: u8) -> bool {
    pm == PredMode::Skip as u8 || pm == PredMode::Direct as u8 || pm == PredMode::Inter as u8
}

/// Inter prediction direction (Section 9.5.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum InterDir {
    #[default]
    L0 = 0, // PRED_List0
    L1 = 1, // PRED_List1
    Bi = 2, // PRED_List01
}

/* EIPM Luma Intra Modes (Section 9.5.6.3 / Figure 24) */
pub const INTRA_DC: u8 = 0;
pub const INTRA_PLANE: u8 = 1;
pub const INTRA_BI: u8 = 2;
pub const INTRA_VER: u8 = 12;
pub const INTRA_HOR: u8 = 24;
pub const INTRA_PCM: u8 = 33;
pub const NUM_INTRA_MODES: usize = 66; // Valid EIPM modes: 0..65 (33 is PCM)

/* Chroma Intra Modes (Table 92) */
pub const CHROMA_DM: u8 = 0;
pub const CHROMA_DC: u8 = 1;
pub const CHROMA_HOR: u8 = 2;
pub const CHROMA_VER: u8 = 3;
pub const CHROMA_BI: u8 = 4;
pub const CHROMA_TSCPM: u8 = 5;
pub const CHROMA_TSCPM_LT: u8 = 6;
pub const CHROMA_TSCPM_L: u8 = 7;
pub const CHROMA_TSCPM_T: u8 = 8;

/* =========================================================================
 * Reference Picture List Set (Table 15)
 * ========================================================================= */

#[derive(Debug, Clone, Copy)]
pub struct Rpl {
    pub num_ref_pic: usize,
    pub ref_to_lib_enable: bool,
    pub lib_idx_flag: [u8; AVS3_MAX_REFS],
    pub delta_doi: [i32; AVS3_MAX_REFS], // Signed DeltaDoi: RefDoi = doiBase - DeltaDoi
    pub ref_doi: [i32; AVS3_MAX_REFS],   // Derived absolute DOI
    pub ref_poi: [i32; AVS3_MAX_REFS],   // Derived absolute POI
}

impl Default for Rpl {
    fn default() -> Self {
        Self {
            num_ref_pic: 0,
            ref_to_lib_enable: false,
            lib_idx_flag: [0; AVS3_MAX_REFS],
            delta_doi: [0; AVS3_MAX_REFS],
            ref_doi: [0; AVS3_MAX_REFS],
            ref_poi: [0; AVS3_MAX_REFS],
        }
    }
}

/* =========================================================================
 * Encoder User Configuration
 * ========================================================================= */

#[derive(Debug, Clone)]
pub struct Avs3Cfg {
    /* Video Geometry & Bit Depth */
    pub width: usize,            // Display horizontal_size
    pub height: usize,           // Display vertical_size
    pub bit_depth: i32,          // Encoding precision: 8 or 10
    pub sample_precision: i32,   // Sample precision: 8 or 10 (<= bit_depth)
    pub profile_id: u8,          // 0x30 (8-bit) or 0x32 (10-bit); 0 = auto
    pub level_id: u8,            // Appendix B level_id; 0 = auto
    pub fps: i32,                // Integer fps (e.g. 24, 25, 30, 50, 60)
    pub frame_rate_code: u8,     // Table 48 code; 0 = auto from fps

    /* Coding Structure */
    pub num_frames: usize,       // Total frames to encode (0 = until EOF)
    pub qp: i32,                 // Base QP: 0..63 (8-bit) or 0..79 (10-bit)
    pub cb_qp_delta: i32,        // -16..16
    pub cr_qp_delta: i32,        // -16..16
    pub intra_period: i32,       // 1 = All-Intra; 0 = single I; >1 = periodic I
    pub gop_size: i32,           // 1 = AI/LD-P; 4 or 8 = RA-B hierarchical GOP
    pub low_delay: bool,         // true = AI/LD-P; false = RA-B
    pub max_dpb_size: usize,     // 2..16
    pub lcu_size: usize,         // 32, 64, or 128 (default 128)

    /* Patch Configuration */
    pub patch_cols: usize,       // Uniform patch columns (default 1)
    pub patch_rows: usize,       // Uniform patch rows (default 1)
    pub cross_patch_lf: bool,    // cross_patch_loop_filter_enable_flag

    /* Loop Filter Configuration */
    pub dbf_enable: bool,        // false in M1 default, true in M3
    pub dbf_type: u8,            // 0 = standard AVS3 DBF, 1 = enhanced DBF
    pub alpha_c_offset: i32,     // -8..8
    pub beta_offset: i32,        // -8..8

    /* Optional High Profile Tools (all false/0 in M1 default) */
    pub num_hmvp_cand: usize,    // 0..8 (0 in M1, 8 in M2+)
    pub cudqp_enable: bool,      // M3 CUDQP
    pub cu_qp_group_size_log2: i32, // 3..6 -> area (1 << (2*log2)), default 6 (64x64)
    pub tscpm_enable: bool,      // Enhanced TSCPM in High Profile
    pub ist_enable: bool,        // Implicit Selection Transform
    pub sbt_enable: bool,        // Sub-Block Transform
    pub esao_enable: bool,       // Enhanced SAO
    pub alf_enable: bool,        // ALF
    pub ealf_enable: bool,       // Enhanced ALF (requires alf_enable)

    /* Output / Misc */
    pub emit_md5: bool,          // Emit 0xB2 picture MD5 user_data + print digest
    pub verbose: bool,           // Verbose per-frame log

    /* Milestone 4: Presets, Threading, SIMD, CBR/BBV, PIR, Streaming */
    pub preset: Preset,
    pub tune: Tune,
    pub threads: usize,          // 0 = auto (available_parallelism), 1 = single-thread
    pub simd_enable: bool,       // Runtime AVX2 enable/disable
    pub bitrate_kbps: u32,       // Target CBR bitrate in kbps (0 = CQP)
    pub vbv_maxrate_kbps: u32,   // Max VBV/BBV rate in kbps (0 = bitrate_kbps)
    pub vbv_bufsize_kbits: u32,  // BBV buffer size in kbits (0 = auto)
    pub intra_refresh: bool,     // Periodic Intra Refresh (rolling intra column wave)
    pub repeat_headers: bool,    // Emit 0xB0 SQH before every IDR / I-frame
    pub flush_per_frame: bool,   // Flush output stream after every encoded frame

    /* Milestone 5: IBC + AMVR + UMVE (all false/0 in M1-M3 default) */
    pub amvr_enable: bool,       // Adaptive Motion Vector Resolution
    pub umve_enable: bool,       // Ultimate Motion Vector Expression
    pub umve_step_set: u8,       // 0 = 5-step (1/4..4-pel), 1 = 8-step (1/4..32-pel)
    pub ibc_enable: bool,        // Intra Block Copy
    pub num_intra_hmvp_cand: usize, // Intra HMVP candidates for IBC (0..=12)

    /* Milestone 6: CRF + CU-Tree + Lookahead + Exact BBV Delay */
    pub crf: Option<f32>,        // Constant Rate Factor target (None = CQP/CBR)
    pub cutree: bool,            // Macroblock/CU-tree adaptive QP via lookahead
    pub lookahead: usize,        // Lookahead frame depth (0..=40)
    pub bbv_delay_enable: bool,  // Emit exact 90kHz bbv_delay in picture headers

    /* Milestone 7 Wave 1: RDOQ + SMVD */
    pub rdoq_enable: bool,       // Rate-Distortion Optimized Quantization (SRCC-coupled)
    pub smvd_enable: bool,       // Symmetric Motion Vector Difference for B-pictures

    /* Milestone 7 Wave 3: AWP + Affine */
    pub awp_enable: bool,        // Angular Weighted Prediction
    pub affine_enable: bool,     // 4-Parameter Affine Motion Compensation

    /* Milestone 8 Wave 1: CCSAO + BGC */
    pub ccsao_enable: bool,      // Cross-Component Sample Adaptive Offset
    pub bgc_enable: bool,        // Bi-directional Gradient Correction

    /* Milestone 8 Wave 2: BIO + DMVR + OBMC */
    pub bio_enable: bool,        // Bi-directional Optical Flow
    pub dmvr_enable: bool,       // Decoder-side Motion Vector Refinement
    pub obmc_enable: bool,       // Overlapped Block Motion Compensation

    /* Milestone 8 Wave 3: ISC / SP (Ordinary String Submode) */
    pub isc_enable: bool,        // Intra String Copy (Screen Content)
    /* Milestone 9 Wave 2: ISC EVS/UBVS */
    pub isc_evs_enable: bool,    // ISC EVS/UBVS non-ordinary string submode (M9 W2)

    /* Post-v0.2 5.2.1: GOP-16 & Scenecut / Dynamic Mini-GOP */
    pub scenecut_thresh: u32,    // 0..=100 (0 = disabled, standard = 40)
    pub dynamic_gop: bool,       // Close RA-B Mini-GOP adaptively on scenecut/keyframe

    /* Post-v0.2 5.2.2: Spatial Variance AQ & Psy-RD / Psy-RDOQ */
    pub aq_mode: u8,             // 0=off, 1=VAQ, 2=Auto-VAQ, 3=Auto-VAQ+Dark
    pub aq_strength: f32,        // 0.0..=3.0 (default 1.0)
    pub psy_rd: f32,             // 0.0..=5.0 (default 0.0)
    pub psy_rdoq: f32,           // 0.0..=10.0 (default 0.0)

    /* Post-v0.2 5.2.3: 2-Pass VBR/ABR & Adaptive Chroma QP */
    pub pass: u8,                // 0=1-pass, 1=Pass 1 write stats, 2=Pass 2 global alloc
    pub stats_path: Option<String>, // 2-pass stats file path
    pub qcomp: f32,              // Ratecurve compression [0.0..=1.0] (default 0.60)
    pub chroma_qp_adapt: bool,   // Saturation-adaptive per-frame chroma QP delta

    /* Post-v0.2 5.3.1: Lossless Row-MT & Frame-MT */
    pub row_mt: bool,            // LCU-row wavefront parallelism inside single patch
    pub frame_threads: bool,     // Lossless frame-level parallelism (RA-B FPP + AI waves)

    /* Post-v0.2 5.3.2: Async I/O Prefetch & Writer Threads */
    pub async_io: bool,          // Async input prefetch + output writer threads (0 when flush_per_frame)

    /* Milestone 9 Wave 1: EMVR + Weighted Quantization Matrix */
    pub emvr_enable: bool,               // Extended MVR (requires HMVP + AMVR)
    pub weight_quant_enable: bool,       // Weighted Quantization Matrix (Sec 9.2.7)
    pub weight_quant_data_index: u8,     // 0=default/SQH, 1=parametric, 2=PicHdr custom
    pub weight_quant_model: u8,          // 0..=2 (Sec 9.2.7.2)
    pub weight_quant_param_index: u8,    // 0=default, 1=delta1, 2=delta2
    pub load_seq_weight_quant_data: bool,// Emit custom WQM in SQH when data_index==0
}

impl Default for Avs3Cfg {
    fn default() -> Self {
        Self {
            width: 256,
            height: 128,
            bit_depth: 8,
            sample_precision: 8,
            profile_id: 0,
            level_id: 0,
            fps: 30,
            frame_rate_code: 5,
            num_frames: 0,
            qp: 32,
            cb_qp_delta: 0,
            cr_qp_delta: 0,
            intra_period: 1,
            gop_size: 1,
            low_delay: true,
            max_dpb_size: 16,
            lcu_size: 128,
            patch_cols: 1,
            patch_rows: 1,
            cross_patch_lf: false,
            dbf_enable: true,
            dbf_type: 1,
            alpha_c_offset: 0,
            beta_offset: 0,
            num_hmvp_cand: 0,
            cudqp_enable: false,
            cu_qp_group_size_log2: 6,
            tscpm_enable: false,
            ist_enable: false,
            sbt_enable: false,
            esao_enable: false,
            alf_enable: false,
            ealf_enable: false,
            emit_md5: false,
            verbose: false,
            preset: Preset::Medium,
            tune: Tune::Default,
            threads: 0,
            simd_enable: true,
            bitrate_kbps: 0,
            vbv_maxrate_kbps: 0,
            vbv_bufsize_kbits: 0,
            intra_refresh: false,
            repeat_headers: false,
            flush_per_frame: false,
            amvr_enable: false,
            umve_enable: false,
            umve_step_set: 0,
            ibc_enable: false,
            num_intra_hmvp_cand: 0,
            crf: None,
            cutree: false,
            lookahead: 0,
            bbv_delay_enable: false,
            rdoq_enable: false,
            smvd_enable: false,
            awp_enable: false,
            affine_enable: false,
            ccsao_enable: false,
            bgc_enable: false,
            bio_enable: false,
            dmvr_enable: false,
            obmc_enable: false,
            isc_enable: false,
            isc_evs_enable: false,
            scenecut_thresh: 0,
            dynamic_gop: true,
            aq_mode: 0,
            aq_strength: 1.0,
            psy_rd: 0.0,
            psy_rdoq: 0.0,
            pass: 0,
            stats_path: None,
            qcomp: 0.60,
            chroma_qp_adapt: false,
            row_mt: false,
            frame_threads: false,
            async_io: false,
            emvr_enable: false,
            weight_quant_enable: false,
            weight_quant_data_index: 0,
            weight_quant_model: 0,
            weight_quant_param_index: 0,
            load_seq_weight_quant_data: false,
        }
    }
}

/* =========================================================================
 * Sequence Header (Table 14)
 * ========================================================================= */

#[derive(Debug, Clone)]
pub struct Avs3Sqh {
    pub profile_id: u8,
    pub level_id: u8,
    pub progressive_sequence: u8,
    pub field_coded_sequence: u8,
    pub library_stream_flag: u8,
    pub library_picture_enable_flag: u8,
    pub duplicate_sequence_header_flag: u8,

    pub horizontal_size: u16,
    pub vertical_size: u16,
    pub chroma_format: u8,      // 1 = 4:2:0
    pub sample_precision: u8,   // 1 = 8-bit, 2 = 10-bit
    pub encoding_precision: u8, // 1 = 8-bit, 2 = 10-bit
    pub aspect_ratio: u8,       // 1 = SAR 1.0
    pub frame_rate_code: u8,    // Table 48

    pub bit_rate: u32,          // In 400 bit/s units (> 0)
    pub low_delay: u8,
    pub temporal_id_enable_flag: u8,
    pub bbv_buffer_size: u32,   // In 16384-bit units (> 0)
    pub max_dpb_minus1: u8,     // 1..15

    pub rpl1_index_exist_flag: u8,
    pub rpl1_same_as_rpl0_flag: u8,
    pub num_rpl_set: [usize; 2],
    pub rpl_set: [[Rpl; AVS3_MAX_RPL_SETS]; 2],
    pub num_ref_default_active_minus1: [usize; 2],

    /* Partitioning Constraints */
    pub log2_lcu_size_minus2: u8,       // 3..5 (32/64/128)
    pub log2_min_cu_size_minus2: u8,    // 0 (4)
    pub log2_max_part_ratio_minus2: u8, // 1 (MaxPartRatio = 8)
    pub max_split_times_minus6: u8,     // 0 (MaxSplitTimes = 6)
    pub log2_min_qt_size_minus2: u8,    // 0..5 (default 1 -> MinQtSize = 8)
    pub log2_max_bt_size_minus2: u8,    // 4 or 5 (64 or 128)
    pub log2_max_eqt_size_minus3: u8,   // 0..3 (default 3 -> MaxEqtSize = 64)

    /* Base Tool Flags */
    pub weight_quant_enable_flag: u8,
    pub load_seq_weight_quant_data_flag: u8,
    pub seq_wqm_4x4: [[u8; 4]; 4],
    pub seq_wqm_8x8: [[u8; 8]; 8],
    pub st_enable_flag: u8,
    pub sao_enable_flag: u8,
    pub alf_enable_flag: u8,
    pub affine_enable_flag: u8,
    pub smvd_enable_flag: u8,
    pub ipcm_enable_flag: u8,
    pub amvr_enable_flag: u8,
    pub num_of_hmvp_cand: u8,
    pub umve_enable_flag: u8,
    pub emvr_enable_flag: u8,
    pub intra_pf_enable_flag: u8,
    pub tscpm_enable_flag: u8,
    pub dt_enable_flag: u8,
    pub log2_max_dt_size_minus4: u8,
    pub pbt_enable_flag: u8,

    /* High Profile Mandatory Implicit Flags (all = 1 for 0x30/0x32) */
    pub eipm_enable_flag: u8,
    pub mipf_enable_flag: u8,
    pub sbtmvp_enable_flag: u8,
    pub srcc_enable_flag: u8,
    pub maec_enable_flag: u8,

    /* High Profile Derived Implicit Flags */
    pub enhanced_tscpm_enable_flag: u8,
    pub intra_pf_chroma_enable_flag: u8,
    pub umve_enhancement_enable_flag: u8,
    pub affine_umve_enable_flag: u8,
    pub enhanced_st_enable_flag: u8,

    /* High Profile Optional Coded Flags */
    pub pmc_enable_flag: u8,
    pub iip_enable_flag: u8,
    pub sawp_enable_flag: u8,
    pub asr_enable_flag: u8,
    pub awp_enable_flag: u8,
    pub etmvp_mvap_enable_flag: u8,
    pub dmvr_enable_flag: u8,
    pub bio_enable_flag: u8,
    pub bgc_enable_flag: u8,
    pub inter_pf_enable_flag: u8,
    pub inter_pc_enable_flag: u8,
    pub obmc_enable_flag: u8,
    pub sbt_enable_flag: u8,
    pub ist_enable_flag: u8,
    pub esao_enable_flag: u8,
    pub ccsao_enable_flag: u8,
    pub ealf_enable_flag: u8,
    pub ibc_enable_flag: u8,
    pub isc_enable_flag: u8,
    pub num_of_intra_hmvp_cand: u8,
    pub fimc_enable_flag: u8,
    pub nn_tools_set_hook: u8,
    pub num_of_nn_filter_minus1: u8,

    /* Reorder & Patch Fields */
    pub output_reorder_delay: u8,
    pub cross_patch_loop_filter_enable_flag: u8,
    pub ref_colocated_patch_flag: u8,
    pub stable_patch_flag: u8,
    pub uniform_patch_flag: u8,
    pub patch_width_minus1: u16,
    pub patch_height_minus1: u16,

    /* Derived Convenience Fields */
    pub bit_depth: i32,
    pub sample_bit_depth: i32,
    pub max_dpb_size: usize,
    pub lcu_size: usize,
    pub lcu_size_log2: usize,
    pub min_cu_size: usize,
    pub min_qt_size: usize,
    pub max_bt_size: usize,
    pub max_eqt_size: usize,
    pub max_split_times: i32,
    pub max_part_ratio: i32,
    pub pic_width_in_luma: usize,
    pub pic_height_in_luma: usize,
    pub pic_width_in_lcu: usize,
    pub pic_height_in_lcu: usize,
    pub pic_width_in_scu: usize,
    pub pic_height_in_scu: usize,
    pub num_patch_cols: usize,
    pub num_patch_rows: usize,
    pub patch_lcu_x: [usize; AVS3_MAX_PATCHES],
    pub patch_lcu_y: [usize; AVS3_MAX_PATCHES],
    pub patch_lcu_w: [usize; AVS3_MAX_PATCHES],
    pub patch_lcu_h: [usize; AVS3_MAX_PATCHES],
}

impl Default for Avs3Sqh {
    fn default() -> Self {
        Self {
            profile_id: AVS3_PROFILE_HIGH_8,
            level_id: 0x12,
            progressive_sequence: 1,
            field_coded_sequence: 0,
            library_stream_flag: 0,
            library_picture_enable_flag: 0,
            duplicate_sequence_header_flag: 0,
            horizontal_size: 0,
            vertical_size: 0,
            chroma_format: 1,
            sample_precision: 1,
            encoding_precision: 1,
            aspect_ratio: 1,
            frame_rate_code: 5,
            bit_rate: 5000,
            low_delay: 1,
            temporal_id_enable_flag: 0,
            bbv_buffer_size: 123,
            max_dpb_minus1: 15,
            rpl1_index_exist_flag: 0,
            rpl1_same_as_rpl0_flag: 1,
            num_rpl_set: [0; 2],
            rpl_set: [[Rpl::default(); AVS3_MAX_RPL_SETS]; 2],
            num_ref_default_active_minus1: [0; 2],
            log2_lcu_size_minus2: 5,
            log2_min_cu_size_minus2: 0,
            log2_max_part_ratio_minus2: 1,
            max_split_times_minus6: 0,
            log2_min_qt_size_minus2: 1,
            log2_max_bt_size_minus2: 5,
            log2_max_eqt_size_minus3: 3,
            weight_quant_enable_flag: 0,
            load_seq_weight_quant_data_flag: 0,
            seq_wqm_4x4: [[64; 4]; 4],
            seq_wqm_8x8: [[64; 8]; 8],
            st_enable_flag: 0,
            sao_enable_flag: 0,
            alf_enable_flag: 0,
            affine_enable_flag: 0,
            smvd_enable_flag: 0,
            ipcm_enable_flag: 0,
            amvr_enable_flag: 0,
            num_of_hmvp_cand: 0,
            umve_enable_flag: 0,
            emvr_enable_flag: 0,
            intra_pf_enable_flag: 0,
            tscpm_enable_flag: 0,
            dt_enable_flag: 0,
            log2_max_dt_size_minus4: 0,
            pbt_enable_flag: 0,
            eipm_enable_flag: 1,
            mipf_enable_flag: 1,
            sbtmvp_enable_flag: 1,
            srcc_enable_flag: 1,
            maec_enable_flag: 1,
            enhanced_tscpm_enable_flag: 0,
            intra_pf_chroma_enable_flag: 0,
            umve_enhancement_enable_flag: 0,
            affine_umve_enable_flag: 0,
            enhanced_st_enable_flag: 0,
            pmc_enable_flag: 0,
            iip_enable_flag: 0,
            sawp_enable_flag: 0,
            asr_enable_flag: 0,
            awp_enable_flag: 0,
            etmvp_mvap_enable_flag: 0,
            dmvr_enable_flag: 0,
            bio_enable_flag: 0,
            bgc_enable_flag: 0,
            inter_pf_enable_flag: 0,
            inter_pc_enable_flag: 0,
            obmc_enable_flag: 0,
            sbt_enable_flag: 0,
            ist_enable_flag: 0,
            esao_enable_flag: 0,
            ccsao_enable_flag: 0,
            ealf_enable_flag: 0,
            ibc_enable_flag: 0,
            isc_enable_flag: 0,
            num_of_intra_hmvp_cand: 0,
            fimc_enable_flag: 0,
            nn_tools_set_hook: 0,
            num_of_nn_filter_minus1: 0,
            output_reorder_delay: 0,
            cross_patch_loop_filter_enable_flag: 0,
            ref_colocated_patch_flag: 0,
            stable_patch_flag: 1,
            uniform_patch_flag: 1,
            patch_width_minus1: 0,
            patch_height_minus1: 0,
            bit_depth: 8,
            sample_bit_depth: 8,
            max_dpb_size: 16,
            lcu_size: 128,
            lcu_size_log2: 7,
            min_cu_size: 4,
            min_qt_size: 8,
            max_bt_size: 128,
            max_eqt_size: 64,
            max_split_times: 6,
            max_part_ratio: 8,
            pic_width_in_luma: 0,
            pic_height_in_luma: 0,
            pic_width_in_lcu: 0,
            pic_height_in_lcu: 0,
            pic_width_in_scu: 0,
            pic_height_in_scu: 0,
            num_patch_cols: 1,
            num_patch_rows: 1,
            patch_lcu_x: [0; AVS3_MAX_PATCHES],
            patch_lcu_y: [0; AVS3_MAX_PATCHES],
            patch_lcu_w: [0; AVS3_MAX_PATCHES],
            patch_lcu_h: [0; AVS3_MAX_PATCHES],
        }
    }
}

/* =========================================================================
 * Picture Header Loop Filter & Weight Quant Parameters (Tables 29, 30, 37-39)
 * ========================================================================= */

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightQuantPicParam {
    pub pic_enable: bool,
    pub data_index: u8,  // 0 = default/SQH, 1 = parametric, 2 = PicHdr custom
    pub param_index: u8, // 0 = default, 1 = delta1, 2 = delta2
    pub model: u8,       // 0..=2 (Sec 9.2.7.2)
    pub delta1: [i16; 6],
    pub delta2: [i16; 6],
    pub custom_4x4: [[u8; 4]; 4],
    pub custom_8x8: [[u8; 8]; 8],
    pub active_4x4: [[u8; 4]; 4],
    pub active_8x8: [[u8; 8]; 8],
    pub active: bool,
}

impl Default for WeightQuantPicParam {
    fn default() -> Self {
        Self {
            pic_enable: false,
            data_index: 0,
            param_index: 0,
            model: 0,
            delta1: [0; 6],
            delta2: [0; 6],
            custom_4x4: [[64; 4]; 4],
            custom_8x8: [[64; 8]; 8],
            active_4x4: [[64; 4]; 4],
            active_8x8: [[64; 8]; 8],
            active: false,
        }
    }
}

impl WeightQuantPicParam {
    /// Normative WQM lookup with Sec 9.2.7.3 upsampling and Sec 9.2.7.4 zero-out (>= 32).
    #[inline]
    pub fn wqm_entry(&self, w: usize, h: usize, y: usize, x: usize) -> u16 {
        if x >= 32 || y >= 32 {
            return 0;
        }
        if !self.active {
            return 64;
        }
        if w == 4 && h == 4 {
            u16::from(self.active_4x4[y][x])
        } else {
            let shift = avs3_log2(w.max(h)).saturating_sub(3);
            u16::from(self.active_8x8[y >> shift][x >> shift])
        }
    }
}

#[derive(Debug, Clone)]
pub struct EsaoPicParam {
    pub pic_enable: [bool; 3],
    pub lcu_ctrl: [bool; 3],
    pub set_num: [u8; 3],               // 1 or 2
    pub luma_param_minus1: [u8; 2],     // 0..=15 -> param in 1..=16
    pub luma_type: [u8; 2],             // 0 | 1
    pub chroma_param_idx: [[u8; 2]; 2], // [comp-1][set] in 0..=95
    pub chroma_band_mode: [[bool; 2]; 2],
    pub chroma_start_band: [[u16; 2]; 2],
    pub chroma_band_num: [[u16; 2]; 2],
    pub coeff: [[[i8; 272]; 2]; 3],     // [comp][set][idx] in -15..=15
    pub lcu_enable: [Vec<u8>; 3],       // [comp][lcu_idx]
    pub lcu_set_idx: [Vec<u8>; 3],      // [comp][lcu_idx]
}

impl Default for EsaoPicParam {
    fn default() -> Self {
        Self {
            pic_enable: [false; 3],
            lcu_ctrl: [false; 3],
            set_num: [1; 3],
            luma_param_minus1: [0; 2],
            luma_type: [0; 2],
            chroma_param_idx: [[0; 2]; 2],
            chroma_band_mode: [[false; 2]; 2],
            chroma_start_band: [[0; 2]; 2],
            chroma_band_num: [[0; 2]; 2],
            coeff: [[[0i8; 272]; 2]; 3],
            lcu_enable: [Vec::new(), Vec::new(), Vec::new()],
            lcu_set_idx: [Vec::new(), Vec::new(), Vec::new()],
        }
    }
}

#[derive(Debug, Clone)]
pub struct CcsaoPicParam {
    pub pic_enable: [bool; 2],            // [0] Cb, [1] Cr
    pub lcu_ctrl: [bool; 2],              // [0] Cb, [1] Cr
    pub set_num: [u8; 2],                 // 1..=4
    pub mode: [[u8; 4]; 2],               // 0 = Band (Mode 0), 1 = Edge (Mode 1)
    pub cand_idx: [[u8; 4]; 2],           // Band mode: 0..=8 (Table 125)
    pub luma_band_minus1: [[u8; 4]; 2],   // Band mode: 0..=15 -> 1..=16
    pub chroma_band_minus1: [[u8; 4]; 2], // Band mode: 0..=1  -> 1..=2
    pub edge_type: [[u8; 4]; 2],          // Edge mode: 0..=3 (Table 126)
    pub edge_band_idx: [[u8; 4]; 2],      // Edge mode: 0..=3
    pub edge_thr_idx: [[u8; 4]; 2],       // Edge mode: 0..=7 -> thr = (idx+1)*2
    pub offset: [[[i8; 32]; 4]; 2],       // [comp-1][set][class] in -15..=15
    pub lcu_enable: [Vec<u8>; 2],         // [comp-1][lcu_idx]
    pub lcu_set_idx: [Vec<u8>; 2],        // [comp-1][lcu_idx]
}

impl CcsaoPicParam {
    /// Normative PictureCcsaoClassNum derivation (T/AI 109.2-2021 Sec 7.2.10).
    #[inline]
    pub fn class_num(&self, cidx: usize, set_idx: usize) -> usize {
        if (self.mode[cidx][set_idx] & 1) != 0 {
            let bidx = self.edge_band_idx[cidx][set_idx].min(3);
            let band_num = if bidx <= 1 { bidx + 1 } else { bidx - 1 };
            (band_num as usize) * 16
        } else {
            let luma_bands = (self.luma_band_minus1[cidx][set_idx].min(15) as usize) + 1;
            let chroma_bands = (self.chroma_band_minus1[cidx][set_idx].min(1) as usize) + 1;
            luma_bands * chroma_bands
        }
    }
}

impl Default for CcsaoPicParam {
    fn default() -> Self {
        Self {
            pic_enable: [false; 2],
            lcu_ctrl: [false; 2],
            set_num: [1; 2],
            mode: [[0; 4]; 2],
            cand_idx: [[0; 4]; 2],
            luma_band_minus1: [[0; 4]; 2],
            chroma_band_minus1: [[0; 4]; 2],
            edge_type: [[0; 4]; 2],
            edge_band_idx: [[0; 4]; 2],
            edge_thr_idx: [[0; 4]; 2],
            offset: [[[0i8; 32]; 4]; 2],
            lcu_enable: [Vec::new(), Vec::new()],
            lcu_set_idx: [Vec::new(), Vec::new()],
        }
    }
}

#[derive(Debug, Clone)]
pub struct AlfPicParam {
    pub pic_enable: [bool; 3],
    pub is_ealf: bool,
    pub luma_filter_num: usize,         // 1..=16 (ALF) or 1..=64 (EALF)
    pub region_order_index: u8,         // 0..=3 (EALF only)
    pub region_distance: [u8; 64],
    pub luma_coeff: [[i16; 15]; 64],
    pub luma_shift_minus6: [i8; 64],    // -1..=1 (EALF only)
    pub chroma_coeff: [[i16; 15]; 2],   // [0] Cb, [1] Cr
    pub chroma_shift_minus6: [i8; 2],   // -1..=1 (EALF only)
    pub lcu_enable: [Vec<u8>; 3],       // [comp][lcu_idx]
}

impl Default for AlfPicParam {
    fn default() -> Self {
        Self {
            pic_enable: [false; 3],
            is_ealf: false,
            luma_filter_num: 1,
            region_order_index: 0,
            region_distance: [0; 64],
            luma_coeff: [[0i16; 15]; 64],
            luma_shift_minus6: [0; 64],
            chroma_coeff: [[0i16; 15]; 2],
            chroma_shift_minus6: [0; 2],
            lcu_enable: [Vec::new(), Vec::new(), Vec::new()],
        }
    }
}

/* =========================================================================
 * Picture Header (Tables 29 & 30)
 * ========================================================================= */

#[derive(Debug, Clone, Default)]
pub struct Avs3PicHdr {
    pub pic_type: PicType,
    pub random_access_decodable_flag: u8,
    pub bbv_delay: u32,
    pub time_code_flag: u8,
    pub time_code: u32,
    pub decode_order_index: u8,
    pub temporal_id: u8,
    pub picture_output_delay: u32,
    pub bbv_check_times: u32,

    pub progressive_frame: u8,
    pub picture_structure: u8,
    pub top_field_first: u8,
    pub repeat_first_field: u8,
    pub top_field_picture_flag: u8,

    /* RPL Selection */
    pub ref_pic_list_set_flag: [u8; 2],
    pub ref_pic_list_set_index: [usize; 2],
    pub rpl: [Rpl; 2],

    pub num_ref_active_override_flag: u8,
    pub num_ref_active_minus1: [usize; 2],

    /* Quantization */
    pub fixed_picture_qp_flag: u8,
    pub picture_qp: u8,
    pub cu_delta_qp_flag: u8,
    pub cu_qp_group_size_log2_minus3: u8,

    /* Deblocking Filter */
    pub deblocking_filter_disable_flag: u8,
    pub deblocking_filter_type: u8,
    pub deblocking_filter_parameter_flag: u8,
    pub alpha_c_offset: i8,
    pub beta_offset: i8,
    pub picture_dbr_v_enable_flag: u8,
    pub picture_alt_dbr_v_enable_flag: u8,
    pub picture_dbr_h_enable_flag: u8,
    pub picture_alt_dbr_h_enable_flag: u8,

    /* Chroma QP Delta */
    pub chroma_quant_param_disable_flag: u8,
    pub chroma_quant_param_delta_cb: i8,
    pub chroma_quant_param_delta_cr: i8,

    /* Optional High Profile Picture-Level Flags */
    pub picture_weight_quant_enable_flag: u8,
    pub wq: WeightQuantPicParam,
    pub esao: EsaoPicParam,
    pub ccsao: CcsaoPicParam,
    pub picture_alf_enable_flag: [u8; 3],
    pub alf: AlfPicParam,
    pub affine_subblock_size_flag: u8,
    pub picture_pmc_param_index: u8,
    pub picture_awp_refine_index: u8,
    pub picture_umve_step_set_index: u8,
    pub picture_obmc_blending_set_index: u8,
    pub picture_inter_pc_skip_flag: u8,
    pub picture_ibc_enable_flag: u8,
    pub picture_isc_os_enable_flag: u8,
    pub picture_isc_evs_ubvs_enable_flag: u8,
    pub picture_fimc_enable_flag: u8,
    pub picture_ts_enable_flag: u8,

    /* Derived fields */
    pub doi: i32,
    pub poi: i32,
    pub num_ref_active: [usize; 2],
    pub cu_qp_group_area: usize,
}

/* =========================================================================
 * Patch Header (Table 33)
 * ========================================================================= */

#[derive(Debug, Clone, Default)]
pub struct Avs3PatchHdr {
    pub patch_idx: u8,
    pub lcu_x: usize,
    pub lcu_y: usize,
    pub lcu_w: usize,
    pub lcu_h: usize,
    pub fixed_patch_qp_flag: u8,
    pub patch_qp: u8,
    pub patch_sao_enable_flag: [u8; 3],
}

/* =========================================================================
 * Compact Per-4x4 SCU Hot Metadata (16 B, 4 SCUs / 64B cache line)
 * ========================================================================= */

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScuHot {
    pub mv: [Mv; 2],      // 8 B (offset 0..8)
    pub ref_idx: [i8; 2], // 2 B (offset 8..10)
    pub patch_id: u16,    // 2 B (offset 10..12)
    /// Bit 0 (0x01): coded_flag (0 | 1)
    /// Bits 1..=3 (0x0E): pred_mode (PredMode as u8, 0..=5)
    /// Bit 4 (0x10): cbf_y (0 | 1)
    /// Bit 5 (0x20): bgc_flag (0 | 1)
    /// Bit 6 (0x40): bgc_idx (0 | 1)
    /// Bit 7 (0x80): isc_cbvp_ok (0 | 1)
    pub flags: u8,        // 1 B (offset 12)
    pub intra_mode: u8,   // 1 B (offset 13)
    pub qp: u8,           // 1 B (offset 14)
    /// Bits 0..=2 (0x07): w_code (0 = unset; 1..=6 => w = 2 << code in 4..=128)
    /// Bits 3..=5 (0x38): h_code (0 = unset; 1..=6 => h = 2 << code in 4..=128)
    /// Bits 6..=7 (0xC0): affine_flag (0 = none, 1 = 4-param, 2 = 6-param)
    pub size_aff: u8,     // 1 B (offset 15)
}

const _: () = {
    assert!(core::mem::size_of::<ScuHot>() == 16);
    assert!(core::mem::align_of::<ScuHot>() == 16);
};

impl Default for ScuHot {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl ScuHot {
    pub const FLAG_CODED: u8 = 0x01;
    pub const PRED_MODE_SHIFT: u8 = 1;
    pub const PRED_MODE_MASK: u8 = 0x0E;
    pub const FLAG_CBF_Y: u8 = 0x10;
    pub const FLAG_BGC: u8 = 0x20;
    pub const FLAG_BGC_IDX: u8 = 0x40;
    pub const FLAG_ISC_CBVP_OK: u8 = 0x80;

    pub const EMPTY: Self = Self {
        mv: [Mv::ZERO; 2],
        ref_idx: [-1, -1],
        patch_id: 0,
        flags: 0,
        intra_mode: 0,
        qp: 0,
        size_aff: 0,
    };

    pub const UNCODED_PATCH: Self = Self {
        patch_id: u16::MAX,
        ..Self::EMPTY
    };

    #[inline]
    pub fn encode_size_code(dim: usize) -> u8 {
        if dim < 4 {
            0
        } else {
            (avs3_log2(dim) as u8).saturating_sub(1).min(6)
        }
    }

    #[inline]
    pub fn decode_size_code(code: u8) -> usize {
        if code == 0 {
            0
        } else {
            2usize << code
        }
    }

    #[inline]
    pub fn pack_flags(
        coded: bool,
        pred_mode: u8,
        cbf_y: u8,
        bgc_flag: u8,
        bgc_idx: u8,
        isc_cbvp_ok: u8,
    ) -> u8 {
        u8::from(coded)
            | ((pred_mode & 0x07) << Self::PRED_MODE_SHIFT)
            | (if cbf_y != 0 { Self::FLAG_CBF_Y } else { 0 })
            | (if bgc_flag != 0 { Self::FLAG_BGC } else { 0 })
            | (if bgc_idx != 0 { Self::FLAG_BGC_IDX } else { 0 })
            | (if isc_cbvp_ok != 0 {
                Self::FLAG_ISC_CBVP_OK
            } else {
                0
            })
    }

    #[inline]
    pub fn pack_size_aff(w: usize, h: usize, aff: u8) -> u8 {
        Self::encode_size_code(w) | (Self::encode_size_code(h) << 3) | ((aff & 0x03) << 6)
    }

    #[inline]
    pub fn is_coded(self) -> bool {
        (self.flags & Self::FLAG_CODED) != 0
    }

    #[inline]
    pub fn coded_flag(self) -> u8 {
        self.flags & Self::FLAG_CODED
    }

    #[inline]
    pub fn is_avail(self, patch_id: u16) -> bool {
        self.is_coded() && self.patch_id == patch_id
    }

    #[inline]
    pub fn pred_mode(self) -> u8 {
        (self.flags & Self::PRED_MODE_MASK) >> Self::PRED_MODE_SHIFT
    }

    #[inline]
    pub fn cbf_y(self) -> u8 {
        u8::from((self.flags & Self::FLAG_CBF_Y) != 0)
    }

    #[inline]
    pub fn bgc_flag(self) -> u8 {
        u8::from((self.flags & Self::FLAG_BGC) != 0)
    }

    #[inline]
    pub fn bgc_idx(self) -> u8 {
        u8::from((self.flags & Self::FLAG_BGC_IDX) != 0)
    }

    #[inline]
    pub fn isc_cbvp_ok(self) -> u8 {
        u8::from((self.flags & Self::FLAG_ISC_CBVP_OK) != 0)
    }

    #[inline]
    pub fn cu_w(self) -> usize {
        Self::decode_size_code(self.size_aff & 0x07)
    }

    #[inline]
    pub fn cu_h(self) -> usize {
        Self::decode_size_code((self.size_aff >> 3) & 0x07)
    }

    #[inline]
    pub fn affine_flag(self) -> u8 {
        (self.size_aff >> 6) & 0x03
    }

    #[inline]
    pub fn set_coded(&mut self, v: bool) {
        if v {
            self.flags |= Self::FLAG_CODED;
        } else {
            self.flags &= !Self::FLAG_CODED;
        }
    }

    #[inline]
    pub fn set_pred_mode(&mut self, pm: u8) {
        self.flags = (self.flags & !Self::PRED_MODE_MASK) | ((pm & 0x07) << Self::PRED_MODE_SHIFT);
    }

    #[inline]
    pub fn set_cbf_y(&mut self, v: u8) {
        if v != 0 {
            self.flags |= Self::FLAG_CBF_Y;
        } else {
            self.flags &= !Self::FLAG_CBF_Y;
        }
    }

    #[inline]
    pub fn set_bgc(&mut self, flag: u8, idx: u8) {
        self.flags &= !(Self::FLAG_BGC | Self::FLAG_BGC_IDX);
        if flag != 0 {
            self.flags |= Self::FLAG_BGC;
        }
        if idx != 0 {
            self.flags |= Self::FLAG_BGC_IDX;
        }
    }

    #[inline]
    pub fn set_isc_cbvp_ok(&mut self, v: u8) {
        if v != 0 {
            self.flags |= Self::FLAG_ISC_CBVP_OK;
        } else {
            self.flags &= !Self::FLAG_ISC_CBVP_OK;
        }
    }

    #[inline]
    pub fn set_cu_size(&mut self, w: usize, h: usize) {
        self.size_aff = (self.size_aff & 0xC0)
            | Self::encode_size_code(w)
            | (Self::encode_size_code(h) << 3);
    }

    #[inline]
    pub fn set_size_aff(&mut self, w: usize, h: usize, aff: u8) {
        self.size_aff = Self::pack_size_aff(w, h, aff);
    }

    #[inline]
    pub fn set_affine_flag(&mut self, aff: u8) {
        self.size_aff = (self.size_aff & 0x3F) | ((aff & 0x03) << 6);
    }
}

/* =========================================================================
 * Picture Frame Buffer + Per-4x4 Coding Metadata (100% Safe Rust)
 * ========================================================================= */

#[derive(Debug, Clone)]
pub struct Avs3Pic {
    /* Dimensions */
    pub width: usize,      // Display width (horizontal_size)
    pub height: usize,     // Display height (vertical_size)
    pub coded_w: usize,    // PicWidthInLuma = align_up(width, 8)
    pub coded_h: usize,    // PicHeightInLuma = align_up(height, 8)
    pub stride_y: usize,   // Stride of y_buf in Pel elements
    pub stride_c: usize,   // Stride of u_buf/v_buf in Pel elements
    pub pad_h_y: usize,    // Allocated coded height of Y (excl. margin)
    pub pad_h_c: usize,    // Allocated coded height of U/V (excl. margin)
    pub margin_y: usize,   // Border padding margin around Y
    pub margin_c: usize,   // Border padding margin around U/V
    pub bit_depth: i32,    // 8 or 10

    /* Pixel Planes (top-left (0,0) is at y_origin / c_origin inside *_buf) */
    pub y_buf: AlignedVec<Pel>,
    pub y_buf_u8: AlignedVec<u8>, // 8-bit shadow luma plane for AVX2 vpsadbw SAD (empty if >8b)
    pub y_u8_valid: bool,
    pub hpel_y: [AlignedVec<Pel>; 3], // Lazy Hpel luma planes: 0=H(2,0), 1=V(0,2), 2=HV(2,2)
    pub hpel_u8: [AlignedVec<u8>; 3], // Lazy 8-bit shadow Hpel planes (empty if >8b)
    pub hpel_margin: usize,           // Valid Hpel border margin (<= margin_y - 4, mult of 8)
    pub hpel_valid: bool,
    pub u_buf: AlignedVec<Pel>,
    pub v_buf: AlignedVec<Pel>,
    pub y_origin: usize,
    pub c_origin: usize,

    /* Picture Order & DPB Status */
    pub doi: i32,
    pub doi_mod: i32,
    pub poi: i32,
    pub temporal_id: u8,
    pub pic_type: PicType,
    pub qp: i32,
    pub cu_delta_qp_flag: u8,
    pub is_referenced: bool,
    pub is_output: bool,
    pub in_use: bool,

    /* Reference POIs used when this picture was coded (for colocated SbTMVP/TMVP) */
    pub ref_poi: [[i32; AVS3_MAX_REFS]; 2],
    pub num_ref_active: [usize; 2],

    /* Per-4x4 SCU Maps — Hot/Cold SoA Split (non-empty when alloc_maps = true) */
    pub scu_w: usize,
    pub scu_h: usize,
    /// Hot per-4x4 SCU metadata (16 B/SCU, 4 SCUs per 64B cache line).
    pub scu_hot: Vec<ScuHot>,
    /// Warm per-4x4 unique CU id (4 B/SCU, used primarily by frame-end DBF).
    pub scu_cu_id: Vec<u32>,
    /// Cold per-4x4 IBC/ISC block vector (4 B/SCU, lazy-allocated on first IBC/ISC CU).
    pub scu_bv: Vec<Mv>,
    /// Cold per-4x4 Affine owning CU top-left `(cu_x, cu_y)` (4 B/SCU, lazy-allocated on first Affine CU).
    pub scu_affine_pos: Vec<(u16, u16)>,
}

impl Avs3Pic {
    pub fn new(
        width: usize,
        height: usize,
        lcu_size: usize,
        bit_depth: i32,
        alloc_maps: bool,
    ) -> Self {
        let lcu = if lcu_size < 32 { 128 } else { lcu_size };
        let coded_w = align_up(width, AVS3_MINI_SIZE);
        let coded_h = align_up(height, AVS3_MINI_SIZE);
        let pad_w_y = align_up(coded_w, lcu);
        let pad_h_y = align_up(coded_h, lcu);
        let pad_w_c = pad_w_y >> 1;
        let pad_h_c = pad_h_y >> 1;
        let margin_y = AVS3_PIC_MARGIN;
        let margin_c = AVS3_PIC_MARGIN >> 1;
        let stride_y = align_up(pad_w_y + 2 * margin_y, 64);
        let stride_c = align_up(pad_w_c + 2 * margin_c, 32);

        let y_elems = stride_y * (pad_h_y + 2 * margin_y);
        let c_elems = stride_c * (pad_h_c + 2 * margin_c);
        let y_origin = margin_y * stride_y + margin_y;
        let c_origin = margin_c * stride_c + margin_c;

        let (scu_w, scu_h, n_scu) = if alloc_maps {
            let sw = coded_w / AVS3_MIN_CU_SIZE;
            let sh = coded_h / AVS3_MIN_CU_SIZE;
            (sw, sh, sw * sh)
        } else {
            (0, 0, 0)
        };

        Self {
            width,
            height,
            coded_w,
            coded_h,
            stride_y,
            stride_c,
            pad_h_y,
            pad_h_c,
            margin_y,
            margin_c,
            bit_depth,
            y_buf: AlignedVec::zeroed(y_elems),
            y_buf_u8: if bit_depth == 8 {
                AlignedVec::zeroed(y_elems)
            } else {
                AlignedVec::new()
            },
            y_u8_valid: false,
            hpel_y: [AlignedVec::new(), AlignedVec::new(), AlignedVec::new()],
            hpel_u8: [AlignedVec::new(), AlignedVec::new(), AlignedVec::new()],
            hpel_margin: margin_y.saturating_sub(4) & !7,
            hpel_valid: false,
            u_buf: AlignedVec::zeroed(c_elems),
            v_buf: AlignedVec::zeroed(c_elems),
            y_origin,
            c_origin,
            doi: 0,
            doi_mod: 0,
            poi: 0,
            temporal_id: 0,
            pic_type: PicType::I,
            qp: 0,
            cu_delta_qp_flag: 0,
            is_referenced: false,
            is_output: false,
            in_use: false,
            ref_poi: [[0; AVS3_MAX_REFS]; 2],
            num_ref_active: [0; 2],
            scu_w,
            scu_h,
            scu_hot: vec![ScuHot::EMPTY; n_scu],
            scu_cu_id: vec![0; n_scu],
            scu_bv: Vec::new(),
            scu_affine_pos: Vec::new(),
        }
    }

    pub fn clear_maps(&mut self) {
        if self.scu_hot.is_empty() {
            return;
        }
        self.scu_hot.fill(ScuHot::EMPTY);
        self.scu_cu_id.fill(0);
        if !self.scu_bv.is_empty() {
            self.scu_bv.fill(Mv::ZERO);
        }
        if !self.scu_affine_pos.is_empty() {
            self.scu_affine_pos.fill((0, 0));
        }
        self.y_u8_valid = false;
        self.hpel_valid = false;
    }

    pub fn clear_maps_uncoded(&mut self) {
        if self.scu_hot.is_empty() {
            return;
        }
        self.scu_hot.fill(ScuHot::UNCODED_PATCH);
        self.scu_cu_id.fill(0);
        if !self.scu_bv.is_empty() {
            self.scu_bv.fill(Mv::ZERO);
        }
        if !self.scu_affine_pos.is_empty() {
            self.scu_affine_pos.fill((0, 0));
        }
        self.y_u8_valid = false;
        self.hpel_valid = false;
    }

    pub fn reset_patch_ids(&mut self, patch_id: u16) {
        for h in &mut self.scu_hot {
            h.patch_id = patch_id;
        }
    }

    #[inline]
    pub fn has_maps(&self) -> bool {
        !self.scu_hot.is_empty()
    }

    #[inline]
    pub fn ensure_scu_bv(&mut self) -> &mut [Mv] {
        let n = self.scu_hot.len();
        if self.scu_bv.len() != n {
            self.scu_bv.resize(n, Mv::ZERO);
        }
        &mut self.scu_bv
    }

    #[inline]
    pub fn ensure_scu_affine_pos(&mut self) -> &mut [(u16, u16)] {
        let n = self.scu_hot.len();
        if self.scu_affine_pos.len() != n {
            self.scu_affine_pos.resize(n, (0, 0));
        }
        &mut self.scu_affine_pos
    }

    #[inline]
    pub fn scu_bv_at(&self, idx: usize) -> Mv {
        self.scu_bv.get(idx).copied().unwrap_or(Mv::ZERO)
    }

    #[inline]
    pub fn scu_affine_pos_size(&self, idx: usize) -> (u16, u16, u8, u8) {
        let (x, y) = self.scu_affine_pos.get(idx).copied().unwrap_or((0, 0));
        let h = self.scu_hot[idx];
        (x, y, h.cu_w() as u8, h.cu_h() as u8)
    }

    pub fn sync_y_u8(&mut self) {
        if self.bit_depth == 8 {
            if self.y_buf_u8.len() != self.y_buf.len() {
                self.y_buf_u8.resize(self.y_buf.len(), 0);
            }
            crate::simd::pack_u16_to_u8(&self.y_buf, &mut self.y_buf_u8);
            self.y_u8_valid = true;
        } else {
            self.y_u8_valid = false;
        }
    }

    #[inline]
    pub fn has_y_u8(&self) -> bool {
        self.bit_depth == 8 && self.y_u8_valid && self.y_buf_u8.len() == self.y_buf.len()
    }

    #[inline]
    pub fn has_hpel(&self) -> bool {
        self.hpel_valid && self.hpel_y[0].len() == self.y_buf.len()
    }

    #[inline]
    pub fn has_hpel_u8(&self) -> bool {
        self.bit_depth == 8 && self.hpel_valid && self.hpel_u8[0].len() == self.y_buf.len()
    }

    #[inline]
    pub fn scu_idx(&self, x_luma: usize, y_luma: usize) -> usize {
        (y_luma >> 2) * self.scu_w + (x_luma >> 2)
    }

    #[inline]
    pub fn y_offset(&self, x: isize, y: isize) -> usize {
        ((y + self.margin_y as isize) as usize) * self.stride_y
            + ((x + self.margin_y as isize) as usize)
    }

    #[inline]
    pub fn c_offset(&self, x: isize, y: isize) -> usize {
        ((y + self.margin_c as isize) as usize) * self.stride_c
            + ((x + self.margin_c as isize) as usize)
    }

    #[inline]
    pub fn y_pixel(&self, x: isize, y: isize) -> Pel {
        self.y_buf[self.y_offset(x, y)]
    }

    #[inline]
    pub fn u_pixel(&self, x: isize, y: isize) -> Pel {
        self.u_buf[self.c_offset(x, y)]
    }

    #[inline]
    pub fn v_pixel(&self, x: isize, y: isize) -> Pel {
        self.v_buf[self.c_offset(x, y)]
    }

    #[inline]
    pub fn y_row(&self, y: isize) -> &[Pel] {
        let start = self.y_offset(0, y);
        &self.y_buf[start..]
    }

    #[inline]
    pub fn y_row_mut(&mut self, y: isize) -> &mut [Pel] {
        let start = self.y_offset(0, y);
        &mut self.y_buf[start..]
    }

    #[inline]
    pub fn u_row(&self, y: isize) -> &[Pel] {
        let start = self.c_offset(0, y);
        &self.u_buf[start..]
    }

    #[inline]
    pub fn u_row_mut(&mut self, y: isize) -> &mut [Pel] {
        let start = self.c_offset(0, y);
        &mut self.u_buf[start..]
    }

    #[inline]
    pub fn v_row(&self, y: isize) -> &[Pel] {
        let start = self.c_offset(0, y);
        &self.v_buf[start..]
    }

    #[inline]
    pub fn v_row_mut(&mut self, y: isize) -> &mut [Pel] {
        let start = self.c_offset(0, y);
        &mut self.v_buf[start..]
    }

    #[inline]
    pub fn plane_buf(&self, comp: usize) -> (&[Pel], usize, usize) {
        match comp {
            COMP_Y => (&self.y_buf, self.y_origin, self.stride_y),
            COMP_U => (&self.u_buf, self.c_origin, self.stride_c),
            _ => (&self.v_buf, self.c_origin, self.stride_c),
        }
    }

    #[inline]
    pub fn plane_buf_mut(&mut self, comp: usize) -> (&mut [Pel], usize, usize) {
        match comp {
            COMP_Y => (&mut self.y_buf, self.y_origin, self.stride_y),
            COMP_U => (&mut self.u_buf, self.c_origin, self.stride_c),
            _ => (&mut self.v_buf, self.c_origin, self.stride_c),
        }
    }
}

/* =========================================================================
 * Intra String Copy (ISC) Ordinary String Part (Table 40, Sec 7.1.11 / 9.7.3)
 * ========================================================================= */

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IscPart {
    pub match_type: u8,         // 1 = matched string, 0 = 4-pixel unmatched/mixed part
    pub len: u16,               // StrLen: 4..=1024 (match_type == 1) or 4 (match_type == 0)
    pub pixel_match: [u8; 4],   // isc_pixel_match_type[i][0..4] (0 | 1) when match_type == 0
    pub sv_above: bool,         // isc_sv_above_flag (SV = (0, -1))
    pub sv_recent: bool,        // isc_sv_recent_flag
    pub sv_recent_idx: u8,      // isc_sv_recent_index (0..NumOfIntraHmvpCand-1)
    pub sv: Mv,                 // Integer-pel string vector (sv_x, sv_y)
    pub unmatched_y: [Pel; 4],  // isc_unmatched_pixel_y[i][0..4]
    pub unmatched_cb: [Pel; 4], // isc_unmatched_pixel_cb[i][0..4] (even x,y when LumaChroma)
    pub unmatched_cr: [Pel; 4], // isc_unmatched_pixel_cr[i][0..4] (even x,y when LumaChroma)
}

/* =========================================================================
 * ISC EVS/UBVS Submode Structures (Tables 41 & 42, Sec 7.2.11 / 9.5.6.5 / 9.7.3.3)
 * ========================================================================= */

/// Single string entry in an EVS/UBVS coding unit (Table 41 & Table 42).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IscEvsString {
    /// `0` = UBVS (`sv = (0, -1)`), `1` = EVS (equal-value string), `2` = UPS (unmatched pixels).
    pub str_type: u8,
    /// `StrLen[i]` (`>= 1`).
    pub len: u16,
    /// Logical PV table index (`0..=15`) when `str_type == 1`.
    pub pv_addr: u8,
    /// `true` iff this EVS string introduces a new PV slot (`PvNum` allocated here).
    pub is_new_pv: bool,
    /// `PvType[i]`: `0` = none/existing PV, `1` = Y-only new PV, `2` = UV-only reactivation, `3` = Y+UV new PV.
    pub pv_type: u8,
    /// Trailing `isc_fopixel_y` (`str_type == 1 && (pv_type == 1 || pv_type == 3)`).
    pub fopixel_y: Pel,
    /// Trailing `isc_fopixel_cb` (`str_type == 1 && (pv_type == 2 || pv_type == 3)`).
    pub fopixel_cb: Pel,
    /// Trailing `isc_fopixel_cr` (`str_type == 1 && (pv_type == 2 || pv_type == 3)`).
    pub fopixel_cr: Pel,
    /// Trailing `isc_nos_up_y` (`str_type == 2`, length `== len`).
    pub nos_up_y: Vec<Pel>,
    /// Trailing `isc_nos_up_cb` (`str_type == 2`, indexed by pixel `k` when `!up_yonly`, empty for luma-only).
    pub nos_up_cb: Vec<Pel>,
    /// Trailing `isc_nos_up_cr` (`str_type == 2`, indexed by pixel `k` when `!up_yonly`, empty for luma-only).
    pub nos_up_cr: Vec<Pel>,
}

/// Complete syntax payload for one EVS/UBVS CU (Table 41 & Table 42).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IscEvsCu {
    /// `isc_ups_present_flag` (`CTX 419`).
    pub ups_present_flag: bool,
    /// `isc_num_of_new_pv` (`0..=15`, EG0 bypass).
    pub num_new_pv: u8,
    /// `isc_num_of_reused_pv` (`0..=15`, EG0 bypass, coded iff `PrevPvBufSize > 0 && num_new_pv < 15`).
    pub num_reused_pv: u8,
    /// `isc_prev_pv_not_reused_run[0..num_reused_pv]` (EG0 bypass).
    pub reused_pv_runs: Vec<u8>,
    /// `isc_ups_max_length_minus1` (`CTX 421..=424`, coded iff `ups_present_flag`).
    pub ups_max_length_minus1: u16,
    /// `isc_evs_ups_num_minus1` sequence emitted per iteration of the `while NumCodedPixel < NumTotalPixel` loop (`CTX 420`).
    pub evs_ups_num_minus1: Vec<u16>,
    /// Ordered UBVS/EVS/UPS strings covering all `w * h` samples in `TravScan` order.
    pub strings: Vec<IscEvsString>,
}

/// Per-LCU-row state for ISC EVS/UBVS (Sec 9.5.6.5.3–5, reset at every LCU row start per patch).
#[derive(Debug, Clone)]
pub struct IscEvsRowState {
    pub prev_pp_info_list: [[i32; 2]; 28],
    pub prev_pv_buf_size: usize,
    pub evs_dpb: [[Pel; 28]; 3],
    pub prev_fop_yonly: [u8; 28],
    /// `0..27` = sleeping slot in `evs_dpb`; `28` = resident in `LcuRowBuf`.
    pub prev_evs_dpb_index: [i8; 28],
    pub prev_evs_dpb_reactivated_yonly: [u8; 28],
    pub prev_comp_luma_freq_occur_pos: [u8; 28],
}

impl Default for IscEvsRowState {
    fn default() -> Self {
        Self {
            prev_pp_info_list: [[-1; 2]; 28],
            prev_pv_buf_size: 0,
            evs_dpb: [[0; 28]; 3],
            prev_fop_yonly: [0; 28],
            prev_evs_dpb_index: [28; 28],
            prev_evs_dpb_reactivated_yonly: [0; 28],
            prev_comp_luma_freq_occur_pos: [0; 28],
        }
    }
}

impl IscEvsRowState {
    /// Reset all EVS/UBVS row-history state at the start of an LCU row inside a patch.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/* =========================================================================
 * Coding Unit Information
 * ========================================================================= */

#[derive(Debug, Clone, Copy)]
pub struct CuInfo {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub depth: i32,
    pub qt_depth: i32,
    pub tree_comp: TreeComp,
    pub cons_pred: ConsPred,
    pub pred_mode: PredMode,

    /* Intra Parameters */
    pub luma_mode: u8,   // 0..65 (EIPM)
    pub chroma_mode: u8, // 0..8 (Table 92)
    pub mpm: [u8; 2],

    /* Inter Parameters */
    pub inter_dir: InterDir,
    pub ref_idx: [i8; 2],
    pub mv: [Mv; 2],
    pub mvd: [Mv; 2],
    pub mvp: [Mv; 2],
    pub skip_idx: u8,
    pub sbtmvp_flag: u8,
    pub sub_mv: [[Mv; 2]; 4],
    pub sub_ref_idx: [[i8; 2]; 4],
    pub amvr_idx: u8,      // 0..=4
    pub extend_mvr_flag: u8, // EMVR flag (0 | 1, Sec 9.5.7.6.4)
    pub umve_flag: u8,     // 0 | 1
    pub umve_mv_idx: u8,   // 0 | 1
    pub umve_step_idx: u8, // 0..=4 (step_set=0) or 0..=7 (step_set=1)
    pub umve_dir_idx: u8,  // 0..=3
    pub smvd_flag: bool,   // Symmetric MVD flag (B-pic only)
    pub bgc_flag: u8,      // Bi-directional Gradient Correction flag (0 | 1)
    pub bgc_idx: u8,       // Bi-directional Gradient Correction index (0 | 1)

    /* AWP Parameters */
    pub awp_flag: bool,
    pub awp_index: u8,
    pub awp_cand_idx: [u8; 2],

    /* Affine Parameters (4-parameter, 1/16-pel CPMVs) */
    pub affine_flag: bool,
    pub affine_amvr_idx: u8,
    pub affine_cand_idx: u8,
    pub affine_cpmv: [[[i32; 2]; 2]; 2], // [list][cp0/cp1][x/y]
    pub affine_mvd: [[[i32; 2]; 2]; 2],  // [list][cp0/cp1][x/y]

    /* IBC Parameters */
    pub bv: Mv,            // 1/4-pel units (integer-pel multiples)
    pub bvd: Mv,           // Coded BV diff shifted by (AbvrIndex + 2)
    pub bvp: Mv,           // Rounded BV predictor in 1/4-pel units
    pub cbvp_idx: u8,      // 0..=6
    pub abvr_idx: u8,      // 0 = 1-pel (AbvrIndex=0), 1 = 4-pel (AbvrIndex=2)

    /* ISC (Ordinary String & EVS/UBVS) Parameters — pool slice range keeps CuInfo Copy */
    pub isc_subtype_flag: u8, // 0 = OS (Table 40), 1 = EVS/UBVS (Tables 41 & 42)
    pub isc_parts_start: u32,
    pub isc_parts_len: u16,

    /* Residual / Transform / QP */
    pub ctp_zero_flag: u8,
    pub cbf: [u8; NUM_COMP],
    pub ist_tu_flag: u8,
    pub sbt_info: u8,
    pub qp_y: i32,
    pub qp_cb: i32,
    pub qp_cr: i32,
    pub qp_delta: i32,
}

impl Default for CuInfo {
    fn default() -> Self {
        Self {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
            depth: 0,
            qt_depth: 0,
            tree_comp: TreeComp::LumaChroma,
            cons_pred: ConsPred::None,
            pred_mode: PredMode::Intra,
            luma_mode: INTRA_DC,
            chroma_mode: CHROMA_DM,
            mpm: [0, 2],
            inter_dir: InterDir::L0,
            ref_idx: [-1, -1],
            mv: [Mv::ZERO; 2],
            mvd: [Mv::ZERO; 2],
            mvp: [Mv::ZERO; 2],
            skip_idx: 0,
            sbtmvp_flag: 0,
            sub_mv: [[Mv::ZERO; 2]; 4],
            sub_ref_idx: [[-1, -1]; 4],
            amvr_idx: 0,
            extend_mvr_flag: 0,
            umve_flag: 0,
            umve_mv_idx: 0,
            umve_step_idx: 0,
            umve_dir_idx: 0,
            smvd_flag: false,
            bgc_flag: 0,
            bgc_idx: 0,
            awp_flag: false,
            awp_index: 0,
            awp_cand_idx: [0, 0],
            affine_flag: false,
            affine_amvr_idx: 0,
            affine_cand_idx: 0,
            affine_cpmv: [[[0; 2]; 2]; 2],
            affine_mvd: [[[0; 2]; 2]; 2],
            bv: Mv::ZERO,
            bvd: Mv::ZERO,
            bvp: Mv::ZERO,
            cbvp_idx: 0,
            abvr_idx: 0,
            isc_subtype_flag: 0,
            isc_parts_start: 0,
            isc_parts_len: 0,
            ctp_zero_flag: 0,
            cbf: [0; NUM_COMP],
            ist_tu_flag: 0,
            sbt_info: 0,
            qp_y: 32,
            qp_cb: 32,
            qp_cr: 32,
            qp_delta: 0,
        }
    }
}

/* =========================================================================
 * Decoded Picture Buffer (Section 9.2.4 / 9.2.5)
 * ========================================================================= */

#[derive(Debug, Clone)]
pub struct Dpb {
    pub slots: Vec<Option<Avs3Pic>>,
    pub max_dpb_size: usize,
    pub num_pics: usize,
    pub doi_prev: i32,
    pub doi_cycle_cnt: i32,
    /// Slot indices (0..AVS3_MAX_DPB_SIZE) or None for L0/L1 reference lists.
    pub ref_list: [[Option<usize>; AVS3_MAX_REFS]; 2],
    pub num_ref_list: [usize; 2],
    pub num_ref_active: [usize; 2],
}

impl Dpb {
    pub fn new(max_dpb_size: usize) -> Self {
        let cap = max_dpb_size.clamp(2, AVS3_MAX_DPB_SIZE);
        Self {
            slots: vec![None; AVS3_MAX_DPB_SIZE],
            max_dpb_size: cap,
            num_pics: 0,
            doi_prev: 0,
            doi_cycle_cnt: 0,
            ref_list: [[None; AVS3_MAX_REFS]; 2],
            num_ref_list: [0; 2],
            num_ref_active: [0; 2],
        }
    }

    #[inline]
    pub fn ref_pic(&self, list: usize, idx: usize) -> Option<&Avs3Pic> {
        let slot = self.ref_list[list][idx]?;
        self.slots[slot].as_ref()
    }
}

/* =========================================================================
 * Top-Level Encoder Packet Statistics
 * ========================================================================= */

#[derive(Debug, Clone, Copy, Default)]
pub struct EncStat {
    pub has_pkt: bool,
    pub pkt_bytes: usize,
    pub pic_type: PicType,
    pub doi: i32,
    pub poi: i32,
    pub qp: i32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_avs3_log2_leading_zeros() {
        let ref_log2 = |x: usize| -> usize {
            let mut n = 0usize;
            while (1usize << (n + 1)) <= x {
                n += 1;
            }
            n
        };
        assert_eq!(avs3_log2(0), 0);
        assert_eq!(avs3_log2(1), 0);
        for x in 0..=4096usize {
            assert_eq!(avs3_log2(x), ref_log2(x), "mismatch at x={x}");
        }
        for shift in 1..usize::BITS {
            let p = 1usize << shift;
            assert_eq!(avs3_log2(p - 1), (shift - 1) as usize);
            assert_eq!(avs3_log2(p), shift as usize);
            if shift + 1 < usize::BITS {
                assert_eq!(avs3_log2(p + 1), shift as usize);
            }
        }
        assert_eq!(avs3_log2(usize::MAX), (usize::BITS - 1) as usize);
    }

    #[test]
    fn test_avs3_pic_aligned_64b() {
        use crate::simd::SIMD_ALIGN;
        for &bit_depth in &[8, 10] {
            for &lcu_size in &[32usize, 64, 128] {
                for &(w, h) in &[(136usize, 136usize), (160, 128), (192, 144), (256, 128)] {
                    let pic = Avs3Pic::new(w, h, lcu_size, bit_depth, false);
                    assert_eq!(pic.stride_y % 64, 0);
                    assert_eq!(pic.stride_c % 32, 0);
                    assert_eq!(pic.y_buf.as_ptr() as usize % SIMD_ALIGN, 0);
                    assert_eq!(pic.u_buf.as_ptr() as usize % SIMD_ALIGN, 0);
                    assert_eq!(pic.v_buf.as_ptr() as usize % SIMD_ALIGN, 0);
                    assert_eq!(pic.y_buf_u8.as_ptr() as usize % SIMD_ALIGN, 0);
                    for y in 0..pic.height as isize {
                        assert_eq!(pic.y_row(y).as_ptr() as usize % SIMD_ALIGN, 0);
                        if bit_depth == 8 {
                            let off = pic.y_offset(0, y);
                            assert_eq!(pic.y_buf_u8[off..].as_ptr() as usize % SIMD_ALIGN, 0);
                        }
                    }
                    for cy in 0..(pic.height / 2) as isize {
                        assert_eq!(pic.u_row(cy).as_ptr() as usize % SIMD_ALIGN, 0);
                        assert_eq!(pic.v_row(cy).as_ptr() as usize % SIMD_ALIGN, 0);
                    }
                }
            }
        }
    }

    #[test]
    fn test_sync_y_u8_pack_exact() {
        let mut pic = Avs3Pic::new(136, 136, 64, 8, false);
        for (i, p) in pic.y_buf.iter_mut().enumerate() {
            *p = ((i * 73 + 17) & 0x03FF) as Pel;
        }
        pic.sync_y_u8();
        assert!(pic.has_y_u8());
        for (i, (&src, &dst)) in pic.y_buf.iter().zip(pic.y_buf_u8.iter()).enumerate() {
            assert_eq!(dst, src as u8, "mismatch at {i}");
        }
    }

    #[test]
    fn test_scu_hot_layout_and_bitfields() {
        assert_eq!(core::mem::size_of::<ScuHot>(), 16);
        assert_eq!(core::mem::align_of::<ScuHot>(), 16);
        assert_eq!(ScuHot::default(), ScuHot::EMPTY);
        assert_eq!(ScuHot::UNCODED_PATCH.patch_id, u16::MAX);
        assert!(!ScuHot::UNCODED_PATCH.is_coded());

        let dims = [0usize, 4, 8, 16, 32, 64, 128];
        for (expected_code, &d) in dims.iter().enumerate() {
            assert_eq!(ScuHot::encode_size_code(d), expected_code as u8);
            assert_eq!(ScuHot::decode_size_code(expected_code as u8), d);
        }

        // Verify independent read/write of every bitfield without crosstalk
        let mut h = ScuHot::EMPTY;
        for &coded in &[false, true] {
            for pm in 0u8..=5 {
                for &cbf in &[0u8, 1] {
                    for &bgc in &[0u8, 1] {
                        for &bgc_i in &[0u8, 1] {
                            for &isc in &[0u8, 1] {
                                h.flags = ScuHot::pack_flags(coded, pm, cbf, bgc, bgc_i, isc);
                                assert_eq!(h.is_coded(), coded);
                                assert_eq!(h.coded_flag(), u8::from(coded));
                                assert_eq!(h.is_avail(0), coded);
                                assert!(!h.is_avail(1));
                                assert_eq!(h.pred_mode(), pm);
                                assert_eq!(h.cbf_y(), cbf);
                                assert_eq!(h.bgc_flag(), bgc);
                                assert_eq!(h.bgc_idx(), bgc_i);
                                assert_eq!(h.isc_cbvp_ok(), isc);
                            }
                        }
                    }
                }
            }
        }

        let mut s = ScuHot::EMPTY;
        s.set_coded(true);
        s.set_pred_mode(PredMode::Isc as u8);
        s.set_cbf_y(1);
        s.set_bgc(1, 0);
        s.set_isc_cbvp_ok(1);
        assert_eq!(s.is_coded(), true);
        assert_eq!(s.pred_mode(), PredMode::Isc as u8);
        assert_eq!(s.cbf_y(), 1);
        assert_eq!(s.bgc_flag(), 1);
        assert_eq!(s.bgc_idx(), 0);
        assert_eq!(s.isc_cbvp_ok(), 1);

        s.set_bgc(0, 1);
        assert_eq!(s.pred_mode(), PredMode::Isc as u8);
        assert_eq!(s.cbf_y(), 1);
        assert_eq!(s.bgc_flag(), 0);
        assert_eq!(s.bgc_idx(), 1);
        assert_eq!(s.isc_cbvp_ok(), 1);

        s.set_coded(false);
        assert!(!s.is_coded());
        assert_eq!(s.pred_mode(), PredMode::Isc as u8);
        s.set_cbf_y(0);
        s.set_isc_cbvp_ok(0);
        assert_eq!(s.cbf_y(), 0);
        assert_eq!(s.isc_cbvp_ok(), 0);
        assert_eq!(s.bgc_idx(), 1);

        for &w in &dims {
            for &ht in &dims {
                for aff in 0u8..=2 {
                    s.set_size_aff(w, ht, aff);
                    assert_eq!(s.cu_w(), w);
                    assert_eq!(s.cu_h(), ht);
                    assert_eq!(s.affine_flag(), aff);
                    s.set_affine_flag(2 - aff);
                    assert_eq!(s.cu_w(), w);
                    assert_eq!(s.cu_h(), ht);
                    assert_eq!(s.affine_flag(), 2 - aff);
                    s.set_cu_size(ht, w);
                    assert_eq!(s.cu_w(), ht);
                    assert_eq!(s.cu_h(), w);
                    assert_eq!(s.affine_flag(), 2 - aff);
                }
            }
        }
    }

    #[test]
    fn test_avs3_pic_lazy_cold_scu_maps() {
        let mut pic = Avs3Pic::new(64, 64, 64, 8, true);
        let n_scu = pic.scu_w * pic.scu_h;
        assert!(pic.has_maps());
        assert_eq!(pic.scu_hot.len(), n_scu);
        assert_eq!(pic.scu_cu_id.len(), n_scu);
        assert!(pic.scu_bv.is_empty());
        assert!(pic.scu_affine_pos.is_empty());
        assert_eq!(pic.scu_bv_at(0), Mv::ZERO);
        assert_eq!(pic.scu_affine_pos_size(0), (0, 0, 0, 0));

        pic.scu_hot[3].set_coded(true);
        pic.scu_hot[3].set_size_aff(32, 16, 1);
        pic.scu_cu_id[3] = 42;
        assert_eq!(pic.scu_affine_pos_size(3), (0, 0, 32, 16));

        pic.ensure_scu_bv()[3] = Mv::new(8, -4);
        assert_eq!(pic.scu_bv.len(), n_scu);
        assert_eq!(pic.scu_bv_at(3), Mv::new(8, -4));

        pic.ensure_scu_affine_pos()[3] = (16, 24);
        assert_eq!(pic.scu_affine_pos.len(), n_scu);
        assert_eq!(pic.scu_affine_pos_size(3), (16, 24, 32, 16));

        pic.reset_patch_ids(5);
        assert!(pic.scu_hot.iter().all(|h| h.patch_id == 5));
        assert!(pic.scu_hot[3].is_avail(5));
        assert!(!pic.scu_hot[3].is_avail(4));

        pic.y_u8_valid = true;
        pic.hpel_valid = true;
        pic.clear_maps();
        assert!(!pic.y_u8_valid && !pic.hpel_valid);
        assert_eq!(pic.scu_hot[3], ScuHot::EMPTY);
        assert_eq!(pic.scu_cu_id[3], 0);
        assert_eq!(pic.scu_bv_at(3), Mv::ZERO);
        assert_eq!(pic.scu_affine_pos_size(3), (0, 0, 0, 0));

        pic.scu_hot[3].set_coded(true);
        pic.scu_cu_id[3] = 7;
        pic.scu_bv[3] = Mv::new(4, 4);
        pic.scu_affine_pos[3] = (8, 8);
        pic.y_u8_valid = true;
        pic.hpel_valid = true;
        pic.clear_maps_uncoded();
        assert!(!pic.y_u8_valid && !pic.hpel_valid);
        assert_eq!(pic.scu_hot[3], ScuHot::UNCODED_PATCH);
        assert_eq!(pic.scu_cu_id[3], 0);
        assert_eq!(pic.scu_bv_at(3), Mv::ZERO);
        assert_eq!(pic.scu_affine_pos_size(3), (0, 0, 0, 0));
    }
}
