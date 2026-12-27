//! Multi-hypothesis Adaptive Entropy Coding (MAEC) dual-window probability model
//! and logarithmic-domain binary arithmetic encoder (T/AI 109.2-2021 Sections 8.3.2 & 8.3.3).

use crate::bitstream::Bitstream;
use crate::types::PicType;

/* =========================================================================
 * Table 60: Normative Context Model Indices (T/AI 109.2-2021 Section 8.3.3.2)
 * Total: 440 context models (0..439)
 * ========================================================================= */

pub const NUM_CTX: usize = 440;

/* LCU-level */
pub const CTX_LCU_QP_DELTA: usize = 0; // 4:   0..3
pub const CTX_SAO_MERGE: usize = 4; // 3:   4..6
pub const CTX_SAO_MODE: usize = 7; // 1:   7
pub const CTX_SAO_OFFSET: usize = 8; // 1:   8
pub const CTX_ALF_LCU_ENABLE: usize = 9; // 1:   9

/* Coding Tree (Table 34) */
pub const CTX_QT_SPLIT: usize = 10; // 4:   10..13
pub const CTX_BET_SPLIT: usize = 14; // 9:   14..22
pub const CTX_BET_TYPE: usize = 23; // 3:   23..25
pub const CTX_BET_DIR: usize = 26; // 5:   26..30
pub const CTX_ROOT_CU_CONS: usize = 31; // 1:   31

/* Intra Chroma & Chroma CBF */
pub const CTX_INTRA_CHROMA_MODE: usize = 32; // 3:   32..34
pub const CTX_CHROMA_EIPM: usize = 35; // 1:   35
pub const CTX_CHROMA_PMC: usize = 36; // 1:   36
pub const CTX_CHROMA_PMC_PARAM: usize = 37; // 1:   37
pub const CTX_CTP_U: usize = 38; // 1:   38
pub const CTX_CTP_V: usize = 39; // 1:   39
pub const CTX_CHROMA_ST: usize = 40; // 1:   40
pub const CTX_TS_CU: usize = 41; // 1:   41

/* Inter CU Mode / Motion */
pub const CTX_SKIP_FLAG: usize = 42; // 4:   42..45
pub const CTX_ADV_PRED: usize = 46; // 1:   46
pub const CTX_AFFINE_FLAG: usize = 47; // 1:   47
pub const CTX_AFFINE_UMVE: usize = 48; // 1:   48
pub const CTX_DIRECT_FLAG: usize = 49; // 2:   49..50
pub const CTX_INTER_PF_FLAG: usize = 51; // 1:   51
pub const CTX_INTER_PF_IDX: usize = 52; // 1:   52
pub const CTX_INTER_PC_FLAG: usize = 53; // 1:   53
pub const CTX_INTER_PC_IDX: usize = 54; // 2:   54..55
pub const CTX_INTRA_CU_FLAG: usize = 56; // 6:   56..61
pub const CTX_SAWP_FLAG: usize = 62; // 1:   62
pub const CTX_DT_SPLIT: usize = 63; // 1:   63
pub const CTX_DT_DIR: usize = 64; // 1:   64
pub const CTX_DT_HQT: usize = 65; // 1:   65
pub const CTX_DT_VQT: usize = 66; // 1:   66
pub const CTX_DT_HADT: usize = 67; // 1:   67
pub const CTX_DT_VADT: usize = 68; // 1:   68
pub const CTX_UMVE_MV: usize = 69; // 1:   69
pub const CTX_UMVE_STEP: usize = 70; // 1:   70
pub const CTX_UMVE_DIR: usize = 71; // 2:   71..72
pub const CTX_AFFINE_CAND: usize = 73; // 4:   73..76
pub const CTX_ETMVP_FLAG: usize = 77; // 1:   77
pub const CTX_ETMVP_CAND: usize = 78; // 4:   78..81
pub const CTX_AWP_FLAG: usize = 82; // 1:   82
pub const CTX_AWP_MVR_FLAG: usize = 83; // 1:   83
pub const CTX_AWP_MVR_STEP: usize = 84; // 1:   84
pub const CTX_AWP_MVR_DIR: usize = 85; // 2:   85..86
pub const CTX_AWP_CAND0: usize = 87; // 1:   87
pub const CTX_AWP_CAND1: usize = 88; // 2:   88..89
pub const CTX_AFFINE_UMVE_STEP: usize = 90; // 1:   90
pub const CTX_AFFINE_UMVE_DIR: usize = 91; // 2:   91..92
pub const CTX_CU_SUBTYPE: usize = 93; // 11:  93..103
pub const CTX_ISC_IBC_FLAG: usize = 104; // 1:   104
pub const CTX_IBC_FLAG: usize = 105; // 3:   105..107
pub const CTX_CBVP_IDX: usize = 108; // 6:   108..113
pub const CTX_ABVR_IDX: usize = 114; // 1:   114
pub const CTX_EXTEND_MVR: usize = 115; // 1:   115
pub const CTX_AFFINE_AMVR: usize = 116; // 2:   116..117
pub const CTX_AMVR_IDX: usize = 118; // 4:   118..121
pub const CTX_INTER_DIR: usize = 122; // 3:   122..124
pub const CTX_SMVD_FLAG: usize = 125; // 1:   125
pub const CTX_REF_IDX: usize = 126; // 3:   126..128
pub const CTX_MVD_X: usize = 129; // 3:   129..131
pub const CTX_MVD_Y: usize = 132; // 3:   132..134
pub const CTX_BV_X: usize = 135; // 7:   135..141
pub const CTX_BV_Y: usize = 142; // 8:   142..149
pub const CTX_BGC_FLAG: usize = 150; // 1:   150
pub const CTX_BGC_IDX: usize = 151; // 1:   151

/* Intra Luma Mode, CBF, CUDQP, SBT */
pub const CTX_INTRA_LUMA_MODE: usize = 152; // 7:   152..158
pub const CTX_LUMA_EIPM: usize = 159; // 1:   159
pub const CTX_INTRA_PF: usize = 160; // 1:   160
pub const CTX_IIP_FLAG: usize = 161; // 1:   161
pub const CTX_CTP_ZERO: usize = 162; // 2:   162..163
pub const CTX_PBT_CU: usize = 164; // 1:   164
pub const CTX_CTP_Y: usize = 165; // 1:   165
pub const CTX_CU_QP_DELTA_ABS: usize = 166; // 4:   166..169
pub const CTX_ENHANCED_TS: usize = 170; // 1:   170
pub const CTX_SBT_CU: usize = 171; // 2:   171..172
pub const CTX_SBT_QUAD: usize = 173; // 1:   173
pub const CTX_SBT_DIR: usize = 174; // 3:   174..176

/* SRCC Transform Block Coefficients (Table 36) */
pub const CTX_SCAN_REGION_X: usize = 177; // 28:  177..204
pub const CTX_SCAN_REGION_Y: usize = 205; // 28:  205..232
pub const CTX_SIG_FLAG: usize = 233; // 60:  233..292
pub const CTX_COEFF_GTX: usize = 293; // 22:  293..314

/* Non-SRCC & Optional Tools */
pub const CTX_COEFF_RUN: usize = 315; // 24:  315..338
pub const CTX_COEFF_LEVEL: usize = 339; // 24:  339..362
pub const CTX_COEFF_LAST: usize = 363; // 34:  363..396
pub const CTX_EST_TU: usize = 397; // 1:   397
pub const CTX_ESAO_LCU_ENABLE: usize = 398; // 1:   398
pub const CTX_CCSAO_LCU_ENABLE: usize = 399; // 1:   399

/* ISC / SP (Intra String Copy, Table 40 & Table 60 pp.163–164) */
pub const CTX_ISC_MATCH_TYPE: usize = 400; // 1:   400
pub const CTX_ISC_PIXEL_MATCH_TYPE: usize = 401; // 1:   401
pub const CTX_ISC_NEXT_REM: usize = 402; // 3:   402..404
pub const CTX_ISC_SV_ABOVE_FLAG: usize = 405; // 1:   405
pub const CTX_ISC_SV_RECENT_FLAG: usize = 406; // 1:   406
pub const CTX_ISC_SV_RECENT_IDX: usize = 407; // 3:   407..409
pub const CTX_ISC_SV_Y_ABS: usize = 410; // 7:   410..416
pub const CTX_ISC_SV_X_NZ: usize = 417; // 1:   417
pub const CTX_ISC_SUBTYPE_FLAG: usize = 418; // 1:   418
pub const CTX_ISC_UPS_PRESENT: usize = 419; // 1:   419
pub const CTX_ISC_EVS_UPS_NUM: usize = 420; // 1:   420
pub const CTX_ISC_UPS_MAX_LEN: usize = 421; // 4:   421..424
pub const CTX_ISC_STR_LEN_PREFIX: usize = 425; // 3:   425..427

/* =========================================================================
 * Normative MAEC Constants (Section 8.3.2.1 & 8.3.3.3.5)
 * ========================================================================= */

#[cfg(test)]
const CWR2LGS: [u16; 10] = [427, 427, 427, 197, 95, 46, 23, 12, 6, 3];

/// Precomputed `-log2(1 - 2^(-lgPmps/256)) * 256` for RDO Q8 bit estimation.
const LPS_BITS_Q8: [u16; 257] = [
    0, 2184, 1928, 1779, 1673, 1591, 1525, 1468, 1419, 1376, 1338, 1303,
    1272, 1243, 1216, 1191, 1167, 1145, 1125, 1105, 1087, 1069, 1053, 1037,
    1022, 1007, 993, 980, 967, 954, 942, 930, 919, 908, 898, 888,
    878, 868, 859, 850, 841, 832, 824, 816, 808, 800, 792, 785,
    777, 770, 763, 756, 750, 743, 737, 730, 724, 718, 712, 707,
    701, 695, 690, 684, 679, 674, 669, 663, 658, 654, 649, 644,
    639, 635, 630, 626, 621, 617, 613, 608, 604, 600, 596, 592,
    588, 584, 580, 577, 573, 569, 566, 562, 558, 555, 551, 548,
    545, 541, 538, 535, 531, 528, 525, 522, 519, 516, 513, 510,
    507, 504, 501, 498, 495, 492, 490, 487, 484, 482, 479, 476,
    474, 471, 468, 466, 463, 461, 458, 456, 454, 451, 449, 446,
    444, 442, 439, 437, 435, 433, 430, 428, 426, 424, 422, 420,
    418, 415, 413, 411, 409, 407, 405, 403, 401, 399, 397, 395,
    394, 392, 390, 388, 386, 384, 382, 381, 379, 377, 375, 373,
    372, 370, 368, 367, 365, 363, 362, 360, 358, 357, 355, 353,
    352, 350, 349, 347, 346, 344, 342, 341, 339, 338, 336, 335,
    333, 332, 331, 329, 328, 326, 325, 323, 322, 321, 319, 318,
    317, 315, 314, 313, 311, 310, 309, 307, 306, 305, 303, 302,
    301, 300, 298, 297, 296, 295, 293, 292, 291, 290, 289, 287,
    286, 285, 284, 283, 282, 281, 279, 278, 277, 276, 275, 274,
    273, 272, 271, 269, 268, 267, 266, 265, 264, 263, 262, 261,
    260, 259, 258, 257, 256,
];

/* =========================================================================
 * Compact Bit-Packed Dual-Window MAEC Context & Encoder State (4 bytes/ctx)
 * ========================================================================= */

/// Compact 4-byte bit-packed dual-window MAEC context model:
/// - bits `0..10`  (`0x0000_03FF`): `lg_pmps0` (10-bit short-window `-log2(P_MPS)*1024`, `0..=1023`)
/// - bits `10..20` (`0x000F_FC00`): `lg_pmps1` (10-bit long-window  `-log2(P_MPS)*1024`, `0..=1023`)
/// - bit  `20`     (`0x0010_0000`): `mps` (1-bit shared MPS symbol, `0 | 1`)
/// - bits `21..32` (`0xFFE0_0000`): `cycno` (LPS cycle counter, `0..=counter_thr2 <= 16`)
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct MaecCtx(u32);

impl std::fmt::Debug for MaecCtx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MaecCtx")
            .field("lg_pmps0", &self.lg_pmps0())
            .field("lg_pmps1", &self.lg_pmps1())
            .field("mps", &self.mps())
            .field("cycno", &self.cycno())
            .finish()
    }
}

impl Default for MaecCtx {
    #[inline(always)]
    fn default() -> Self {
        Self::INIT
    }
}

impl MaecCtx {
    pub const INIT: Self = Self::new(1023, 1023, 0, 0);

    #[inline(always)]
    pub const fn new(lg_pmps0: u16, lg_pmps1: u16, mps: u8, cycno: u8) -> Self {
        Self(
            ((lg_pmps0 as u32) & 0x3FF)
                | (((lg_pmps1 as u32) & 0x3FF) << 10)
                | (((mps as u32) & 1) << 20)
                | ((cycno as u32) << 21),
        )
    }

    #[inline(always)]
    pub const fn lg_pmps0(self) -> u16 {
        (self.0 & 0x3FF) as u16
    }

    #[inline(always)]
    pub const fn lg_pmps1(self) -> u16 {
        ((self.0 >> 10) & 0x3FF) as u16
    }

    #[inline(always)]
    pub const fn mps(self) -> u8 {
        ((self.0 >> 20) & 1) as u8
    }

    #[inline(always)]
    pub const fn cycno(self) -> u8 {
        (self.0 >> 21) as u8
    }

    /// Dual-window combined Q8 MPS bit-cost (`1..=255`).
    #[inline(always)]
    pub const fn lg_pmps_q8(self) -> usize {
        let s = (((self.0 & 0x3FF) + ((self.0 >> 10) & 0x3FF) + 1) >> 3) as usize;
        if s == 0 {
            1
        } else {
            s
        }
    }
}

/// Compact RDO snapshot (~1.77 KB, 33% smaller via 4-byte `MaecCtx`) for full save/restore.
#[derive(Debug, Clone, Copy)]
pub struct MaecRdoState {
    pub ctx: [MaecCtx; NUM_CTX],
    pub frac_bits_q8: u32,
    pub counter_thr1: u8,
    pub counter_thr2: u8,
}

impl Default for MaecRdoState {
    fn default() -> Self {
        Self {
            ctx: [MaecCtx::INIT; NUM_CTX],
            frac_bits_q8: 0,
            counter_thr1: 0,
            counter_thr2: 8,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct MaecUndoEntry {
    ctx_idx: u16,
    old: MaecCtx,
}

/// Linear checkpoint handle for zero-allocation incremental RDO rollback/commit.
///
/// Use [`MaecEncoder::rdo_restore`] (`&MaecUndoMark`) inside multi-candidate screening loops,
/// then close the checkpoint with [`MaecEncoder::rdo_rollback`] or [`MaecEncoder::rdo_commit`].
#[must_use = "pass MaecUndoMark to rdo_rollback or rdo_commit to close the checkpoint"]
#[derive(Debug, PartialEq, Eq)]
pub struct MaecUndoMark {
    undo_len: usize,
    frac_bits_q8: u32,
    prev_depth: u32,
}

#[derive(Debug, Clone)]
pub struct MaecEncoder {
    pub ctx: [MaecCtx; NUM_CTX],
    pub counter_thr1: u8, // 0 for I-pic, 3 for P/B-pic
    pub counter_thr2: u8, // 8 for I-pic, 16 for P/B-pic

    /* Arithmetic coder registers (used when is_rdo == false) */
    low: u32,  // 9-bit interval base [0..511]
    r_t1: u16, // 8-bit interval mantissa [0..255], R = 256 + r_t1

    /* Bit-cost estimator mode (is_rdo == true skips raw bit buffer writes) */
    pub is_rdo: bool,
    pub frac_bits_q8: u32, // Exact Q8 bit estimate (1.0 bit = 256)

    /* Incremental RDO undo trail (zero overhead when undo_depth == 0) */
    undo_log: Vec<MaecUndoEntry>,
    undo_depth: u32,

    /* Raw bit buffer (carry-propagated before Appendix A anti-emulation) */
    raw_buf: Vec<u8>,
    cur_byte: u8, // Right-aligned pending bits (bit_cnt bits)
    bit_cnt: u8,  // 0..7
}

impl MaecEncoder {
    /// Create a patch-level MAEC bitstream encoder with initial buffer capacity.
    pub fn new(pic_type: PicType, init_cap: usize) -> Self {
        let cap = init_cap.max(4096);
        let (thr1, thr2) = thresholds_for(pic_type);
        Self {
            ctx: [MaecCtx::INIT; NUM_CTX],
            counter_thr1: thr1,
            counter_thr2: thr2,
            low: 0,
            r_t1: 0xFF,
            is_rdo: false,
            frac_bits_q8: 0,
            undo_log: Vec::new(),
            undo_depth: 0,
            raw_buf: Vec::with_capacity(cap),
            cur_byte: 0,
            bit_cnt: 0,
        }
    }

    /// Create an RDO-only bit estimator (pre-allocates undo trail; no bitstream buffer).
    pub fn new_rdo(pic_type: PicType) -> Self {
        let (thr1, thr2) = thresholds_for(pic_type);
        Self {
            ctx: [MaecCtx::INIT; NUM_CTX],
            counter_thr1: thr1,
            counter_thr2: thr2,
            low: 0,
            r_t1: 0xFF,
            is_rdo: true,
            frac_bits_q8: 0,
            undo_log: Vec::with_capacity(2048),
            undo_depth: 0,
            raw_buf: Vec::new(),
            cur_byte: 0,
            bit_cnt: 0,
        }
    }

    /// Reset context models and coder state for a new patch (real encoding mode).
    pub fn reset(&mut self, pic_type: PicType) {
        let (thr1, thr2) = thresholds_for(pic_type);
        self.ctx.fill(MaecCtx::INIT);
        self.counter_thr1 = thr1;
        self.counter_thr2 = thr2;
        self.low = 0;
        self.r_t1 = 0xFF;
        self.is_rdo = false;
        self.frac_bits_q8 = 0;
        self.undo_log.clear();
        self.undo_depth = 0;
        self.raw_buf.clear();
        self.cur_byte = 0;
        self.bit_cnt = 0;
    }

    /// Reset context models for RDO estimation.
    pub fn reset_rdo(&mut self, pic_type: PicType) {
        let (thr1, thr2) = thresholds_for(pic_type);
        self.ctx.fill(MaecCtx::INIT);
        self.counter_thr1 = thr1;
        self.counter_thr2 = thr2;
        self.low = 0;
        self.r_t1 = 0xFF;
        self.is_rdo = true;
        self.frac_bits_q8 = 0;
        self.undo_log.clear();
        self.undo_depth = 0;
    }

    /// Save context models and Q8 bit count (works from real or RDO encoder).
    #[inline]
    pub fn save_rdo(&self, st: &mut MaecRdoState) {
        st.ctx = self.ctx;
        st.frac_bits_q8 = self.frac_bits_q8;
        st.counter_thr1 = self.counter_thr1;
        st.counter_thr2 = self.counter_thr2;
    }

    /// Restore context models and Q8 bit count into this encoder.
    /// Safe even if called inside an active `rdo_checkpoint` (records diffs onto undo trail).
    #[inline]
    pub fn load_rdo(&mut self, st: &MaecRdoState) {
        if self.undo_depth > 0 {
            for (i, (cur, &new_c)) in self.ctx.iter_mut().zip(st.ctx.iter()).enumerate() {
                if *cur != new_c {
                    self.undo_log.push(MaecUndoEntry {
                        ctx_idx: i as u16,
                        old: *cur,
                    });
                    *cur = new_c;
                }
            }
        } else {
            self.ctx = st.ctx;
        }
        self.frac_bits_q8 = st.frac_bits_q8;
        self.counter_thr1 = st.counter_thr1;
        self.counter_thr2 = st.counter_thr2;
    }

    /// Open a (possibly nested) incremental RDO checkpoint.
    /// Records only contexts actually modified by `encode_bin` until closed by
    /// [`Self::rdo_rollback`] or [`Self::rdo_commit`].
    #[inline]
    pub fn rdo_checkpoint(&mut self) -> MaecUndoMark {
        debug_assert!(self.is_rdo, "rdo_checkpoint is only valid on RDO MaecEncoder");
        let mark = MaecUndoMark {
            undo_len: self.undo_log.len(),
            frac_bits_q8: self.frac_bits_q8,
            prev_depth: self.undo_depth,
        };
        self.undo_depth += 1;
        mark
    }

    /// Roll back all context mutations since `mark` and restore `frac_bits_q8`,
    /// keeping `mark` active for subsequent candidate trials in a loop.
    #[inline]
    pub fn rdo_restore(&mut self, mark: &MaecUndoMark) {
        let target_len = mark.undo_len;
        let cur_len = self.undo_log.len();
        debug_assert!(cur_len >= target_len);
        for entry in self.undo_log[target_len..cur_len].iter().rev() {
            self.ctx[entry.ctx_idx as usize] = entry.old;
        }
        self.undo_log.truncate(target_len);
        self.frac_bits_q8 = mark.frac_bits_q8;
        self.undo_depth = mark.prev_depth + 1;
    }

    /// Roll back all context mutations since `mark`, restore `frac_bits_q8`, and close `mark`.
    #[inline]
    pub fn rdo_rollback(&mut self, mark: MaecUndoMark) {
        self.rdo_restore(&mark);
        self.undo_depth = mark.prev_depth;
        if self.undo_depth == 0 {
            debug_assert!(self.undo_log.is_empty());
        }
    }

    /// Keep current mutated context state and close `mark`.
    /// When `mark` is nested inside an outer checkpoint, its trail entries are retained so the
    /// outer checkpoint can still roll them back cleanly; when outermost, the trail is cleared.
    #[inline]
    pub fn rdo_commit(&mut self, mark: MaecUndoMark) {
        debug_assert!(self.undo_depth > mark.prev_depth);
        self.undo_depth = mark.prev_depth;
        if self.undo_depth == 0 {
            self.undo_log.clear();
        }
    }

    /// Current active nested checkpoint depth (`0` when not recording undo entries).
    #[inline]
    pub fn rdo_undo_depth(&self) -> u32 {
        self.undo_depth
    }

    /// Current number of recorded undo entries (for diagnostics/tests).
    #[inline]
    pub fn rdo_undo_len(&self) -> usize {
        self.undo_log.len()
    }

    /// Batch-snapshot contiguous contexts `base..base + len` onto the RDO undo trail
    /// when `undo_depth > 0` (amortizes per-bin undo push for multi-bin SRCC blocks).
    #[inline]
    pub fn push_undo_range(&mut self, base: usize, len: usize) {
        debug_assert!(base + len <= NUM_CTX);
        if self.undo_depth > 0 {
            self.undo_log.reserve(len);
            let slice = &self.ctx[base..base + len];
            for (i, &old) in slice.iter().enumerate() {
                self.undo_log.push(MaecUndoEntry {
                    ctx_idx: (base + i) as u16,
                    old,
                });
            }
        }
    }

    /// Query accumulated fractional bits in Q8 fixed-point (1.0 bit = 256).
    #[inline]
    pub fn bits_q8(&self) -> u32 {
        self.frac_bits_q8
    }

    /// Query accumulated fractional bits as f64.
    #[inline]
    pub fn bits(&self) -> f64 {
        (self.frac_bits_q8 as f64) * (1.0 / 256.0)
    }

    /// Read-only exact Q8 bit cost (`1.0 bit = 256`) of coding `bin_val` (`0` or `1`)
    /// under context `ctx_idx` without mutating MAEC state (for SRCC-coupled RDOQ).
    #[inline(always)]
    pub fn est_bin_cost_q8(&self, bin_val: u32, ctx_idx: usize) -> u32 {
        debug_assert!(ctx_idx < NUM_CTX);
        let b = u8::from(bin_val != 0);
        let ctx = self.ctx[ctx_idx];
        let lg_pmps = ctx.lg_pmps_q8();
        let mps_cost = lg_pmps as u32;
        let lps_cost = LPS_BITS_Q8[lg_pmps & 0xFF] as u32;
        if b == ctx.mps() {
            mps_cost
        } else {
            lps_cost
        }
    }

    /// Read-only exact Q8 bit cost pair `(cost0_q8, cost1_q8)` for context `ctx_idx`
    /// without mutating MAEC state (for SRCC-coupled RDOQ).
    #[inline(always)]
    pub fn est_bin_pair_cost_q8(&self, ctx_idx: usize) -> (u32, u32) {
        debug_assert!(ctx_idx < NUM_CTX);
        let ctx = self.ctx[ctx_idx];
        let lg_pmps = ctx.lg_pmps_q8();
        let mps_cost = lg_pmps as u32;
        let lps_cost = LPS_BITS_Q8[lg_pmps & 0xFF] as u32;
        if ctx.mps() == 0 {
            (mps_cost, lps_cost)
        } else {
            (lps_cost, mps_cost)
        }
    }

    /// Batch-compute read-only `(cost0_q8, cost1_q8)` pairs for contiguous contexts
    /// `base_ctx..base_ctx + out.len()` without mutating MAEC state (TU-level RDOQ cache).
    #[inline]
    pub fn fill_ctx_pair_costs_q8(&self, base_ctx: usize, out: &mut [(u32, u32)]) {
        let src = &self.ctx[base_ctx..base_ctx + out.len()];
        for (dst, &ctx) in out.iter_mut().zip(src.iter()) {
            let lg_pmps = ctx.lg_pmps_q8();
            let mps_cost = lg_pmps as u32;
            let lps_cost = LPS_BITS_Q8[lg_pmps & 0xFF] as u32;
            *dst = if ctx.mps() == 0 {
                (mps_cost, lps_cost)
            } else {
                (lps_cost, mps_cost)
            };
        }
    }

    /* =====================================================================
     * Core MAEC Primitives (Section 8.3.3.3)
     * ===================================================================== */

    /// Context-coded bin (Section 8.3.3.3.2 + 8.3.3.3.5).
    /// Hot RDO path executes branchless `maec_rdo_bin_step` inline; real arithmetic coder is cold.
    #[inline(always)]
    pub fn encode_bin(&mut self, bin_val: u32, ctx_idx: usize) {
        debug_assert!(ctx_idx < NUM_CTX);
        let b = u32::from(bin_val != 0);
        let old = self.ctx[ctx_idx];
        if self.undo_depth > 0 {
            self.undo_log.push(MaecUndoEntry {
                ctx_idx: ctx_idx as u16,
                old,
            });
        }
        if self.is_rdo {
            self.frac_bits_q8 += maec_rdo_bin_step(
                &mut self.ctx[ctx_idx],
                b,
                self.counter_thr1,
                self.counter_thr2,
            );
        } else {
            self.encode_bin_real(ctx_idx, b as u8, old);
        }
    }

    /// Specialized RDO-only context-coded bin (skips `is_rdo` check).
    #[inline(always)]
    pub fn encode_bin_rdo(&mut self, bin_val: u32, ctx_idx: usize) {
        debug_assert!(self.is_rdo);
        debug_assert!(ctx_idx < NUM_CTX);
        let b = u32::from(bin_val != 0);
        if self.undo_depth > 0 {
            let old = self.ctx[ctx_idx];
            self.undo_log.push(MaecUndoEntry {
                ctx_idx: ctx_idx as u16,
                old,
            });
        }
        self.frac_bits_q8 += maec_rdo_bin_step(
            &mut self.ctx[ctx_idx],
            b,
            self.counter_thr1,
            self.counter_thr2,
        );
    }

    #[cold]
    #[inline(never)]
    fn encode_bin_real(&mut self, ctx_idx: usize, b: u8, old: MaecCtx) {
        let pred_mps = old.mps();
        let lg_pmps = old.lg_pmps_q8() as u32;
        self.encode_prob(b, pred_mps, lg_pmps);
        self.ctx[ctx_idx] = update_ctx_val(old, b as u32, self.counter_thr1, self.counter_thr2);
    }

    /// Equal-probability bypass bin (Section 8.3.3.3.4: lgPmps = 1024 >> 2 = 256, mps = 0).
    /// Specialized algebraic simplification of `encode_prob(b, 0, 256)`: since `r_t1 <= 255 < 256`,
    /// `s_flag` is always `true`, `r_t2 == r_t1`, `r_t1` is invariant, and no LPS renorm loop runs.
    #[inline(always)]
    pub fn encode_ep(&mut self, bin_val: u32) {
        self.frac_bits_q8 += 256;
        if !self.is_rdo {
            self.encode_ep_real(bin_val);
        }
    }

    #[inline(always)]
    fn encode_ep_bit_only(&mut self, bin_val: u32) {
        self.shift_out_1();
        if bin_val != 0 {
            self.low += 256 + (self.r_t1 as u32);
            if self.low >= 512 {
                self.carry_propagate();
                self.low -= 512;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn encode_ep_real(&mut self, bin_val: u32) {
        self.encode_ep_bit_only(bin_val);
    }

    /// Write `nbits` MSB-first bypass bins.
    #[inline(always)]
    pub fn encode_ep_bins(&mut self, val: u32, nbits: u32) {
        self.frac_bits_q8 += nbits << 8;
        if !self.is_rdo {
            self.encode_ep_bins_real(val, nbits);
        }
    }

    #[cold]
    #[inline(never)]
    fn encode_ep_bins_real(&mut self, val: u32, nbits: u32) {
        for i in (0..nbits).rev() {
            self.encode_ep_bit_only((val >> i) & 1);
        }
    }

    /// Termination / LCU stuffing bin (Section 8.3.3.3.3: lgPmps = 4 >> 2 = 1, mps = 0).
    #[inline]
    pub fn encode_terminate(&mut self, bin_val: u32) {
        let b = if bin_val != 0 { 1u8 } else { 0u8 };
        self.encode_prob(b, 0, 1);
    }

    /// Flush the remaining 9 bits of `low` + normative `next_start_code()` ('1' + zero pad)
    /// into `bs` through Appendix A anti-emulation.
    /// Caller MUST have already encoded the final LCU's `aec_lcu_stuffing_bit = 1`
    /// and MUST call `hls::write_patch_end(bs)` immediately after.
    pub fn finish(&mut self, bs: &mut Bitstream) {
        if self.is_rdo {
            return;
        }

        // Flush remaining 9 bits of `low` (bit 8 down to bit 0), matching decoder's
        // initial read_bits(9) lookahead after the final stuffing bit = 1.
        for shift in (0..=8).rev() {
            self.emit_bit((self.low >> shift) & 1);
        }

        let total_bits = self.raw_buf.len() * 8 + (self.bit_cnt as usize);
        if self.bit_cnt > 0 {
            let last_byte = self.cur_byte << (8 - self.bit_cnt);
            self.raw_buf.push(last_byte);
        }

        bs.write_raw_bits(&self.raw_buf, total_bits);
        bs.write_next_start_code();
    }

    /* =====================================================================
     * Internal Arithmetic Coder & Carry Propagation
     * ===================================================================== */

    #[inline]
    fn emit_bit(&mut self, bit: u32) {
        self.cur_byte = (self.cur_byte << 1) | ((bit & 1) as u8);
        self.bit_cnt += 1;
        if self.bit_cnt == 8 {
            self.raw_buf.push(self.cur_byte);
            self.cur_byte = 0;
            self.bit_cnt = 0;
        }
    }

    #[inline]
    fn carry_propagate(&mut self) {
        if self.bit_cnt > 0 {
            let mask = (1u8 << self.bit_cnt) - 1;
            if (self.cur_byte & mask) != mask {
                self.cur_byte += 1;
                return;
            }
            self.cur_byte = 0;
        }
        let mut idx = self.raw_buf.len();
        while idx > 0 && self.raw_buf[idx - 1] == 0xFF {
            self.raw_buf[idx - 1] = 0x00;
            idx -= 1;
        }
        debug_assert!(idx > 0, "MAEC carry overflow past bit 0");
        if idx > 0 {
            self.raw_buf[idx - 1] += 1;
        }
    }

    #[inline]
    fn shift_out_1(&mut self) {
        let out_bit = (self.low >> 8) & 1;
        self.emit_bit(out_bit);
        self.low = (self.low & 0xFF) << 1;
    }

    #[inline]
    fn encode_prob(&mut self, bin_val: u8, pred_mps: u8, lg_pmps: u32) {
        debug_assert!((1..=256).contains(&lg_pmps));
        debug_assert!(bin_val <= 1);

        // Always accumulate exact Q8 bit cost (branchless CMOV, bounds-proofed LUT)
        let is_mps = bin_val == pred_mps;
        let lps_cost = LPS_BITS_Q8[(lg_pmps as usize).min(256)] as u32;
        self.frac_bits_q8 += if is_mps { lg_pmps } else { lps_cost };

        if self.is_rdo {
            return;
        }

        let r_t1 = self.r_t1 as u32;
        let (r_t2, s_flag) = if r_t1 >= lg_pmps {
            (r_t1 - lg_pmps, false)
        } else {
            (256 + r_t1 - lg_pmps, true)
        };

        if s_flag {
            self.shift_out_1();
        }

        if bin_val == pred_mps {
            self.r_t1 = r_t2 as u16;
        } else {
            self.low += 256 + r_t2;
            if self.low >= 512 {
                self.carry_propagate();
                self.low -= 512;
            }
            let mut t_rlps = if !s_flag { lg_pmps } else { r_t1 + lg_pmps };
            while t_rlps < 0x100 {
                t_rlps <<= 1;
                self.shift_out_1();
            }
            self.r_t1 = (t_rlps & 0xFF) as u16;
        }
    }
}

#[inline]
const fn thresholds_for(pic_type: PicType) -> (u8, u8) {
    match pic_type {
        PicType::I => (0, 8),
        PicType::P | PicType::B => (3, 16),
    }
}

/// Branchless normative MAEC dual-window probability update (Section 8.3.3.3.5).
/// Uses compile-time constants (`A=4, B=6, CWR2LGS[3]=197, CWR2LGS[4]=95, CWR2LGS[6]=23`)
/// and CMOV selection; preserves M1 verified fix (`p0 > 1023 || p1 > 1023` flips `mps`).
#[inline(always)]
pub fn update_ctx_val(old: MaecCtx, bin_val: u32, thr1: u8, thr2: u8) -> MaecCtx {
    let raw = old.0;
    let p0 = raw & 0x3FF;
    let p1 = (raw >> 10) & 0x3FF;
    let mps = (raw >> 20) & 1;
    let cycno = raw >> 21;

    let b = u32::from(bin_val != 0);
    let is_mps = b == mps;
    let thr1_u32 = thr1 as u32;
    let thr2_u32 = thr2 as u32;
    let short_cwr = cycno < thr1_u32;
    let long_update = cycno >= thr2_u32;

    let p0_mps = if short_cwr {
        p0 - (p0 >> 3) - (p0 >> 5)
    } else {
        p0 - (p0 >> 4) - (p0 >> 6)
    };
    let p1_mps = if long_update {
        p1 - (p1 >> 6) - (p1 >> 8)
    } else {
        p0_mps
    };

    let lgs0 = if short_cwr { 197u32 } else { 95u32 };
    let p0_lps_raw = p0 + lgs0;
    let p1_lps_raw = if long_update { p1 + 23 } else { p0_lps_raw };
    let flip = (p0_lps_raw > 1023) | (p1_lps_raw > 1023);
    let p0_lps = if p0_lps_raw > 1023 {
        2047 - p0_lps_raw
    } else {
        p0_lps_raw
    };
    let p1_lps = if p1_lps_raw > 1023 {
        2047 - p1_lps_raw
    } else {
        p1_lps_raw
    };

    let p0_new = if is_mps { p0_mps } else { p0_lps };
    let p1_new = if is_mps { p1_mps } else { p1_lps };
    let mps_new = mps ^ u32::from(!is_mps & flip);
    let cycno_new = if is_mps {
        if cycno == 0 { 1 } else { cycno }
    } else if cycno < thr2_u32 {
        cycno + 1
    } else {
        thr2_u32
    };

    MaecCtx(p0_new | (p1_new << 10) | (mps_new << 20) | (cycno_new << 21))
}

/// Branchless fused RDO bin cost + dual-window context update (single `ctx.0` unpack).
#[inline(always)]
pub fn maec_rdo_bin_step(ctx: &mut MaecCtx, bin_val: u32, thr1: u8, thr2: u8) -> u32 {
    let raw = ctx.0;
    let p0 = raw & 0x3FF;
    let p1 = (raw >> 10) & 0x3FF;
    let mps = (raw >> 20) & 1;
    let cycno = raw >> 21;

    let b = u32::from(bin_val != 0);
    let is_mps = b == mps;
    let lg_pmps = ((p0 + p1 + 1) >> 3).max(1);
    let lps_cost = LPS_BITS_Q8[(lg_pmps as usize) & 0xFF] as u32;
    let cost = if is_mps { lg_pmps } else { lps_cost };

    let thr1_u32 = thr1 as u32;
    let thr2_u32 = thr2 as u32;
    let short_cwr = cycno < thr1_u32;
    let long_update = cycno >= thr2_u32;

    let p0_mps = if short_cwr {
        p0 - (p0 >> 3) - (p0 >> 5)
    } else {
        p0 - (p0 >> 4) - (p0 >> 6)
    };
    let p1_mps = if long_update {
        p1 - (p1 >> 6) - (p1 >> 8)
    } else {
        p0_mps
    };

    let lgs0 = if short_cwr { 197u32 } else { 95u32 };
    let p0_lps_raw = p0 + lgs0;
    let p1_lps_raw = if long_update { p1 + 23 } else { p0_lps_raw };
    let flip = (p0_lps_raw > 1023) | (p1_lps_raw > 1023);
    let p0_lps = if p0_lps_raw > 1023 {
        2047 - p0_lps_raw
    } else {
        p0_lps_raw
    };
    let p1_lps = if p1_lps_raw > 1023 {
        2047 - p1_lps_raw
    } else {
        p1_lps_raw
    };

    let p0_new = if is_mps { p0_mps } else { p0_lps };
    let p1_new = if is_mps { p1_mps } else { p1_lps };
    let mps_new = mps ^ u32::from(!is_mps & flip);
    let cycno_new = if is_mps {
        if cycno == 0 { 1 } else { cycno }
    } else if cycno < thr2_u32 {
        cycno + 1
    } else {
        thr2_u32
    };

    ctx.0 = p0_new | (p1_new << 10) | (mps_new << 20) | (cycno_new << 21);
    cost
}

#[cfg(test)]
#[inline]
fn update_ctx(ctx: &mut MaecCtx, bin_val: u8, thr1: u8, thr2: u8) {
    *ctx = update_ctx_val(*ctx, bin_val as u32, thr1, thr2);
}

/* =========================================================================
 * Unit Tests (Normative Reference Decoder Round-Trip & Regression Tests)
 * ========================================================================= */

#[cfg(test)]
pub(crate) mod test_util {
    use super::*;

    /// Independent Appendix A de-emulating bit reader for normative test verification.
    pub(crate) struct RefBsReader<'a> {
        data: &'a [u8],
        byte_idx: usize,
        cur_bits: [u8; 8],
        cur_nbits: usize,
        bit_idx: usize,
        prev2: u8,
        prev1: u8,
        pub(crate) emul_removed: usize,
    }

    impl<'a> RefBsReader<'a> {
        pub(crate) fn new(data: &'a [u8]) -> Self {
            Self {
                data,
                byte_idx: 0,
                cur_bits: [0; 8],
                cur_nbits: 0,
                bit_idx: 0,
                prev2: 0xFF,
                prev1: 0xFF,
                emul_removed: 0,
            }
        }

        fn load_byte(&mut self) {
            assert!(self.byte_idx < self.data.len());
            let b = self.data[self.byte_idx];
            self.byte_idx += 1;
            if self.prev2 == 0x00 && self.prev1 == 0x00 && b == 0x02 {
                self.cur_nbits = 6;
                for i in 0..6 {
                    self.cur_bits[i] = (b >> (7 - i)) & 1;
                }
                self.emul_removed += 1;
            } else {
                self.cur_nbits = 8;
                for i in 0..8 {
                    self.cur_bits[i] = (b >> (7 - i)) & 1;
                }
            }
            self.prev2 = self.prev1;
            self.prev1 = b;
            self.bit_idx = 0;
        }

        pub(crate) fn read_bits(&mut self, n: u32) -> u32 {
            let mut v = 0u32;
            for _ in 0..n {
                if self.bit_idx >= self.cur_nbits {
                    self.load_byte();
                }
                v = (v << 1) | (self.cur_bits[self.bit_idx] as u32);
                self.bit_idx += 1;
            }
            v
        }

        pub(crate) fn check_patch_end(&mut self) -> bool {
            if self.bit_idx >= self.cur_nbits {
                if self.byte_idx + 5 != self.data.len() {
                    return false;
                }
                if self.data[self.byte_idx] != 0x80 {
                    return false;
                }
                self.byte_idx += 1;
            } else {
                if self.cur_bits[self.bit_idx] != 1 {
                    return false;
                }
                for i in (self.bit_idx + 1)..self.cur_nbits {
                    if self.cur_bits[i] != 0 {
                        return false;
                    }
                }
                if self.byte_idx + 4 != self.data.len() {
                    return false;
                }
            }
            self.data[self.byte_idx..self.byte_idx + 4] == [0x00, 0x00, 0x01, 0x8F]
        }
    }

    /// Independent normative MAEC decoder (T/AI 109.2-2021 Section 8.3.2.2 & 8.3.3.3).
    pub(crate) struct RefMaecDecoder<'a> {
        pub(crate) reader: RefBsReader<'a>,
        bound_s: i32,
        r_s1: i32,
        r_t1: i32,
        b_flag: i32,
        value_s: i32,
        value_t: i32,
        value_d: i32,
        ctx: [MaecCtx; NUM_CTX],
        thr1: u8,
        thr2: u8,
    }

    impl<'a> RefMaecDecoder<'a> {
        pub(crate) fn new(data: &'a [u8], pic_type: PicType, bound_s: i32) -> Self {
            let mut reader = RefBsReader::new(data);
            let value_t = reader.read_bits(9) as i32;
            let (thr1, thr2) = thresholds_for(pic_type);
            Self {
                reader,
                bound_s,
                r_s1: 0,
                r_t1: 0xFF,
                b_flag: 0,
                value_s: 0,
                value_t,
                value_d: 1,
                ctx: [MaecCtx::INIT; NUM_CTX],
                thr1,
                thr2,
            }
        }

        fn decode_raw(&mut self, pred_mps: u8, lg_pmps: i32) -> u8 {
            if self.value_d != 0 || (self.b_flag == 1 && self.r_s1 == self.bound_s) {
                self.r_s1 = 0;
                self.value_s = 0;
                while self.value_t < 0x100 && self.value_s < self.bound_s {
                    self.value_s += 1;
                    self.value_t = (self.value_t << 1) | (self.reader.read_bits(1) as i32);
                }
                self.b_flag = if self.value_t < 0x100 { 1 } else { 0 };
                self.value_t &= 0xFF;
            }

            let (r_s2, r_t2, s_flag) = if self.r_t1 >= lg_pmps {
                (self.r_s1, self.r_t1 - lg_pmps, false)
            } else {
                (self.r_s1 + 1, 256 + self.r_t1 - lg_pmps, true)
            };

            if (r_s2 > self.value_s || (r_s2 == self.value_s && self.value_t >= r_t2))
                && self.b_flag == 0
            {
                let bin_val = pred_mps ^ 1;
                let mut t_rlps = if !s_flag {
                    lg_pmps
                } else {
                    self.r_t1 + lg_pmps
                };
                if r_s2 == self.value_s {
                    self.value_t -= r_t2;
                } else {
                    self.value_t =
                        256 + ((self.value_t << 1) | (self.reader.read_bits(1) as i32)) - r_t2;
                }
                while t_rlps < 0x100 {
                    t_rlps <<= 1;
                    self.value_t = (self.value_t << 1) | (self.reader.read_bits(1) as i32);
                }
                self.r_t1 = t_rlps & 0xFF;
                self.value_d = 1;
                bin_val
            } else {
                self.r_s1 = r_s2;
                self.r_t1 = r_t2;
                self.value_d = 0;
                pred_mps
            }
        }

        pub(crate) fn decode_bin(&mut self, ctx_idx: usize) -> u8 {
            let c = self.ctx[ctx_idx];
            let lg_pmps = c.lg_pmps_q8() as i32;
            let b = self.decode_raw(c.mps(), lg_pmps);
            update_ctx(&mut self.ctx[ctx_idx], b, self.thr1, self.thr2);
            b
        }

        pub(crate) fn decode_ep(&mut self) -> u8 {
            self.decode_raw(0, 256)
        }

        pub(crate) fn decode_term(&mut self) -> u8 {
            self.decode_raw(0, 1)
        }

        pub(crate) fn decode_eg0_ep(&mut self) -> u32 {
            let mut m = 0u32;
            while self.decode_ep() == 0 {
                m += 1;
            }
            let mut rem = 0u32;
            for _ in 0..m {
                rem = (rem << 1) | (self.decode_ep() as u32);
            }
            (1u32 << m) + rem - 1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::RefMaecDecoder;
    use super::*;
    use crate::hls::write_patch_end;

    fn xorshift32(state: &mut u32) -> u32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *state = x;
        x
    }

    #[test]
    fn test_maec_roundtrip_carry_and_anti_emulation() {
        let mut rng = 0x1234_5678u32;
        let mut ae = MaecEncoder::new(PicType::I, 4096);
        let mut total_emul = 0usize;

        for tc in 0..205 {
            let pt = if tc % 2 == 0 { PicType::I } else { PicType::B };
            let bound_s = if tc % 3 == 0 { 10 } else { 254 };
            let mut bs = Bitstream::with_capacity(4096);
            bs.set_emul_prevent(true);
            ae.reset(pt);

            let mut ops: Vec<(u8, usize, u8)> = Vec::new();
            match tc {
                0 => {}
                1 => ops.extend((0..1200).map(|_| (1, 0, 0))),
                2 => {
                    ops.extend((0..1200).map(|_| (1, 0, 1)));
                    ops[600].2 = 0;
                }
                3 => ops.extend((0..1500).map(|_| (0, 0, 0))),
                4 => ops.extend((0..1500).map(|_| (0, 0, 1))),
                _ => {
                    let n = (xorshift32(&mut rng) % 800 + 1) as usize;
                    for _ in 0..n {
                        let r = xorshift32(&mut rng) % 100;
                        if r < 70 {
                            let c = (xorshift32(&mut rng) as usize) % NUM_CTX;
                            let v = (xorshift32(&mut rng) & 1) as u8;
                            ops.push((0, c, v));
                        } else if r < 95 {
                            ops.push((1, 0, (xorshift32(&mut rng) & 1) as u8));
                        } else {
                            ops.push((2, 0, 0));
                        }
                    }
                }
            }

            for &(kind, ctx_idx, val) in &ops {
                match kind {
                    0 => ae.encode_bin(val as u32, ctx_idx),
                    1 => ae.encode_ep(val as u32),
                    _ => ae.encode_terminate(val as u32),
                }
            }
            ae.encode_terminate(1);
            ae.finish(&mut bs);
            write_patch_end(&mut bs);

            let data = bs.as_slice();
            // Verify no accidental start code 00 00 00 / 00 00 01 before final 4 bytes
            if data.len() > 6 {
                for i in 0..(data.len() - 6) {
                    assert!(
                        !(data[i] == 0x00
                            && data[i + 1] == 0x00
                            && (data[i + 2] == 0x00 || data[i + 2] == 0x01)),
                        "start code emulation at {i} in tc {tc}"
                    );
                }
            }

            let mut dec = RefMaecDecoder::new(data, pt, bound_s);
            for (step, &(kind, ctx_idx, val)) in ops.iter().enumerate() {
                let got = match kind {
                    0 => dec.decode_bin(ctx_idx),
                    1 => dec.decode_ep(),
                    _ => dec.decode_term(),
                };
                assert_eq!(got, val, "mismatch tc={tc} step={step}");
            }
            assert_eq!(dec.decode_term(), 1);
            assert!(dec.reader.check_patch_end());
            total_emul += dec.reader.emul_removed;
        }
        assert!(total_emul > 0);
    }

    #[test]
    fn test_maec_dual_window_mps_flip_and_rdo_save_load() {
        // Regression test for M1 fix #23: cycno == counterThr2 with p0 <= 1023 && p1 > 1023
        let mut ctx = MaecCtx::new(880, 1004, 1, 8);
        // LPS (bin_val = 0 != mps = 1): p0 = 880 + 95 = 975 (<=1023), p1 = 1004 + 23 = 1027 (>1023)
        update_ctx(&mut ctx, 0, 0, 8);
        assert_eq!(ctx.mps(), 0, "mps must flip when p1 > 1023 even if p0 <= 1023");
        assert_eq!(ctx.lg_pmps0(), 975);
        assert_eq!(ctx.lg_pmps1(), 2047 - 1027);
        assert_eq!(ctx.cycno(), 8);

        // Verify RDO save/load restores exact state & zero bit count
        let mut rdo = MaecEncoder::new_rdo(PicType::I);
        let mut snap = MaecRdoState::default();
        rdo.save_rdo(&mut snap);
        for i in 0..100u32 {
            rdo.encode_bin(i & 1, CTX_QT_SPLIT);
        }
        assert!(rdo.bits_q8() > 0);
        rdo.load_rdo(&snap);
        assert_eq!(rdo.bits_q8(), 0);
        assert_eq!(rdo.ctx[CTX_QT_SPLIT], MaecCtx::INIT);

        // Verify read-only est_bin_cost_q8 / est_bin_pair_cost_q8 match encode_bin delta exactly
        let mut probe = MaecEncoder::new_rdo(PicType::B);
        for step in 0..40u32 {
            let ctx_idx = CTX_SIG_FLAG + (step as usize % 60);
            let before_ctx = probe.ctx[ctx_idx];
            let before_bits = probe.bits_q8();
            let (c0, c1) = probe.est_bin_pair_cost_q8(ctx_idx);
            assert_eq!(c0, probe.est_bin_cost_q8(0, ctx_idx));
            assert_eq!(c1, probe.est_bin_cost_q8(1, ctx_idx));
            assert_eq!(probe.ctx[ctx_idx], before_ctx, "est_bin must not mutate ctx");
            assert_eq!(probe.bits_q8(), before_bits, "est_bin must not mutate bits");

            let bit = (step ^ (step >> 2)) & 1;
            let expected = if bit == 0 { c0 } else { c1 };
            probe.encode_bin(bit, ctx_idx);
            assert_eq!(probe.bits_q8() - before_bits, expected);
        }

        // Verify fill_ctx_pair_costs_q8 matches est_bin_pair_cost_q8 across all 440 contexts
        let mut all_pairs = [(0u32, 0u32); NUM_CTX];
        probe.fill_ctx_pair_costs_q8(0, &mut all_pairs);
        for (idx, &pair) in all_pairs.iter().enumerate() {
            assert_eq!(pair, probe.est_bin_pair_cost_q8(idx), "ctx={idx}");
        }
        // Verify SRCC luma (17) and chroma (9 / 5) sub-slices
        let mut sig_luma = [(0u32, 0u32); 17];
        let mut sig_chroma = [(0u32, 0u32); 9];
        let mut gtx_luma = [(0u32, 0u32); 17];
        let mut gtx_chroma = [(0u32, 0u32); 5];
        probe.fill_ctx_pair_costs_q8(CTX_SIG_FLAG + 34, &mut sig_luma);
        probe.fill_ctx_pair_costs_q8(CTX_SIG_FLAG + 51, &mut sig_chroma);
        probe.fill_ctx_pair_costs_q8(CTX_COEFF_GTX, &mut gtx_luma);
        probe.fill_ctx_pair_costs_q8(CTX_COEFF_GTX + 17, &mut gtx_chroma);
        for i in 0..17 {
            assert_eq!(sig_luma[i], probe.est_bin_pair_cost_q8(CTX_SIG_FLAG + 34 + i));
            assert_eq!(gtx_luma[i], probe.est_bin_pair_cost_q8(CTX_COEFF_GTX + i));
        }
        for i in 0..9 {
            assert_eq!(sig_chroma[i], probe.est_bin_pair_cost_q8(CTX_SIG_FLAG + 51 + i));
        }
        for i in 0..5 {
            assert_eq!(gtx_chroma[i], probe.est_bin_pair_cost_q8(CTX_COEFF_GTX + 17 + i));
        }

        // Verify specialized encode_ep / encode_ep_bins match encode_prob(b, 0, 256) byte-for-byte
        let mut ae_fast = MaecEncoder::new(PicType::B, 1024);
        let mut ae_ref = MaecEncoder::new(PicType::B, 1024);
        let mut rdo_fast = MaecEncoder::new_rdo(PicType::B);
        let mut rdo_ref = MaecEncoder::new_rdo(PicType::B);
        for step in 0..200u32 {
            let b = (step * 7 + 3) & 1;
            let ctx_i = CTX_SIG_FLAG + (step as usize % 60);
            ae_fast.encode_bin(b, ctx_i);
            ae_ref.encode_bin(b, ctx_i);
            rdo_fast.encode_bin(b, ctx_i);
            rdo_ref.encode_bin(b, ctx_i);

            let nbits = (step % 11) + 1;
            let val = (step.wrapping_mul(0x9E37_79B9)) & ((1u32 << nbits) - 1);
            ae_fast.encode_ep_bins(val, nbits);
            rdo_fast.encode_ep_bins(val, nbits);
            for i in (0..nbits).rev() {
                let eb = ((val >> i) & 1) as u8;
                ae_ref.encode_prob(eb, 0, 256);
                rdo_ref.encode_prob(eb, 0, 256);
            }
            assert_eq!(ae_fast.bits_q8(), ae_ref.bits_q8());
            assert_eq!(rdo_fast.bits_q8(), rdo_ref.bits_q8());
        }
        ae_fast.encode_terminate(1);
        ae_ref.encode_terminate(1);
        let mut bs_fast = Bitstream::with_capacity(1024);
        let mut bs_ref = Bitstream::with_capacity(1024);
        bs_fast.set_emul_prevent(true);
        bs_ref.set_emul_prevent(true);
        ae_fast.finish(&mut bs_fast);
        ae_ref.finish(&mut bs_ref);
        assert_eq!(bs_fast.as_slice(), bs_ref.as_slice());
    }

    #[test]
    fn test_p2_compact_ctx_and_nested_rdo_undo_trail_exact() {
        // 1. Compact layout check: 4 bytes per MaecCtx (1,760 B context table vs 2,640 B before)
        assert_eq!(std::mem::size_of::<MaecCtx>(), 4);
        assert_eq!(std::mem::size_of::<MaecRdoState>(), 4 * NUM_CTX + 8);

        // 2. Verify bit-packed update_ctx matches literal unpacked dual-window arithmetic
        let mut state_rng = 0xDEAD_BEEFu32;
        let next_rng = |s: &mut u32| -> u32 {
            let mut x = *s;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *s = x;
            x
        };
        for &(thr1, thr2) in &[(0u8, 8u8), (3u8, 16u8)] {
            let mut packed = MaecCtx::INIT;
            let (mut p0, mut p1, mut mps, mut cycno) = (1023u32, 1023u32, 0u8, 0u8);
            for _ in 0..5000 {
                let b = (next_rng(&mut state_rng) & 1) as u8;
                update_ctx(&mut packed, b, thr1, thr2);

                let cwr = if cycno < thr1 { 3usize } else { 4usize };
                let long_upd = cycno >= thr2;
                if b != mps {
                    cycno = if cycno < thr2 { cycno + 1 } else { thr2 };
                } else if cycno == 0 {
                    cycno = 1;
                }
                if b == mps {
                    p0 = p0 - (p0 >> cwr) - (p0 >> (cwr + 2));
                    p1 = if long_upd {
                        p1 - (p1 >> 6) - (p1 >> 8)
                    } else {
                        p0
                    };
                } else {
                    p0 += CWR2LGS[cwr] as u32;
                    p1 = if long_upd {
                        p1 + (CWR2LGS[6] as u32)
                    } else {
                        p0
                    };
                    if p0 > 1023 || p1 > 1023 {
                        mps ^= 1;
                    }
                    if p0 > 1023 {
                        p0 = 2047 - p0;
                    }
                    if p1 > 1023 {
                        p1 = 2047 - p1;
                    }
                }
                assert_eq!(packed.lg_pmps0() as u32, p0);
                assert_eq!(packed.lg_pmps1() as u32, p1);
                assert_eq!(packed.mps(), mps);
                assert_eq!(packed.cycno(), cycno);
            }
        }

        // 3. Exhaustive nested checkpoint / restore / rollback / commit equivalence vs save_rdo / load_rdo
        let mut ae_undo = MaecEncoder::new_rdo(PicType::B);
        let mut ae_snap = MaecEncoder::new_rdo(PicType::B);

        // Pre-warm contexts so they aren't at INIT
        for i in 0..80u32 {
            let ci = (i as usize * 7) % NUM_CTX;
            let b = (i ^ (i >> 3)) & 1;
            ae_undo.encode_bin(b, ci);
            ae_snap.encode_bin(b, ci);
        }
        assert_eq!(ae_undo.rdo_undo_depth(), 0);
        assert_eq!(ae_undo.rdo_undo_len(), 0);

        let mut snap0 = MaecRdoState::default();
        ae_snap.save_rdo(&mut snap0);
        let mark0 = ae_undo.rdo_checkpoint();
        assert_eq!(ae_undo.rdo_undo_depth(), 1);

        // Outer loop: simulate 4 split candidates with nested child CU candidate loops + child commits
        for split_i in 0..4u32 {
            ae_undo.rdo_restore(&mark0);
            ae_snap.load_rdo(&snap0);
            assert_eq!(ae_undo.ctx, ae_snap.ctx);
            assert_eq!(ae_undo.bits_q8(), ae_snap.bits_q8());

            // Split flags
            ae_undo.encode_bin(split_i & 1, CTX_QT_SPLIT + (split_i as usize % 4));
            ae_snap.encode_bin(split_i & 1, CTX_QT_SPLIT + (split_i as usize % 4));

            // Child 0: nested checkpoint, try 3 candidates via rdo_restore, then commit winner
            let mut snap1 = MaecRdoState::default();
            ae_snap.save_rdo(&mut snap1);
            let mark1 = ae_undo.rdo_checkpoint();
            assert_eq!(ae_undo.rdo_undo_depth(), 2);

            for cand in 0..3u32 {
                ae_undo.rdo_restore(&mark1);
                ae_snap.load_rdo(&snap1);
                for k in 0..18u32 {
                    let ci = CTX_SIG_FLAG + ((split_i * 13 + cand * 5 + k) as usize % 60);
                    let b = (k + cand + split_i) & 1;
                    ae_undo.encode_bin(b, ci);
                    ae_snap.encode_bin(b, ci);
                }
                ae_undo.encode_ep_bins(cand * 3 + 1, 5);
                ae_snap.encode_ep_bins(cand * 3 + 1, 5);
                assert_eq!(ae_undo.ctx, ae_snap.ctx);
                assert_eq!(ae_undo.bits_q8(), ae_snap.bits_q8());
            }

            // Commit winning candidate (cand=2) inside mark1 — outer mark0 MUST keep trail!
            ae_undo.rdo_commit(mark1);
            assert_eq!(ae_undo.rdo_undo_depth(), 1);
            assert!(ae_undo.rdo_undo_len() > 0);
            assert_eq!(ae_undo.ctx, ae_snap.ctx);
            assert_eq!(ae_undo.bits_q8(), ae_snap.bits_q8());

            // Child 1: 3-level deep nesting with rollback + mixed load_rdo inside active checkpoint
            let mut snap2 = MaecRdoState::default();
            ae_snap.save_rdo(&mut snap2);
            let mark2 = ae_undo.rdo_checkpoint();
            let mark3 = ae_undo.rdo_checkpoint();
            assert_eq!(ae_undo.rdo_undo_depth(), 3);
            for k in 0..12u32 {
                let ci = CTX_COEFF_GTX + (k as usize % 22);
                ae_undo.encode_bin(k & 1, ci);
                ae_snap.encode_bin(k & 1, ci);
            }
            // Mixed load_rdo inside active checkpoint must remain rollback-safe
            ae_undo.load_rdo(&snap0);
            ae_snap.load_rdo(&snap0);
            assert_eq!(ae_undo.ctx, ae_snap.ctx);
            assert_eq!(ae_undo.bits_q8(), ae_snap.bits_q8());

            // Roll back mark3 (reverses the load_rdo & mutations), then roll back mark2
            ae_undo.rdo_rollback(mark3);
            ae_undo.rdo_rollback(mark2);
            ae_snap.load_rdo(&snap2);
            assert_eq!(ae_undo.rdo_undo_depth(), 1);
            assert_eq!(ae_undo.ctx, ae_snap.ctx);
            assert_eq!(ae_undo.bits_q8(), ae_snap.bits_q8());
        }

        // Finally roll back outermost mark0 — MUST reverse every committed child mutation back to snap0!
        ae_undo.rdo_rollback(mark0);
        ae_snap.load_rdo(&snap0);
        assert_eq!(ae_undo.rdo_undo_depth(), 0);
        assert_eq!(ae_undo.rdo_undo_len(), 0);
        assert_eq!(ae_undo.ctx, ae_snap.ctx);
        assert_eq!(ae_undo.bits_q8(), ae_snap.bits_q8());

        // Verify outermost rdo_commit keeps mutations and empties undo_log cleanly
        let mark_final = ae_undo.rdo_checkpoint();
        for k in 0..25u32 {
            let ci = CTX_SKIP_FLAG + (k as usize % 4);
            ae_undo.encode_bin(k & 1, ci);
            ae_snap.encode_bin(k & 1, ci);
        }
        ae_undo.rdo_commit(mark_final);
        assert_eq!(ae_undo.rdo_undo_depth(), 0);
        assert_eq!(ae_undo.rdo_undo_len(), 0);
        assert_eq!(ae_undo.ctx, ae_snap.ctx);
        assert_eq!(ae_undo.bits_q8(), ae_snap.bits_q8());
    }

    #[test]
    fn test_511_branchless_maec_step_and_push_undo_range_exact() {
        // 1. Exhaustive comparison of branchless maec_rdo_bin_step & update_ctx_val against
        //    literal normative dual-window reference across all thresholds, cycno, mps, bin, and
        //    dense p0/p1 boundary values.
        let p_vals: [u16; 13] = [
            0, 1, 6, 7, 511, 826, 827, 928, 929, 1000, 1001, 1022, 1023,
        ];
        for &(thr1, thr2) in &[(0u8, 8u8), (3u8, 16u8)] {
            for cycno in 0..=16u8 {
                for mps in 0..=1u8 {
                    for &p0 in &p_vals {
                        for &p1 in &p_vals {
                            let init = MaecCtx::new(p0, p1, mps, cycno);
                            let lg_ref = (((p0 as u32) + (p1 as u32) + 1) >> 3).max(1);
                            assert_eq!(init.lg_pmps_q8(), lg_ref as usize);

                            for bin in 0..=1u32 {
                                // Literal normative reference
                                let cwr = if cycno < thr1 { 3usize } else { 4usize };
                                let long_upd = cycno >= thr2;
                                let mut cyc_ref = cycno;
                                let mut mps_ref = mps;
                                let (p0_ref, p1_ref) = if bin as u8 == mps {
                                    if cyc_ref == 0 {
                                        cyc_ref = 1;
                                    }
                                    let q0 = (p0 as u32)
                                        - ((p0 as u32) >> cwr)
                                        - ((p0 as u32) >> (cwr + 2));
                                    let q1 = if long_upd {
                                        (p1 as u32) - ((p1 as u32) >> 6) - ((p1 as u32) >> 8)
                                    } else {
                                        q0
                                    };
                                    (q0, q1)
                                } else {
                                    cyc_ref = if cyc_ref < thr2 { cyc_ref + 1 } else { thr2 };
                                    let mut q0 = (p0 as u32) + (CWR2LGS[cwr] as u32);
                                    let mut q1 = if long_upd {
                                        (p1 as u32) + (CWR2LGS[6] as u32)
                                    } else {
                                        q0
                                    };
                                    if q0 > 1023 || q1 > 1023 {
                                        mps_ref ^= 1;
                                    }
                                    if q0 > 1023 {
                                        q0 = 2047 - q0;
                                    }
                                    if q1 > 1023 {
                                        q1 = 2047 - q1;
                                    }
                                    (q0, q1)
                                };
                                let expected_ctx =
                                    MaecCtx::new(p0_ref as u16, p1_ref as u16, mps_ref, cyc_ref);
                                let expected_cost = if bin as u8 == mps {
                                    lg_ref
                                } else {
                                    LPS_BITS_Q8[lg_ref as usize] as u32
                                };

                                let got_val = update_ctx_val(init, bin, thr1, thr2);
                                assert_eq!(
                                    got_val, expected_ctx,
                                    "update_ctx_val diff thr=({thr1},{thr2}) cyc={cycno} mps={mps} p=({p0},{p1}) b={bin}"
                                );

                                let mut step_ctx = init;
                                let got_cost = maec_rdo_bin_step(&mut step_ctx, bin, thr1, thr2);
                                assert_eq!(got_ctx_u32(step_ctx), got_ctx_u32(expected_ctx));
                                assert_eq!(
                                    got_cost, expected_cost,
                                    "maec_rdo_bin_step cost diff thr=({thr1},{thr2}) cyc={cycno} mps={mps} p=({p0},{p1}) b={bin}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // 2. Verify push_undo_range + direct maec_rdo_bin_step matches nested checkpoints/rollbacks/commits
        let mut ae_batch = MaecEncoder::new_rdo(PicType::B);
        let mut ae_ref = MaecEncoder::new_rdo(PicType::B);
        for i in 0..64u32 {
            let c = CTX_SIG_FLAG + (i as usize % 60);
            ae_batch.encode_bin_rdo(i & 1, c);
            ae_ref.encode_bin(i & 1, c);
        }
        assert_eq!(ae_batch.ctx, ae_ref.ctx);
        assert_eq!(ae_batch.bits_q8(), ae_ref.bits_q8());

        let m0 = ae_batch.rdo_checkpoint();
        let mut snap0 = MaecRdoState::default();
        ae_ref.save_rdo(&mut snap0);

        for trial in 0..3u32 {
            ae_batch.rdo_restore(&m0);
            ae_ref.load_rdo(&snap0);

            let m1 = ae_batch.rdo_checkpoint();
            let mut snap1 = MaecRdoState::default();
            ae_ref.save_rdo(&mut snap1);

            ae_batch.push_undo_range(CTX_SIG_FLAG + 34, 17);
            ae_batch.push_undo_range(CTX_COEFF_GTX, 17);
            let mut acc = 0u32;
            for k in 0..40u32 {
                let b = (k + trial) & 1;
                let s_idx = CTX_SIG_FLAG + 34 + (k as usize % 17);
                let g_idx = CTX_COEFF_GTX + (k as usize % 17);
                acc += maec_rdo_bin_step(
                    &mut ae_batch.ctx[s_idx],
                    b,
                    ae_batch.counter_thr1,
                    ae_batch.counter_thr2,
                );
                acc += maec_rdo_bin_step(
                    &mut ae_batch.ctx[g_idx],
                    b ^ 1,
                    ae_batch.counter_thr1,
                    ae_batch.counter_thr2,
                );
                ae_ref.encode_bin(b, s_idx);
                ae_ref.encode_bin(b ^ 1, g_idx);
            }
            ae_batch.frac_bits_q8 += acc;
            assert_eq!(ae_batch.ctx, ae_ref.ctx);
            assert_eq!(ae_batch.bits_q8(), ae_ref.bits_q8());

            if trial == 1 {
                ae_batch.rdo_commit(m1);
            } else {
                ae_batch.rdo_rollback(m1);
                ae_ref.load_rdo(&snap1);
                assert_eq!(ae_batch.ctx, ae_ref.ctx);
                assert_eq!(ae_batch.bits_q8(), ae_ref.bits_q8());
            }
        }

        ae_batch.rdo_rollback(m0);
        ae_ref.load_rdo(&snap0);
        assert_eq!(ae_batch.rdo_undo_depth(), 0);
        assert_eq!(ae_batch.rdo_undo_len(), 0);
        assert_eq!(ae_batch.ctx, ae_ref.ctx);
        assert_eq!(ae_batch.bits_q8(), ae_ref.bits_q8());
    }

    #[inline]
    fn got_ctx_u32(c: MaecCtx) -> u32 {
        c.0
    }
}
