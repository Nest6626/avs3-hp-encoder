//! Runtime-dispatched x86_64 AVX2 SIMD kernels with scalar fallbacks.
//!
//! `unsafe` is strictly isolated to this module (enabled by `#![deny(unsafe_code)]`
//! in `lib.rs` with `#[allow(unsafe_code)]` only here). Every AVX2 kernel is
//! verified bit-for-bit identical against its scalar reference across all valid
//! block dimensions `4..=128` and both 8-bit (`[0..=255]`) and 10-bit (`[0..=1023]`)
//! sample ranges.

#![allow(unsafe_code)]

use std::alloc::{alloc, alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::fmt;
use std::mem::{align_of, size_of};
use std::ops::{Deref, DerefMut};
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::OnceLock;

use crate::intra_pred::IntraRef;
use crate::transform::TrType;
use crate::types::{clip3, clip3_i64, Pel, Res};

/* =========================================================================
 * Runtime CPU Feature Detection & Static DspTable Dispatch
 * ========================================================================= */

/// Cached host CPU feature flags detected once on first use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuCaps {
    pub sse42: bool,
    pub popcnt: bool,
    pub bmi1: bool,
    pub bmi2: bool,
    pub avx2: bool,
    pub avxvnni: bool,
    pub avxvnniint8: bool,
    pub avxvnniint16: bool,
    pub gfni: bool,
}

/// Active SIMD dispatch tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DspTier {
    Scalar,
    Avx2,
    Avx2Vnni,
}

impl DspTier {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            DspTier::Scalar => "scalar",
            DspTier::Avx2 => "avx2",
            DspTier::Avx2Vnni => "avx2-vnni",
        }
    }
}

impl CpuCaps {
    #[inline]
    pub const fn preferred_tier(self) -> DspTier {
        if self.avx2 && self.avxvnni {
            DspTier::Avx2Vnni
        } else if self.avx2 {
            DspTier::Avx2
        } else {
            DspTier::Scalar
        }
    }
}

fn detect_cpu_caps() -> CpuCaps {
    #[cfg(target_arch = "x86_64")]
    {
        CpuCaps {
            sse42: is_x86_feature_detected!("sse4.2"),
            popcnt: is_x86_feature_detected!("popcnt"),
            bmi1: is_x86_feature_detected!("bmi1"),
            bmi2: is_x86_feature_detected!("bmi2"),
            avx2: is_x86_feature_detected!("avx2"),
            avxvnni: is_x86_feature_detected!("avxvnni"),
            avxvnniint8: is_x86_feature_detected!("avxvnniint8"),
            avxvnniint16: is_x86_feature_detected!("avxvnniint16"),
            gfni: is_x86_feature_detected!("gfni"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        CpuCaps::default()
    }
}

static CPU_CAPS: OnceLock<CpuCaps> = OnceLock::new();

/// Return cached host CPU capabilities (probed at most once per process).
#[inline]
pub fn cpu_caps() -> CpuCaps {
    *CPU_CAPS.get_or_init(detect_cpu_caps)
}

type SadU8Fn = fn(&[u8], usize, &[u8], usize, usize, usize) -> u32;
type SadU16Fn = fn(&[Pel], usize, &[Pel], usize, usize, usize) -> u32;
type SseU16Fn = fn(&[Pel], usize, &[Pel], usize, usize, usize) -> u64;
type SatdU16Fn = fn(&[Pel], usize, &[Pel], usize, usize, usize) -> u32;
type SubBlockI16Fn = fn(&[Pel], usize, &[Pel], usize, &mut [Res], usize, usize, usize);
type ReconBlockU16Fn = fn(&[Pel], usize, &[Res], usize, &mut [Pel], usize, usize, usize, i32);
type BiPredAvgFn = fn(&mut [Pel], usize, &[Pel], usize, usize, usize);
type McLuma1dFn = fn(&[Pel], usize, usize, &mut [Pel], usize, usize, usize, &[i32; 8], i32);
type McLuma2dFn =
    fn(&[Pel], usize, usize, &mut [Pel], usize, usize, usize, &[i32; 8], &[i32; 8], i32, &mut [i32]);
type McChroma1dFn = fn(&[Pel], usize, usize, &mut [Pel], usize, usize, usize, &[i32; 4], i32);
type McChroma2dFn =
    fn(&[Pel], usize, usize, &mut [Pel], usize, usize, usize, &[i32; 4], &[i32; 4], i32, &mut [i32]);
type QuantBlockFn = fn(&[i32], &mut [i16], usize, usize, usize, u64, u32, u64) -> usize;
type DequantBlockFn = fn(&[i16], &mut [i16], usize, usize, usize, i64, i64, i32, bool);
type FwdTrans2dFn = fn(&[Res], usize, &mut [i32], usize, usize, TrType, TrType);
type InvTrans2dFn = fn(&[i16], &mut [Res], usize, usize, usize, i32, TrType, TrType);
type IntraPlaneFn = fn(i32, i32, i32, i32, i32, usize, usize, i32, &mut [Pel], usize);
type IntraBilinearFn = fn(&IntraRef, i32, i32, i32, &mut [Pel], usize);
type IntraAngularFn = fn(&IntraRef, u8, bool, bool, &mut [Pel], usize);
type PackU16ToU8Fn = fn(&[u16], &mut [u8]);
type DbfEdgeBatchFn = fn(&mut [Pel], usize, usize, usize, &[i32; 8], &[i32; 8], u8, u8);
type Crc32cU32Fn = fn(u32, u32) -> u32;
type Crc32cU64Fn = fn(u32, u64) -> u32;
type Crc32cBytesFn = fn(u32, &[u8]) -> u32;
type MatchLenU16Fn = fn(&[Pel], &[Pel], usize) -> usize;
#[allow(clippy::type_complexity)]
type EsaoLumaFilterFn = fn(&[i32], &mut [Pel], usize, usize, usize, usize, usize, usize, usize, usize, u8, &[i8; 272], i32);
#[allow(clippy::type_complexity)]
type EsaoLumaEvalSseFn = fn(&[i32], &[i32], usize, usize, usize, usize, usize, usize, u8, &[i8; 272], i32) -> (i64, i64);
#[allow(clippy::type_complexity)]
type EsaoChromaFilterFn = fn(&mut [Pel], usize, usize, usize, usize, usize, usize, usize, &[i8; 272], i32);
#[allow(clippy::type_complexity)]
type EsaoChromaEvalSseFn = fn(&[i32], &[i32], usize, usize, usize, usize, usize, usize, &[i8; 272], i32) -> (i64, i64);
#[allow(clippy::type_complexity)]
type CcsaoFilterFn = fn(&[i32], usize, &[i32], usize, &mut [Pel], usize, usize, usize, usize, usize, usize, bool, usize, u8, usize, usize, usize, usize, &[i8; 32], i32);
#[allow(clippy::type_complexity)]
type CcsaoEvalSseFn = fn(&[i32], &[i32], &[i32], usize, &[i32], usize, usize, usize, usize, usize, bool, usize, u8, usize, usize, usize, usize, &[i8; 32], i32) -> (i64, i64);
#[allow(clippy::type_complexity)]
type AlfFilterFn = fn(&[i32], &mut [Pel], usize, usize, usize, (usize, usize, usize, usize), (usize, usize, usize, usize), &[i16; 15], bool, u32, i32);
#[allow(clippy::type_complexity)]
type AlfEvalSseFn = fn(&[i32], &[i32], usize, usize, usize, (usize, usize, usize, usize), (usize, usize, usize, usize), &[i16; 15], bool, u32, i32) -> (i64, i64);
#[allow(clippy::type_complexity)]
type AlfStatsFn = fn(&[i32], &[i32], usize, usize, usize, (usize, usize, usize, usize), (usize, usize, usize, usize), bool, &mut [[i64; 14]; 14], &mut [i64; 14], &mut u64);
#[allow(clippy::type_complexity)]
type AwpBlendPlaneFn = fn(&[Pel], usize, &[Pel], usize, &mut [Pel], usize, &[u8], usize, usize);
type AwpBlendedSadFn = fn(&[Pel], usize, &[Pel], &[Pel], &[u8], usize, usize) -> u64;
#[allow(clippy::type_complexity)]
type BgcApplyStridedFn = fn(&[Pel], usize, &[Pel], usize, &mut [Pel], usize, usize, usize, u8, i32);
#[allow(clippy::type_complexity)]
type BiPredAvgBgcFn = fn(&mut [Pel], usize, &[Pel], usize, usize, usize, u8, i32);
#[allow(clippy::type_complexity)]
type ObmcBlendFn = fn(&mut [Pel], usize, &[Pel], usize, &[i32], usize, usize, i32);
#[allow(clippy::type_complexity)]
type BioGrad2dFn = fn(&[Pel], usize, usize, usize, usize, usize, usize, &mut [i32], &mut [i32], usize, &mut [i32]);
#[allow(clippy::type_complexity)]
type ApplyBioBlockFn = fn(&[Pel], usize, &[Pel], usize, &[i32], &[i32], &[i32], &[i32], usize, &mut [Pel], usize, usize, usize, i32);
type DmvrSad21Fn = fn(&[Pel], &[Pel], usize, usize, usize) -> [[i32; 5]; 5];
type SadX4U8Fn = fn(&[u8], usize, [&[u8]; 4], usize, usize, usize) -> [u32; 4];
type SadX4U16Fn = fn(&[Pel], usize, [&[Pel]; 4], usize, usize, usize) -> [u32; 4];
type BiPredSadU8Fn = fn(&[u8], usize, &[u8], usize, &[u8], usize, usize, usize) -> u32;
type BiPredSadU16Fn = fn(&[Pel], usize, &[Pel], usize, &[Pel], usize, usize, usize) -> u32;
type AvgPelU16Fn = fn(&mut [Pel], usize, &[Pel], usize, &[Pel], usize, usize, usize);
type RdoqFindCandSrXyFn = fn(&[i32], usize, usize, usize, i32) -> Option<(usize, usize)>;
type AcEnergyU16Fn = fn(&[Pel], usize, usize, usize) -> u32;
type AcEnergy4x4MapFn = fn(&[Pel], usize, usize, usize, &mut [u32]);

struct DspTable {
    tier: DspTier,
    sad_u8: SadU8Fn,
    sad_u16: SadU16Fn,
    sad_x4_u8: SadX4U8Fn,
    sad_x4_u16: SadX4U16Fn,
    bi_pred_sad_u8: BiPredSadU8Fn,
    bi_pred_sad_u16: BiPredSadU16Fn,
    avg_pel_u16: AvgPelU16Fn,
    rdoq_find_cand_sr_xy: RdoqFindCandSrXyFn,
    ac_energy_u16: AcEnergyU16Fn,
    ac_energy_4x4_map: AcEnergy4x4MapFn,
    sse_u16: SseU16Fn,
    satd_u16: SatdU16Fn,
    sub_block_i16: SubBlockI16Fn,
    recon_block_u16: ReconBlockU16Fn,
    bi_pred_avg: BiPredAvgFn,
    mc_luma_h: McLuma1dFn,
    mc_luma_v: McLuma1dFn,
    mc_luma_2d: McLuma2dFn,
    mc_chroma_h: McChroma1dFn,
    mc_chroma_v: McChroma1dFn,
    mc_chroma_2d: McChroma2dFn,
    quant_block: QuantBlockFn,
    dequant_block: DequantBlockFn,
    fwd_trans_2d: Option<FwdTrans2dFn>,
    inv_trans_2d: Option<InvTrans2dFn>,
    intra_plane: Option<IntraPlaneFn>,
    intra_bilinear: Option<IntraBilinearFn>,
    intra_angular: Option<IntraAngularFn>,
    pack_u16_to_u8: PackU16ToU8Fn,
    dbf_luma_hor_edge_batch: DbfEdgeBatchFn,
    dbf_luma_ver_edge_batch: DbfEdgeBatchFn,
    dbf_chroma_hor_edge_batch: DbfEdgeBatchFn,
    dbf_chroma_ver_edge_batch: DbfEdgeBatchFn,
    crc32c_u32: Crc32cU32Fn,
    crc32c_u64: Crc32cU64Fn,
    crc32c_bytes: Crc32cBytesFn,
    match_len_u16: MatchLenU16Fn,
    esao_luma_filter: EsaoLumaFilterFn,
    esao_luma_eval_sse: EsaoLumaEvalSseFn,
    esao_chroma_filter: EsaoChromaFilterFn,
    esao_chroma_eval_sse: EsaoChromaEvalSseFn,
    ccsao_filter: CcsaoFilterFn,
    ccsao_eval_sse: CcsaoEvalSseFn,
    alf_filter: AlfFilterFn,
    alf_eval_sse: AlfEvalSseFn,
    alf_stats: AlfStatsFn,
    awp_blend_plane: AwpBlendPlaneFn,
    awp_blended_sad: AwpBlendedSadFn,
    apply_bgc_block_strided: BgcApplyStridedFn,
    bi_pred_avg_bgc: BiPredAvgBgcFn,
    obmc_blend_top: ObmcBlendFn,
    obmc_blend_left: ObmcBlendFn,
    bio_grad_2d: BioGrad2dFn,
    apply_bio_block: ApplyBioBlockFn,
    dmvr_sad_21: DmvrSad21Fn,
}

impl DspTable {
    const fn scalar() -> Self {
        Self {
            tier: DspTier::Scalar,
            sad_u8: sad_u8_scalar,
            sad_u16: sad_u16_scalar,
            sad_x4_u8: sad_x4_u8_scalar,
            sad_x4_u16: sad_x4_u16_scalar,
            bi_pred_sad_u8: bi_pred_sad_u8_scalar,
            bi_pred_sad_u16: bi_pred_sad_u16_scalar,
            avg_pel_u16: avg_pel_u16_scalar,
            rdoq_find_cand_sr_xy: rdoq_find_cand_sr_xy_scalar,
            ac_energy_u16: ac_energy_u16_scalar,
            ac_energy_4x4_map: ac_energy_4x4_map_scalar,
            sse_u16: sse_u16_scalar,
            satd_u16: satd_u16_scalar,
            sub_block_i16: sub_block_i16_scalar,
            recon_block_u16: recon_block_u16_scalar,
            bi_pred_avg: bi_pred_avg_scalar,
            mc_luma_h: mc_luma_h_scalar,
            mc_luma_v: mc_luma_v_scalar,
            mc_luma_2d: mc_luma_2d_scalar,
            mc_chroma_h: mc_chroma_h_scalar,
            mc_chroma_v: mc_chroma_v_scalar,
            mc_chroma_2d: mc_chroma_2d_scalar,
            quant_block: quant_block_scalar,
            dequant_block: dequant_block_scalar,
            fwd_trans_2d: None,
            inv_trans_2d: None,
            intra_plane: None,
            intra_bilinear: None,
            intra_angular: None,
            pack_u16_to_u8: pack_u16_to_u8_scalar,
            dbf_luma_hor_edge_batch: dbf_luma_hor_edge_batch_scalar,
            dbf_luma_ver_edge_batch: dbf_luma_ver_edge_batch_scalar,
            dbf_chroma_hor_edge_batch: dbf_chroma_hor_edge_batch_scalar,
            dbf_chroma_ver_edge_batch: dbf_chroma_ver_edge_batch_scalar,
            crc32c_u32: crc32c_u32_scalar,
            crc32c_u64: crc32c_u64_scalar,
            crc32c_bytes: crc32c_bytes_scalar,
            match_len_u16: match_len_u16_scalar,
            esao_luma_filter: esao_luma_filter_unit_scalar,
            esao_luma_eval_sse: esao_luma_eval_lcu_sse_scalar,
            esao_chroma_filter: esao_chroma_filter_unit_scalar,
            esao_chroma_eval_sse: esao_chroma_eval_lcu_sse_scalar,
            ccsao_filter: ccsao_filter_unit_scalar,
            ccsao_eval_sse: ccsao_eval_lcu_sse_scalar,
            alf_filter: alf_filter_unit_scalar,
            alf_eval_sse: alf_eval_lcu_sse_scalar,
            alf_stats: alf_collect_lcu_stats_scalar,
            awp_blend_plane: awp_blend_plane_scalar,
            awp_blended_sad: awp_blended_sad_scalar,
            apply_bgc_block_strided: apply_bgc_block_strided_scalar,
            bi_pred_avg_bgc: bi_pred_avg_bgc_scalar,
            obmc_blend_top: obmc_blend_top_scalar,
            obmc_blend_left: obmc_blend_left_scalar,
            bio_grad_2d: bio_grad_2d_scalar,
            apply_bio_block: apply_bio_block_scalar,
            dmvr_sad_21: dmvr_sad_21_scalar,
        }
    }

    fn build_hw(caps: CpuCaps) -> Self {
        let mut t = Self::scalar();
        t.tier = caps.preferred_tier();
        #[cfg(target_arch = "x86_64")]
        {
            if caps.sse42 {
                t.crc32c_u32 = sse42_dispatch::crc32c_u32;
                t.crc32c_u64 = sse42_dispatch::crc32c_u64;
                t.crc32c_bytes = sse42_dispatch::crc32c_bytes;
            }
            if caps.avx2 {
                t.sad_u8 = avx2_dispatch::sad_u8;
                t.sad_u16 = avx2_dispatch::sad_u16;
                t.sad_x4_u8 = avx2_dispatch::sad_x4_u8;
                t.sad_x4_u16 = avx2_dispatch::sad_x4_u16;
                t.bi_pred_sad_u8 = avx2_dispatch::bi_pred_sad_u8;
                t.bi_pred_sad_u16 = avx2_dispatch::bi_pred_sad_u16;
                t.avg_pel_u16 = avx2_dispatch::avg_pel_u16;
                t.rdoq_find_cand_sr_xy = avx2_dispatch::rdoq_find_cand_sr_xy;
                t.ac_energy_u16 = avx2_dispatch::ac_energy_u16;
                t.ac_energy_4x4_map = avx2_dispatch::ac_energy_4x4_map;
                t.sse_u16 = avx2_dispatch::sse_u16;
                t.satd_u16 = avx2_dispatch::satd_u16;
                t.sub_block_i16 = avx2_dispatch::sub_block_i16;
                t.recon_block_u16 = avx2_dispatch::recon_block_u16;
                t.bi_pred_avg = avx2_dispatch::bi_pred_avg;
                t.mc_luma_h = avx2_dispatch::mc_luma_h;
                t.mc_luma_v = avx2_dispatch::mc_luma_v;
                t.mc_luma_2d = avx2_dispatch::mc_luma_2d;
                t.mc_chroma_h = avx2_dispatch::mc_chroma_h;
                t.mc_chroma_v = avx2_dispatch::mc_chroma_v;
                t.mc_chroma_2d = avx2_dispatch::mc_chroma_2d;
                t.quant_block = avx2_dispatch::quant_block;
                t.dequant_block = avx2_dispatch::dequant_block;
                t.fwd_trans_2d = Some(avx2_dispatch::fwd_trans_2d);
                t.inv_trans_2d = Some(avx2_dispatch::inv_trans_2d);
                t.intra_plane = Some(avx2_dispatch::intra_plane);
                t.intra_bilinear = Some(avx2_dispatch::intra_bilinear);
                t.intra_angular = Some(avx2_dispatch::intra_angular);
                t.pack_u16_to_u8 = avx2_dispatch::pack_u16_to_u8;
                t.dbf_luma_hor_edge_batch = avx2_dispatch::dbf_luma_hor_edge_batch;
                t.dbf_luma_ver_edge_batch = avx2_dispatch::dbf_luma_ver_edge_batch;
                t.dbf_chroma_hor_edge_batch = avx2_dispatch::dbf_chroma_hor_edge_batch;
                t.dbf_chroma_ver_edge_batch = avx2_dispatch::dbf_chroma_ver_edge_batch;
                t.match_len_u16 = avx2_dispatch::match_len_u16;
                t.esao_luma_filter = avx2_dispatch::esao_luma_filter_unit;
                t.esao_luma_eval_sse = avx2_dispatch::esao_luma_eval_lcu_sse;
                t.esao_chroma_filter = avx2_dispatch::esao_chroma_filter_unit;
                t.esao_chroma_eval_sse = avx2_dispatch::esao_chroma_eval_lcu_sse;
                t.ccsao_filter = avx2_dispatch::ccsao_filter_unit;
                t.ccsao_eval_sse = avx2_dispatch::ccsao_eval_lcu_sse;
                t.alf_filter = avx2_dispatch::alf_filter_unit;
                t.alf_eval_sse = avx2_dispatch::alf_eval_lcu_sse;
                t.alf_stats = avx2_dispatch::alf_collect_lcu_stats;
                t.awp_blend_plane = avx2_dispatch::awp_blend_plane;
                t.awp_blended_sad = avx2_dispatch::awp_blended_sad;
                t.apply_bgc_block_strided = avx2_dispatch::apply_bgc_block_strided;
                t.bi_pred_avg_bgc = avx2_dispatch::bi_pred_avg_bgc;
                t.obmc_blend_top = avx2_dispatch::obmc_blend_top;
                t.obmc_blend_left = avx2_dispatch::obmc_blend_left;
                t.bio_grad_2d = avx2_dispatch::bio_grad_2d;
                t.apply_bio_block = avx2_dispatch::apply_bio_block;
                t.dmvr_sad_21 = avx2_dispatch::dmvr_sad_21;
            }
            if caps.avx2 && caps.avxvnni {
                t.sse_u16 = vnni_dispatch::sse_u16;
                t.mc_luma_h = vnni_dispatch::mc_luma_h;
                t.mc_luma_v = vnni_dispatch::mc_luma_v;
                t.mc_luma_2d = vnni_dispatch::mc_luma_2d;
                t.esao_luma_eval_sse = vnni_dispatch::esao_luma_eval_lcu_sse;
                t.esao_chroma_eval_sse = vnni_dispatch::esao_chroma_eval_lcu_sse;
                t.ccsao_eval_sse = vnni_dispatch::ccsao_eval_lcu_sse;
                t.alf_filter = vnni_dispatch::alf_filter_unit;
                t.alf_eval_sse = vnni_dispatch::alf_eval_lcu_sse;
                t.alf_stats = vnni_dispatch::alf_collect_lcu_stats;
                t.bio_grad_2d = vnni_dispatch::bio_grad_2d;
                t.apply_bio_block = vnni_dispatch::apply_bio_block;
                t.fwd_trans_2d = Some(vnni_dispatch::fwd_trans_2d);
                t.inv_trans_2d = Some(vnni_dispatch::inv_trans_2d);
            }
            if caps.avx2 && caps.avxvnniint16 {
                t.awp_blend_plane = vnni_dispatch::awp_blend_plane;
                t.awp_blended_sad = vnni_dispatch::awp_blended_sad;
                t.obmc_blend_top = vnni_dispatch::obmc_blend_top;
                t.obmc_blend_left = vnni_dispatch::obmc_blend_left;
            }
        }
        t
    }
}

static SCALAR_DSP: DspTable = DspTable::scalar();
static HW_DSP: OnceLock<DspTable> = OnceLock::new();
static ACTIVE_DSP: AtomicPtr<DspTable> = AtomicPtr::new(ptr::null_mut());
static SIMD_ENABLED: AtomicBool = AtomicBool::new(true);

#[inline]
fn hw_dsp() -> &'static DspTable {
    HW_DSP.get_or_init(|| DspTable::build_hw(cpu_caps()))
}

#[cold]
#[inline(never)]
fn init_active_dsp() -> &'static DspTable {
    let tbl: &'static DspTable = if SIMD_ENABLED.load(Ordering::Relaxed) {
        hw_dsp()
    } else {
        &SCALAR_DSP
    };
    ACTIVE_DSP.store(tbl as *const DspTable as *mut DspTable, Ordering::Relaxed);
    tbl
}

#[inline(always)]
fn active_dsp() -> &'static DspTable {
    let p = ACTIVE_DSP.load(Ordering::Relaxed);
    if !p.is_null() {
        // SAFETY: ACTIVE_DSP is only ever set to `&SCALAR_DSP` or `HW_DSP.get_or_init(...)`,
        // both of which live for `'static` and are immutable once published.
        unsafe { &*p }
    } else {
        init_active_dsp()
    }
}

/// Enable or disable runtime SIMD dispatch (`--simd 0|1` CLI toggle).
#[inline]
pub fn set_simd_enabled(enable: bool) {
    SIMD_ENABLED.store(enable, Ordering::Relaxed);
    let tbl: &'static DspTable = if enable { hw_dsp() } else { &SCALAR_DSP };
    ACTIVE_DSP.store(tbl as *const DspTable as *mut DspTable, Ordering::Relaxed);
}

/// Returns `true` if SIMD dispatch is enabled and the host CPU supports AVX2.
#[inline]
pub fn simd_enabled() -> bool {
    active_dsp().tier != DspTier::Scalar
}

/// Returns the currently active dispatch tier (`Scalar`, `Avx2`, or `Avx2Vnni`).
#[inline]
pub fn active_dsp_tier() -> DspTier {
    active_dsp().tier
}

/// Returns `true` if the user toggle is enabled (ignoring CPU feature detection).
#[inline]
pub fn simd_flag() -> bool {
    SIMD_ENABLED.load(Ordering::Relaxed)
}

/* =========================================================================
 * 64-Byte Aligned Buffer (`AlignedVec<T>`) — `unsafe` Isolated Here
 * ========================================================================= */

/// Alignment in bytes for SIMD-friendly frame and scratch buffers (cache-line & AVX2 friendly).
pub const SIMD_ALIGN: usize = 64;

mod private {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for i8 {}
    impl Sealed for u16 {}
    impl Sealed for i16 {}
    impl Sealed for u32 {}
    impl Sealed for i32 {}
    impl Sealed for u64 {}
    impl Sealed for i64 {}
    impl Sealed for usize {}
    impl Sealed for isize {}
}

/// Sealed safe marker trait for primitive integer types valid to initialize as all-zero bytes.
pub trait Zeroable: Copy + private::Sealed {}
impl Zeroable for u8 {}
impl Zeroable for i8 {}
impl Zeroable for u16 {}
impl Zeroable for i16 {}
impl Zeroable for u32 {}
impl Zeroable for i32 {}
impl Zeroable for u64 {}
impl Zeroable for i64 {}
impl Zeroable for usize {}
impl Zeroable for isize {}

/// Contiguous heap buffer guaranteed to be aligned to [`SIMD_ALIGN`] (64 bytes).
pub struct AlignedVec<T> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
}

impl<T> AlignedVec<T> {
    #[inline]
    fn check_align() {
        assert!(
            align_of::<T>() <= SIMD_ALIGN,
            "AlignedVec<T> requires align_of::<T>() <= SIMD_ALIGN (64)"
        );
    }

    #[inline]
    fn dangling() -> NonNull<T> {
        Self::check_align();
        // SAFETY: SIMD_ALIGN (64) is non-zero and a multiple of align_of::<T>() (<= 64).
        unsafe { NonNull::new_unchecked(SIMD_ALIGN as *mut T) }
    }

    #[inline]
    fn layout_for(cap: usize) -> Layout {
        Self::check_align();
        let bytes = size_of::<T>()
            .checked_mul(cap)
            .expect("AlignedVec capacity byte-size overflow");
        assert!(bytes > 0, "AlignedVec layout must be non-zero");
        Layout::from_size_align(bytes, SIMD_ALIGN).expect("invalid AlignedVec layout")
    }

    /// Create an empty 64-byte aligned buffer without allocating.
    #[inline]
    pub fn new() -> Self {
        Self {
            ptr: Self::dangling(),
            len: 0,
            cap: 0,
        }
    }

    /// Allocate a 64-byte aligned buffer of `len` zero-initialized elements.
    pub fn zeroed(len: usize) -> Self
    where
        T: Zeroable,
    {
        if len == 0 || size_of::<T>() == 0 {
            return Self {
                ptr: Self::dangling(),
                len,
                cap: 0,
            };
        }
        let layout = Self::layout_for(len);
        // SAFETY: `layout.size() > 0` and `layout.align() == 64`.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw as *mut T) else {
            handle_alloc_error(layout);
        };
        Self {
            ptr,
            len,
            cap: len,
        }
    }

    /// Allocate a 64-byte aligned buffer of `len` clones of `val`.
    pub fn with_value(len: usize, val: T) -> Self
    where
        T: Clone,
    {
        if len == 0 || size_of::<T>() == 0 {
            return Self {
                ptr: Self::dangling(),
                len,
                cap: 0,
            };
        }
        let layout = Self::layout_for(len);
        // SAFETY: `layout.size() > 0` and `layout.align() == 64`.
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw as *mut T) else {
            handle_alloc_error(layout);
        };
        let mut v = Self {
            ptr,
            len: 0,
            cap: len,
        };
        for i in 0..len {
            // SAFETY: slot `i < cap` is uninitialized, exclusively owned, and properly aligned.
            unsafe {
                v.ptr.as_ptr().add(i).write(val.clone());
            }
            v.len = i + 1;
        }
        v
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `ptr` is aligned and valid for `len` initialized elements.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `ptr` is aligned, unique, and valid for `len` initialized elements.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Resize buffer to `new_len`, truncating or appending clones of `val`.
    pub fn resize(&mut self, new_len: usize, val: T)
    where
        T: Clone,
    {
        if new_len <= self.len {
            let drop_cnt = self.len - new_len;
            if drop_cnt > 0 {
                // SAFETY: elements `[new_len..self.len]` are initialized and dropped exactly once.
                unsafe {
                    let tail = ptr::slice_from_raw_parts_mut(self.ptr.as_ptr().add(new_len), drop_cnt);
                    self.len = new_len;
                    ptr::drop_in_place(tail);
                }
            }
            return;
        }

        if size_of::<T>() == 0 {
            self.len = new_len;
            return;
        }

        if new_len > self.cap {
            let new_cap = new_len;
            let new_layout = Self::layout_for(new_cap);
            // SAFETY: `new_layout.size() > 0`.
            let raw = unsafe { alloc(new_layout) };
            let Some(new_ptr) = NonNull::new(raw as *mut T) else {
                handle_alloc_error(new_layout);
            };
            let old_ptr = self.ptr;
            let old_cap = self.cap;
            let old_len = self.len;
            if old_len > 0 {
                // SAFETY: non-overlapping copy of `old_len` initialized elements.
                unsafe {
                    ptr::copy_nonoverlapping(old_ptr.as_ptr(), new_ptr.as_ptr(), old_len);
                }
            }
            self.ptr = new_ptr;
            self.cap = new_cap;
            if old_cap > 0 {
                let old_layout = Self::layout_for(old_cap);
                // SAFETY: elements moved out; `old_ptr` was allocated with `old_layout`.
                unsafe {
                    dealloc(old_ptr.as_ptr() as *mut u8, old_layout);
                }
            }
        }

        for i in self.len..new_len {
            // SAFETY: slot `i < self.cap` is uninitialized and exclusively owned.
            unsafe {
                self.ptr.as_ptr().add(i).write(val.clone());
            }
            self.len = i + 1;
        }
    }

    /// Drop all elements and set length to 0 while keeping any existing allocation.
    pub fn clear(&mut self) {
        if self.len > 0 {
            let old_len = self.len;
            self.len = 0;
            // SAFETY: elements `[0..old_len]` were initialized and will not be touched again.
            unsafe {
                ptr::drop_in_place(ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), old_len));
            }
        }
    }

    /// Overwrite every element with a clone of `val`.
    pub fn fill(&mut self, val: T)
    where
        T: Clone,
    {
        self.as_mut_slice().fill(val);
    }
}

impl<T> Default for AlignedVec<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone> Clone for AlignedVec<T> {
    fn clone(&self) -> Self {
        if self.len == 0 || size_of::<T>() == 0 {
            return Self {
                ptr: Self::dangling(),
                len: self.len,
                cap: 0,
            };
        }
        let layout = Self::layout_for(self.len);
        // SAFETY: `layout.size() > 0`.
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw as *mut T) else {
            handle_alloc_error(layout);
        };
        let mut out = Self {
            ptr,
            len: 0,
            cap: self.len,
        };
        for (i, item) in self.as_slice().iter().enumerate() {
            // SAFETY: slot `i < out.cap` is uninitialized and exclusively owned.
            unsafe {
                out.ptr.as_ptr().add(i).write(item.clone());
            }
            out.len = i + 1;
        }
        out
    }
}

impl<T> Drop for AlignedVec<T> {
    fn drop(&mut self) {
        self.clear();
        if self.cap > 0 && size_of::<T>() > 0 {
            let layout = Self::layout_for(self.cap);
            // SAFETY: `self.ptr` was allocated with `layout` and all elements are dropped.
            unsafe {
                dealloc(self.ptr.as_ptr() as *mut u8, layout);
            }
        }
    }
}

impl<T> Deref for AlignedVec<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> DerefMut for AlignedVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T> AsRef<[T]> for AlignedVec<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> AsMut<[T]> for AlignedVec<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: fmt::Debug> fmt::Debug for AlignedVec<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_slice(), f)
    }
}

impl<T: PartialEq> PartialEq for AlignedVec<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq> Eq for AlignedVec<T> {}

// SAFETY: `AlignedVec<T>` uniquely owns its backing allocation of `T`.
unsafe impl<T: Send> Send for AlignedVec<T> {}
// SAFETY: `&AlignedVec<T>` only grants shared access `&[T]`.
unsafe impl<T: Sync> Sync for AlignedVec<T> {}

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

pub fn sad_x4_u8_scalar(
    src: &[u8],
    src_stride: usize,
    refs: [&[u8]; 4],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> [u32; 4] {
    let mut sum = [0u32; 4];
    for j in 0..h {
        let srow = &src[j * src_stride..j * src_stride + w];
        let r0 = &refs[0][j * ref_stride..j * ref_stride + w];
        let r1 = &refs[1][j * ref_stride..j * ref_stride + w];
        let r2 = &refs[2][j * ref_stride..j * ref_stride + w];
        let r3 = &refs[3][j * ref_stride..j * ref_stride + w];
        for i in 0..w {
            let s = srow[i] as i32;
            sum[0] += (s - r0[i] as i32).unsigned_abs();
            sum[1] += (s - r1[i] as i32).unsigned_abs();
            sum[2] += (s - r2[i] as i32).unsigned_abs();
            sum[3] += (s - r3[i] as i32).unsigned_abs();
        }
    }
    sum
}

pub fn sad_x4_u16_scalar(
    src: &[Pel],
    src_stride: usize,
    refs: [&[Pel]; 4],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> [u32; 4] {
    let mut sum = [0u32; 4];
    for j in 0..h {
        let srow = &src[j * src_stride..j * src_stride + w];
        let r0 = &refs[0][j * ref_stride..j * ref_stride + w];
        let r1 = &refs[1][j * ref_stride..j * ref_stride + w];
        let r2 = &refs[2][j * ref_stride..j * ref_stride + w];
        let r3 = &refs[3][j * ref_stride..j * ref_stride + w];
        for i in 0..w {
            let s = srow[i] as i32;
            sum[0] += (s - r0[i] as i32).unsigned_abs();
            sum[1] += (s - r1[i] as i32).unsigned_abs();
            sum[2] += (s - r2[i] as i32).unsigned_abs();
            sum[3] += (s - r3[i] as i32).unsigned_abs();
        }
    }
    sum
}

#[allow(clippy::too_many_arguments)]
pub fn bi_pred_sad_u8_scalar(
    orig: &[u8],
    orig_stride: usize,
    p0: &[u8],
    s0: usize,
    p1: &[u8],
    s1: usize,
    w: usize,
    h: usize,
) -> u32 {
    let mut sum = 0u32;
    for j in 0..h {
        let ro = &orig[j * orig_stride..j * orig_stride + w];
        let r0 = &p0[j * s0..j * s0 + w];
        let r1 = &p1[j * s1..j * s1 + w];
        for i in 0..w {
            let avg = (r0[i] as i32 + r1[i] as i32 + 1) >> 1;
            sum += (ro[i] as i32 - avg).unsigned_abs();
        }
    }
    sum
}

#[allow(clippy::too_many_arguments)]
pub fn bi_pred_sad_u16_scalar(
    orig: &[Pel],
    orig_stride: usize,
    p0: &[Pel],
    s0: usize,
    p1: &[Pel],
    s1: usize,
    w: usize,
    h: usize,
) -> u32 {
    let mut sum = 0u32;
    for j in 0..h {
        let ro = &orig[j * orig_stride..j * orig_stride + w];
        let r0 = &p0[j * s0..j * s0 + w];
        let r1 = &p1[j * s1..j * s1 + w];
        for i in 0..w {
            let avg = (r0[i] as i32 + r1[i] as i32 + 1) >> 1;
            sum += (ro[i] as i32 - avg).unsigned_abs();
        }
    }
    sum
}

#[allow(clippy::too_many_arguments)]
pub fn avg_pel_u16_scalar(
    dst: &mut [Pel],
    dst_stride: usize,
    p0: &[Pel],
    s0: usize,
    p1: &[Pel],
    s1: usize,
    w: usize,
    h: usize,
) {
    for j in 0..h {
        let rd = &mut dst[j * dst_stride..j * dst_stride + w];
        let r0 = &p0[j * s0..j * s0 + w];
        let r1 = &p1[j * s1..j * s1 + w];
        for i in 0..w {
            rd[i] = ((r0[i] as i32 + r1[i] as i32 + 1) >> 1) as Pel;
        }
    }
}

/// Scalar candidate scan-region finder: finds `(max_x, max_y)` over `0..w_lim × 0..h_lim`
/// where `|fwd_coeff[y * w + x]| > thresh` (`thresh >= 0`, exact for all `i32` incl. `i32::MIN`).
pub fn rdoq_find_cand_sr_xy_scalar(
    fwd_coeff: &[i32],
    w: usize,
    w_lim: usize,
    h_lim: usize,
    thresh: i32,
) -> Option<(usize, usize)> {
    let th = thresh.max(0) as u32;
    let mut sr_y: isize = -1;
    let mut sr_x: isize = -1;
    for y in (0..h_lim).rev() {
        let row = &fwd_coeff[y * w..y * w + w_lim];
        let min_x = (sr_x + 1) as usize;
        for x in (min_x..w_lim).rev() {
            if row[x].unsigned_abs() > th {
                sr_x = x as isize;
                if sr_y < 0 {
                    sr_y = y as isize;
                }
                break;
            }
        }
        if sr_y >= 0 && (sr_x as usize) + 1 == w_lim {
            break;
        }
    }
    if sr_y >= 0 && sr_x >= 0 {
        Some((sr_x as usize, sr_y as usize))
    } else {
        None
    }
}

/// Scalar 4x4 2D Hadamard AC energy (excludes `(0,0)` DC term, `(sum_15_abs + 1) >> 1`).
#[inline]
fn ac_energy_4x4_scalar(src: &[Pel], stride: usize) -> u32 {
    let mut m = [[0i32; 4]; 4];
    for y in 0..4 {
        let row = &src[y * stride..y * stride + 4];
        let d0 = row[0] as i32;
        let d1 = row[1] as i32;
        let d2 = row[2] as i32;
        let d3 = row[3] as i32;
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
        if x != 0 {
            sum += (t0 + t2).unsigned_abs();
        }
        sum += (t1 + t3).unsigned_abs();
        sum += (t0 - t2).unsigned_abs();
        sum += (t1 - t3).unsigned_abs();
    }
    (sum + 1) >> 1
}

/// Sum of 4x4 2D Hadamard AC energies over `(w & !3) x (h & !3)` (scalar reference).
pub fn ac_energy_u16_scalar(src: &[Pel], stride: usize, w: usize, h: usize) -> u32 {
    let w_al = w & !3;
    let h_al = h & !3;
    let mut total = 0u32;
    let mut y = 0usize;
    while y < h_al {
        let mut x = 0usize;
        while x < w_al {
            total += ac_energy_4x4_scalar(&src[y * stride + x..], stride);
            x += 4;
        }
        y += 4;
    }
    total
}

/// Compute per-4x4-block 2D Hadamard AC energy map into `out[by * w4 + bx]` (scalar reference).
pub fn ac_energy_4x4_map_scalar(
    src: &[Pel],
    stride: usize,
    w4: usize,
    h4: usize,
    out: &mut [u32],
) {
    debug_assert!(out.len() >= w4 * h4);
    for by in 0..h4 {
        let y = by << 2;
        for bx in 0..w4 {
            let x = bx << 2;
            out[by * w4 + bx] = ac_energy_4x4_scalar(&src[y * stride + x..], stride);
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
 * Castagnoli CRC32C (0x82F63B78) & Vector Match-Length Scan (Scalar Refs)
 * ========================================================================= */

const CRC32C_POLY: u32 = 0x82F6_3B78;

const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut b = 0;
        while b < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY;
            } else {
                crc >>= 1;
            }
            b += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Scalar CRC32C matching x86 SSE4.2 `_mm_crc32_u8` bit-for-bit.
#[inline]
pub fn crc32c_u8_scalar(crc: u32, v: u8) -> u32 {
    (crc >> 8) ^ CRC32C_TABLE[((crc as u8) ^ v) as usize]
}

/// Scalar CRC32C matching x86 SSE4.2 `_mm_crc32_u32` bit-for-bit.
#[inline]
pub fn crc32c_u32_scalar(mut crc: u32, v: u32) -> u32 {
    crc = crc32c_u8_scalar(crc, v as u8);
    crc = crc32c_u8_scalar(crc, (v >> 8) as u8);
    crc = crc32c_u8_scalar(crc, (v >> 16) as u8);
    crc32c_u8_scalar(crc, (v >> 24) as u8)
}

/// Scalar CRC32C matching x86 SSE4.2 `_mm_crc32_u64` bit-for-bit.
#[inline]
pub fn crc32c_u64_scalar(crc: u32, v: u64) -> u32 {
    let lo = crc32c_u32_scalar(crc, v as u32);
    crc32c_u32_scalar(lo, (v >> 32) as u32)
}

/// Scalar CRC32C over an arbitrary byte slice matching SSE4.2 bit-for-bit.
#[inline]
pub fn crc32c_bytes_scalar(mut crc: u32, data: &[u8]) -> u32 {
    let mut i = 0usize;
    while i + 8 <= data.len() {
        let word = u64::from_le_bytes([
            data[i],
            data[i + 1],
            data[i + 2],
            data[i + 3],
            data[i + 4],
            data[i + 5],
            data[i + 6],
            data[i + 7],
        ]);
        crc = crc32c_u64_scalar(crc, word);
        i += 8;
    }
    if i + 4 <= data.len() {
        let word = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        crc = crc32c_u32_scalar(crc, word);
        i += 4;
    }
    while i < data.len() {
        crc = crc32c_u8_scalar(crc, data[i]);
        i += 1;
    }
    crc
}

/// Scalar match-length scan returning the index of the first mismatch in `0..len`.
#[inline]
pub fn match_len_u16_scalar(a: &[Pel], b: &[Pel], len: usize) -> usize {
    let n = len.min(a.len()).min(b.len());
    let mut i = 0usize;
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

/* =========================================================================
 * Stage B Wave B1: Normative Loop-Filter Tables & Scalar References
 * (ESAO, CCSAO, ALF 9-tap, EALF 15-tap)
 * ========================================================================= */

const LF_ALF_HOR: [isize; 8] = [0, 0, 1, 0, 1, 3, 2, 1];
const LF_ALF_VER: [isize; 8] = [3, 2, 1, 1, -1, 0, 0, 0];
const LF_EALF_HOR: [isize; 14] = [0, 2, 1, 0, 1, 2, 2, 1, 0, 1, 2, 3, 2, 1];
const LF_EALF_VER: [isize; 14] = [3, 2, 2, 2, -2, -2, 1, 1, 1, -1, -1, 0, 0, 0];

const LF_CCSAO_CAND_POS_X: [isize; 9] = [-1, 0, 1, -1, 0, 1, -1, 0, 1];
const LF_CCSAO_CAND_POS_Y: [[isize; 4]; 9] = [
    [-1, 0, 2, 4],
    [-1, 0, 2, 4],
    [-1, 0, 2, 4],
    [0, 0, 2, 4],
    [0, 0, 2, 4],
    [0, 0, 2, 4],
    [1, 1, 2, 4],
    [1, 1, 2, 4],
    [1, 1, 2, 4],
];

const LF_CCSAO_EDGE_TYPE_X: [[isize; 2]; 4] = [[-1, 1], [0, 0], [-1, 1], [1, -1]];
const LF_CCSAO_EDGE_TYPE_Y: [[[isize; 4]; 2]; 4] = [
    [[0, 0, 2, 4], [0, 0, 2, 4]],
    [[-1, 0, 2, 4], [1, 1, 2, 4]],
    [[-1, 0, 2, 4], [1, 1, 2, 4]],
    [[-1, 0, 2, 4], [1, 1, 2, 4]],
];

#[inline]
fn lf_ccsao_line_index(y_c: usize, lcu_h_c: usize, is_bottom_lcu: bool) -> usize {
    if is_bottom_lcu {
        return 0;
    }
    let ry = y_c % lcu_h_c;
    if ry + 4 >= lcu_h_c {
        lcu_h_c - 1 - ry
    } else {
        0
    }
}

#[inline]
fn lf_esao_luma_class(
    snap: &[i32],
    w: usize,
    x: usize,
    y: usize,
    param: usize,
    luma_type: u8,
    bit_depth: i32,
) -> usize {
    let center = snap[y * w + x];
    let mut c1 = if luma_type == 0 { 8i32 } else { 0i32 };
    for dy in -1isize..=1 {
        let row = (y as isize + dy) as usize * w;
        for dx in -1isize..=1 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nbr = snap[row + (x as isize + dx) as usize];
            if luma_type == 0 {
                if center < nbr {
                    c1 += 1;
                } else if center > nbr {
                    c1 -= 1;
                }
            } else if center < nbr {
                c1 += 1;
            }
        }
    }
    let classes = if luma_type != 0 { 9usize } else { 17usize };
    let band = ((center as usize) * param) >> bit_depth;
    band * classes + (c1 as usize)
}

#[allow(clippy::too_many_arguments)]
pub fn esao_luma_filter_unit_scalar(
    snap: &[i32],
    dst_buf: &mut [Pel],
    stride: usize,
    margin: usize,
    w_y: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    param: usize,
    luma_type: u8,
    coeffs: &[i8; 272],
    bit_depth: i32,
) {
    let max_pel = (1i32 << bit_depth) - 1;
    for y in y0..y1 {
        let dst_row = (y + margin) * stride + margin;
        for x in x0..x1 {
            let c = lf_esao_luma_class(snap, w_y, x, y, param, luma_type, bit_depth);
            let off = i32::from(coeffs[c]);
            dst_buf[dst_row + x] = clip3(0, max_pel, snap[y * w_y + x] + off) as Pel;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn esao_luma_eval_lcu_sse_scalar(
    orig: &[i32],
    snap: &[i32],
    w_y: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    param: usize,
    luma_type: u8,
    coeffs: &[i8; 272],
    bit_depth: i32,
) -> (i64, i64) {
    let max_pel = (1i32 << bit_depth) - 1;
    let mut sb = 0i64;
    let mut sa = 0i64;
    for y in y0..y1 {
        let row = y * w_y;
        for x in x0..x1 {
            let p = snap[row + x];
            let o = orig[row + x];
            let c = lf_esao_luma_class(snap, w_y, x, y, param, luma_type, bit_depth);
            let pf = (p + i32::from(coeffs[c])).clamp(0, max_pel);
            let db = o - p;
            let da = o - pf;
            sb += i64::from(db * db);
            sa += i64::from(da * da);
        }
    }
    (sb, sa)
}

#[allow(clippy::too_many_arguments)]
pub fn esao_chroma_filter_unit_scalar(
    buf: &mut [Pel],
    stride: usize,
    margin: usize,
    cx0: usize,
    cx1: usize,
    cy0: usize,
    cy1: usize,
    tab_val: usize,
    eff_coeffs: &[i8; 272],
    bit_depth: i32,
) {
    let max_pel = (1i32 << bit_depth) - 1;
    for y in cy0..cy1 {
        let row_off = (y + margin) * stride + margin;
        for x in cx0..cx1 {
            let p = i32::from(buf[row_off + x]);
            let c = ((p as usize) * tab_val) >> bit_depth;
            let off = i32::from(eff_coeffs[c]);
            buf[row_off + x] = clip3(0, max_pel, p + off) as Pel;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn esao_chroma_eval_lcu_sse_scalar(
    orig: &[i32],
    rec: &[i32],
    w_c: usize,
    cx0: usize,
    cx1: usize,
    cy0: usize,
    cy1: usize,
    tab_val: usize,
    eff_coeffs: &[i8; 272],
    bit_depth: i32,
) -> (i64, i64) {
    let max_pel = (1i32 << bit_depth) - 1;
    let mut sb = 0i64;
    let mut sa = 0i64;
    for y in cy0..cy1 {
        let row = y * w_c;
        for x in cx0..cx1 {
            let p = rec[row + x];
            let o = orig[row + x];
            let c = ((p as usize) * tab_val) >> bit_depth;
            let pf = (p + i32::from(eff_coeffs[c])).clamp(0, max_pel);
            let db = o - p;
            let da = o - pf;
            sb += i64::from(db * db);
            sa += i64::from(da * da);
        }
    }
    (sb, sa)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn lf_ccsao_band_class(
    dbf_y: &[i32],
    w_y: usize,
    dbf_c: &[i32],
    w_c: usize,
    x_c: usize,
    y_c: usize,
    line_idx: usize,
    cand_idx: usize,
    luma_bands: usize,
    chroma_bands: usize,
    bit_depth: i32,
) -> usize {
    let x_l = ((x_c << 1) as isize + LF_CCSAO_CAND_POS_X[cand_idx]) as usize;
    let y_l = ((y_c << 1) as isize + LF_CCSAO_CAND_POS_Y[cand_idx][line_idx]) as usize;
    let pl = dbf_y[y_l * w_y + x_l] as usize;
    let pc = dbf_c[y_c * w_c + x_c] as usize;
    let band_l = (pl * luma_bands) >> bit_depth;
    let band_c = (pc * chroma_bands) >> bit_depth;
    band_l * chroma_bands + band_c
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn lf_ccsao_edge_class(
    dbf_y: &[i32],
    w_y: usize,
    dbf_c: &[i32],
    w_c: usize,
    x_c: usize,
    y_c: usize,
    line_idx: usize,
    edge_type: usize,
    edge_band_idx: usize,
    edge_thr_idx: usize,
    bit_depth: i32,
) -> usize {
    let x_l = x_c << 1;
    let yc2 = (y_c << 1) as isize;
    let y_l_off = match line_idx {
        3 => 4isize,
        2 => 2isize,
        _ => 0isize,
    };
    let pl = dbf_y[((yc2 + y_l_off) as usize) * w_y + x_l];
    let a1 = LF_CCSAO_EDGE_TYPE_X[edge_type][0];
    let a2 = LF_CCSAO_EDGE_TYPE_Y[edge_type][0][line_idx];
    let b1 = LF_CCSAO_EDGE_TYPE_X[edge_type][1];
    let b2 = LF_CCSAO_EDGE_TYPE_Y[edge_type][1][line_idx];
    let pa = dbf_y[((yc2 + a2) as usize) * w_y + ((x_l as isize + a1) as usize)];
    let pb = dbf_y[((yc2 + b2) as usize) * w_y + ((x_l as isize + b1) as usize)];
    let diff1 = pl - pa;
    let diff2 = pl - pb;
    let thr = (edge_thr_idx as i32 + 1) * 2;
    let c1 = if diff1 < 0 {
        if diff1 < -thr { 0usize } else { 1usize }
    } else if diff1 < thr { 2usize } else { 3usize };
    let c2 = if diff2 < 0 {
        if diff2 < -thr { 0usize } else { 1usize }
    } else if diff2 < thr { 2usize } else { 3usize };
    let band_num = if edge_band_idx <= 1 {
        edge_band_idx + 1
    } else {
        edge_band_idx - 1
    };
    let band = if edge_band_idx < 2 {
        ((pl as usize) * band_num) >> bit_depth
    } else {
        ((dbf_c[y_c * w_c + x_c] as usize) * band_num) >> bit_depth
    };
    band * 16 + c1 * 4 + c2
}

#[allow(clippy::too_many_arguments)]
pub fn ccsao_filter_unit_scalar(
    dbf_y: &[i32],
    w_y: usize,
    dbf_c: &[i32],
    w_c: usize,
    dst_buf: &mut [Pel],
    stride_c: usize,
    margin_c: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    is_bottom_lcu: bool,
    lcu_h_c: usize,
    mode: u8,
    param0: usize,
    param1: usize,
    param2: usize,
    _class_num: usize,
    offsets: &[i8; 32],
    bit_depth: i32,
) {
    let max_pel = (1i32 << bit_depth) - 1;
    for y_c in y0..y1 {
        let line_idx = lf_ccsao_line_index(y_c, lcu_h_c, is_bottom_lcu);
        let dst_row = (y_c + margin_c) * stride_c + margin_c;
        for x_c in x0..x1 {
            let cls = if mode == 0 {
                lf_ccsao_band_class(dbf_y, w_y, dbf_c, w_c, x_c, y_c, line_idx, param0, param1, param2, bit_depth)
            } else {
                lf_ccsao_edge_class(dbf_y, w_y, dbf_c, w_c, x_c, y_c, line_idx, param0, param1, param2, bit_depth)
            };
            let off = i32::from(offsets[cls]);
            if off != 0 {
                dst_buf[dst_row + x_c] = clip3(0, max_pel, i32::from(dst_buf[dst_row + x_c]) + off) as Pel;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn ccsao_eval_lcu_sse_scalar(
    orig_c: &[i32],
    rec_c: &[i32],
    dbf_y: &[i32],
    w_y: usize,
    dbf_c: &[i32],
    w_c: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    is_bottom_lcu: bool,
    lcu_h_c: usize,
    mode: u8,
    param0: usize,
    param1: usize,
    param2: usize,
    _class_num: usize,
    offsets: &[i8; 32],
    bit_depth: i32,
) -> (i64, i64) {
    let max_pel = (1i32 << bit_depth) - 1;
    let mut sb = 0i64;
    let mut sa = 0i64;
    for y_c in y0..y1 {
        let line_idx = lf_ccsao_line_index(y_c, lcu_h_c, is_bottom_lcu);
        let row = y_c * w_c;
        for x_c in x0..x1 {
            let p = rec_c[row + x_c];
            let o = orig_c[row + x_c];
            let cls = if mode == 0 {
                lf_ccsao_band_class(dbf_y, w_y, dbf_c, w_c, x_c, y_c, line_idx, param0, param1, param2, bit_depth)
            } else {
                lf_ccsao_edge_class(dbf_y, w_y, dbf_c, w_c, x_c, y_c, line_idx, param0, param1, param2, bit_depth)
            };
            let pf = (p + i32::from(offsets[cls])).clamp(0, max_pel);
            let db = o - p;
            let da = o - pf;
            sb += i64::from(db * db);
            sa += i64::from(da * da);
        }
    }
    (sb, sa)
}

#[inline]
fn lf_alf_reconstruct_center(coeffs: &[i16; 15], taps: usize, shift: u32) -> i32 {
    let mut two_sum = 0i32;
    for &c in coeffs.iter().take(taps) {
        two_sum += 2 * i32::from(c);
    }
    i32::from(coeffs[taps]) + (1i32 << shift) - two_sum
}

#[inline]
fn lf_alf_sample_clamped(
    snap: &[i32],
    plane_w: usize,
    nx: isize,
    ny: isize,
    unit: (usize, usize, usize, usize),
    dom: (usize, usize, usize, usize),
) -> i32 {
    let (u_x0, u_x1, u_y0, u_y1) = unit;
    let (d_x0, d_x1, d_y0, d_y1) = dom;
    let out_dom = nx < d_x0 as isize
        || nx >= d_x1 as isize
        || ny < d_y0 as isize
        || ny >= d_y1 as isize;
    let out_vert = ny < u_y0 as isize || ny >= u_y1 as isize;
    let (fx, fy) = if out_dom || out_vert {
        (
            nx.clamp(u_x0 as isize, (u_x1 - 1) as isize) as usize,
            ny.clamp(u_y0 as isize, (u_y1 - 1) as isize) as usize,
        )
    } else {
        (nx as usize, ny as usize)
    };
    snap[fy * plane_w + fx]
}

#[allow(clippy::too_many_arguments)]
pub fn alf_filter_unit_scalar(
    snap: &[i32],
    dst_buf: &mut [Pel],
    stride: usize,
    margin: usize,
    plane_w: usize,
    unit: (usize, usize, usize, usize),
    dom: (usize, usize, usize, usize),
    coeffs: &[i16; 15],
    is_ealf: bool,
    shift: u32,
    max_pel: i32,
) {
    let (u_x0, u_x1, u_y0, u_y1) = unit;
    if u_x0 >= u_x1 || u_y0 >= u_y1 {
        return;
    }
    let taps = if is_ealf { 14usize } else { 8usize };
    let center_c = lf_alf_reconstruct_center(coeffs, taps, shift);
    let offset = 1i32 << (shift - 1);
    let hor = if is_ealf { &LF_EALF_HOR[..] } else { &LF_ALF_HOR[..] };
    let ver = if is_ealf { &LF_EALF_VER[..] } else { &LF_ALF_VER[..] };

    for y in u_y0..u_y1 {
        let dst_row = (y + margin) * stride + margin;
        let yi = y as isize;
        for x in u_x0..u_x1 {
            let xi = x as isize;
            let mut acc = center_c * snap[y * plane_w + x];
            for j in 0..taps {
                let c = i32::from(coeffs[j]);
                if c != 0 {
                    let s_m = lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom);
                    let s_p = lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom);
                    acc += c * (s_m + s_p);
                }
            }
            dst_buf[dst_row + x] = clip3(0, max_pel, (acc + offset) >> shift) as Pel;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn alf_eval_lcu_sse_scalar(
    orig: &[i32],
    snap: &[i32],
    plane_w: usize,
    ex1: usize,
    ey1: usize,
    unit: (usize, usize, usize, usize),
    dom: (usize, usize, usize, usize),
    coeffs: &[i16; 15],
    is_ealf: bool,
    shift: u32,
    max_pel: i32,
) -> (i64, i64) {
    let (u_x0, _, u_y0, _) = unit;
    if u_x0 >= ex1 || u_y0 >= ey1 {
        return (0, 0);
    }
    let taps = if is_ealf { 14usize } else { 8usize };
    let center_c = lf_alf_reconstruct_center(coeffs, taps, shift);
    let offset = 1i32 << (shift - 1);
    let hor = if is_ealf { &LF_EALF_HOR[..] } else { &LF_ALF_HOR[..] };
    let ver = if is_ealf { &LF_EALF_VER[..] } else { &LF_ALF_VER[..] };

    let mut sb = 0i64;
    let mut sa = 0i64;
    for y in u_y0..ey1 {
        let yi = y as isize;
        let row = y * plane_w;
        for x in u_x0..ex1 {
            let xi = x as isize;
            let p = snap[row + x];
            let o = orig[row + x];
            let mut acc = center_c * p;
            for j in 0..taps {
                let c = i32::from(coeffs[j]);
                if c != 0 {
                    let s_m = lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom);
                    let s_p = lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom);
                    acc += c * (s_m + s_p);
                }
            }
            let pf = ((acc + offset) >> shift).clamp(0, max_pel);
            let db = o - p;
            let da = o - pf;
            sb += i64::from(db * db);
            sa += i64::from(da * da);
        }
    }
    (sb, sa)
}

#[allow(clippy::too_many_arguments)]
pub fn alf_collect_lcu_stats_scalar(
    orig: &[i32],
    snap: &[i32],
    plane_w: usize,
    ex1: usize,
    ey1: usize,
    unit: (usize, usize, usize, usize),
    dom: (usize, usize, usize, usize),
    is_ealf: bool,
    out_a: &mut [[i64; 14]; 14],
    out_b: &mut [i64; 14],
    out_cnt: &mut u64,
) {
    let (u_x0, _, u_y0, _) = unit;
    if u_x0 >= ex1 || u_y0 >= ey1 {
        return;
    }
    let taps = if is_ealf { 14usize } else { 8usize };
    let hor = if is_ealf { &LF_EALF_HOR[..] } else { &LF_ALF_HOR[..] };
    let ver = if is_ealf { &LF_EALF_VER[..] } else { &LF_ALF_VER[..] };

    let mut phi = [0i64; 14];
    for y in u_y0..ey1 {
        let yi = y as isize;
        let row = y * plane_w;
        for x in u_x0..ex1 {
            let xi = x as isize;
            let p = snap[row + x];
            let err = i64::from(orig[row + x] - p);
            let two_p = 2 * p;
            for j in 0..taps {
                let s_m = lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom);
                let s_p = lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom);
                phi[j] = i64::from(s_m + s_p - two_p);
            }
            *out_cnt += 1;
            for i in 0..taps {
                let pi = phi[i];
                out_b[i] += err * pi;
                for j in i..taps {
                    out_a[i][j] += pi * phi[j];
                }
            }
        }
    }
    for i in 0..taps {
        for j in 0..i {
            out_a[i][j] = out_a[j][i];
        }
    }
}

/* =========================================================================
 * Stage B Wave B2: Inter Refinement Scalar References (AWP, BGC, OBMC, BIO, DMVR)
 * ========================================================================= */

const B2_LUMA_FILTER: [[i32; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 57, 19, -7, 3, -1],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [-1, 3, -7, 19, 57, -10, 4, -1],
];

const B2_BIO_GRAD_FILTER: [[i32; 8]; 4] = [
    [-4, 11, -39, -1, 41, -14, 8, -2],
    [-2, 6, -19, -31, 53, -12, 7, -2],
    [0, -1, 0, -50, 50, 0, 1, 0],
    [2, -7, 12, -53, 31, 19, -6, 2],
];

#[allow(clippy::too_many_arguments)]
pub fn awp_blend_plane_scalar(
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

#[allow(clippy::too_many_arguments)]
pub fn apply_bgc_block_strided_scalar(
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
    let max_pel = (1i32 << bit_depth) - 1;
    let idx1 = (bgc_idx & 1) != 0;
    for y in 0..h {
        let r0 = y * s0;
        let r1 = y * s1;
        let rc = y * sc;
        for x in 0..w {
            let p0 = i32::from(pred_l0[r0 + x]);
            let p1 = i32::from(pred_l1[r1 + x]);
            let g = if idx1 { (p0 - p1) >> 3 } else { (p1 - p0) >> 3 };
            pred_comb[rc + x] = clip3(0, max_pel, i32::from(pred_comb[rc + x]) + g) as Pel;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn bi_pred_avg_bgc_scalar(
    dst_p0: &mut [Pel],
    s0: usize,
    p1_buf: &[Pel],
    s1: usize,
    w: usize,
    h: usize,
    bgc_idx: u8,
    bit_depth: i32,
) {
    let max_pel = (1i32 << bit_depth) - 1;
    let idx1 = (bgc_idx & 1) != 0;
    for y in 0..h {
        let r0 = y * s0;
        let r1 = y * s1;
        for x in 0..w {
            let p0 = i32::from(dst_p0[r0 + x]);
            let p1 = i32::from(p1_buf[r1 + x]);
            let comb = (p0 + p1 + 1) >> 1;
            let g = if idx1 { (p0 - p1) >> 3 } else { (p1 - p0) >> 3 };
            dst_p0[r0 + x] = clip3(0, max_pel, comb + g) as Pel;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn obmc_blend_top_scalar(
    dst: &mut [Pel],
    dst_stride: usize,
    obmc: &[Pel],
    obmc_stride: usize,
    weights: &[i32],
    w: usize,
    h: usize,
    max_pel: i32,
) {
    for y in 0..h {
        let wt = weights[y];
        let inv_wt = 64 - wt;
        let drow = y * dst_stride;
        let orow = y * obmc_stride;
        for x in 0..w {
            let v = (wt * i32::from(dst[drow + x]) + inv_wt * i32::from(obmc[orow + x]) + 32) >> 6;
            dst[drow + x] = clip3(0, max_pel, v) as Pel;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn obmc_blend_left_scalar(
    dst: &mut [Pel],
    dst_stride: usize,
    obmc: &[Pel],
    obmc_stride: usize,
    weights: &[i32],
    w: usize,
    h: usize,
    max_pel: i32,
) {
    for y in 0..h {
        let drow = y * dst_stride;
        let orow = y * obmc_stride;
        for x in 0..w {
            let wt = weights[x];
            let inv_wt = 64 - wt;
            let v = (wt * i32::from(dst[drow + x]) + inv_wt * i32::from(obmc[orow + x]) + 32) >> 6;
            dst[drow + x] = clip3(0, max_pel, v) as Pel;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn bio_grad_2d_scalar(
    src: &[Pel],
    src_stride: usize,
    src_tl: usize,
    w: usize,
    h: usize,
    xf: usize,
    yf: usize,
    grad_x: &mut [i32],
    grad_y: &mut [i32],
    grad_stride: usize,
    tmp_mc: &mut [i32],
) {
    let tmp_h = h + 7;
    let tmp = &mut tmp_mc[..tmp_h * w];
    let gx_f = &B2_BIO_GRAD_FILTER[xf];
    for j in 0..tmp_h {
        let row_p = src_tl + j * src_stride;
        let trow = j * w;
        for i in 0..w {
            let p = row_p + i;
            let sum = gx_f[0] * i32::from(src[p - 3])
                + gx_f[1] * i32::from(src[p - 2])
                + gx_f[2] * i32::from(src[p - 1])
                + gx_f[3] * i32::from(src[p])
                + gx_f[4] * i32::from(src[p + 1])
                + gx_f[5] * i32::from(src[p + 2])
                + gx_f[6] * i32::from(src[p + 3])
                + gx_f[7] * i32::from(src[p + 4]);
            tmp[trow + i] = (sum + 2) >> 2;
        }
    }
    if yf == 0 {
        for j in 0..h {
            let drow = j * grad_stride;
            let trow = (j + 3) * w;
            for i in 0..w {
                grad_x[drow + i] = (tmp[trow + i] + 128) >> 8;
            }
        }
    } else {
        let fv = &B2_LUMA_FILTER[yf];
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
    if xf == 0 {
        for j in 0..tmp_h {
            let row_p = src_tl + j * src_stride;
            let trow = j * w;
            for i in 0..w {
                tmp[trow + i] = i32::from(src[row_p + i]) << 4;
            }
        }
    } else {
        let fh = &B2_LUMA_FILTER[xf];
        for j in 0..tmp_h {
            let row_p = src_tl + j * src_stride;
            let trow = j * w;
            for i in 0..w {
                let p = row_p + i;
                let sum = fh[0] * i32::from(src[p - 3])
                    + fh[1] * i32::from(src[p - 2])
                    + fh[2] * i32::from(src[p - 1])
                    + fh[3] * i32::from(src[p])
                    + fh[4] * i32::from(src[p + 1])
                    + fh[5] * i32::from(src[p + 2])
                    + fh[6] * i32::from(src[p + 3])
                    + fh[7] * i32::from(src[p + 4]);
                tmp[trow + i] = (sum + 2) >> 2;
            }
        }
    }
    let gy_f = &B2_BIO_GRAD_FILTER[yf];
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

#[allow(clippy::too_many_arguments)]
pub fn apply_bio_block_scalar(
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
    const LIMIT_BIO: i64 = 768;
    const DENOM_BIO: i64 = 2;
    let max_pel = (1i32 << bit_depth) - 1;
    for by in (0..h).step_by(4) {
        for bx in (0..w).step_by(4) {
            let (mut t1, mut t2, mut t3, mut t4, mut t5) = (0i64, 0i64, 0i64, 0i64, 0i64);
            for j in by..(by + 4) {
                let (r0, r1, rg) = (j * s0, j * s1, j * grad_stride);
                for i in bx..(bx + 4) {
                    let t = i64::from(pred_l0[r0 + i]) - i64::from(pred_l1[r1 + i]);
                    let gx = i64::from(grad_x_l0[rg + i]) + i64::from(grad_x_l1[rg + i]);
                    let gy = i64::from(grad_y_l0[rg + i]) + i64::from(grad_y_l1[rg + i]);
                    t1 += gx * gx;
                    t2 += gx * gy;
                    t3 += -gx * t;
                    t4 += gy * gy;
                    t5 += -gy * t;
                }
            }
            let vx = if t1 > DENOM_BIO {
                let sh = 63 - ((t1 + DENOM_BIO) as u64).leading_zeros();
                ((t3 << 5) >> sh).clamp(-LIMIT_BIO, LIMIT_BIO)
            } else {
                0
            };
            let vy = if t4 > DENOM_BIO {
                let sh = 63 - (((t4 + DENOM_BIO) << 1) as u64).leading_zeros();
                (((t5 << 6) - vx * t2) >> sh).clamp(-LIMIT_BIO, LIMIT_BIO)
            } else {
                0
            };
            for j in by..(by + 4) {
                let (r0, r1, rg, rd) = (j * s0, j * s1, j * grad_stride, j * dst_stride);
                for i in bx..(bx + 4) {
                    let dgx = i64::from(grad_x_l0[rg + i]) - i64::from(grad_x_l1[rg + i]);
                    let dgy = i64::from(grad_y_l0[rg + i]) - i64::from(grad_y_l1[rg + i]);
                    let raw_b = vx * dgx + vy * dgy;
                    let b = if raw_b > 0 { (raw_b + 32) >> 6 } else { -((-raw_b + 32) >> 6) };
                    let val = (i64::from(pred_l0[r0 + i]) + i64::from(pred_l1[r1 + i]) + b + 1) >> 1;
                    dst[rd + i] = clip3(0, max_pel, val as i32) as Pel;
                }
            }
        }
    }
}

pub fn dmvr_sad_21_scalar(
    win_l0: &[Pel],
    win_l1: &[Pel],
    search_w: usize,
    sub_w: usize,
    sub_h: usize,
) -> [[i32; 5]; 5] {
    const SEARCH_START: i32 = 5;
    let mut sad_mat = [[i32::MAX; 5]; 5];
    for &(dx, dy) in &crate::tables::AVS3_DMVR_SEARCH_POS {
        let mut sad = 0i32;
        let y0_base = (SEARCH_START + dy) as usize;
        let y1_base = (SEARCH_START - dy) as usize;
        let x0_base = (SEARCH_START + dx) as usize;
        let x1_base = (SEARCH_START - dx) as usize;
        for y in 0..sub_h {
            let r0 = (y0_base + y) * search_w + x0_base;
            let r1 = (y1_base + y) * search_w + x1_base;
            for x in 0..sub_w {
                sad += (i32::from(win_l0[r0 + x]) - i32::from(win_l1[r1 + x])).abs();
            }
        }
        sad_mat[(dx + 2) as usize][(dy + 2) as usize] = sad;
    }
    sad_mat
}

pub fn awp_blended_sad_scalar(
    orig: &[Pel],
    orig_stride: usize,
    p0: &[Pel],
    p1: &[Pel],
    w_y: &[u8],
    w: usize,
    h: usize,
) -> u64 {
    let mut sad = 0u64;
    for y in 0..h {
        let orow = y * orig_stride;
        let prow = y * w;
        for x in 0..w {
            let wt = i32::from(w_y[prow + x]);
            let pred = (i32::from(p0[prow + x]) * wt + i32::from(p1[prow + x]) * (8 - wt) + 4) >> 3;
            sad += (i32::from(orig[orow + x]) - pred).unsigned_abs() as u64;
        }
    }
    sad
}

pub fn pack_u16_to_u8_scalar(src: &[u16], dst: &mut [u8]) {
    let n = src.len().min(dst.len());
    for i in 0..n {
        dst[i] = src[i] as u8;
    }
}

/* =========================================================================
 * x86_64 SSE4.2 / AVX2 Kernels
 * ========================================================================= */

#[cfg(target_arch = "x86_64")]
mod sse42_dispatch {
    use core::arch::x86_64::*;

    #[target_feature(enable = "sse4.2")]
    unsafe fn crc32c_u32_hw(crc: u32, v: u32) -> u32 {
        _mm_crc32_u32(crc, v)
    }

    #[target_feature(enable = "sse4.2")]
    unsafe fn crc32c_u64_hw(crc: u32, v: u64) -> u32 {
        _mm_crc32_u64(crc as u64, v) as u32
    }

    #[target_feature(enable = "sse4.2")]
    unsafe fn crc32c_bytes_hw(mut crc: u32, data: &[u8]) -> u32 {
        let mut i = 0usize;
        let len = data.len();
        let ptr = data.as_ptr();
        while i + 8 <= len {
            let word = (ptr.add(i) as *const u64).read_unaligned();
            crc = _mm_crc32_u64(crc as u64, word) as u32;
            i += 8;
        }
        if i + 4 <= len {
            let word = (ptr.add(i) as *const u32).read_unaligned();
            crc = _mm_crc32_u32(crc, word);
            i += 4;
        }
        while i < len {
            crc = _mm_crc32_u8(crc, *ptr.add(i));
            i += 1;
        }
        crc
    }

    #[inline]
    pub fn crc32c_u32(crc: u32, v: u32) -> u32 {
        // SAFETY: only installed in `HW_DSP` when `caps.sse42` is true.
        unsafe { crc32c_u32_hw(crc, v) }
    }

    #[inline]
    pub fn crc32c_u64(crc: u32, v: u64) -> u32 {
        // SAFETY: only installed in `HW_DSP` when `caps.sse42` is true.
        unsafe { crc32c_u64_hw(crc, v) }
    }

    #[inline]
    pub fn crc32c_bytes(crc: u32, data: &[u8]) -> u32 {
        // SAFETY: only installed in `HW_DSP` when `caps.sse42` is true.
        unsafe { crc32c_bytes_hw(crc, data) }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2_dispatch {
    use super::avx2;
    use super::{
        bi_pred_avg_scalar, dbf_chroma_hor_edge_batch_scalar, dbf_luma_hor_edge_batch_scalar,
        dequant_block_scalar, mc_chroma_2d_scalar, mc_chroma_h_scalar, mc_chroma_v_scalar,
        mc_luma_2d_scalar, mc_luma_h_scalar, mc_luma_v_scalar, quant_block_scalar,
        recon_block_u16_scalar, sad_u8_scalar, sub_block_i16_scalar,
    };
    use crate::intra_pred::IntraRef;
    use crate::transform::TrType;
    use crate::types::{Pel, Res};
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    unsafe fn match_len_u16_avx2(a: &[Pel], b: &[Pel], len: usize) -> usize {
        let n = len.min(a.len()).min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            let va = _mm256_loadu_si256(ap.add(i) as *const __m256i);
            let vb = _mm256_loadu_si256(bp.add(i) as *const __m256i);
            let eq = _mm256_cmpeq_epi16(va, vb);
            let mask = _mm256_movemask_epi8(eq);
            if mask != -1i32 {
                let first_diff_byte = (!mask as u32).trailing_zeros() as usize;
                return i + (first_diff_byte >> 1);
            }
            i += 16;
        }
        while i < n && *ap.add(i) == *bp.add(i) {
            i += 1;
        }
        i
    }

    pub fn sad_u8(src: &[u8], ss: usize, r: &[u8], rs: usize, w: usize, h: usize) -> u32 {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::sad_u8_avx2(src, ss, r, rs, w, h) }
        } else {
            sad_u8_scalar(src, ss, r, rs, w, h)
        }
    }

    pub fn sad_u16(src: &[Pel], ss: usize, r: &[Pel], rs: usize, w: usize, h: usize) -> u32 {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { avx2::sad_u16_avx2(src, ss, r, rs, w, h) }
    }

    pub fn sad_x4_u8(
        src: &[u8],
        ss: usize,
        refs: [&[u8]; 4],
        rs: usize,
        w: usize,
        h: usize,
    ) -> [u32; 4] {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::sad_x4_u8_avx2(src, ss, refs, rs, w, h) }
        } else {
            super::sad_x4_u8_scalar(src, ss, refs, rs, w, h)
        }
    }

    pub fn sad_x4_u16(
        src: &[Pel],
        ss: usize,
        refs: [&[Pel]; 4],
        rs: usize,
        w: usize,
        h: usize,
    ) -> [u32; 4] {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::sad_x4_u16_avx2(src, ss, refs, rs, w, h) }
        } else {
            super::sad_x4_u16_scalar(src, ss, refs, rs, w, h)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bi_pred_sad_u8(
        orig: &[u8],
        os: usize,
        p0: &[u8],
        s0: usize,
        p1: &[u8],
        s1: usize,
        w: usize,
        h: usize,
    ) -> u32 {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::bi_pred_sad_u8_avx2(orig, os, p0, s0, p1, s1, w, h) }
        } else {
            super::bi_pred_sad_u8_scalar(orig, os, p0, s0, p1, s1, w, h)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bi_pred_sad_u16(
        orig: &[Pel],
        os: usize,
        p0: &[Pel],
        s0: usize,
        p1: &[Pel],
        s1: usize,
        w: usize,
        h: usize,
    ) -> u32 {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::bi_pred_sad_u16_avx2(orig, os, p0, s0, p1, s1, w, h) }
        } else {
            super::bi_pred_sad_u16_scalar(orig, os, p0, s0, p1, s1, w, h)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn avg_pel_u16(
        dst: &mut [Pel],
        ds: usize,
        p0: &[Pel],
        s0: usize,
        p1: &[Pel],
        s1: usize,
        w: usize,
        h: usize,
    ) {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::avg_pel_u16_avx2(dst, ds, p0, s0, p1, s1, w, h) };
        } else {
            super::avg_pel_u16_scalar(dst, ds, p0, s0, p1, s1, w, h);
        }
    }

    pub fn sse_u16(src: &[Pel], ss: usize, r: &[Pel], rs: usize, w: usize, h: usize) -> u64 {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { avx2::sse_u16_avx2(src, ss, r, rs, w, h) }
    }

    pub fn satd_u16(src: &[Pel], ss: usize, r: &[Pel], rs: usize, w: usize, h: usize) -> u32 {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { avx2::satd_u16_avx2(src, ss, r, rs, w, h) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sub_block_i16(
        orig: &[Pel],
        os: usize,
        pred: &[Pel],
        ps: usize,
        res: &mut [Res],
        rs: usize,
        w: usize,
        h: usize,
    ) {
        if w >= 8 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::sub_block_i16_avx2(orig, os, pred, ps, res, rs, w, h) };
        } else {
            sub_block_i16_scalar(orig, os, pred, ps, res, rs, w, h);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn recon_block_u16(
        pred: &[Pel],
        ps: usize,
        res: &[Res],
        rs: usize,
        recon: &mut [Pel],
        ds: usize,
        w: usize,
        h: usize,
        bd: i32,
    ) {
        if w >= 8 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::recon_block_u16_avx2(pred, ps, res, rs, recon, ds, w, h, bd) };
        } else {
            recon_block_u16_scalar(pred, ps, res, rs, recon, ds, w, h, bd);
        }
    }

    pub fn bi_pred_avg(p0: &mut [Pel], s0: usize, p1: &[Pel], s1: usize, w: usize, h: usize) {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::bi_pred_avg_avx2(p0, s0, p1, s1, w, h) };
        } else {
            bi_pred_avg_scalar(p0, s0, p1, s1, w, h);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mc_luma_h(
        src: &[Pel],
        ss: usize,
        base: usize,
        dst: &mut [Pel],
        ds: usize,
        w: usize,
        h: usize,
        f: &[i32; 8],
        max_pel: i32,
    ) {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::mc_luma_h_avx2(src, ss, base, dst, ds, w, h, f, max_pel) };
        } else {
            mc_luma_h_scalar(src, ss, base, dst, ds, w, h, f, max_pel);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mc_luma_v(
        src: &[Pel],
        ss: usize,
        base: usize,
        dst: &mut [Pel],
        ds: usize,
        w: usize,
        h: usize,
        f: &[i32; 8],
        max_pel: i32,
    ) {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::mc_luma_v_avx2(src, ss, base, dst, ds, w, h, f, max_pel) };
        } else {
            mc_luma_v_scalar(src, ss, base, dst, ds, w, h, f, max_pel);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mc_luma_2d(
        src: &[Pel],
        ss: usize,
        base: usize,
        dst: &mut [Pel],
        ds: usize,
        w: usize,
        h: usize,
        fh: &[i32; 8],
        fv: &[i32; 8],
        bd: i32,
        tmp: &mut [i32],
    ) {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::mc_luma_2d_avx2(src, ss, base, dst, ds, w, h, fh, fv, bd, tmp) };
        } else {
            mc_luma_2d_scalar(src, ss, base, dst, ds, w, h, fh, fv, bd, tmp);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mc_chroma_h(
        src: &[Pel],
        ss: usize,
        base: usize,
        dst: &mut [Pel],
        ds: usize,
        w: usize,
        h: usize,
        f: &[i32; 4],
        max_pel: i32,
    ) {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::mc_chroma_h_avx2(src, ss, base, dst, ds, w, h, f, max_pel) };
        } else {
            mc_chroma_h_scalar(src, ss, base, dst, ds, w, h, f, max_pel);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mc_chroma_v(
        src: &[Pel],
        ss: usize,
        base: usize,
        dst: &mut [Pel],
        ds: usize,
        w: usize,
        h: usize,
        f: &[i32; 4],
        max_pel: i32,
    ) {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::mc_chroma_v_avx2(src, ss, base, dst, ds, w, h, f, max_pel) };
        } else {
            mc_chroma_v_scalar(src, ss, base, dst, ds, w, h, f, max_pel);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mc_chroma_2d(
        src: &[Pel],
        ss: usize,
        base: usize,
        dst: &mut [Pel],
        ds: usize,
        w: usize,
        h: usize,
        fh: &[i32; 4],
        fv: &[i32; 4],
        bd: i32,
        tmp: &mut [i32],
    ) {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::mc_chroma_2d_avx2(src, ss, base, dst, ds, w, h, fh, fv, bd, tmp) };
        } else {
            mc_chroma_2d_scalar(src, ss, base, dst, ds, w, h, fh, fv, bd, tmp);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quant_block(
        fwd_coeff: &[i32],
        qcoeff: &mut [i16],
        w: usize,
        w_lim: usize,
        h_lim: usize,
        q_scale: u64,
        q_shift: u32,
        dz: u64,
    ) -> usize {
        if w_lim >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::quant_block_avx2(fwd_coeff, qcoeff, w, w_lim, h_lim, q_scale, q_shift, dz) }
        } else {
            quant_block_scalar(fwd_coeff, qcoeff, w, w_lim, h_lim, q_scale, q_shift, dz)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequant_block(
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
        if w_lim >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe {
                avx2::dequant_block_avx2(qcoeff, coeff, w, w_lim, h_lim, dq, add, total_shift, is_odd)
            };
        } else {
            dequant_block_scalar(qcoeff, coeff, w, w_lim, h_lim, dq, add, total_shift, is_odd);
        }
    }

    pub fn rdoq_find_cand_sr_xy(
        fwd_coeff: &[i32],
        w: usize,
        w_lim: usize,
        h_lim: usize,
        thresh: i32,
    ) -> Option<(usize, usize)> {
        if w_lim >= 4 && thresh >= 0 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { avx2::rdoq_find_cand_sr_xy_avx2(fwd_coeff, w, w_lim, h_lim, thresh) }
        } else {
            super::rdoq_find_cand_sr_xy_scalar(fwd_coeff, w, w_lim, h_lim, thresh)
        }
    }

    pub fn ac_energy_u16(src: &[Pel], stride: usize, w: usize, h: usize) -> u32 {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { avx2::ac_energy_u16_avx2(src, stride, w, h) }
    }

    pub fn ac_energy_4x4_map(
        src: &[Pel],
        stride: usize,
        w4: usize,
        h4: usize,
        out: &mut [u32],
    ) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { avx2::ac_energy_4x4_map_avx2(src, stride, w4, h4, out) };
    }

    pub fn fwd_trans_2d(
        res: &[Res],
        rs: usize,
        fwd_coeff: &mut [i32],
        w: usize,
        h: usize,
        tr_h: TrType,
        tr_v: TrType,
    ) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { super::stage_c_tr::fwd_trans_2d_asm_avx2(res, rs, fwd_coeff, w, h, tr_h, tr_v) };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inv_trans_2d(
        coeff: &[i16],
        res: &mut [Res],
        rs: usize,
        w: usize,
        h: usize,
        bd: i32,
        tr_h: TrType,
        tr_v: TrType,
    ) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { super::stage_c_tr::inv_trans_2d_asm_avx2(coeff, res, rs, w, h, bd, tr_h, tr_v) };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn intra_plane(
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
    ) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { avx2::intra_plane_avx2(ia, ib, ic, half_w_m1, half_h_m1, w, h, bd, pred, stride) };
    }

    pub fn intra_bilinear(
        ref_s: &IntraRef,
        ia: i32,
        ib: i32,
        ic: i32,
        pred: &mut [Pel],
        stride: usize,
    ) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { avx2::intra_bilinear_avx2(ref_s, ia, ib, ic, pred, stride) };
    }

    pub fn pack_u16_to_u8(src: &[u16], dst: &mut [u8]) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { avx2::pack_u16_to_u8_avx2(src, dst) };
    }

    pub fn intra_angular(
        ref_s: &IntraRef,
        mode: u8,
        mipf_enable: bool,
        is_chroma: bool,
        pred: &mut [Pel],
        stride: usize,
    ) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { avx2::intra_angular_avx2(ref_s, mode, mipf_enable, is_chroma, pred, stride) };
    }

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
        if len == 8 && active_mask != 0 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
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
                )
            };
        } else {
            dbf_luma_hor_edge_batch_scalar(plane, stride, q0_base, len, alpha, beta, active_mask, dbf_type);
        }
    }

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
        if len > 0 && active_mask != 0 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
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
                )
            };
        }
    }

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
        if len == 8 && active_mask != 0 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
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
                )
            };
        } else {
            dbf_chroma_hor_edge_batch_scalar(plane, stride, q0_base, len, alpha, beta, active_mask, dbf_type);
        }
    }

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
        if len > 0 && active_mask != 0 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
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
                )
            };
        }
    }

    pub fn match_len_u16(a: &[Pel], b: &[Pel], len: usize) -> usize {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { match_len_u16_avx2(a, b, len) }
    }

    /* ---------------- Wave B1 Pure AVX2 Loop-Filter Kernels ---------------- */

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_i32_to_i64(v: __m256i) -> i64 {
        let mut buf = [0i32; 8];
        _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, v);
        i64::from(buf[0])
            + i64::from(buf[1])
            + i64::from(buf[2])
            + i64::from(buf[3])
            + i64::from(buf[4])
            + i64::from(buf[5])
            + i64::from(buf[6])
            + i64::from(buf[7])
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn esao_luma_class_8_i32(
        snap_ptr: *const i32,
        w_y: usize,
        luma_type: u8,
        v_param: __m256i,
        v_classes: __m256i,
        v_sh_bd: __m128i,
    ) -> (__m256i, __m256i) {
        let center = _mm256_loadu_si256(snap_ptr as *const __m256i);
        let mut c1 = _mm256_set1_epi32(if luma_type == 0 { 8 } else { 0 });
        let row_m = snap_ptr.sub(w_y);
        let row_p = snap_ptr.add(w_y);
        let nbrs = [
            _mm256_loadu_si256(row_m.sub(1) as *const __m256i),
            _mm256_loadu_si256(row_m as *const __m256i),
            _mm256_loadu_si256(row_m.add(1) as *const __m256i),
            _mm256_loadu_si256(snap_ptr.sub(1) as *const __m256i),
            _mm256_loadu_si256(snap_ptr.add(1) as *const __m256i),
            _mm256_loadu_si256(row_p.sub(1) as *const __m256i),
            _mm256_loadu_si256(row_p as *const __m256i),
            _mm256_loadu_si256(row_p.add(1) as *const __m256i),
        ];
        if luma_type == 0 {
            for nbr in nbrs {
                // cmpgt returns -1 when true, so sub adds +1 for (nbr > center) and add subtracts 1 for (center > nbr)
                let lt = _mm256_cmpgt_epi32(nbr, center);
                let gt = _mm256_cmpgt_epi32(center, nbr);
                c1 = _mm256_sub_epi32(c1, lt);
                c1 = _mm256_add_epi32(c1, gt);
            }
        } else {
            for nbr in nbrs {
                let lt = _mm256_cmpgt_epi32(nbr, center);
                c1 = _mm256_sub_epi32(c1, lt);
            }
        }
        let band = _mm256_sra_epi32(_mm256_mullo_epi32(center, v_param), v_sh_bd);
        let cls = _mm256_add_epi32(_mm256_mullo_epi32(band, v_classes), c1);
        (center, cls)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn lut_i8_8lanes_avx2(
        cls: __m256i,
        lut0: __m256i,
        lut1: __m256i,
        coeffs: *const i8,
        lut_mode: u8,
    ) -> __m256i {
        match lut_mode {
            1 => {
                // <= 16 entries: single-register vpshufb + sign-extend i8->i32
                let idx = _mm256_and_si256(cls, _mm256_set1_epi32(0x0F));
                let raw = _mm256_shuffle_epi8(lut0, idx);
                _mm256_srai_epi32::<24>(_mm256_slli_epi32::<24>(raw))
            }
            2 => {
                // 17..=32 entries: dual-register vpshufb + vpblendvb + sign-extend i8->i32
                let idx = _mm256_and_si256(cls, _mm256_set1_epi32(0x0F));
                let lo = _mm256_shuffle_epi8(lut0, idx);
                let hi = _mm256_shuffle_epi8(lut1, idx);
                let mask = _mm256_cmpgt_epi32(cls, _mm256_set1_epi32(15));
                let raw = _mm256_blendv_epi8(lo, hi, mask);
                _mm256_srai_epi32::<24>(_mm256_slli_epi32::<24>(raw))
            }
            _ => {
                let mut idx_arr = [0u32; 8];
                _mm256_storeu_si256(idx_arr.as_mut_ptr() as *mut __m256i, cls);
                let offs = [
                    i32::from(*coeffs.add(idx_arr[0] as usize)),
                    i32::from(*coeffs.add(idx_arr[1] as usize)),
                    i32::from(*coeffs.add(idx_arr[2] as usize)),
                    i32::from(*coeffs.add(idx_arr[3] as usize)),
                    i32::from(*coeffs.add(idx_arr[4] as usize)),
                    i32::from(*coeffs.add(idx_arr[5] as usize)),
                    i32::from(*coeffs.add(idx_arr[6] as usize)),
                    i32::from(*coeffs.add(idx_arr[7] as usize)),
                ];
                _mm256_loadu_si256(offs.as_ptr() as *const __m256i)
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn load_lut_regs_272(coeffs: &[i8; 272], num_entries: usize) -> (__m256i, __m256i, u8) {
        if num_entries <= 16 {
            let mut b = [0i8; 16];
            b[..num_entries].copy_from_slice(&coeffs[..num_entries]);
            let l128 = _mm_loadu_si128(b.as_ptr() as *const __m128i);
            let l0 = _mm256_broadcastsi128_si256(l128);
            (l0, l0, 1)
        } else if num_entries <= 32 {
            let mut b0 = [0i8; 16];
            let mut b1 = [0i8; 16];
            b0.copy_from_slice(&coeffs[..16]);
            let hi = num_entries - 16;
            b1[..hi].copy_from_slice(&coeffs[16..16 + hi]);
            let l0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(b0.as_ptr() as *const __m128i));
            let l1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(b1.as_ptr() as *const __m128i));
            (l0, l1, 2)
        } else {
            let z = _mm256_setzero_si256();
            (z, z, 0)
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn esao_luma_filter_unit_avx2(
        snap: &[i32],
        dst_buf: &mut [Pel],
        stride: usize,
        margin: usize,
        w_y: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        param: usize,
        luma_type: u8,
        coeffs: &[i8; 272],
        bit_depth: i32,
    ) {
        let classes = if luma_type != 0 { 9usize } else { 17usize };
        let (lut0, lut1, lut_mode) = load_lut_regs_272(coeffs, classes * param);
        let v_param = _mm256_set1_epi32(param as i32);
        let v_classes = _mm256_set1_epi32(classes as i32);
        let v_sh_bd = _mm_cvtsi32_si128(bit_depth);
        let v_zero = _mm256_setzero_si256();
        let max_pel = (1i32 << bit_depth) - 1;
        let v_max = _mm256_set1_epi32(max_pel);

        for y in y0..y1 {
            let s_row = snap.as_ptr().add(y * w_y);
            let d_row = dst_buf.as_mut_ptr().add((y + margin) * stride + margin);
            let mut x = x0;
            while x + 8 <= x1 {
                let (center, cls) = esao_luma_class_8_i32(s_row.add(x), w_y, luma_type, v_param, v_classes, v_sh_bd);
                let off = lut_i8_8lanes_avx2(cls, lut0, lut1, coeffs.as_ptr(), lut_mode);
                let out = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(center, off), v_zero), v_max);
                let pk = _mm_packus_epi32(_mm256_castsi256_si128(out), _mm256_extracti128_si256::<1>(out));
                _mm_storeu_si128(d_row.add(x) as *mut __m128i, pk);
                x += 8;
            }
            while x < x1 {
                let c = super::lf_esao_luma_class(snap, w_y, x, y, param, luma_type, bit_depth);
                *d_row.add(x) = super::clip3(0, max_pel, *s_row.add(x) + i32::from(coeffs[c])) as Pel;
                x += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn esao_luma_eval_lcu_sse_avx2(
        orig: &[i32],
        snap: &[i32],
        w_y: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        param: usize,
        luma_type: u8,
        coeffs: &[i8; 272],
        bit_depth: i32,
    ) -> (i64, i64) {
        let classes = if luma_type != 0 { 9usize } else { 17usize };
        let (lut0, lut1, lut_mode) = load_lut_regs_272(coeffs, classes * param);
        let v_param = _mm256_set1_epi32(param as i32);
        let v_classes = _mm256_set1_epi32(classes as i32);
        let v_sh_bd = _mm_cvtsi32_si128(bit_depth);
        let v_zero = _mm256_setzero_si256();
        let max_pel = (1i32 << bit_depth) - 1;
        let v_max = _mm256_set1_epi32(max_pel);
        let mut sb = 0i64;
        let mut sa = 0i64;

        for y in y0..y1 {
            let s_row = snap.as_ptr().add(y * w_y);
            let o_row = orig.as_ptr().add(y * w_y);
            let mut row_sb = _mm256_setzero_si256();
            let mut row_sa = _mm256_setzero_si256();
            let mut x = x0;
            while x + 8 <= x1 {
                let (center, cls) = esao_luma_class_8_i32(s_row.add(x), w_y, luma_type, v_param, v_classes, v_sh_bd);
                let off = lut_i8_8lanes_avx2(cls, lut0, lut1, coeffs.as_ptr(), lut_mode);
                let pf = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(center, off), v_zero), v_max);
                let o = _mm256_loadu_si256(o_row.add(x) as *const __m256i);
                let db = _mm256_sub_epi32(o, center);
                let da = _mm256_sub_epi32(o, pf);
                row_sb = _mm256_add_epi32(row_sb, _mm256_mullo_epi32(db, db));
                row_sa = _mm256_add_epi32(row_sa, _mm256_mullo_epi32(da, da));
                x += 8;
            }
            sb += hsum_i32_to_i64(row_sb);
            sa += hsum_i32_to_i64(row_sa);
            while x < x1 {
                let p = *s_row.add(x);
                let o = *o_row.add(x);
                let c = super::lf_esao_luma_class(snap, w_y, x, y, param, luma_type, bit_depth);
                let pf = (p + i32::from(coeffs[c])).clamp(0, max_pel);
                let db = o - p;
                let da = o - pf;
                sb += i64::from(db * db);
                sa += i64::from(da * da);
                x += 1;
            }
        }
        (sb, sa)
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn esao_chroma_filter_unit_avx2(
        buf: &mut [Pel],
        stride: usize,
        margin: usize,
        cx0: usize,
        cx1: usize,
        cy0: usize,
        cy1: usize,
        tab_val: usize,
        eff_coeffs: &[i8; 272],
        bit_depth: i32,
    ) {
        let (lut0, lut1, lut_mode) = load_lut_regs_272(eff_coeffs, tab_val);
        let v_tab = _mm256_set1_epi32(tab_val as i32);
        let v_sh_bd = _mm_cvtsi32_si128(bit_depth);
        let v_zero = _mm256_setzero_si256();
        let max_pel = (1i32 << bit_depth) - 1;
        let v_max = _mm256_set1_epi32(max_pel);

        for y in cy0..cy1 {
            let d_row = buf.as_mut_ptr().add((y + margin) * stride + margin);
            let mut x = cx0;
            while x + 8 <= cx1 {
                let p = _mm256_cvtepu16_epi32(_mm_loadu_si128(d_row.add(x) as *const __m128i));
                let cls = _mm256_sra_epi32(_mm256_mullo_epi32(p, v_tab), v_sh_bd);
                let off = lut_i8_8lanes_avx2(cls, lut0, lut1, eff_coeffs.as_ptr(), lut_mode);
                let out = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(p, off), v_zero), v_max);
                let pk = _mm_packus_epi32(_mm256_castsi256_si128(out), _mm256_extracti128_si256::<1>(out));
                _mm_storeu_si128(d_row.add(x) as *mut __m128i, pk);
                x += 8;
            }
            while x < cx1 {
                let p = i32::from(*d_row.add(x));
                let c = ((p as usize) * tab_val) >> bit_depth;
                *d_row.add(x) = super::clip3(0, max_pel, p + i32::from(eff_coeffs[c])) as Pel;
                x += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn esao_chroma_eval_lcu_sse_avx2(
        orig: &[i32],
        rec: &[i32],
        w_c: usize,
        cx0: usize,
        cx1: usize,
        cy0: usize,
        cy1: usize,
        tab_val: usize,
        eff_coeffs: &[i8; 272],
        bit_depth: i32,
    ) -> (i64, i64) {
        let (lut0, lut1, lut_mode) = load_lut_regs_272(eff_coeffs, tab_val);
        let v_tab = _mm256_set1_epi32(tab_val as i32);
        let v_sh_bd = _mm_cvtsi32_si128(bit_depth);
        let v_zero = _mm256_setzero_si256();
        let max_pel = (1i32 << bit_depth) - 1;
        let v_max = _mm256_set1_epi32(max_pel);
        let mut sb = 0i64;
        let mut sa = 0i64;

        for y in cy0..cy1 {
            let r_row = rec.as_ptr().add(y * w_c);
            let o_row = orig.as_ptr().add(y * w_c);
            let mut row_sb = _mm256_setzero_si256();
            let mut row_sa = _mm256_setzero_si256();
            let mut x = cx0;
            while x + 8 <= cx1 {
                let p = _mm256_loadu_si256(r_row.add(x) as *const __m256i);
                let o = _mm256_loadu_si256(o_row.add(x) as *const __m256i);
                let cls = _mm256_sra_epi32(_mm256_mullo_epi32(p, v_tab), v_sh_bd);
                let off = lut_i8_8lanes_avx2(cls, lut0, lut1, eff_coeffs.as_ptr(), lut_mode);
                let pf = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(p, off), v_zero), v_max);
                let db = _mm256_sub_epi32(o, p);
                let da = _mm256_sub_epi32(o, pf);
                row_sb = _mm256_add_epi32(row_sb, _mm256_mullo_epi32(db, db));
                row_sa = _mm256_add_epi32(row_sa, _mm256_mullo_epi32(da, da));
                x += 8;
            }
            sb += hsum_i32_to_i64(row_sb);
            sa += hsum_i32_to_i64(row_sa);
            while x < cx1 {
                let p = *r_row.add(x);
                let o = *o_row.add(x);
                let c = ((p as usize) * tab_val) >> bit_depth;
                let pf = (p + i32::from(eff_coeffs[c])).clamp(0, max_pel);
                let db = o - p;
                let da = o - pf;
                sb += i64::from(db * db);
                sa += i64::from(da * da);
                x += 1;
            }
        }
        (sb, sa)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_even_stride2_8_i32(ptr: *const i32) -> __m256i {
        // Load 16 contiguous i32 samples and compact even indices [0, 2, 4, 6, 8, 10, 12, 14] (NO gather!)
        let lo = _mm256_loadu_si256(ptr as *const __m256i);
        let hi = _mm256_loadu_si256(ptr.add(8) as *const __m256i);
        let idx = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        let p_lo = _mm256_permutevar8x32_epi32(lo, idx);
        let p_hi = _mm256_permutevar8x32_epi32(hi, idx);
        _mm256_permute2x128_si256::<0x20>(p_lo, p_hi)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn load_lut_regs_32(offsets: &[i8; 32], class_num: usize) -> (__m256i, __m256i, u8) {
        if class_num <= 16 {
            let l0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(offsets.as_ptr() as *const __m128i));
            (l0, l0, 1)
        } else {
            let l0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(offsets.as_ptr() as *const __m128i));
            let l1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(offsets.as_ptr().add(16) as *const __m128i));
            (l0, l1, 2)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn ccsao_class_8_i32(
        dbf_y: &[i32],
        w_y: usize,
        dbf_c: &[i32],
        w_c: usize,
        x_c: usize,
        y_c: usize,
        line_idx: usize,
        mode: u8,
        param0: usize,
        param1: usize,
        param2: usize,
        v_sh_bd: __m128i,
    ) -> __m256i {
        let pc = _mm256_loadu_si256(dbf_c.as_ptr().add(y_c * w_c + x_c) as *const __m256i);
        let x_l = x_c << 1;
        let yc2 = (y_c << 1) as isize;
        if mode == 0 {
            let pl = load_even_stride2_8_i32(
                dbf_y.as_ptr().add(((yc2 + super::LF_CCSAO_CAND_POS_Y[param0][line_idx]) as usize) * w_y + ((x_l as isize + super::LF_CCSAO_CAND_POS_X[param0]) as usize)),
            );
            let v_lb = _mm256_set1_epi32(param1 as i32);
            let v_cb = _mm256_set1_epi32(param2 as i32);
            let band_l = _mm256_sra_epi32(_mm256_mullo_epi32(pl, v_lb), v_sh_bd);
            let band_c = _mm256_sra_epi32(_mm256_mullo_epi32(pc, v_cb), v_sh_bd);
            _mm256_add_epi32(_mm256_mullo_epi32(band_l, v_cb), band_c)
        } else {
            let y_l_off = match line_idx { 3 => 4isize, 2 => 2isize, _ => 0isize };
            let pl = load_even_stride2_8_i32(dbf_y.as_ptr().add(((yc2 + y_l_off) as usize) * w_y + x_l));
            let a1 = super::LF_CCSAO_EDGE_TYPE_X[param0][0];
            let a2 = super::LF_CCSAO_EDGE_TYPE_Y[param0][0][line_idx];
            let b1 = super::LF_CCSAO_EDGE_TYPE_X[param0][1];
            let b2 = super::LF_CCSAO_EDGE_TYPE_Y[param0][1][line_idx];
            let pa = load_even_stride2_8_i32(dbf_y.as_ptr().add(((yc2 + a2) as usize) * w_y + ((x_l as isize + a1) as usize)));
            let pb = load_even_stride2_8_i32(dbf_y.as_ptr().add(((yc2 + b2) as usize) * w_y + ((x_l as isize + b1) as usize)));
            let d1 = _mm256_sub_epi32(pl, pa);
            let d2 = _mm256_sub_epi32(pl, pb);
            let thr = (param2 as i32 + 1) * 2;
            let v_thr = _mm256_set1_epi32(thr);
            let v_nthr = _mm256_set1_epi32(-thr);
            let v_zero = _mm256_setzero_si256();
            // c = (d >= -thr) + (d >= 0) + (d >= thr)
            let c1 = _mm256_sub_epi32(
                _mm256_sub_epi32(v_zero, _mm256_cmpgt_epi32(d1, _mm256_sub_epi32(v_nthr, _mm256_set1_epi32(1)))),
                _mm256_add_epi32(
                    _mm256_cmpgt_epi32(d1, _mm256_set1_epi32(-1)),
                    _mm256_cmpgt_epi32(d1, _mm256_sub_epi32(v_thr, _mm256_set1_epi32(1))),
                ),
            );
            let c2 = _mm256_sub_epi32(
                _mm256_sub_epi32(v_zero, _mm256_cmpgt_epi32(d2, _mm256_sub_epi32(v_nthr, _mm256_set1_epi32(1)))),
                _mm256_add_epi32(
                    _mm256_cmpgt_epi32(d2, _mm256_set1_epi32(-1)),
                    _mm256_cmpgt_epi32(d2, _mm256_sub_epi32(v_thr, _mm256_set1_epi32(1))),
                ),
            );
            let band_num = if param1 <= 1 { param1 + 1 } else { param1 - 1 } as i32;
            let src_b = if param1 < 2 { pl } else { pc };
            let band = _mm256_sra_epi32(_mm256_mullo_epi32(src_b, _mm256_set1_epi32(band_num)), v_sh_bd);
            _mm256_add_epi32(_mm256_slli_epi32::<4>(band), _mm256_add_epi32(_mm256_slli_epi32::<2>(c1), c2))
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn ccsao_filter_unit_avx2(
        dbf_y: &[i32],
        w_y: usize,
        dbf_c: &[i32],
        w_c: usize,
        dst_buf: &mut [Pel],
        stride_c: usize,
        margin_c: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        is_bottom_lcu: bool,
        lcu_h_c: usize,
        mode: u8,
        param0: usize,
        param1: usize,
        param2: usize,
        class_num: usize,
        offsets: &[i8; 32],
        bit_depth: i32,
    ) {
        let (lut0, lut1, lut_mode) = load_lut_regs_32(offsets, class_num);
        let v_sh_bd = _mm_cvtsi32_si128(bit_depth);
        let v_zero = _mm256_setzero_si256();
        let max_pel = (1i32 << bit_depth) - 1;
        let v_max = _mm256_set1_epi32(max_pel);
        // Ensure 16-element luma load `(x_c*2 + 1) + 15 < w_y` -> `x_c*2 + 16 < w_y`
        let safe_x1 = if w_y > 16 { x1.min((w_y - 16) >> 1) } else { x0 };

        for y_c in y0..y1 {
            let line_idx = super::lf_ccsao_line_index(y_c, lcu_h_c, is_bottom_lcu);
            let d_row = dst_buf.as_mut_ptr().add((y_c + margin_c) * stride_c + margin_c);
            let mut x_c = x0;
            while x_c + 8 <= safe_x1 {
                let cls = ccsao_class_8_i32(dbf_y, w_y, dbf_c, w_c, x_c, y_c, line_idx, mode, param0, param1, param2, v_sh_bd);
                let off = lut_i8_8lanes_avx2(cls, lut0, lut1, offsets.as_ptr(), lut_mode);
                let cur = _mm256_cvtepu16_epi32(_mm_loadu_si128(d_row.add(x_c) as *const __m128i));
                let out = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(cur, off), v_zero), v_max);
                let pk = _mm_packus_epi32(_mm256_castsi256_si128(out), _mm256_extracti128_si256::<1>(out));
                _mm_storeu_si128(d_row.add(x_c) as *mut __m128i, pk);
                x_c += 8;
            }
            while x_c < x1 {
                let cls = if mode == 0 {
                    super::lf_ccsao_band_class(dbf_y, w_y, dbf_c, w_c, x_c, y_c, line_idx, param0, param1, param2, bit_depth)
                } else {
                    super::lf_ccsao_edge_class(dbf_y, w_y, dbf_c, w_c, x_c, y_c, line_idx, param0, param1, param2, bit_depth)
                };
                let off = i32::from(offsets[cls]);
                if off != 0 {
                    *d_row.add(x_c) = super::clip3(0, max_pel, i32::from(*d_row.add(x_c)) + off) as Pel;
                }
                x_c += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn ccsao_eval_lcu_sse_avx2(
        orig_c: &[i32],
        rec_c: &[i32],
        dbf_y: &[i32],
        w_y: usize,
        dbf_c: &[i32],
        w_c: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        is_bottom_lcu: bool,
        lcu_h_c: usize,
        mode: u8,
        param0: usize,
        param1: usize,
        param2: usize,
        class_num: usize,
        offsets: &[i8; 32],
        bit_depth: i32,
    ) -> (i64, i64) {
        let (lut0, lut1, lut_mode) = load_lut_regs_32(offsets, class_num);
        let v_sh_bd = _mm_cvtsi32_si128(bit_depth);
        let v_zero = _mm256_setzero_si256();
        let max_pel = (1i32 << bit_depth) - 1;
        let v_max = _mm256_set1_epi32(max_pel);
        let safe_x1 = if w_y > 16 { x1.min((w_y - 16) >> 1) } else { x0 };
        let mut sb = 0i64;
        let mut sa = 0i64;

        for y_c in y0..y1 {
            let line_idx = super::lf_ccsao_line_index(y_c, lcu_h_c, is_bottom_lcu);
            let r_row = rec_c.as_ptr().add(y_c * w_c);
            let o_row = orig_c.as_ptr().add(y_c * w_c);
            let mut row_sb = _mm256_setzero_si256();
            let mut row_sa = _mm256_setzero_si256();
            let mut x_c = x0;
            while x_c + 8 <= safe_x1 {
                let cls = ccsao_class_8_i32(dbf_y, w_y, dbf_c, w_c, x_c, y_c, line_idx, mode, param0, param1, param2, v_sh_bd);
                let off = lut_i8_8lanes_avx2(cls, lut0, lut1, offsets.as_ptr(), lut_mode);
                let p = _mm256_loadu_si256(r_row.add(x_c) as *const __m256i);
                let o = _mm256_loadu_si256(o_row.add(x_c) as *const __m256i);
                let pf = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(p, off), v_zero), v_max);
                let db = _mm256_sub_epi32(o, p);
                let da = _mm256_sub_epi32(o, pf);
                row_sb = _mm256_add_epi32(row_sb, _mm256_mullo_epi32(db, db));
                row_sa = _mm256_add_epi32(row_sa, _mm256_mullo_epi32(da, da));
                x_c += 8;
            }
            sb += hsum_i32_to_i64(row_sb);
            sa += hsum_i32_to_i64(row_sa);
            while x_c < x1 {
                let p = *r_row.add(x_c);
                let o = *o_row.add(x_c);
                let cls = if mode == 0 {
                    super::lf_ccsao_band_class(dbf_y, w_y, dbf_c, w_c, x_c, y_c, line_idx, param0, param1, param2, bit_depth)
                } else {
                    super::lf_ccsao_edge_class(dbf_y, w_y, dbf_c, w_c, x_c, y_c, line_idx, param0, param1, param2, bit_depth)
                };
                let pf = (p + i32::from(offsets[cls])).clamp(0, max_pel);
                let db = o - p;
                let da = o - pf;
                sb += i64::from(db * db);
                sa += i64::from(da * da);
                x_c += 1;
            }
        }
        (sb, sa)
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn alf_filter_unit_avx2(
        snap: &[i32],
        dst_buf: &mut [Pel],
        stride: usize,
        margin: usize,
        plane_w: usize,
        unit: (usize, usize, usize, usize),
        dom: (usize, usize, usize, usize),
        coeffs: &[i16; 15],
        is_ealf: bool,
        shift: u32,
        max_pel: i32,
    ) {
        let (u_x0, u_x1, u_y0, u_y1) = unit;
        if u_x0 >= u_x1 || u_y0 >= u_y1 {
            return;
        }
        let taps = if is_ealf { 14usize } else { 8usize };
        let center_c = super::lf_alf_reconstruct_center(coeffs, taps, shift);
        if !(-32768..=32767).contains(&center_c) {
            super::alf_filter_unit_scalar(snap, dst_buf, stride, margin, plane_w, unit, dom, coeffs, is_ealf, shift, max_pel);
            return;
        }
        let offset = 1i32 << (shift - 1);
        let hor = if is_ealf { &super::LF_EALF_HOR[..] } else { &super::LF_ALF_HOR[..] };
        let ver = if is_ealf { &super::LF_EALF_VER[..] } else { &super::LF_ALF_VER[..] };
        let mut c_pairs = [_mm256_setzero_si256(); 7];
        for j in 0..(taps >> 1) {
            let c0 = i32::from(coeffs[2 * j]);
            let c1 = i32::from(coeffs[2 * j + 1]);
            c_pairs[j] = _mm256_set1_epi32((c0 & 0xFFFF) | (c1 << 16));
        }
        let v_center_c = _mm256_set1_epi32(center_c);
        let v_off = _mm256_set1_epi32(offset);
        let v_sh = _mm_cvtsi32_si128(shift as i32);
        let v_zero = _mm256_setzero_si256();
        let v_max = _mm256_set1_epi32(max_pel);

        // Strict interior region guaranteed inside `unit` and `dom` by >= 3 pixels on every side
        let in_y0 = u_y0 + 3;
        let in_y1 = u_y1.saturating_sub(3);
        let in_x0 = u_x0 + 3;
        let in_x1 = u_x1.saturating_sub(3);
        let s_stride = plane_w as isize;
        let mut pair_off = [0isize; 14];
        for j in 0..taps {
            pair_off[j] = ver[j] * s_stride + hor[j];
        }

        for y in u_y0..u_y1 {
            let d_row = dst_buf.as_mut_ptr().add((y + margin) * stride + margin);
            let s_row = snap.as_ptr().add(y * plane_w);
            let yi = y as isize;
            let row_interior = y >= in_y0 && y < in_y1 && in_x0 + 8 <= in_x1;
            let mut x = u_x0;
            if row_interior {
                while x < in_x0 {
                    let xi = x as isize;
                    let mut acc = center_c * snap[y * plane_w + x];
                    for j in 0..taps {
                        let c = i32::from(coeffs[j]);
                        if c != 0 {
                            acc += c * (super::lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom)
                                + super::lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom));
                        }
                    }
                    *d_row.add(x) = super::clip3(0, max_pel, (acc + offset) >> shift) as Pel;
                    x += 1;
                }
                while x + 8 <= in_x1 {
                    let p_ptr = s_row.add(x);
                    let pc = _mm256_loadu_si256(p_ptr as *const __m256i);
                    let mut acc = _mm256_mullo_epi32(pc, v_center_c);
                    for j in 0..(taps >> 1) {
                        let o0 = pair_off[2 * j];
                        let o1 = pair_off[2 * j + 1];
                        let s0 = _mm256_add_epi32(
                            _mm256_loadu_si256(p_ptr.offset(-o0) as *const __m256i),
                            _mm256_loadu_si256(p_ptr.offset(o0) as *const __m256i),
                        );
                        let s1 = _mm256_add_epi32(
                            _mm256_loadu_si256(p_ptr.offset(-o1) as *const __m256i),
                            _mm256_loadu_si256(p_ptr.offset(o1) as *const __m256i),
                        );
                        let packed = _mm256_or_si256(s0, _mm256_slli_epi32::<16>(s1));
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(packed, c_pairs[j]));
                    }
                    let out = _mm256_min_epi32(
                        _mm256_max_epi32(_mm256_sra_epi32(_mm256_add_epi32(acc, v_off), v_sh), v_zero),
                        v_max,
                    );
                    let pk = _mm_packus_epi32(_mm256_castsi256_si128(out), _mm256_extracti128_si256::<1>(out));
                    _mm_storeu_si128(d_row.add(x) as *mut __m128i, pk);
                    x += 8;
                }
            }
            while x < u_x1 {
                let xi = x as isize;
                let mut acc = center_c * snap[y * plane_w + x];
                for j in 0..taps {
                    let c = i32::from(coeffs[j]);
                    if c != 0 {
                        acc += c * (super::lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom)
                            + super::lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom));
                    }
                }
                *d_row.add(x) = super::clip3(0, max_pel, (acc + offset) >> shift) as Pel;
                x += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn alf_eval_lcu_sse_avx2(
        orig: &[i32],
        snap: &[i32],
        plane_w: usize,
        ex1: usize,
        ey1: usize,
        unit: (usize, usize, usize, usize),
        dom: (usize, usize, usize, usize),
        coeffs: &[i16; 15],
        is_ealf: bool,
        shift: u32,
        max_pel: i32,
    ) -> (i64, i64) {
        let (u_x0, u_x1, u_y0, u_y1) = unit;
        if u_x0 >= ex1 || u_y0 >= ey1 {
            return (0, 0);
        }
        let taps = if is_ealf { 14usize } else { 8usize };
        let center_c = super::lf_alf_reconstruct_center(coeffs, taps, shift);
        if !(-32768..=32767).contains(&center_c) {
            return super::alf_eval_lcu_sse_scalar(orig, snap, plane_w, ex1, ey1, unit, dom, coeffs, is_ealf, shift, max_pel);
        }
        let offset = 1i32 << (shift - 1);
        let hor = if is_ealf { &super::LF_EALF_HOR[..] } else { &super::LF_ALF_HOR[..] };
        let ver = if is_ealf { &super::LF_EALF_VER[..] } else { &super::LF_ALF_VER[..] };
        let mut c_pairs = [_mm256_setzero_si256(); 7];
        for j in 0..(taps >> 1) {
            let c0 = i32::from(coeffs[2 * j]);
            let c1 = i32::from(coeffs[2 * j + 1]);
            c_pairs[j] = _mm256_set1_epi32((c0 & 0xFFFF) | (c1 << 16));
        }
        let v_center_c = _mm256_set1_epi32(center_c);
        let v_off = _mm256_set1_epi32(offset);
        let v_sh = _mm_cvtsi32_si128(shift as i32);
        let v_zero = _mm256_setzero_si256();
        let v_max = _mm256_set1_epi32(max_pel);

        let in_y0 = u_y0 + 3;
        let in_y1 = ey1.min(u_y1.saturating_sub(3));
        let in_x0 = u_x0 + 3;
        let in_x1 = ex1.min(u_x1.saturating_sub(3));
        let s_stride = plane_w as isize;
        let mut pair_off = [0isize; 14];
        for j in 0..taps {
            pair_off[j] = ver[j] * s_stride + hor[j];
        }
        let mut sb = 0i64;
        let mut sa = 0i64;

        for y in u_y0..ey1 {
            let s_row = snap.as_ptr().add(y * plane_w);
            let o_row = orig.as_ptr().add(y * plane_w);
            let yi = y as isize;
            let row_interior = y >= in_y0 && y < in_y1 && in_x0 + 8 <= in_x1;
            let mut row_sb = _mm256_setzero_si256();
            let mut row_sa = _mm256_setzero_si256();
            let mut x = u_x0;
            if row_interior {
                while x < in_x0 {
                    let xi = x as isize;
                    let p = *s_row.add(x);
                    let o = *o_row.add(x);
                    let mut acc = center_c * p;
                    for j in 0..taps {
                        let c = i32::from(coeffs[j]);
                        if c != 0 {
                            acc += c * (super::lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom)
                                + super::lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom));
                        }
                    }
                    let pf = ((acc + offset) >> shift).clamp(0, max_pel);
                    let db = o - p;
                    let da = o - pf;
                    sb += i64::from(db * db);
                    sa += i64::from(da * da);
                    x += 1;
                }
                while x + 8 <= in_x1 {
                    let p_ptr = s_row.add(x);
                    let pc = _mm256_loadu_si256(p_ptr as *const __m256i);
                    let o = _mm256_loadu_si256(o_row.add(x) as *const __m256i);
                    let mut acc = _mm256_mullo_epi32(pc, v_center_c);
                    for j in 0..(taps >> 1) {
                        let o0 = pair_off[2 * j];
                        let o1 = pair_off[2 * j + 1];
                        let s0 = _mm256_add_epi32(
                            _mm256_loadu_si256(p_ptr.offset(-o0) as *const __m256i),
                            _mm256_loadu_si256(p_ptr.offset(o0) as *const __m256i),
                        );
                        let s1 = _mm256_add_epi32(
                            _mm256_loadu_si256(p_ptr.offset(-o1) as *const __m256i),
                            _mm256_loadu_si256(p_ptr.offset(o1) as *const __m256i),
                        );
                        let packed = _mm256_or_si256(s0, _mm256_slli_epi32::<16>(s1));
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(packed, c_pairs[j]));
                    }
                    let pf = _mm256_min_epi32(
                        _mm256_max_epi32(_mm256_sra_epi32(_mm256_add_epi32(acc, v_off), v_sh), v_zero),
                        v_max,
                    );
                    let db = _mm256_sub_epi32(o, pc);
                    let da = _mm256_sub_epi32(o, pf);
                    row_sb = _mm256_add_epi32(row_sb, _mm256_mullo_epi32(db, db));
                    row_sa = _mm256_add_epi32(row_sa, _mm256_mullo_epi32(da, da));
                    x += 8;
                }
            }
            sb += hsum_i32_to_i64(row_sb);
            sa += hsum_i32_to_i64(row_sa);
            while x < ex1 {
                let xi = x as isize;
                let p = *s_row.add(x);
                let o = *o_row.add(x);
                let mut acc = center_c * p;
                for j in 0..taps {
                    let c = i32::from(coeffs[j]);
                    if c != 0 {
                        acc += c * (super::lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom)
                            + super::lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom));
                    }
                }
                let pf = ((acc + offset) >> shift).clamp(0, max_pel);
                let db = o - p;
                let da = o - pf;
                sb += i64::from(db * db);
                sa += i64::from(da * da);
                x += 1;
            }
        }
        (sb, sa)
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn alf_collect_lcu_stats_avx2(
        orig: &[i32],
        snap: &[i32],
        plane_w: usize,
        ex1: usize,
        ey1: usize,
        unit: (usize, usize, usize, usize),
        dom: (usize, usize, usize, usize),
        is_ealf: bool,
        out_a: &mut [[i64; 14]; 14],
        out_b: &mut [i64; 14],
        out_cnt: &mut u64,
    ) {
        let (u_x0, u_x1, u_y0, u_y1) = unit;
        if u_x0 >= ex1 || u_y0 >= ey1 {
            return;
        }
        let taps = if is_ealf { 14usize } else { 8usize };
        let hor = if is_ealf { &super::LF_EALF_HOR[..] } else { &super::LF_ALF_HOR[..] };
        let ver = if is_ealf { &super::LF_EALF_VER[..] } else { &super::LF_ALF_VER[..] };
        let in_y0 = u_y0 + 3;
        let in_y1 = ey1.min(u_y1.saturating_sub(3));
        let in_x0 = u_x0 + 3;
        let in_x1 = ex1.min(u_x1.saturating_sub(3));
        let s_stride = plane_w as isize;
        let mut pair_off = [0isize; 14];
        for j in 0..taps {
            pair_off[j] = ver[j] * s_stride + hor[j];
        }
        let mut phi_sc = [0i64; 14];
        let mut phi_p = [_mm256_setzero_si256(); 14];
        let mut a_row = [[_mm256_setzero_si256(); 14]; 14];
        let mut b_row = [_mm256_setzero_si256(); 14];

        for y in u_y0..ey1 {
            let s_row = snap.as_ptr().add(y * plane_w);
            let o_row = orig.as_ptr().add(y * plane_w);
            let yi = y as isize;
            let row_interior = y >= in_y0 && y < in_y1 && in_x0 + 16 <= in_x1;
            let mut x = u_x0;
            if row_interior {
                while x < in_x0 {
                    let xi = x as isize;
                    let p = *s_row.add(x);
                    let err = i64::from(*o_row.add(x) - p);
                    let two_p = 2 * p;
                    for j in 0..taps {
                        let s_m = super::lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom);
                        let s_p = super::lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom);
                        phi_sc[j] = i64::from(s_m + s_p - two_p);
                    }
                    *out_cnt += 1;
                    for i in 0..taps {
                        let pi = phi_sc[i];
                        out_b[i] += err * pi;
                        for j in i..taps {
                            out_a[i][j] += pi * phi_sc[j];
                        }
                    }
                    x += 1;
                }
                while x + 16 <= in_x1 {
                    let p_ptr = s_row.add(x);
                    let p0 = _mm256_loadu_si256(p_ptr as *const __m256i);
                    let p1 = _mm256_loadu_si256(p_ptr.add(8) as *const __m256i);
                    let two_p0 = _mm256_slli_epi32::<1>(p0);
                    let two_p1 = _mm256_slli_epi32::<1>(p1);
                    let err0 = _mm256_sub_epi32(_mm256_loadu_si256(o_row.add(x) as *const __m256i), p0);
                    let err1 = _mm256_sub_epi32(_mm256_loadu_si256(o_row.add(x + 8) as *const __m256i), p1);
                    let err_p = _mm256_packs_epi32(err0, err1);
                    for j in 0..taps {
                        let o = pair_off[j];
                        let d0 = _mm256_sub_epi32(
                            _mm256_add_epi32(
                                _mm256_loadu_si256(p_ptr.offset(-o) as *const __m256i),
                                _mm256_loadu_si256(p_ptr.offset(o) as *const __m256i),
                            ),
                            two_p0,
                        );
                        let d1 = _mm256_sub_epi32(
                            _mm256_add_epi32(
                                _mm256_loadu_si256(p_ptr.add(8).offset(-o) as *const __m256i),
                                _mm256_loadu_si256(p_ptr.add(8).offset(o) as *const __m256i),
                            ),
                            two_p1,
                        );
                        phi_p[j] = _mm256_packs_epi32(d0, d1);
                    }
                    for i in 0..taps {
                        let pi = phi_p[i];
                        b_row[i] = _mm256_add_epi32(b_row[i], _mm256_madd_epi16(pi, err_p));
                        for j in i..taps {
                            a_row[i][j] = _mm256_add_epi32(a_row[i][j], _mm256_madd_epi16(pi, phi_p[j]));
                        }
                    }
                    *out_cnt += 16;
                    x += 16;
                    // Flush every 16-pixel step if needed? Max 128 px/row -> safe up to 256 px before i32 overflow
                    if ((x - in_x0) & 0x7F) == 0 {
                        for i in 0..taps {
                            out_b[i] += hsum_i32_to_i64(b_row[i]);
                            b_row[i] = _mm256_setzero_si256();
                            for j in i..taps {
                                out_a[i][j] += hsum_i32_to_i64(a_row[i][j]);
                                a_row[i][j] = _mm256_setzero_si256();
                            }
                        }
                    }
                }
                for i in 0..taps {
                    out_b[i] += hsum_i32_to_i64(b_row[i]);
                    b_row[i] = _mm256_setzero_si256();
                    for j in i..taps {
                        out_a[i][j] += hsum_i32_to_i64(a_row[i][j]);
                        a_row[i][j] = _mm256_setzero_si256();
                    }
                }
            }
            while x < ex1 {
                let xi = x as isize;
                let p = *s_row.add(x);
                let err = i64::from(*o_row.add(x) - p);
                let two_p = 2 * p;
                for j in 0..taps {
                    let s_m = super::lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom);
                    let s_p = super::lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom);
                    phi_sc[j] = i64::from(s_m + s_p - two_p);
                }
                *out_cnt += 1;
                for i in 0..taps {
                    let pi = phi_sc[i];
                    out_b[i] += err * pi;
                    for j in i..taps {
                        out_a[i][j] += pi * phi_sc[j];
                    }
                }
                x += 1;
            }
        }
        for i in 0..taps {
            for j in 0..i {
                out_a[i][j] = out_a[j][i];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn esao_luma_filter_unit(
        snap: &[i32],
        dst_buf: &mut [Pel],
        stride: usize,
        margin: usize,
        w_y: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        param: usize,
        luma_type: u8,
        coeffs: &[i8; 272],
        bit_depth: i32,
    ) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { esao_luma_filter_unit_avx2(snap, dst_buf, stride, margin, w_y, x0, x1, y0, y1, param, luma_type, coeffs, bit_depth) };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn esao_luma_eval_lcu_sse(
        orig: &[i32],
        snap: &[i32],
        w_y: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        param: usize,
        luma_type: u8,
        coeffs: &[i8; 272],
        bit_depth: i32,
    ) -> (i64, i64) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { esao_luma_eval_lcu_sse_avx2(orig, snap, w_y, x0, x1, y0, y1, param, luma_type, coeffs, bit_depth) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn esao_chroma_filter_unit(
        buf: &mut [Pel],
        stride: usize,
        margin: usize,
        cx0: usize,
        cx1: usize,
        cy0: usize,
        cy1: usize,
        tab_val: usize,
        eff_coeffs: &[i8; 272],
        bit_depth: i32,
    ) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { esao_chroma_filter_unit_avx2(buf, stride, margin, cx0, cx1, cy0, cy1, tab_val, eff_coeffs, bit_depth) };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn esao_chroma_eval_lcu_sse(
        orig: &[i32],
        rec: &[i32],
        w_c: usize,
        cx0: usize,
        cx1: usize,
        cy0: usize,
        cy1: usize,
        tab_val: usize,
        eff_coeffs: &[i8; 272],
        bit_depth: i32,
    ) -> (i64, i64) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { esao_chroma_eval_lcu_sse_avx2(orig, rec, w_c, cx0, cx1, cy0, cy1, tab_val, eff_coeffs, bit_depth) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ccsao_filter_unit(
        dbf_y: &[i32],
        w_y: usize,
        dbf_c: &[i32],
        w_c: usize,
        dst_buf: &mut [Pel],
        stride_c: usize,
        margin_c: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        is_bottom_lcu: bool,
        lcu_h_c: usize,
        mode: u8,
        param0: usize,
        param1: usize,
        param2: usize,
        class_num: usize,
        offsets: &[i8; 32],
        bit_depth: i32,
    ) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe {
            ccsao_filter_unit_avx2(dbf_y, w_y, dbf_c, w_c, dst_buf, stride_c, margin_c, x0, x1, y0, y1, is_bottom_lcu, lcu_h_c, mode, param0, param1, param2, class_num, offsets, bit_depth)
        };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ccsao_eval_lcu_sse(
        orig_c: &[i32],
        rec_c: &[i32],
        dbf_y: &[i32],
        w_y: usize,
        dbf_c: &[i32],
        w_c: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        is_bottom_lcu: bool,
        lcu_h_c: usize,
        mode: u8,
        param0: usize,
        param1: usize,
        param2: usize,
        class_num: usize,
        offsets: &[i8; 32],
        bit_depth: i32,
    ) -> (i64, i64) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe {
            ccsao_eval_lcu_sse_avx2(orig_c, rec_c, dbf_y, w_y, dbf_c, w_c, x0, x1, y0, y1, is_bottom_lcu, lcu_h_c, mode, param0, param1, param2, class_num, offsets, bit_depth)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alf_filter_unit(
        snap: &[i32],
        dst_buf: &mut [Pel],
        stride: usize,
        margin: usize,
        plane_w: usize,
        unit: (usize, usize, usize, usize),
        dom: (usize, usize, usize, usize),
        coeffs: &[i16; 15],
        is_ealf: bool,
        shift: u32,
        max_pel: i32,
    ) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { alf_filter_unit_avx2(snap, dst_buf, stride, margin, plane_w, unit, dom, coeffs, is_ealf, shift, max_pel) };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alf_eval_lcu_sse(
        orig: &[i32],
        snap: &[i32],
        plane_w: usize,
        ex1: usize,
        ey1: usize,
        unit: (usize, usize, usize, usize),
        dom: (usize, usize, usize, usize),
        coeffs: &[i16; 15],
        is_ealf: bool,
        shift: u32,
        max_pel: i32,
    ) -> (i64, i64) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { alf_eval_lcu_sse_avx2(orig, snap, plane_w, ex1, ey1, unit, dom, coeffs, is_ealf, shift, max_pel) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alf_collect_lcu_stats(
        orig: &[i32],
        snap: &[i32],
        plane_w: usize,
        ex1: usize,
        ey1: usize,
        unit: (usize, usize, usize, usize),
        dom: (usize, usize, usize, usize),
        is_ealf: bool,
        out_a: &mut [[i64; 14]; 14],
        out_b: &mut [i64; 14],
        out_cnt: &mut u64,
    ) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { alf_collect_lcu_stats_avx2(orig, snap, plane_w, ex1, ey1, unit, dom, is_ealf, out_a, out_b, out_cnt) };
    }

    /* ---------------- Wave B2 Pure AVX2 / SSE4.1 Inter Kernels ---------------- */

    #[target_feature(enable = "avx2")]
    unsafe fn awp_blended_sad_avx2(
        orig: &[Pel],
        orig_stride: usize,
        p0: &[Pel],
        p1: &[Pel],
        w_y: &[u8],
        w: usize,
        h: usize,
    ) -> u64 {
        let v8_256 = _mm256_set1_epi16(8);
        let v4_256 = _mm256_set1_epi16(4);
        let v1_256 = _mm256_set1_epi16(1);
        let v8_128 = _mm_set1_epi16(8);
        let v4_128 = _mm_set1_epi16(4);
        let v1_128 = _mm_set1_epi16(1);
        let mut total = 0u64;

        let mut y = 0usize;
        while y < h {
            let blk_h = (h - y).min(16);
            let mut acc16_256 = _mm256_setzero_si256();
            let mut acc16_128 = _mm_setzero_si128();
            let mut tail_sad = 0u64;
            for r in 0..blk_h {
                let row_y = y + r;
                let op = orig.as_ptr().add(row_y * orig_stride);
                let p0p = p0.as_ptr().add(row_y * w);
                let p1p = p1.as_ptr().add(row_y * w);
                let wp = w_y.as_ptr().add(row_y * w);
                let mut x = 0usize;
                while x + 16 <= w {
                    let w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(wp.add(x) as *const __m128i));
                    let w1 = _mm256_sub_epi16(v8_256, w0);
                    let a = _mm256_loadu_si256(p0p.add(x) as *const __m256i);
                    let b = _mm256_loadu_si256(p1p.add(x) as *const __m256i);
                    let s = _mm256_add_epi16(
                        _mm256_add_epi16(_mm256_mullo_epi16(a, w0), _mm256_mullo_epi16(b, w1)),
                        v4_256,
                    );
                    let pred = _mm256_srli_epi16::<3>(s);
                    let ov = _mm256_loadu_si256(op.add(x) as *const __m256i);
                    let diff = _mm256_abs_epi16(_mm256_sub_epi16(ov, pred));
                    acc16_256 = _mm256_add_epi16(acc16_256, diff);
                    x += 16;
                }
                while x + 8 <= w {
                    let w0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(wp.add(x) as *const __m128i));
                    let w1 = _mm_sub_epi16(v8_128, w0);
                    let a = _mm_loadu_si128(p0p.add(x) as *const __m128i);
                    let b = _mm_loadu_si128(p1p.add(x) as *const __m128i);
                    let s = _mm_add_epi16(
                        _mm_add_epi16(_mm_mullo_epi16(a, w0), _mm_mullo_epi16(b, w1)),
                        v4_128,
                    );
                    let pred = _mm_srli_epi16::<3>(s);
                    let ov = _mm_loadu_si128(op.add(x) as *const __m128i);
                    let diff = _mm_abs_epi16(_mm_sub_epi16(ov, pred));
                    acc16_128 = _mm_add_epi16(acc16_128, diff);
                    x += 8;
                }
                if x + 4 <= w {
                    let w_bytes = (wp.add(x) as *const i32).read_unaligned();
                    let w0 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(w_bytes));
                    let w1 = _mm_sub_epi16(v8_128, w0);
                    let a = _mm_loadl_epi64(p0p.add(x) as *const __m128i);
                    let b = _mm_loadl_epi64(p1p.add(x) as *const __m128i);
                    let s = _mm_add_epi16(
                        _mm_add_epi16(_mm_mullo_epi16(a, w0), _mm_mullo_epi16(b, w1)),
                        v4_128,
                    );
                    let pred = _mm_srli_epi16::<3>(s);
                    let ov = _mm_loadl_epi64(op.add(x) as *const __m128i);
                    let diff = _mm_abs_epi16(_mm_sub_epi16(ov, pred));
                    acc16_128 = _mm_add_epi16(acc16_128, _mm_unpacklo_epi64(diff, _mm_setzero_si128()));
                    x += 4;
                }
                while x < w {
                    let wt = i32::from(*wp.add(x));
                    let pred = (i32::from(*p0p.add(x)) * wt + i32::from(*p1p.add(x)) * (8 - wt) + 4) >> 3;
                    tail_sad += (i32::from(*op.add(x)) - pred).unsigned_abs() as u64;
                    x += 1;
                }
            }
            let sum32_256 = _mm256_madd_epi16(acc16_256, v1_256);
            let sum32_128 = _mm_add_epi32(
                _mm_add_epi32(
                    _mm256_castsi256_si128(sum32_256),
                    _mm256_extracti128_si256::<1>(sum32_256),
                ),
                _mm_madd_epi16(acc16_128, v1_128),
            );
            let h1 = _mm_add_epi32(sum32_128, _mm_srli_si128::<8>(sum32_128));
            let h2 = _mm_add_epi32(h1, _mm_srli_si128::<4>(h1));
            total += (_mm_cvtsi128_si32(h2) as u32) as u64 + tail_sad;
            y += blk_h;
        }
        total
    }

    #[allow(clippy::too_many_arguments)]
    pub fn awp_blended_sad(
        orig: &[Pel],
        orig_stride: usize,
        p0: &[Pel],
        p1: &[Pel],
        w_y: &[u8],
        w: usize,
        h: usize,
    ) -> u64 {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { awp_blended_sad_avx2(orig, orig_stride, p0, p1, w_y, w, h) }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn awp_blend_plane_avx2(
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
        let v8_256 = _mm256_set1_epi16(8);
        let v4_256 = _mm256_set1_epi16(4);
        let v8_128 = _mm_set1_epi16(8);
        let v4_128 = _mm_set1_epi16(4);
        for y in 0..ph {
            let p0 = pred0.as_ptr().add(y * s0);
            let p1 = pred1.as_ptr().add(y * s1);
            let dp = dst.as_mut_ptr().add(y * ds);
            let wp = weights.as_ptr().add(y * pw);
            let mut x = 0usize;
            while x + 16 <= pw {
                let w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(wp.add(x) as *const __m128i));
                let w1 = _mm256_sub_epi16(v8_256, w0);
                let a = _mm256_loadu_si256(p0.add(x) as *const __m256i);
                let b = _mm256_loadu_si256(p1.add(x) as *const __m256i);
                let s = _mm256_add_epi16(_mm256_add_epi16(_mm256_mullo_epi16(a, w0), _mm256_mullo_epi16(b, w1)), v4_256);
                _mm256_storeu_si256(dp.add(x) as *mut __m256i, _mm256_srli_epi16::<3>(s));
                x += 16;
            }
            while x + 8 <= pw {
                let w0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(wp.add(x) as *const __m128i));
                let w1 = _mm_sub_epi16(v8_128, w0);
                let a = _mm_loadu_si128(p0.add(x) as *const __m128i);
                let b = _mm_loadu_si128(p1.add(x) as *const __m128i);
                let s = _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(a, w0), _mm_mullo_epi16(b, w1)), v4_128);
                _mm_storeu_si128(dp.add(x) as *mut __m128i, _mm_srli_epi16::<3>(s));
                x += 8;
            }
            if x + 4 <= pw {
                let w_bytes = (wp.add(x) as *const i32).read_unaligned();
                let w0 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(w_bytes));
                let w1 = _mm_sub_epi16(v8_128, w0);
                let a = _mm_loadl_epi64(p0.add(x) as *const __m128i);
                let b = _mm_loadl_epi64(p1.add(x) as *const __m128i);
                let s = _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(a, w0), _mm_mullo_epi16(b, w1)), v4_128);
                _mm_storel_epi64(dp.add(x) as *mut __m128i, _mm_srli_epi16::<3>(s));
                x += 4;
            }
            while x < pw {
                let wt = i32::from(*wp.add(x));
                *dp.add(x) = ((i32::from(*p0.add(x)) * wt + i32::from(*p1.add(x)) * (8 - wt) + 4) >> 3) as Pel;
                x += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn apply_bgc_block_strided_avx2(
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
        let max_pel = (1i32 << bit_depth) - 1;
        let idx1 = (bgc_idx & 1) != 0;
        let vz_256 = _mm256_setzero_si256();
        let vm_256 = _mm256_set1_epi16(max_pel as i16);
        let vz_128 = _mm_setzero_si128();
        let vm_128 = _mm_set1_epi16(max_pel as i16);
        for y in 0..h {
            let p0 = pred_l0.as_ptr().add(y * s0);
            let p1 = pred_l1.as_ptr().add(y * s1);
            let cp = pred_comb.as_mut_ptr().add(y * sc);
            let mut x = 0usize;
            while x + 16 <= w {
                let a = _mm256_loadu_si256(p0.add(x) as *const __m256i);
                let b = _mm256_loadu_si256(p1.add(x) as *const __m256i);
                let diff = if idx1 { _mm256_sub_epi16(a, b) } else { _mm256_sub_epi16(b, a) };
                let g = _mm256_srai_epi16::<3>(diff);
                let c = _mm256_loadu_si256(cp.add(x) as *const __m256i);
                let out = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(c, g), vz_256), vm_256);
                _mm256_storeu_si256(cp.add(x) as *mut __m256i, out);
                x += 16;
            }
            while x + 8 <= w {
                let a = _mm_loadu_si128(p0.add(x) as *const __m128i);
                let b = _mm_loadu_si128(p1.add(x) as *const __m128i);
                let diff = if idx1 { _mm_sub_epi16(a, b) } else { _mm_sub_epi16(b, a) };
                let g = _mm_srai_epi16::<3>(diff);
                let c = _mm_loadu_si128(cp.add(x) as *const __m128i);
                let out = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(c, g), vz_128), vm_128);
                _mm_storeu_si128(cp.add(x) as *mut __m128i, out);
                x += 8;
            }
            if x + 4 <= w {
                let a = _mm_loadl_epi64(p0.add(x) as *const __m128i);
                let b = _mm_loadl_epi64(p1.add(x) as *const __m128i);
                let diff = if idx1 { _mm_sub_epi16(a, b) } else { _mm_sub_epi16(b, a) };
                let g = _mm_srai_epi16::<3>(diff);
                let c = _mm_loadl_epi64(cp.add(x) as *const __m128i);
                let out = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(c, g), vz_128), vm_128);
                _mm_storel_epi64(cp.add(x) as *mut __m128i, out);
                x += 4;
            }
            while x < w {
                let a = i32::from(*p0.add(x));
                let b = i32::from(*p1.add(x));
                let g = if idx1 { (a - b) >> 3 } else { (b - a) >> 3 };
                *cp.add(x) = super::clip3(0, max_pel, i32::from(*cp.add(x)) + g) as Pel;
                x += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn bi_pred_avg_bgc_avx2(
        dst_p0: &mut [Pel],
        s0: usize,
        p1_buf: &[Pel],
        s1: usize,
        w: usize,
        h: usize,
        bgc_idx: u8,
        bit_depth: i32,
    ) {
        let max_pel = (1i32 << bit_depth) - 1;
        let idx1 = (bgc_idx & 1) != 0;
        let vz_256 = _mm256_setzero_si256();
        let vm_256 = _mm256_set1_epi16(max_pel as i16);
        let vz_128 = _mm_setzero_si128();
        let vm_128 = _mm_set1_epi16(max_pel as i16);
        for y in 0..h {
            let p0 = dst_p0.as_mut_ptr().add(y * s0);
            let p1 = p1_buf.as_ptr().add(y * s1);
            let mut x = 0usize;
            while x + 16 <= w {
                let a = _mm256_loadu_si256(p0.add(x) as *const __m256i);
                let b = _mm256_loadu_si256(p1.add(x) as *const __m256i);
                let comb = _mm256_avg_epu16(a, b);
                let diff = if idx1 { _mm256_sub_epi16(a, b) } else { _mm256_sub_epi16(b, a) };
                let g = _mm256_srai_epi16::<3>(diff);
                let out = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(comb, g), vz_256), vm_256);
                _mm256_storeu_si256(p0.add(x) as *mut __m256i, out);
                x += 16;
            }
            while x + 8 <= w {
                let a = _mm_loadu_si128(p0.add(x) as *const __m128i);
                let b = _mm_loadu_si128(p1.add(x) as *const __m128i);
                let comb = _mm_avg_epu16(a, b);
                let diff = if idx1 { _mm_sub_epi16(a, b) } else { _mm_sub_epi16(b, a) };
                let g = _mm_srai_epi16::<3>(diff);
                let out = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(comb, g), vz_128), vm_128);
                _mm_storeu_si128(p0.add(x) as *mut __m128i, out);
                x += 8;
            }
            if x + 4 <= w {
                let a = _mm_loadl_epi64(p0.add(x) as *const __m128i);
                let b = _mm_loadl_epi64(p1.add(x) as *const __m128i);
                let comb = _mm_avg_epu16(a, b);
                let diff = if idx1 { _mm_sub_epi16(a, b) } else { _mm_sub_epi16(b, a) };
                let g = _mm_srai_epi16::<3>(diff);
                let out = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(comb, g), vz_128), vm_128);
                _mm_storel_epi64(p0.add(x) as *mut __m128i, out);
                x += 4;
            }
            while x < w {
                let a = i32::from(*p0.add(x));
                let b = i32::from(*p1.add(x));
                let comb = (a + b + 1) >> 1;
                let g = if idx1 { (a - b) >> 3 } else { (b - a) >> 3 };
                *p0.add(x) = super::clip3(0, max_pel, comb + g) as Pel;
                x += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn obmc_blend_top_avx2(
        dst: &mut [Pel],
        dst_stride: usize,
        obmc: &[Pel],
        obmc_stride: usize,
        weights: &[i32],
        w: usize,
        h: usize,
        max_pel: i32,
    ) {
        // Unsigned u16 math: max 64*1023 + 32 = 65504 <= u16::MAX (NO signed i16 shift!)
        let v32_128 = _mm_set1_epi16(32);
        let vm_128 = _mm_set1_epi16(max_pel as i16);
        let v32_256 = _mm256_set1_epi16(32);
        let vm_256 = _mm256_set1_epi16(max_pel as i16);
        for y in 0..h {
            let wt = weights[y];
            let inv_wt = 64 - wt;
            let dp = dst.as_mut_ptr().add(y * dst_stride);
            let op = obmc.as_ptr().add(y * obmc_stride);
            let mut x = 0usize;
            if w >= 16 {
                let vw0 = _mm256_set1_epi16(wt as i16);
                let vw1 = _mm256_set1_epi16(inv_wt as i16);
                while x + 16 <= w {
                    let a = _mm256_loadu_si256(dp.add(x) as *const __m256i);
                    let b = _mm256_loadu_si256(op.add(x) as *const __m256i);
                    let s = _mm256_add_epi16(_mm256_add_epi16(_mm256_mullo_epi16(a, vw0), _mm256_mullo_epi16(b, vw1)), v32_256);
                    _mm256_storeu_si256(dp.add(x) as *mut __m256i, _mm256_min_epu16(_mm256_srli_epi16::<6>(s), vm_256));
                    x += 16;
                }
            }
            if x + 8 <= w {
                let vw0 = _mm_set1_epi16(wt as i16);
                let vw1 = _mm_set1_epi16(inv_wt as i16);
                while x + 8 <= w {
                    let a = _mm_loadu_si128(dp.add(x) as *const __m128i);
                    let b = _mm_loadu_si128(op.add(x) as *const __m128i);
                    let s = _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(a, vw0), _mm_mullo_epi16(b, vw1)), v32_128);
                    _mm_storeu_si128(dp.add(x) as *mut __m128i, _mm_min_epu16(_mm_srli_epi16::<6>(s), vm_128));
                    x += 8;
                }
            }
            if x + 4 <= w {
                let vw0 = _mm_set1_epi16(wt as i16);
                let vw1 = _mm_set1_epi16(inv_wt as i16);
                let a = _mm_loadl_epi64(dp.add(x) as *const __m128i);
                let b = _mm_loadl_epi64(op.add(x) as *const __m128i);
                let s = _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(a, vw0), _mm_mullo_epi16(b, vw1)), v32_128);
                _mm_storel_epi64(dp.add(x) as *mut __m128i, _mm_min_epu16(_mm_srli_epi16::<6>(s), vm_128));
                x += 4;
            }
            while x < w {
                let v = (wt * i32::from(*dp.add(x)) + inv_wt * i32::from(*op.add(x)) + 32) >> 6;
                *dp.add(x) = super::clip3(0, max_pel, v) as Pel;
                x += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn obmc_blend_left_avx2(
        dst: &mut [Pel],
        dst_stride: usize,
        obmc: &[Pel],
        obmc_stride: usize,
        weights: &[i32],
        w: usize,
        h: usize,
        max_pel: i32,
    ) {
        // Unsigned u16 math: max 64*1023 + 32 = 65504 <= u16::MAX
        let v32_128 = _mm_set1_epi16(32);
        let v64_128 = _mm_set1_epi16(64);
        let vm_128 = _mm_set1_epi16(max_pel as i16);
        let v32_256 = _mm256_set1_epi16(32);
        let v64_256 = _mm256_set1_epi16(64);
        let vm_256 = _mm256_set1_epi16(max_pel as i16);
        for y in 0..h {
            let dp = dst.as_mut_ptr().add(y * dst_stride);
            let op = obmc.as_ptr().add(y * obmc_stride);
            let mut x = 0usize;
            while x + 16 <= w {
                let w_lo = _mm256_loadu_si256(weights.as_ptr().add(x) as *const __m256i);
                let w_hi = _mm256_loadu_si256(weights.as_ptr().add(x + 8) as *const __m256i);
                let vw0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(w_lo, w_hi));
                let vw1 = _mm256_sub_epi16(v64_256, vw0);
                let a = _mm256_loadu_si256(dp.add(x) as *const __m256i);
                let b = _mm256_loadu_si256(op.add(x) as *const __m256i);
                let s = _mm256_add_epi16(_mm256_add_epi16(_mm256_mullo_epi16(a, vw0), _mm256_mullo_epi16(b, vw1)), v32_256);
                _mm256_storeu_si256(dp.add(x) as *mut __m256i, _mm256_min_epu16(_mm256_srli_epi16::<6>(s), vm_256));
                x += 16;
            }
            while x + 8 <= w {
                let w_lo = _mm_loadu_si128(weights.as_ptr().add(x) as *const __m128i);
                let w_hi = _mm_loadu_si128(weights.as_ptr().add(x + 4) as *const __m128i);
                let vw0 = _mm_packs_epi32(w_lo, w_hi);
                let vw1 = _mm_sub_epi16(v64_128, vw0);
                let a = _mm_loadu_si128(dp.add(x) as *const __m128i);
                let b = _mm_loadu_si128(op.add(x) as *const __m128i);
                let s = _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(a, vw0), _mm_mullo_epi16(b, vw1)), v32_128);
                _mm_storeu_si128(dp.add(x) as *mut __m128i, _mm_min_epu16(_mm_srli_epi16::<6>(s), vm_128));
                x += 8;
            }
            if x + 4 <= w {
                let w_lo = _mm_loadu_si128(weights.as_ptr().add(x) as *const __m128i);
                let vw0 = _mm_packs_epi32(w_lo, w_lo);
                let vw1 = _mm_sub_epi16(v64_128, vw0);
                let a = _mm_loadl_epi64(dp.add(x) as *const __m128i);
                let b = _mm_loadl_epi64(op.add(x) as *const __m128i);
                let s = _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(a, vw0), _mm_mullo_epi16(b, vw1)), v32_128);
                _mm_storel_epi64(dp.add(x) as *mut __m128i, _mm_min_epu16(_mm_srli_epi16::<6>(s), vm_128));
                x += 4;
            }
            while x < w {
                let wt = weights[x];
                let inv_wt = 64 - wt;
                let v = (wt * i32::from(*dp.add(x)) + inv_wt * i32::from(*op.add(x)) + 32) >> 6;
                *dp.add(x) = super::clip3(0, max_pel, v) as Pel;
                x += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn bio_grad_2d_avx2(
        src: &[Pel],
        src_stride: usize,
        src_tl: usize,
        w: usize,
        h: usize,
        xf: usize,
        yf: usize,
        grad_x: &mut [i32],
        grad_y: &mut [i32],
        grad_stride: usize,
        tmp_mc: &mut [i32],
    ) {
        let tmp_h = h + 7;
        let tmp = &mut tmp_mc[..tmp_h * w];
        let pack2 = |a: i32, b: i32| -> i32 { (a & 0xFFFF) | (b << 16) };
        let mask16 = _mm256_set1_epi32(0xFFFF);
        let voff_h = _mm256_set1_epi32(2);
        let voff_v = _mm256_set1_epi32(8192);
        let voff_y0 = _mm256_set1_epi32(128);

        let gx_f = &super::B2_BIO_GRAD_FILTER[xf];
        let gxf01 = _mm256_set1_epi32(pack2(gx_f[0], gx_f[1]));
        let gxf23 = _mm256_set1_epi32(pack2(gx_f[2], gx_f[3]));
        let gxf45 = _mm256_set1_epi32(pack2(gx_f[4], gx_f[5]));
        let gxf67 = _mm256_set1_epi32(pack2(gx_f[6], gx_f[7]));
        for j in 0..tmp_h {
            let sptr = src.as_ptr().add(src_tl + j * src_stride);
            let tptr = tmp.as_mut_ptr().add(j * w);
            let mut i = 0usize;
            while i + 8 <= w {
                let sum = avx2::mc_8tap_h_8pel_i32(sptr.add(i), gxf01, gxf23, gxf45, gxf67);
                _mm256_storeu_si256(tptr.add(i) as *mut __m256i, _mm256_srai_epi32::<2>(_mm256_add_epi32(sum, voff_h)));
                i += 8;
            }
            while i < w {
                let p = sptr.add(i);
                let sum = gx_f[0] * i32::from(*p.sub(3)) + gx_f[1] * i32::from(*p.sub(2))
                    + gx_f[2] * i32::from(*p.sub(1)) + gx_f[3] * i32::from(*p)
                    + gx_f[4] * i32::from(*p.add(1)) + gx_f[5] * i32::from(*p.add(2))
                    + gx_f[6] * i32::from(*p.add(3)) + gx_f[7] * i32::from(*p.add(4));
                *tptr.add(i) = (sum + 2) >> 2;
                i += 1;
            }
        }
        if yf == 0 {
            for j in 0..h {
                let dptr = grad_x.as_mut_ptr().add(j * grad_stride);
                let tptr = tmp.as_ptr().add((j + 3) * w);
                let mut i = 0usize;
                while i + 8 <= w {
                    let v = _mm256_loadu_si256(tptr.add(i) as *const __m256i);
                    _mm256_storeu_si256(dptr.add(i) as *mut __m256i, _mm256_srai_epi32::<8>(_mm256_add_epi32(v, voff_y0)));
                    i += 8;
                }
                while i < w {
                    *dptr.add(i) = (*tptr.add(i) + 128) >> 8;
                    i += 1;
                }
            }
        } else {
            let fv = &super::B2_LUMA_FILTER[yf];
            let fv01 = _mm256_set1_epi32(pack2(fv[0], fv[1]));
            let fv23 = _mm256_set1_epi32(pack2(fv[2], fv[3]));
            let fv45 = _mm256_set1_epi32(pack2(fv[4], fv[5]));
            let fv67 = _mm256_set1_epi32(pack2(fv[6], fv[7]));
            for j in 0..h {
                let dptr = grad_x.as_mut_ptr().add(j * grad_stride);
                let t0 = tmp.as_ptr().add(j * w);
                let mut i = 0usize;
                while i + 8 <= w {
                    let p01 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(w + i) as *const __m256i)));
                    let p23 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(2 * w + i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(3 * w + i) as *const __m256i)));
                    let p45 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(4 * w + i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(5 * w + i) as *const __m256i)));
                    let p67 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(6 * w + i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(7 * w + i) as *const __m256i)));
                    let sum = _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_madd_epi16(p01, fv01), _mm256_madd_epi16(p23, fv23)),
                        _mm256_add_epi32(_mm256_madd_epi16(p45, fv45), _mm256_madd_epi16(p67, fv67)),
                    );
                    _mm256_storeu_si256(dptr.add(i) as *mut __m256i, _mm256_srai_epi32::<14>(_mm256_add_epi32(sum, voff_v)));
                    i += 8;
                }
                while i < w {
                    let mut sum = 0i32;
                    for k in 0..8usize {
                        sum += fv[k] * *t0.add(k * w + i);
                    }
                    *dptr.add(i) = (sum + 8192) >> 14;
                    i += 1;
                }
            }
        }

        if xf == 0 {
            for j in 0..tmp_h {
                let sptr = src.as_ptr().add(src_tl + j * src_stride);
                let tptr = tmp.as_mut_ptr().add(j * w);
                let mut i = 0usize;
                while i + 8 <= w {
                    let v = _mm256_cvtepu16_epi32(_mm_loadu_si128(sptr.add(i) as *const __m128i));
                    _mm256_storeu_si256(tptr.add(i) as *mut __m256i, _mm256_slli_epi32::<4>(v));
                    i += 8;
                }
                while i < w {
                    *tptr.add(i) = i32::from(*sptr.add(i)) << 4;
                    i += 1;
                }
            }
        } else {
            let fh = &super::B2_LUMA_FILTER[xf];
            let fh01 = _mm256_set1_epi32(pack2(fh[0], fh[1]));
            let fh23 = _mm256_set1_epi32(pack2(fh[2], fh[3]));
            let fh45 = _mm256_set1_epi32(pack2(fh[4], fh[5]));
            let fh67 = _mm256_set1_epi32(pack2(fh[6], fh[7]));
            for j in 0..tmp_h {
                let sptr = src.as_ptr().add(src_tl + j * src_stride);
                let tptr = tmp.as_mut_ptr().add(j * w);
                let mut i = 0usize;
                while i + 8 <= w {
                    let sum = avx2::mc_8tap_h_8pel_i32(sptr.add(i), fh01, fh23, fh45, fh67);
                    _mm256_storeu_si256(tptr.add(i) as *mut __m256i, _mm256_srai_epi32::<2>(_mm256_add_epi32(sum, voff_h)));
                    i += 8;
                }
                while i < w {
                    let p = sptr.add(i);
                    let sum = fh[0] * i32::from(*p.sub(3)) + fh[1] * i32::from(*p.sub(2))
                        + fh[2] * i32::from(*p.sub(1)) + fh[3] * i32::from(*p)
                        + fh[4] * i32::from(*p.add(1)) + fh[5] * i32::from(*p.add(2))
                        + fh[6] * i32::from(*p.add(3)) + fh[7] * i32::from(*p.add(4));
                    *tptr.add(i) = (sum + 2) >> 2;
                    i += 1;
                }
            }
        }
        let gy_f = &super::B2_BIO_GRAD_FILTER[yf];
        let gyf01 = _mm256_set1_epi32(pack2(gy_f[0], gy_f[1]));
        let gyf23 = _mm256_set1_epi32(pack2(gy_f[2], gy_f[3]));
        let gyf45 = _mm256_set1_epi32(pack2(gy_f[4], gy_f[5]));
        let gyf67 = _mm256_set1_epi32(pack2(gy_f[6], gy_f[7]));
        for j in 0..h {
            let dptr = grad_y.as_mut_ptr().add(j * grad_stride);
            let t0 = tmp.as_ptr().add(j * w);
            let mut i = 0usize;
            while i + 8 <= w {
                let p01 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(w + i) as *const __m256i)));
                let p23 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(2 * w + i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(3 * w + i) as *const __m256i)));
                let p45 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(4 * w + i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(5 * w + i) as *const __m256i)));
                let p67 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(6 * w + i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(7 * w + i) as *const __m256i)));
                let sum = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(p01, gyf01), _mm256_madd_epi16(p23, gyf23)),
                    _mm256_add_epi32(_mm256_madd_epi16(p45, gyf45), _mm256_madd_epi16(p67, gyf67)),
                );
                _mm256_storeu_si256(dptr.add(i) as *mut __m256i, _mm256_srai_epi32::<14>(_mm256_add_epi32(sum, voff_v)));
                i += 8;
            }
            while i < w {
                let mut sum = 0i32;
                for k in 0..8usize {
                    sum += gy_f[k] * *t0.add(k * w + i);
                }
                *dptr.add(i) = (sum + 8192) >> 14;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn apply_bio_block_avx2(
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
        const LIMIT_BIO: i64 = 768;
        const DENOM_BIO: i64 = 2;
        let max_pel = (1i32 << bit_depth) - 1;
        let v32 = _mm_set1_epi32(32);
        let v1 = _mm_set1_epi32(1);
        let vz = _mm_setzero_si128();
        let vm = _mm_set1_epi32(max_pel);
        let v_lim = _mm256_set1_epi32(8191);
        let v_nlim = _mm256_set1_epi32(-8191);

        for by in (0..h).step_by(4) {
            for bx in (0..w).step_by(4) {
                // Load 4x4 subblock (16 pixels) into 2 __m256i registers per array
                let load_4x4_i32 = |ptr: *const i32, st: usize| -> (__m256i, __m256i) {
                    let r0 = _mm_loadu_si128(ptr as *const __m128i);
                    let r1 = _mm_loadu_si128(ptr.add(st) as *const __m128i);
                    let r2 = _mm_loadu_si128(ptr.add(2 * st) as *const __m128i);
                    let r3 = _mm_loadu_si128(ptr.add(3 * st) as *const __m128i);
                    (_mm256_set_m128i(r1, r0), _mm256_set_m128i(r3, r2))
                };
                let (gx0_a, gx0_b) = load_4x4_i32(grad_x_l0.as_ptr().add(by * grad_stride + bx), grad_stride);
                let (gx1_a, gx1_b) = load_4x4_i32(grad_x_l1.as_ptr().add(by * grad_stride + bx), grad_stride);
                let (gy0_a, gy0_b) = load_4x4_i32(grad_y_l0.as_ptr().add(by * grad_stride + bx), grad_stride);
                let (gy1_a, gy1_b) = load_4x4_i32(grad_y_l1.as_ptr().add(by * grad_stride + bx), grad_stride);
                let gx_a = _mm256_add_epi32(gx0_a, gx1_a);
                let gx_b = _mm256_add_epi32(gx0_b, gx1_b);
                let gy_a = _mm256_add_epi32(gy0_a, gy1_a);
                let gy_b = _mm256_add_epi32(gy0_b, gy1_b);

                // Safe fast path when |gx|, |gy| <= 8191 (guaranteed for all normative 8/10-bit inputs)
                let out_x = _mm256_or_si256(
                    _mm256_or_si256(_mm256_cmpgt_epi32(gx_a, v_lim), _mm256_cmpgt_epi32(v_nlim, gx_a)),
                    _mm256_or_si256(_mm256_cmpgt_epi32(gx_b, v_lim), _mm256_cmpgt_epi32(v_nlim, gx_b)),
                );
                let out_y = _mm256_or_si256(
                    _mm256_or_si256(_mm256_cmpgt_epi32(gy_a, v_lim), _mm256_cmpgt_epi32(v_nlim, gy_a)),
                    _mm256_or_si256(_mm256_cmpgt_epi32(gy_b, v_lim), _mm256_cmpgt_epi32(v_nlim, gy_b)),
                );
                if _mm256_testz_si256(_mm256_or_si256(out_x, out_y), _mm256_set1_epi32(-1)) == 0 {
                    let (mut t1, mut t2, mut t3, mut t4, mut t5) = (0i64, 0i64, 0i64, 0i64, 0i64);
                    for j in by..(by + 4) {
                        for i in bx..(bx + 4) {
                            let t = i64::from(pred_l0[j * s0 + i]) - i64::from(pred_l1[j * s1 + i]);
                            let gx = i64::from(grad_x_l0[j * grad_stride + i]) + i64::from(grad_x_l1[j * grad_stride + i]);
                            let gy = i64::from(grad_y_l0[j * grad_stride + i]) + i64::from(grad_y_l1[j * grad_stride + i]);
                            t1 += gx * gx;
                            t2 += gx * gy;
                            t3 += -gx * t;
                            t4 += gy * gy;
                            t5 += -gy * t;
                        }
                    }
                    let vx = if t1 > DENOM_BIO { ((t3 << 5) >> (63 - ((t1 + DENOM_BIO) as u64).leading_zeros())).clamp(-LIMIT_BIO, LIMIT_BIO) } else { 0 };
                    let vy = if t4 > DENOM_BIO { (((t5 << 6) - vx * t2) >> (63 - (((t4 + DENOM_BIO) << 1) as u64).leading_zeros())).clamp(-LIMIT_BIO, LIMIT_BIO) } else { 0 };
                    for j in by..(by + 4) {
                        for i in bx..(bx + 4) {
                            let dgx = i64::from(grad_x_l0[j * grad_stride + i]) - i64::from(grad_x_l1[j * grad_stride + i]);
                            let dgy = i64::from(grad_y_l0[j * grad_stride + i]) - i64::from(grad_y_l1[j * grad_stride + i]);
                            let raw_b = vx * dgx + vy * dgy;
                            let b = if raw_b > 0 { (raw_b + 32) >> 6 } else { -((-raw_b + 32) >> 6) };
                            let val = (i64::from(pred_l0[j * s0 + i]) + i64::from(pred_l1[j * s1 + i]) + b + 1) >> 1;
                            dst[j * dst_stride + i] = super::clip3(0, max_pel, val as i32) as Pel;
                        }
                    }
                    continue;
                }

                let p0_0 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l0.as_ptr().add(by * s0 + bx) as *const __m128i));
                let p0_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l0.as_ptr().add((by + 1) * s0 + bx) as *const __m128i));
                let p0_2 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l0.as_ptr().add((by + 2) * s0 + bx) as *const __m128i));
                let p0_3 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l0.as_ptr().add((by + 3) * s0 + bx) as *const __m128i));
                let p1_0 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l1.as_ptr().add(by * s1 + bx) as *const __m128i));
                let p1_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l1.as_ptr().add((by + 1) * s1 + bx) as *const __m128i));
                let p1_2 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l1.as_ptr().add((by + 2) * s1 + bx) as *const __m128i));
                let p1_3 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l1.as_ptr().add((by + 3) * s1 + bx) as *const __m128i));

                let nt_a = _mm256_sub_epi32(_mm256_set_m128i(p1_1, p1_0), _mm256_set_m128i(p0_1, p0_0));
                let nt_b = _mm256_sub_epi32(_mm256_set_m128i(p1_3, p1_2), _mm256_set_m128i(p0_3, p0_2));

                let gx_p = _mm256_packs_epi32(gx_a, gx_b);
                let gy_p = _mm256_packs_epi32(gy_a, gy_b);
                let nt_p = _mm256_packs_epi32(nt_a, nt_b);

                let t1 = hsum_i32_to_i64(_mm256_madd_epi16(gx_p, gx_p));
                let t2 = hsum_i32_to_i64(_mm256_madd_epi16(gx_p, gy_p));
                let t3 = hsum_i32_to_i64(_mm256_madd_epi16(gx_p, nt_p));
                let t4 = hsum_i32_to_i64(_mm256_madd_epi16(gy_p, gy_p));
                let t5 = hsum_i32_to_i64(_mm256_madd_epi16(gy_p, nt_p));

                let vx = if t1 > DENOM_BIO {
                    let sh = 63 - ((t1 + DENOM_BIO) as u64).leading_zeros();
                    ((t3 << 5) >> sh).clamp(-LIMIT_BIO, LIMIT_BIO)
                } else {
                    0
                };
                let vy = if t4 > DENOM_BIO {
                    let sh = 63 - (((t4 + DENOM_BIO) << 1) as u64).leading_zeros();
                    (((t5 << 6) - vx * t2) >> sh).clamp(-LIMIT_BIO, LIMIT_BIO)
                } else {
                    0
                };
                let v_vx = _mm_set1_epi32(vx as i32);
                let v_vy = _mm_set1_epi32(vy as i32);
                let p0_rows = [p0_0, p0_1, p0_2, p0_3];
                let p1_rows = [p1_0, p1_1, p1_2, p1_3];
                for r in 0..4usize {
                    let rg = (by + r) * grad_stride + bx;
                    let dgx = _mm_sub_epi32(
                        _mm_loadu_si128(grad_x_l0.as_ptr().add(rg) as *const __m128i),
                        _mm_loadu_si128(grad_x_l1.as_ptr().add(rg) as *const __m128i),
                    );
                    let dgy = _mm_sub_epi32(
                        _mm_loadu_si128(grad_y_l0.as_ptr().add(rg) as *const __m128i),
                        _mm_loadu_si128(grad_y_l1.as_ptr().add(rg) as *const __m128i),
                    );
                    let raw_b = _mm_add_epi32(_mm_mullo_epi32(v_vx, dgx), _mm_mullo_epi32(v_vy, dgy));
                    let b = _mm_sign_epi32(_mm_srai_epi32::<6>(_mm_add_epi32(_mm_abs_epi32(raw_b), v32)), raw_b);
                    let val = _mm_srai_epi32::<1>(_mm_add_epi32(_mm_add_epi32(p0_rows[r], p1_rows[r]), _mm_add_epi32(b, v1)));
                    let clamped = _mm_min_epi32(_mm_max_epi32(val, vz), vm);
                    _mm_storel_epi64(dst.as_mut_ptr().add((by + r) * dst_stride + bx) as *mut __m128i, _mm_packus_epi32(clamped, clamped));
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn dmvr_sad_21_avx2(
        win_l0: &[Pel],
        win_l1: &[Pel],
        search_w: usize,
        sub_w: usize,
        sub_h: usize,
    ) -> [[i32; 5]; 5] {
        const SEARCH_START: i32 = 5;
        let mut sad_mat = [[i32::MAX; 5]; 5];
        for &(dx, dy) in &crate::tables::AVS3_DMVR_SEARCH_POS {
            let y0_base = (SEARCH_START + dy) as usize;
            let y1_base = (SEARCH_START - dy) as usize;
            let x0_base = (SEARCH_START + dx) as usize;
            let x1_base = (SEARCH_START - dx) as usize;
            let sad = if sub_w == 16 && sub_h <= 16 {
                let mut acc = _mm256_setzero_si256();
                for y in 0..sub_h {
                    let p0 = win_l0.as_ptr().add((y0_base + y) * search_w + x0_base);
                    let p1 = win_l1.as_ptr().add((y1_base + y) * search_w + x1_base);
                    let d = _mm256_sub_epi16(
                        _mm256_loadu_si256(p0 as *const __m256i),
                        _mm256_loadu_si256(p1 as *const __m256i),
                    );
                    acc = _mm256_add_epi16(acc, _mm256_abs_epi16(d));
                }
                let lo = _mm256_castsi256_si128(acc);
                let hi = _mm256_extracti128_si256::<1>(acc);
                let s16 = _mm_add_epi16(lo, hi);
                let mut buf = [0u16; 8];
                _mm_storeu_si128(buf.as_mut_ptr() as *mut __m128i, s16);
                buf.iter().map(|&v| i32::from(v)).sum()
            } else if sub_w == 8 && sub_h <= 16 {
                let mut acc = _mm_setzero_si128();
                for y in 0..sub_h {
                    let p0 = win_l0.as_ptr().add((y0_base + y) * search_w + x0_base);
                    let p1 = win_l1.as_ptr().add((y1_base + y) * search_w + x1_base);
                    let d = _mm_sub_epi16(
                        _mm_loadu_si128(p0 as *const __m128i),
                        _mm_loadu_si128(p1 as *const __m128i),
                    );
                    acc = _mm_add_epi16(acc, _mm_abs_epi16(d));
                }
                let mut buf = [0u16; 8];
                _mm_storeu_si128(buf.as_mut_ptr() as *mut __m128i, acc);
                buf.iter().map(|&v| i32::from(v)).sum()
            } else if sub_w == 4 && sub_h <= 16 {
                let mut acc = _mm_setzero_si128();
                for y in 0..sub_h {
                    let p0 = win_l0.as_ptr().add((y0_base + y) * search_w + x0_base);
                    let p1 = win_l1.as_ptr().add((y1_base + y) * search_w + x1_base);
                    let d = _mm_sub_epi16(
                        _mm_loadl_epi64(p0 as *const __m128i),
                        _mm_loadl_epi64(p1 as *const __m128i),
                    );
                    acc = _mm_add_epi16(acc, _mm_abs_epi16(d));
                }
                let mut buf = [0u16; 4];
                _mm_storel_epi64(buf.as_mut_ptr() as *mut __m128i, acc);
                buf.iter().map(|&v| i32::from(v)).sum()
            } else {
                let mut s = 0i32;
                for y in 0..sub_h {
                    let r0 = (y0_base + y) * search_w + x0_base;
                    let r1 = (y1_base + y) * search_w + x1_base;
                    for x in 0..sub_w {
                        s += (i32::from(win_l0[r0 + x]) - i32::from(win_l1[r1 + x])).abs();
                    }
                }
                s
            };
            sad_mat[(dx + 2) as usize][(dy + 2) as usize] = sad;
        }
        sad_mat
    }

    #[allow(clippy::too_many_arguments)]
    pub fn awp_blend_plane(pred0: &[Pel], s0: usize, pred1: &[Pel], s1: usize, dst: &mut [Pel], ds: usize, weights: &[u8], pw: usize, ph: usize) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { awp_blend_plane_avx2(pred0, s0, pred1, s1, dst, ds, weights, pw, ph) };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_bgc_block_strided(pred_l0: &[Pel], s0: usize, pred_l1: &[Pel], s1: usize, pred_comb: &mut [Pel], sc: usize, w: usize, h: usize, bgc_idx: u8, bit_depth: i32) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { apply_bgc_block_strided_avx2(pred_l0, s0, pred_l1, s1, pred_comb, sc, w, h, bgc_idx, bit_depth) };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bi_pred_avg_bgc(dst_p0: &mut [Pel], s0: usize, p1_buf: &[Pel], s1: usize, w: usize, h: usize, bgc_idx: u8, bit_depth: i32) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { bi_pred_avg_bgc_avx2(dst_p0, s0, p1_buf, s1, w, h, bgc_idx, bit_depth) };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn obmc_blend_top(dst: &mut [Pel], dst_stride: usize, obmc: &[Pel], obmc_stride: usize, weights: &[i32], w: usize, h: usize, max_pel: i32) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { obmc_blend_top_avx2(dst, dst_stride, obmc, obmc_stride, weights, w, h, max_pel) };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn obmc_blend_left(dst: &mut [Pel], dst_stride: usize, obmc: &[Pel], obmc_stride: usize, weights: &[i32], w: usize, h: usize, max_pel: i32) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { obmc_blend_left_avx2(dst, dst_stride, obmc, obmc_stride, weights, w, h, max_pel) };
    }

    #[target_feature(enable = "avx2")]
    unsafe fn bio_grad_2d_4wide_sse41(
        src: &[Pel],
        src_stride: usize,
        src_tl: usize,
        h: usize,
        xf: usize,
        yf: usize,
        grad_x: &mut [i32],
        grad_y: &mut [i32],
        grad_stride: usize,
        tmp_mc: &mut [i32],
    ) {
        let tmp_h = h + 7;
        let tmp = &mut tmp_mc[..tmp_h * 4];
        let pack2 = |a: i32, b: i32| -> i32 { (a & 0xFFFF) | (b << 16) };
        let m16 = _mm_set1_epi32(0xFFFF);
        let h_tap4 = |sptr: *const u16, f01: __m128i, f23: __m128i, f45: __m128i, f67: __m128i| -> __m128i {
            let v0 = _mm_cvtepu16_epi32(_mm_loadl_epi64(sptr.sub(3) as *const __m128i));
            let v1 = _mm_cvtepu16_epi32(_mm_loadl_epi64(sptr.sub(2) as *const __m128i));
            let v2 = _mm_cvtepu16_epi32(_mm_loadl_epi64(sptr.sub(1) as *const __m128i));
            let v3 = _mm_cvtepu16_epi32(_mm_loadl_epi64(sptr as *const __m128i));
            let v4 = _mm_cvtepu16_epi32(_mm_loadl_epi64(sptr.add(1) as *const __m128i));
            let v5 = _mm_cvtepu16_epi32(_mm_loadl_epi64(sptr.add(2) as *const __m128i));
            let v6 = _mm_cvtepu16_epi32(_mm_loadl_epi64(sptr.add(3) as *const __m128i));
            let v7 = _mm_cvtepu16_epi32(_mm_loadl_epi64(sptr.add(4) as *const __m128i));
            let p01 = _mm_or_si128(v0, _mm_slli_epi32::<16>(v1));
            let p23 = _mm_or_si128(v2, _mm_slli_epi32::<16>(v3));
            let p45 = _mm_or_si128(v4, _mm_slli_epi32::<16>(v5));
            let p67 = _mm_or_si128(v6, _mm_slli_epi32::<16>(v7));
            _mm_add_epi32(
                _mm_add_epi32(_mm_madd_epi16(p01, f01), _mm_madd_epi16(p23, f23)),
                _mm_add_epi32(_mm_madd_epi16(p45, f45), _mm_madd_epi16(p67, f67)),
            )
        };
        let v_tap4 = |t0: *const i32, f01: __m128i, f23: __m128i, f45: __m128i, f67: __m128i| -> __m128i {
            let p01 = _mm_or_si128(_mm_and_si128(_mm_loadu_si128(t0 as *const __m128i), m16), _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(4) as *const __m128i)));
            let p23 = _mm_or_si128(_mm_and_si128(_mm_loadu_si128(t0.add(8) as *const __m128i), m16), _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(12) as *const __m128i)));
            let p45 = _mm_or_si128(_mm_and_si128(_mm_loadu_si128(t0.add(16) as *const __m128i), m16), _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(20) as *const __m128i)));
            let p67 = _mm_or_si128(_mm_and_si128(_mm_loadu_si128(t0.add(24) as *const __m128i), m16), _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(28) as *const __m128i)));
            _mm_add_epi32(
                _mm_add_epi32(_mm_madd_epi16(p01, f01), _mm_madd_epi16(p23, f23)),
                _mm_add_epi32(_mm_madd_epi16(p45, f45), _mm_madd_epi16(p67, f67)),
            )
        };
        let voff2 = _mm_set1_epi32(2);
        let voff128 = _mm_set1_epi32(128);
        let voff8192 = _mm_set1_epi32(8192);
        let gx_f = &super::B2_BIO_GRAD_FILTER[xf];
        let (g01, g23, g45, g67) = (_mm_set1_epi32(pack2(gx_f[0], gx_f[1])), _mm_set1_epi32(pack2(gx_f[2], gx_f[3])), _mm_set1_epi32(pack2(gx_f[4], gx_f[5])), _mm_set1_epi32(pack2(gx_f[6], gx_f[7])));
        for j in 0..tmp_h {
            let sum = h_tap4(src.as_ptr().add(src_tl + j * src_stride), g01, g23, g45, g67);
            _mm_storeu_si128(tmp.as_mut_ptr().add(j * 4) as *mut __m128i, _mm_srai_epi32::<2>(_mm_add_epi32(sum, voff2)));
        }
        if yf == 0 {
            for j in 0..h {
                let v = _mm_loadu_si128(tmp.as_ptr().add((j + 3) * 4) as *const __m128i);
                _mm_storeu_si128(grad_x.as_mut_ptr().add(j * grad_stride) as *mut __m128i, _mm_srai_epi32::<8>(_mm_add_epi32(v, voff128)));
            }
        } else {
            let fv = &super::B2_LUMA_FILTER[yf];
            let (f01, f23, f45, f67) = (_mm_set1_epi32(pack2(fv[0], fv[1])), _mm_set1_epi32(pack2(fv[2], fv[3])), _mm_set1_epi32(pack2(fv[4], fv[5])), _mm_set1_epi32(pack2(fv[6], fv[7])));
            for j in 0..h {
                let sum = v_tap4(tmp.as_ptr().add(j * 4), f01, f23, f45, f67);
                _mm_storeu_si128(grad_x.as_mut_ptr().add(j * grad_stride) as *mut __m128i, _mm_srai_epi32::<14>(_mm_add_epi32(sum, voff8192)));
            }
        }
        if xf == 0 {
            for j in 0..tmp_h {
                let v = _mm_cvtepu16_epi32(_mm_loadl_epi64(src.as_ptr().add(src_tl + j * src_stride) as *const __m128i));
                _mm_storeu_si128(tmp.as_mut_ptr().add(j * 4) as *mut __m128i, _mm_slli_epi32::<4>(v));
            }
        } else {
            let fh = &super::B2_LUMA_FILTER[xf];
            let (f01, f23, f45, f67) = (_mm_set1_epi32(pack2(fh[0], fh[1])), _mm_set1_epi32(pack2(fh[2], fh[3])), _mm_set1_epi32(pack2(fh[4], fh[5])), _mm_set1_epi32(pack2(fh[6], fh[7])));
            for j in 0..tmp_h {
                let sum = h_tap4(src.as_ptr().add(src_tl + j * src_stride), f01, f23, f45, f67);
                _mm_storeu_si128(tmp.as_mut_ptr().add(j * 4) as *mut __m128i, _mm_srai_epi32::<2>(_mm_add_epi32(sum, voff2)));
            }
        }
        let gy_f = &super::B2_BIO_GRAD_FILTER[yf];
        let (f01, f23, f45, f67) = (_mm_set1_epi32(pack2(gy_f[0], gy_f[1])), _mm_set1_epi32(pack2(gy_f[2], gy_f[3])), _mm_set1_epi32(pack2(gy_f[4], gy_f[5])), _mm_set1_epi32(pack2(gy_f[6], gy_f[7])));
        for j in 0..h {
            let sum = v_tap4(tmp.as_ptr().add(j * 4), f01, f23, f45, f67);
            _mm_storeu_si128(grad_y.as_mut_ptr().add(j * grad_stride) as *mut __m128i, _mm_srai_epi32::<14>(_mm_add_epi32(sum, voff8192)));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bio_grad_2d(src: &[Pel], src_stride: usize, src_tl: usize, w: usize, h: usize, xf: usize, yf: usize, grad_x: &mut [i32], grad_y: &mut [i32], grad_stride: usize, tmp_mc: &mut [i32]) {
        if w == 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true (SSE4.1 implied).
            unsafe { bio_grad_2d_4wide_sse41(src, src_stride, src_tl, h, xf, yf, grad_x, grad_y, grad_stride, tmp_mc) };
        } else {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
            unsafe { bio_grad_2d_avx2(src, src_stride, src_tl, w, h, xf, yf, grad_x, grad_y, grad_stride, tmp_mc) };
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_bio_block(pred_l0: &[Pel], s0: usize, pred_l1: &[Pel], s1: usize, grad_x_l0: &[i32], grad_y_l0: &[i32], grad_x_l1: &[i32], grad_y_l1: &[i32], grad_stride: usize, dst: &mut [Pel], dst_stride: usize, w: usize, h: usize, bit_depth: i32) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { apply_bio_block_avx2(pred_l0, s0, pred_l1, s1, grad_x_l0, grad_y_l0, grad_x_l1, grad_y_l1, grad_stride, dst, dst_stride, w, h, bit_depth) };
    }

    pub fn dmvr_sad_21(win_l0: &[Pel], win_l1: &[Pel], search_w: usize, sub_w: usize, sub_h: usize) -> [[i32; 5]; 5] {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2` is true.
        unsafe { dmvr_sad_21_avx2(win_l0, win_l1, search_w, sub_w, sub_h) }
    }
}

/* =========================================================================
 * x86_64 AVX2 + VNNI (VEX-encoded `vpdpwssd` / `vpdpwuud` / `vpdpwusd` / `vpdpbssd`)
 * ========================================================================= */


/* =========================================================================
 * Stage C: Tier 3 Zero-Transpose, Zero-Spill `global_asm!` Transform Engine
 * (`extern "sysv64"`, Windows COFF-clean, VEX-only `{vex} vpdpwssd`, `vzeroupper`)
 * ========================================================================= */

#[cfg(target_arch = "x86_64")]
mod stage_c_tr {
    use crate::transform::{get_tr_matrix, TrType};
    use std::sync::OnceLock;

    #[repr(C, align(32))]
    struct Align32<T>(T);

    /// Forward 4x4 DCT-2 pair constants: `[A: 8x i16, B: 8x i16]`.
    static FWD_DCT2_4_AB: Align32<[i16; 16]> = Align32([
        32, 32, 42, 17, 32, -32, 17, -42,
        32, 32, -17, -42, -32, 32, 42, -17,
    ]);

    /// Inverse 4x4 DCT-2^T pair constants: `[A: 8x i16, B: 8x i16]`.
    static INV_DCT2_4_AB: Align32<[i16; 16]> = Align32([
        32, 42, 32, 17, 32, -17, 32, -42,
        32, 17, -32, -42, -32, 42, 32, -17,
    ]);

    /// Forward 8x8 DCT-2 pair constants: 4 YMM vectors (`p=0..4`, lane `k=0..8` = `(M[k,2p], M[k,2p+1])`).
    const fn build_fwd_dct2_8_pairs() -> [i16; 64] {
        let m: [[i16; 8]; 8] = [
            [32, 32, 32, 32, 32, 32, 32, 32],
            [44, 38, 25, 9, -9, -25, -38, -44],
            [42, 17, -17, -42, -42, -17, 17, 42],
            [38, -9, -44, -25, 25, 44, 9, -38],
            [32, -32, -32, 32, 32, -32, -32, 32],
            [25, -44, 9, 38, -38, -9, 44, -25],
            [17, -42, 42, -17, -17, 42, -42, 17],
            [9, -25, 38, -44, 44, -38, 25, -9],
        ];
        let mut out = [0i16; 64];
        let mut p = 0;
        while p < 4 {
            let mut k = 0;
            while k < 8 {
                out[p * 16 + k * 2] = m[k][2 * p];
                out[p * 16 + k * 2 + 1] = m[k][2 * p + 1];
                k += 1;
            }
            p += 1;
        }
        out
    }

    /// Inverse 8x8 DCT-2^T constants:
    /// `[0..64]`: row-major pairs for Pass 1 vertical (`y=0..8, p=0..4` -> `(M[2p,y], M[2p+1,y])`).
    /// `[64..128]`: 4 YMM vectors for Pass 2 horizontal (`p=0..4`, lane `y=0..8` -> `(M[2p,y], M[2p+1,y])`).
    const fn build_inv_dct2_8_tbl() -> [i16; 128] {
        let m: [[i16; 8]; 8] = [
            [32, 32, 32, 32, 32, 32, 32, 32],
            [44, 38, 25, 9, -9, -25, -38, -44],
            [42, 17, -17, -42, -42, -17, 17, 42],
            [38, -9, -44, -25, 25, 44, 9, -38],
            [32, -32, -32, 32, 32, -32, -32, 32],
            [25, -44, 9, 38, -38, -9, 44, -25],
            [17, -42, 42, -17, -17, 42, -42, 17],
            [9, -25, 38, -44, 44, -38, 25, -9],
        ];
        let mut out = [0i16; 128];
        let mut y = 0;
        while y < 8 {
            let mut p = 0;
            while p < 4 {
                out[y * 8 + p * 2] = m[2 * p][y];
                out[y * 8 + p * 2 + 1] = m[2 * p + 1][y];
                p += 1;
            }
            y += 1;
        }
        let mut p = 0;
        while p < 4 {
            let mut k = 0;
            while k < 8 {
                out[64 + p * 16 + k * 2] = m[2 * p][k];
                out[64 + p * 16 + k * 2 + 1] = m[2 * p + 1][k];
                k += 1;
            }
            p += 1;
        }
        out
    }

    static FWD_DCT2_8_PAIRS: Align32<[i16; 64]> = Align32(build_fwd_dct2_8_pairs());
    static INV_DCT2_8_TBL: Align32<[i16; 128]> = Align32(build_inv_dct2_8_tbl());

    struct PackedMatSet {
        // Indexed by [tr_type as usize][log2_size - 2] (sizes 4, 8, 16, 32, 64)
        fwd_hor: [[Vec<i16>; 5]; 3],
        fwd_ver: [[Vec<i32>; 5]; 3],
        inv_ver: [[Vec<i16>; 5]; 3],
        inv_hor: [[Vec<i16>; 5]; 3],
    }

    fn build_packed_mats() -> PackedMatSet {
        let mut set = PackedMatSet {
            fwd_hor: Default::default(),
            fwd_ver: Default::default(),
            inv_ver: Default::default(),
            inv_hor: Default::default(),
        };
        for tr_idx in 0..3usize {
            let tr = match tr_idx {
                0 => TrType::Dct2,
                1 => TrType::Dst7,
                _ => TrType::Dct8,
            };
            let max_s = match tr {
                TrType::Dct2 => 64usize,
                TrType::Dst7 => 32usize,
                TrType::Dct8 => 16usize,
            };
            for log2_n in 2..=6usize {
                let n = 1usize << log2_n;
                if n > max_s {
                    continue;
                }
                let n_lim = n.min(32);
                let mat = get_tr_matrix(tr, n);
                let slot = log2_n - 2;

                // fwd_ver: i32 copy of mat [n_lim * n]
                let mut fv = Vec::with_capacity(n_lim * n);
                for k in 0..n_lim {
                    for y in 0..n {
                        fv.push(i32::from(mat[k * n + y]));
                    }
                }
                set.fwd_ver[tr_idx][slot] = fv;

                // fwd_hor: pairs
                if n == 4 {
                    let mut fh = vec![0i16; 16];
                    for k in 0..4 {
                        fh[k * 2] = i16::from(mat[k * 4]);
                        fh[k * 2 + 1] = i16::from(mat[k * 4 + 1]);
                        fh[8 + k * 2] = i16::from(mat[k * 4 + 2]);
                        fh[8 + k * 2 + 1] = i16::from(mat[k * 4 + 3]);
                    }
                    set.fwd_hor[tr_idx][slot] = fh;
                } else {
                    let n_pairs = n >> 1;
                    let mut fh = Vec::with_capacity(n_lim * n);
                    let mut kb = 0usize;
                    while kb < n_lim {
                        for p in 0..n_pairs {
                            for j in 0..8 {
                                fh.push(i16::from(mat[(kb + j) * n + 2 * p]));
                                fh.push(i16::from(mat[(kb + j) * n + 2 * p + 1]));
                            }
                        }
                        kb += 8;
                    }
                    set.fwd_hor[tr_idx][slot] = fh;
                }

                // inv_ver: [y in 0..n][p in 0..n_lim/2] pairs `(mat[2p, y], mat[2p+1, y])`
                let n_pairs_lim = n_lim >> 1;
                let mut iv = Vec::with_capacity(n * n_lim);
                for y in 0..n {
                    for p in 0..n_pairs_lim {
                        iv.push(i16::from(mat[(2 * p) * n + y]));
                        iv.push(i16::from(mat[(2 * p + 1) * n + y]));
                    }
                }
                set.inv_ver[tr_idx][slot] = iv;

                // inv_hor: pairs of T^T
                if n == 4 {
                    let mut ih = vec![0i16; 16];
                    for k in 0..4 {
                        ih[k * 2] = i16::from(mat[k]);
                        ih[k * 2 + 1] = i16::from(mat[4 + k]);
                        ih[8 + k * 2] = i16::from(mat[8 + k]);
                        ih[8 + k * 2 + 1] = i16::from(mat[12 + k]);
                    }
                    set.inv_hor[tr_idx][slot] = ih;
                } else {
                    let mut ih = Vec::with_capacity(n * n_lim);
                    let mut kb = 0usize;
                    while kb < n {
                        for p in 0..n_pairs_lim {
                            for j in 0..8 {
                                ih.push(i16::from(mat[(2 * p) * n + kb + j]));
                                ih.push(i16::from(mat[(2 * p + 1) * n + kb + j]));
                            }
                        }
                        kb += 8;
                    }
                    set.inv_hor[tr_idx][slot] = ih;
                }
            }
        }
        set
    }

    static PACKED_MATS: OnceLock<PackedMatSet> = OnceLock::new();

    #[inline]
    fn packed_mats() -> &'static PackedMatSet {
        PACKED_MATS.get_or_init(build_packed_mats)
    }

    extern "sysv64" {
        fn avs3_fwd_dct2_4x4_avx2(
            res: *const i16,
            res_stride_bytes: usize,
            out: *mut i32,
            tbl: *const i16,
        );
        fn avs3_inv_dct2_4x4_avx2(
            coeff: *const i16,
            res: *mut i16,
            res_stride_bytes: usize,
            tbl: *const i16,
            shift1: u32,
            max_val: i32,
        );
        fn avs3_fwd_dct2_8x8_avx2(
            res: *const i16,
            res_stride_bytes: usize,
            out: *mut i32,
            tbl: *const i16,
        );
        fn avs3_fwd_dct2_8x8_vnni(
            res: *const i16,
            res_stride_bytes: usize,
            out: *mut i32,
            tbl: *const i16,
        );
        fn avs3_inv_dct2_8x8_avx2(
            coeff: *const i16,
            res: *mut i16,
            res_stride_bytes: usize,
            tbl: *const i16,
            shift1: u32,
            max_val: i32,
        );
        fn avs3_inv_dct2_8x8_vnni(
            coeff: *const i16,
            res: *mut i16,
            res_stride_bytes: usize,
            tbl: *const i16,
            shift1: u32,
            max_val: i32,
        );
        fn avs3_fwd_hor_avx2(
            res: *const i16,
            res_stride_bytes: usize,
            tmp: *mut i32,
            w: usize,
            h: usize,
            mat_pairs: *const i16,
            sh1: u32,
        );
        fn avs3_fwd_hor_vnni(
            res: *const i16,
            res_stride_bytes: usize,
            tmp: *mut i32,
            w: usize,
            h: usize,
            mat_pairs: *const i16,
            sh1: u32,
        );
        fn avs3_fwd_ver_avx2(
            tmp: *const i32,
            out: *mut i32,
            out_stride_bytes: usize,
            w_lim: usize,
            h: usize,
            mat_i32: *const i32,
            sh2: u32,
            is_odd: u32,
        );
        fn avs3_inv_ver_avx2(
            coeff: *const i16,
            coeff_stride_bytes: usize,
            tmp: *mut i16,
            w_lim: usize,
            h: usize,
            mat_t_pairs: *const i16,
        );
        fn avs3_inv_ver_vnni(
            coeff: *const i16,
            coeff_stride_bytes: usize,
            tmp: *mut i16,
            w_lim: usize,
            h: usize,
            mat_t_pairs: *const i16,
        );
        fn avs3_inv_hor_avx2(
            tmp: *const i16,
            res: *mut i16,
            res_stride_bytes: usize,
            w: usize,
            h: usize,
            mat_t_pairs: *const i16,
            shift1: u32,
            max_val: i32,
        );
        fn avs3_inv_hor_vnni(
            tmp: *const i16,
            res: *mut i16,
            res_stride_bytes: usize,
            w: usize,
            h: usize,
            mat_t_pairs: *const i16,
            shift1: u32,
            max_val: i32,
        );
    }

    core::arch::global_asm!(
        // =====================================================================
        // avs3_fwd_dct2_4x4_avx2(rdi=res, rsi=stride_b, rdx=out, rcx=tbl)
        // Zero-transpose, zero-stack, zero-spill 128-bit kernel.
        // =====================================================================
        ".globl avs3_fwd_dct2_4x4_avx2",
        ".p2align 4",
        "avs3_fwd_dct2_4x4_avx2:",
        "vmovdqa xmm8, xmmword ptr [rcx]",
        "vmovdqa xmm9, xmmword ptr [rcx + 16]",
        "mov eax, 1",
        "vmovd xmm10, eax",
        "vpbroadcastd xmm10, xmm10",

        // Pass 1: Horizontal 4 rows
        "vmovq xmm0, qword ptr [rdi]",
        "vpshufd xmm4, xmm0, 0x00",
        "vpshufd xmm5, xmm0, 0x55",
        "vpmaddwd xmm4, xmm4, xmm8",
        "vpmaddwd xmm5, xmm5, xmm9",
        "vpaddd xmm0, xmm4, xmm5",
        "vpaddd xmm0, xmm0, xmm10",
        "vpsrad xmm0, xmm0, 1",

        "add rdi, rsi",
        "vmovq xmm1, qword ptr [rdi]",
        "vpshufd xmm4, xmm1, 0x00",
        "vpshufd xmm5, xmm1, 0x55",
        "vpmaddwd xmm4, xmm4, xmm8",
        "vpmaddwd xmm5, xmm5, xmm9",
        "vpaddd xmm1, xmm4, xmm5",
        "vpaddd xmm1, xmm1, xmm10",
        "vpsrad xmm1, xmm1, 1",

        "add rdi, rsi",
        "vmovq xmm2, qword ptr [rdi]",
        "vpshufd xmm4, xmm2, 0x00",
        "vpshufd xmm5, xmm2, 0x55",
        "vpmaddwd xmm4, xmm4, xmm8",
        "vpmaddwd xmm5, xmm5, xmm9",
        "vpaddd xmm2, xmm4, xmm5",
        "vpaddd xmm2, xmm2, xmm10",
        "vpsrad xmm2, xmm2, 1",

        "add rdi, rsi",
        "vmovq xmm3, qword ptr [rdi]",
        "vpshufd xmm4, xmm3, 0x00",
        "vpshufd xmm5, xmm3, 0x55",
        "vpmaddwd xmm4, xmm4, xmm8",
        "vpmaddwd xmm5, xmm5, xmm9",
        "vpaddd xmm3, xmm4, xmm5",
        "vpaddd xmm3, xmm3, xmm10",
        "vpsrad xmm3, xmm3, 1",

        // Pass 2: Vertical butterfly in-place (sh2=6, rnd2=32)
        "vpaddd xmm4, xmm0, xmm3",
        "vpsubd xmm0, xmm0, xmm3",
        "vpaddd xmm5, xmm1, xmm2",
        "vpsubd xmm1, xmm1, xmm2",
        "mov eax, 32",
        "vmovd xmm12, eax",
        "vpbroadcastd xmm12, xmm12",
        "mov eax, 42",
        "vmovd xmm10, eax",
        "vpbroadcastd xmm10, xmm10",
        "mov eax, 17",
        "vmovd xmm11, eax",
        "vpbroadcastd xmm11, xmm11",

        "vpaddd xmm6, xmm4, xmm5",
        "vpslld xmm6, xmm6, 5",
        "vpaddd xmm6, xmm6, xmm12",
        "vpsrad xmm6, xmm6, 6",
        "vmovdqu xmmword ptr [rdx], xmm6",

        "vpsubd xmm7, xmm4, xmm5",
        "vpslld xmm7, xmm7, 5",
        "vpaddd xmm7, xmm7, xmm12",
        "vpsrad xmm7, xmm7, 6",
        "vmovdqu xmmword ptr [rdx + 32], xmm7",

        "vpmulld xmm6, xmm0, xmm10",
        "vpmulld xmm7, xmm1, xmm11",
        "vpaddd xmm6, xmm6, xmm7",
        "vpaddd xmm6, xmm6, xmm12",
        "vpsrad xmm6, xmm6, 6",
        "vmovdqu xmmword ptr [rdx + 16], xmm6",

        "vpmulld xmm6, xmm0, xmm11",
        "vpmulld xmm7, xmm1, xmm10",
        "vpsubd xmm6, xmm6, xmm7",
        "vpaddd xmm6, xmm6, xmm12",
        "vpsrad xmm6, xmm6, 6",
        "vmovdqu xmmword ptr [rdx + 48], xmm6",
        "vzeroupper",
        "ret",

        // =====================================================================
        // avs3_inv_dct2_4x4_avx2(rdi=coeff, rsi=res, rdx=stride_b, rcx=tbl, r8d=sh1, r9d=max)
        // Zero-transpose, zero-stack, zero-spill 128-bit kernel.
        // =====================================================================
        ".globl avs3_inv_dct2_4x4_avx2",
        ".p2align 4",
        "avs3_inv_dct2_4x4_avx2:",
        "vpmovsxwd xmm0, qword ptr [rdi]",
        "vpmovsxwd xmm1, qword ptr [rdi + 8]",
        "vpmovsxwd xmm2, qword ptr [rdi + 16]",
        "vpmovsxwd xmm3, qword ptr [rdi + 24]",
        "mov eax, 42",
        "vmovd xmm10, eax",
        "vpbroadcastd xmm10, xmm10",
        "mov eax, 17",
        "vmovd xmm11, eax",
        "vpbroadcastd xmm11, xmm11",
        "mov eax, 16",
        "vmovd xmm12, eax",
        "vpbroadcastd xmm12, xmm12",

        // Pass 1: Vertical inverse DCT-2
        "vpslld xmm4, xmm0, 5",
        "vpslld xmm5, xmm2, 5",
        "vpaddd xmm6, xmm4, xmm5",
        "vpsubd xmm7, xmm4, xmm5",
        "vpmulld xmm4, xmm1, xmm10",
        "vpmulld xmm5, xmm3, xmm11",
        "vpaddd xmm4, xmm4, xmm5",
        "vpmulld xmm5, xmm1, xmm11",
        "vpmulld xmm1, xmm3, xmm10",
        "vpsubd xmm5, xmm5, xmm1",

        "vpaddd xmm0, xmm6, xmm4",
        "vpaddd xmm0, xmm0, xmm12",
        "vpsrad xmm0, xmm0, 5",
        "vpackssdw xmm0, xmm0, xmm0",

        "vpaddd xmm1, xmm7, xmm5",
        "vpaddd xmm1, xmm1, xmm12",
        "vpsrad xmm1, xmm1, 5",
        "vpackssdw xmm1, xmm1, xmm1",

        "vpsubd xmm2, xmm7, xmm5",
        "vpaddd xmm2, xmm2, xmm12",
        "vpsrad xmm2, xmm2, 5",
        "vpackssdw xmm2, xmm2, xmm2",

        "vpsubd xmm3, xmm6, xmm4",
        "vpaddd xmm3, xmm3, xmm12",
        "vpsrad xmm3, xmm3, 5",
        "vpackssdw xmm3, xmm3, xmm3",

        // Pass 2: Horizontal inverse DCT-2^T
        "vmovdqa xmm8, xmmword ptr [rcx]",
        "vmovdqa xmm9, xmmword ptr [rcx + 16]",
        "vmovd xmm11, r8d",
        "lea eax, [r8d - 1]",
        "mov ecx, eax",
        "mov eax, 1",
        "shl eax, cl",
        "vmovd xmm10, eax",
        "vpbroadcastd xmm10, xmm10",
        "vmovd xmm12, r9d",
        "vpbroadcastd xmm12, xmm12",
        "mov eax, r9d",
        "not eax",
        "vmovd xmm13, eax",
        "vpbroadcastd xmm13, xmm13",

        "vpshufd xmm4, xmm0, 0x00",
        "vpshufd xmm5, xmm0, 0x55",
        "vpmaddwd xmm4, xmm4, xmm8",
        "vpmaddwd xmm5, xmm5, xmm9",
        "vpaddd xmm4, xmm4, xmm5",
        "vpaddd xmm4, xmm4, xmm10",
        "vpsrad xmm4, xmm4, xmm11",
        "vpmaxsd xmm4, xmm4, xmm13",
        "vpminsd xmm4, xmm4, xmm12",
        "vpackssdw xmm4, xmm4, xmm4",
        "vmovq qword ptr [rsi], xmm4",

        "add rsi, rdx",
        "vpshufd xmm4, xmm1, 0x00",
        "vpshufd xmm5, xmm1, 0x55",
        "vpmaddwd xmm4, xmm4, xmm8",
        "vpmaddwd xmm5, xmm5, xmm9",
        "vpaddd xmm4, xmm4, xmm5",
        "vpaddd xmm4, xmm4, xmm10",
        "vpsrad xmm4, xmm4, xmm11",
        "vpmaxsd xmm4, xmm4, xmm13",
        "vpminsd xmm4, xmm4, xmm12",
        "vpackssdw xmm4, xmm4, xmm4",
        "vmovq qword ptr [rsi], xmm4",

        "add rsi, rdx",
        "vpshufd xmm4, xmm2, 0x00",
        "vpshufd xmm5, xmm2, 0x55",
        "vpmaddwd xmm4, xmm4, xmm8",
        "vpmaddwd xmm5, xmm5, xmm9",
        "vpaddd xmm4, xmm4, xmm5",
        "vpaddd xmm4, xmm4, xmm10",
        "vpsrad xmm4, xmm4, xmm11",
        "vpmaxsd xmm4, xmm4, xmm13",
        "vpminsd xmm4, xmm4, xmm12",
        "vpackssdw xmm4, xmm4, xmm4",
        "vmovq qword ptr [rsi], xmm4",

        "add rsi, rdx",
        "vpshufd xmm4, xmm3, 0x00",
        "vpshufd xmm5, xmm3, 0x55",
        "vpmaddwd xmm4, xmm4, xmm8",
        "vpmaddwd xmm5, xmm5, xmm9",
        "vpaddd xmm4, xmm4, xmm5",
        "vpaddd xmm4, xmm4, xmm10",
        "vpsrad xmm4, xmm4, xmm11",
        "vpmaxsd xmm4, xmm4, xmm13",
        "vpminsd xmm4, xmm4, xmm12",
        "vpackssdw xmm4, xmm4, xmm4",
        "vmovq qword ptr [rsi], xmm4",
        "vzeroupper",
        "ret",

        // =====================================================================
        // avs3_fwd_dct2_8x8_avx2(rdi=res, rsi=stride_b, rdx=out, rcx=tbl)
        // Zero-transpose, zero-stack, zero-spill 256-bit AVX2 kernel.
        // =====================================================================
        ".globl avs3_fwd_dct2_8x8_avx2",
        ".p2align 4",
        "avs3_fwd_dct2_8x8_avx2:",
        "vmovdqa ymm8, ymmword ptr [rcx]",
        "vmovdqa ymm9, ymmword ptr [rcx + 32]",
        "vmovdqa ymm10, ymmword ptr [rcx + 64]",
        "vmovdqa ymm11, ymmword ptr [rcx + 96]",
        "mov eax, 2",
        "vmovd xmm12, eax",
        "vpbroadcastd ymm12, xmm12",

        // Macro-like unrolled Pass 1 for rows 0..7 -> ymm0..ymm7
        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm0, ymm13, ymm8",
        "vpmaddwd ymm14, ymm14, ymm9",
        "vpaddd ymm0, ymm0, ymm14",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "vpmaddwd ymm13, ymm13, ymm10",
        "vpmaddwd ymm14, ymm14, ymm11",
        "vpaddd ymm13, ymm13, ymm14",
        "vpaddd ymm0, ymm0, ymm13",
        "vpaddd ymm0, ymm0, ymm12",
        "vpsrad ymm0, ymm0, 2",
        "add rdi, rsi",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm1, ymm13, ymm8",
        "vpmaddwd ymm14, ymm14, ymm9",
        "vpaddd ymm1, ymm1, ymm14",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "vpmaddwd ymm13, ymm13, ymm10",
        "vpmaddwd ymm14, ymm14, ymm11",
        "vpaddd ymm13, ymm13, ymm14",
        "vpaddd ymm1, ymm1, ymm13",
        "vpaddd ymm1, ymm1, ymm12",
        "vpsrad ymm1, ymm1, 2",
        "add rdi, rsi",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm2, ymm13, ymm8",
        "vpmaddwd ymm14, ymm14, ymm9",
        "vpaddd ymm2, ymm2, ymm14",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "vpmaddwd ymm13, ymm13, ymm10",
        "vpmaddwd ymm14, ymm14, ymm11",
        "vpaddd ymm13, ymm13, ymm14",
        "vpaddd ymm2, ymm2, ymm13",
        "vpaddd ymm2, ymm2, ymm12",
        "vpsrad ymm2, ymm2, 2",
        "add rdi, rsi",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm3, ymm13, ymm8",
        "vpmaddwd ymm14, ymm14, ymm9",
        "vpaddd ymm3, ymm3, ymm14",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "vpmaddwd ymm13, ymm13, ymm10",
        "vpmaddwd ymm14, ymm14, ymm11",
        "vpaddd ymm13, ymm13, ymm14",
        "vpaddd ymm3, ymm3, ymm13",
        "vpaddd ymm3, ymm3, ymm12",
        "vpsrad ymm3, ymm3, 2",
        "add rdi, rsi",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm4, ymm13, ymm8",
        "vpmaddwd ymm14, ymm14, ymm9",
        "vpaddd ymm4, ymm4, ymm14",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "vpmaddwd ymm13, ymm13, ymm10",
        "vpmaddwd ymm14, ymm14, ymm11",
        "vpaddd ymm13, ymm13, ymm14",
        "vpaddd ymm4, ymm4, ymm13",
        "vpaddd ymm4, ymm4, ymm12",
        "vpsrad ymm4, ymm4, 2",
        "add rdi, rsi",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm5, ymm13, ymm8",
        "vpmaddwd ymm14, ymm14, ymm9",
        "vpaddd ymm5, ymm5, ymm14",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "vpmaddwd ymm13, ymm13, ymm10",
        "vpmaddwd ymm14, ymm14, ymm11",
        "vpaddd ymm13, ymm13, ymm14",
        "vpaddd ymm5, ymm5, ymm13",
        "vpaddd ymm5, ymm5, ymm12",
        "vpsrad ymm5, ymm5, 2",
        "add rdi, rsi",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm6, ymm13, ymm8",
        "vpmaddwd ymm14, ymm14, ymm9",
        "vpaddd ymm6, ymm6, ymm14",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "vpmaddwd ymm13, ymm13, ymm10",
        "vpmaddwd ymm14, ymm14, ymm11",
        "vpaddd ymm13, ymm13, ymm14",
        "vpaddd ymm6, ymm6, ymm13",
        "vpaddd ymm6, ymm6, ymm12",
        "vpsrad ymm6, ymm6, 2",
        "add rdi, rsi",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm7, ymm13, ymm8",
        "vpmaddwd ymm14, ymm14, ymm9",
        "vpaddd ymm7, ymm7, ymm14",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "vpmaddwd ymm13, ymm13, ymm10",
        "vpmaddwd ymm14, ymm14, ymm11",
        "vpaddd ymm13, ymm13, ymm14",
        "vpaddd ymm7, ymm7, ymm13",
        "vpaddd ymm7, ymm7, ymm12",
        "vpsrad ymm7, ymm7, 2",

        "jmp .L_fwd_dct2_8x8_pass2",

        // =====================================================================
        // avs3_fwd_dct2_8x8_vnni(rdi=res, rsi=stride_b, rdx=out, rcx=tbl)
        // Zero-transpose, zero-stack, zero-spill 256-bit VEX VNNI kernel.
        // =====================================================================
        ".globl avs3_fwd_dct2_8x8_vnni",
        ".p2align 4",
        "avs3_fwd_dct2_8x8_vnni:",
        "vmovdqa ymm8, ymmword ptr [rcx]",
        "vmovdqa ymm9, ymmword ptr [rcx + 32]",
        "vmovdqa ymm10, ymmword ptr [rcx + 64]",
        "vmovdqa ymm11, ymmword ptr [rcx + 96]",
        "mov eax, 2",
        "vmovd xmm12, eax",
        "vpbroadcastd ymm12, xmm12",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm0, ymm13, ymm8",
        "{{vex}} vpdpwssd ymm0, ymm14, ymm9",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "{{vex}} vpdpwssd ymm0, ymm13, ymm10",
        "{{vex}} vpdpwssd ymm0, ymm14, ymm11",
        "vpaddd ymm0, ymm0, ymm12",
        "vpsrad ymm0, ymm0, 2",
        "add rdi, rsi",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm1, ymm13, ymm8",
        "{{vex}} vpdpwssd ymm1, ymm14, ymm9",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "{{vex}} vpdpwssd ymm1, ymm13, ymm10",
        "{{vex}} vpdpwssd ymm1, ymm14, ymm11",
        "vpaddd ymm1, ymm1, ymm12",
        "vpsrad ymm1, ymm1, 2",
        "add rdi, rsi",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm2, ymm13, ymm8",
        "{{vex}} vpdpwssd ymm2, ymm14, ymm9",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "{{vex}} vpdpwssd ymm2, ymm13, ymm10",
        "{{vex}} vpdpwssd ymm2, ymm14, ymm11",
        "vpaddd ymm2, ymm2, ymm12",
        "vpsrad ymm2, ymm2, 2",
        "add rdi, rsi",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm3, ymm13, ymm8",
        "{{vex}} vpdpwssd ymm3, ymm14, ymm9",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "{{vex}} vpdpwssd ymm3, ymm13, ymm10",
        "{{vex}} vpdpwssd ymm3, ymm14, ymm11",
        "vpaddd ymm3, ymm3, ymm12",
        "vpsrad ymm3, ymm3, 2",
        "add rdi, rsi",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm4, ymm13, ymm8",
        "{{vex}} vpdpwssd ymm4, ymm14, ymm9",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "{{vex}} vpdpwssd ymm4, ymm13, ymm10",
        "{{vex}} vpdpwssd ymm4, ymm14, ymm11",
        "vpaddd ymm4, ymm4, ymm12",
        "vpsrad ymm4, ymm4, 2",
        "add rdi, rsi",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm5, ymm13, ymm8",
        "{{vex}} vpdpwssd ymm5, ymm14, ymm9",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "{{vex}} vpdpwssd ymm5, ymm13, ymm10",
        "{{vex}} vpdpwssd ymm5, ymm14, ymm11",
        "vpaddd ymm5, ymm5, ymm12",
        "vpsrad ymm5, ymm5, 2",
        "add rdi, rsi",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm6, ymm13, ymm8",
        "{{vex}} vpdpwssd ymm6, ymm14, ymm9",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "{{vex}} vpdpwssd ymm6, ymm13, ymm10",
        "{{vex}} vpdpwssd ymm6, ymm14, ymm11",
        "vpaddd ymm6, ymm6, ymm12",
        "vpsrad ymm6, ymm6, 2",
        "add rdi, rsi",

        "vpbroadcastd ymm13, dword ptr [rdi]",
        "vpbroadcastd ymm14, dword ptr [rdi + 4]",
        "vpmaddwd ymm7, ymm13, ymm8",
        "{{vex}} vpdpwssd ymm7, ymm14, ymm9",
        "vpbroadcastd ymm13, dword ptr [rdi + 8]",
        "vpbroadcastd ymm14, dword ptr [rdi + 12]",
        "{{vex}} vpdpwssd ymm7, ymm13, ymm10",
        "{{vex}} vpdpwssd ymm7, ymm14, ymm11",
        "vpaddd ymm7, ymm7, ymm12",
        "vpsrad ymm7, ymm7, 2",

        // Shared Pass 2 vertical butterfly in-place (sh2=6, rnd2=32)
        ".L_fwd_dct2_8x8_pass2:",
        "vpaddd ymm8, ymm0, ymm7",
        "vpsubd ymm0, ymm0, ymm7",
        "vpaddd ymm9, ymm1, ymm6",
        "vpsubd ymm1, ymm1, ymm6",
        "vpaddd ymm10, ymm2, ymm5",
        "vpsubd ymm2, ymm2, ymm5",
        "vpaddd ymm11, ymm3, ymm4",
        "vpsubd ymm3, ymm3, ymm4",

        "vpaddd ymm4, ymm8, ymm11",
        "vpaddd ymm5, ymm9, ymm10",
        "vpsubd ymm6, ymm8, ymm11",
        "vpsubd ymm7, ymm9, ymm10",

        "mov eax, 32",
        "vmovd xmm12, eax",
        "vpbroadcastd ymm12, xmm12",
        "mov eax, 42",
        "vmovd xmm13, eax",
        "vpbroadcastd ymm13, xmm13",
        "mov eax, 17",
        "vmovd xmm14, eax",
        "vpbroadcastd ymm14, xmm14",

        // y0 = ((ee0+ee1)<<5 + 32) >> 6
        "vpaddd ymm8, ymm4, ymm5",
        "vpslld ymm8, ymm8, 5",
        "vpaddd ymm8, ymm8, ymm12",
        "vpsrad ymm8, ymm8, 6",
        "vmovdqu ymmword ptr [rdx], ymm8",
        // y4 = ((ee0-ee1)<<5 + 32) >> 6
        "vpsubd ymm9, ymm4, ymm5",
        "vpslld ymm9, ymm9, 5",
        "vpaddd ymm9, ymm9, ymm12",
        "vpsrad ymm9, ymm9, 6",
        "vmovdqu ymmword ptr [rdx + 128], ymm9",
        // y2 = (eo0*42 + eo1*17 + 32) >> 6
        "vpmulld ymm8, ymm6, ymm13",
        "vpmulld ymm9, ymm7, ymm14",
        "vpaddd ymm8, ymm8, ymm9",
        "vpaddd ymm8, ymm8, ymm12",
        "vpsrad ymm8, ymm8, 6",
        "vmovdqu ymmword ptr [rdx + 64], ymm8",
        // y6 = (eo0*17 - eo1*42 + 32) >> 6
        "vpmulld ymm8, ymm6, ymm14",
        "vpmulld ymm9, ymm7, ymm13",
        "vpsubd ymm8, ymm8, ymm9",
        "vpaddd ymm8, ymm8, ymm12",
        "vpsrad ymm8, ymm8, 6",
        "vmovdqu ymmword ptr [rdx + 192], ymm8",

        // Odd outputs y1, y3, y5, y7 from o0..o3 in ymm0..ymm3
        "mov eax, 44",
        "vmovd xmm8, eax",
        "vpbroadcastd ymm8, xmm8",
        "mov eax, 38",
        "vmovd xmm9, eax",
        "vpbroadcastd ymm9, xmm9",
        "mov eax, 25",
        "vmovd xmm10, eax",
        "vpbroadcastd ymm10, xmm10",
        "mov eax, 9",
        "vmovd xmm11, eax",
        "vpbroadcastd ymm11, xmm11",

        // y1 = 44*o0 + 38*o1 + 25*o2 + 9*o3
        "vpmulld ymm4, ymm0, ymm8",
        "vpmulld ymm5, ymm1, ymm9",
        "vpaddd ymm4, ymm4, ymm5",
        "vpmulld ymm5, ymm2, ymm10",
        "vpaddd ymm4, ymm4, ymm5",
        "vpmulld ymm5, ymm3, ymm11",
        "vpaddd ymm4, ymm4, ymm5",
        "vpaddd ymm4, ymm4, ymm12",
        "vpsrad ymm4, ymm4, 6",
        "vmovdqu ymmword ptr [rdx + 32], ymm4",

        // y3 = 38*o0 - 9*o1 - 44*o2 - 25*o3
        "vpmulld ymm4, ymm0, ymm9",
        "vpmulld ymm5, ymm1, ymm11",
        "vpsubd ymm4, ymm4, ymm5",
        "vpmulld ymm5, ymm2, ymm8",
        "vpsubd ymm4, ymm4, ymm5",
        "vpmulld ymm5, ymm3, ymm10",
        "vpsubd ymm4, ymm4, ymm5",
        "vpaddd ymm4, ymm4, ymm12",
        "vpsrad ymm4, ymm4, 6",
        "vmovdqu ymmword ptr [rdx + 96], ymm4",

        // y5 = 25*o0 - 44*o1 + 9*o2 + 38*o3
        "vpmulld ymm4, ymm0, ymm10",
        "vpmulld ymm5, ymm1, ymm8",
        "vpsubd ymm4, ymm4, ymm5",
        "vpmulld ymm5, ymm2, ymm11",
        "vpaddd ymm4, ymm4, ymm5",
        "vpmulld ymm5, ymm3, ymm9",
        "vpaddd ymm4, ymm4, ymm5",
        "vpaddd ymm4, ymm4, ymm12",
        "vpsrad ymm4, ymm4, 6",
        "vmovdqu ymmword ptr [rdx + 160], ymm4",

        // y7 = 9*o0 - 25*o1 + 38*o2 - 44*o3
        "vpmulld ymm4, ymm0, ymm11",
        "vpmulld ymm5, ymm1, ymm10",
        "vpsubd ymm4, ymm4, ymm5",
        "vpmulld ymm5, ymm2, ymm9",
        "vpaddd ymm4, ymm4, ymm5",
        "vpmulld ymm5, ymm3, ymm8",
        "vpsubd ymm4, ymm4, ymm5",
        "vpaddd ymm4, ymm4, ymm12",
        "vpsrad ymm4, ymm4, 6",
        "vmovdqu ymmword ptr [rdx + 224], ymm4",
        "vzeroupper",
        "ret",

        // =====================================================================
        // avs3_inv_dct2_8x8_avx2(rdi=coeff, rsi=res, rdx=stride_b, rcx=tbl, r8d=sh1, r9d=max)
        // Zero-transpose, zero-vpmulld, zero-spill 256-bit AVX2 kernel (128B L1 tmp).
        // =====================================================================
        ".globl avs3_inv_dct2_8x8_avx2",
        ".p2align 4",
        "avs3_inv_dct2_8x8_avx2:",
        "sub rsp, 136",
        "vmovdqu xmm4, xmmword ptr [rdi]",
        "vmovdqu xmm5, xmmword ptr [rdi + 16]",
        "vpunpcklwd xmm6, xmm4, xmm5",
        "vpunpckhwd xmm7, xmm4, xmm5",
        "vinserti128 ymm0, ymm6, xmm7, 1",
        "vmovdqu xmm4, xmmword ptr [rdi + 32]",
        "vmovdqu xmm5, xmmword ptr [rdi + 48]",
        "vpunpcklwd xmm6, xmm4, xmm5",
        "vpunpckhwd xmm7, xmm4, xmm5",
        "vinserti128 ymm1, ymm6, xmm7, 1",
        "vmovdqu xmm4, xmmword ptr [rdi + 64]",
        "vmovdqu xmm5, xmmword ptr [rdi + 80]",
        "vpunpcklwd xmm6, xmm4, xmm5",
        "vpunpckhwd xmm7, xmm4, xmm5",
        "vinserti128 ymm2, ymm6, xmm7, 1",
        "vmovdqu xmm4, xmmword ptr [rdi + 96]",
        "vmovdqu xmm5, xmmword ptr [rdi + 112]",
        "vpunpcklwd xmm6, xmm4, xmm5",
        "vpunpckhwd xmm7, xmm4, xmm5",
        "vinserti128 ymm3, ymm6, xmm7, 1",

        "mov eax, 16",
        "vmovd xmm12, eax",
        "vpbroadcastd ymm12, xmm12",
        "xor r10d, r10d",
        ".L_idct2_8_p1_avx2:",
        "vpbroadcastd ymm8, dword ptr [rcx + r10]",
        "vpbroadcastd ymm9, dword ptr [rcx + r10 + 4]",
        "vpmaddwd ymm4, ymm0, ymm8",
        "vpmaddwd ymm5, ymm1, ymm9",
        "vpaddd ymm4, ymm4, ymm5",
        "vpbroadcastd ymm8, dword ptr [rcx + r10 + 8]",
        "vpbroadcastd ymm9, dword ptr [rcx + r10 + 12]",
        "vpmaddwd ymm6, ymm2, ymm8",
        "vpmaddwd ymm7, ymm3, ymm9",
        "vpaddd ymm6, ymm6, ymm7",
        "vpaddd ymm4, ymm4, ymm6",
        "vpaddd ymm4, ymm4, ymm12",
        "vpsrad ymm4, ymm4, 5",
        "vpackssdw ymm4, ymm4, ymm4",
        "vpermq ymm4, ymm4, 0xD8",
        "vmovdqa xmmword ptr [rsp + r10], xmm4",
        "add r10, 16",
        "cmp r10, 128",
        "jb .L_idct2_8_p1_avx2",

        // Pass 2: Horizontal DCT-2^T
        "vmovdqa ymm8, ymmword ptr [rcx + 128]",
        "vmovdqa ymm9, ymmword ptr [rcx + 160]",
        "vmovdqa ymm10, ymmword ptr [rcx + 192]",
        "vmovdqa ymm11, ymmword ptr [rcx + 224]",
        "vmovd xmm13, r8d",
        "lea ecx, [r8 - 1]",
        "mov eax, 1",
        "shl eax, cl",
        "vmovd xmm12, eax",
        "vpbroadcastd ymm12, xmm12",
        "vmovd xmm14, r9d",
        "vpbroadcastd ymm14, xmm14",
        "mov eax, r9d",
        "not eax",
        "vmovd xmm15, eax",
        "vpbroadcastd ymm15, xmm15",
        "xor r10d, r10d",
        ".L_idct2_8_p2_avx2:",
        "vpbroadcastd ymm0, dword ptr [rsp + r10]",
        "vpbroadcastd ymm1, dword ptr [rsp + r10 + 4]",
        "vpmaddwd ymm4, ymm0, ymm8",
        "vpmaddwd ymm5, ymm1, ymm9",
        "vpaddd ymm4, ymm4, ymm5",
        "vpbroadcastd ymm2, dword ptr [rsp + r10 + 8]",
        "vpbroadcastd ymm3, dword ptr [rsp + r10 + 12]",
        "vpmaddwd ymm6, ymm2, ymm10",
        "vpmaddwd ymm7, ymm3, ymm11",
        "vpaddd ymm6, ymm6, ymm7",
        "vpaddd ymm4, ymm4, ymm6",
        "vpaddd ymm4, ymm4, ymm12",
        "vpsrad ymm4, ymm4, xmm13",
        "vpmaxsd ymm4, ymm4, ymm15",
        "vpminsd ymm4, ymm4, ymm14",
        "vpackssdw ymm4, ymm4, ymm4",
        "vpermq ymm4, ymm4, 0xD8",
        "vmovdqu xmmword ptr [rsi], xmm4",
        "add rsi, rdx",
        "add r10, 16",
        "cmp r10, 128",
        "jb .L_idct2_8_p2_avx2",
        "add rsp, 136",
        "vzeroupper",
        "ret",

        // =====================================================================
        // avs3_inv_dct2_8x8_vnni(rdi=coeff, rsi=res, rdx=stride_b, rcx=tbl, r8d=sh1, r9d=max)
        // Zero-transpose, zero-vpmulld, zero-spill 256-bit VEX VNNI kernel.
        // =====================================================================
        ".globl avs3_inv_dct2_8x8_vnni",
        ".p2align 4",
        "avs3_inv_dct2_8x8_vnni:",
        "sub rsp, 136",
        "vmovdqu xmm4, xmmword ptr [rdi]",
        "vmovdqu xmm5, xmmword ptr [rdi + 16]",
        "vpunpcklwd xmm6, xmm4, xmm5",
        "vpunpckhwd xmm7, xmm4, xmm5",
        "vinserti128 ymm0, ymm6, xmm7, 1",
        "vmovdqu xmm4, xmmword ptr [rdi + 32]",
        "vmovdqu xmm5, xmmword ptr [rdi + 48]",
        "vpunpcklwd xmm6, xmm4, xmm5",
        "vpunpckhwd xmm7, xmm4, xmm5",
        "vinserti128 ymm1, ymm6, xmm7, 1",
        "vmovdqu xmm4, xmmword ptr [rdi + 64]",
        "vmovdqu xmm5, xmmword ptr [rdi + 80]",
        "vpunpcklwd xmm6, xmm4, xmm5",
        "vpunpckhwd xmm7, xmm4, xmm5",
        "vinserti128 ymm2, ymm6, xmm7, 1",
        "vmovdqu xmm4, xmmword ptr [rdi + 96]",
        "vmovdqu xmm5, xmmword ptr [rdi + 112]",
        "vpunpcklwd xmm6, xmm4, xmm5",
        "vpunpckhwd xmm7, xmm4, xmm5",
        "vinserti128 ymm3, ymm6, xmm7, 1",

        "mov eax, 16",
        "vmovd xmm12, eax",
        "vpbroadcastd ymm12, xmm12",
        "xor r10d, r10d",
        ".L_idct2_8_p1_vnni:",
        "vpbroadcastd ymm8, dword ptr [rcx + r10]",
        "vpbroadcastd ymm9, dword ptr [rcx + r10 + 4]",
        "vpmaddwd ymm4, ymm0, ymm8",
        "{{vex}} vpdpwssd ymm4, ymm1, ymm9",
        "vpbroadcastd ymm8, dword ptr [rcx + r10 + 8]",
        "vpbroadcastd ymm9, dword ptr [rcx + r10 + 12]",
        "{{vex}} vpdpwssd ymm4, ymm2, ymm8",
        "{{vex}} vpdpwssd ymm4, ymm3, ymm9",
        "vpaddd ymm4, ymm4, ymm12",
        "vpsrad ymm4, ymm4, 5",
        "vpackssdw ymm4, ymm4, ymm4",
        "vpermq ymm4, ymm4, 0xD8",
        "vmovdqa xmmword ptr [rsp + r10], xmm4",
        "add r10, 16",
        "cmp r10, 128",
        "jb .L_idct2_8_p1_vnni",

        "vmovdqa ymm8, ymmword ptr [rcx + 128]",
        "vmovdqa ymm9, ymmword ptr [rcx + 160]",
        "vmovdqa ymm10, ymmword ptr [rcx + 192]",
        "vmovdqa ymm11, ymmword ptr [rcx + 224]",
        "vmovd xmm13, r8d",
        "lea ecx, [r8 - 1]",
        "mov eax, 1",
        "shl eax, cl",
        "vmovd xmm12, eax",
        "vpbroadcastd ymm12, xmm12",
        "vmovd xmm14, r9d",
        "vpbroadcastd ymm14, xmm14",
        "mov eax, r9d",
        "not eax",
        "vmovd xmm15, eax",
        "vpbroadcastd ymm15, xmm15",
        "xor r10d, r10d",
        ".L_idct2_8_p2_vnni:",
        "vpbroadcastd ymm0, dword ptr [rsp + r10]",
        "vpbroadcastd ymm1, dword ptr [rsp + r10 + 4]",
        "vpmaddwd ymm4, ymm0, ymm8",
        "{{vex}} vpdpwssd ymm4, ymm1, ymm9",
        "vpbroadcastd ymm2, dword ptr [rsp + r10 + 8]",
        "vpbroadcastd ymm3, dword ptr [rsp + r10 + 12]",
        "{{vex}} vpdpwssd ymm4, ymm2, ymm10",
        "{{vex}} vpdpwssd ymm4, ymm3, ymm11",
        "vpaddd ymm4, ymm4, ymm12",
        "vpsrad ymm4, ymm4, xmm13",
        "vpmaxsd ymm4, ymm4, ymm15",
        "vpminsd ymm4, ymm4, ymm14",
        "vpackssdw ymm4, ymm4, ymm4",
        "vpermq ymm4, ymm4, 0xD8",
        "vmovdqu xmmword ptr [rsi], xmm4",
        "add rsi, rdx",
        "add r10, 16",
        "cmp r10, 128",
        "jb .L_idct2_8_p2_vnni",
        "add rsp, 136",
        "vzeroupper",
        "ret",

        // =====================================================================
        // avs3_fwd_hor_avx2(rdi=res, rsi=stride_b, rdx=tmp, rcx=w, r8=h, r9=mat, [rsp+8]=sh1)
        // Zero-transpose horizontal forward pass (4 rows/iter, 8 cols/kb).
        // =====================================================================
        ".globl avs3_fwd_hor_avx2",
        ".p2align 4",
        "avs3_fwd_hor_avx2:",
        "push rbx",
        "push rbp",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "mov r11d, dword ptr [rsp + 56]",
        "vmovd xmm15, r11d",
        "xor r10d, r10d",
        "test r11d, r11d",
        "jz .L_fh_a_nr",
        "mov r12, rcx",
        "lea ecx, [r11 - 1]",
        "mov r10d, 1",
        "shl r10d, cl",
        "mov rcx, r12",
        ".L_fh_a_nr:",
        "vmovd xmm14, r10d",
        "vpbroadcastd ymm14, xmm14",
        "cmp rcx, 4",
        "jne .L_fh_a_wide",
        "vmovdqa xmm8, xmmword ptr [r9]",
        "vmovdqa xmm9, xmmword ptr [r9 + 16]",
        ".L_fh_a_w4:",
        "vmovq xmm0, qword ptr [rdi]",
        "vpshufd xmm4, xmm0, 0x00",
        "vpshufd xmm5, xmm0, 0x55",
        "vpmaddwd xmm4, xmm4, xmm8",
        "vpmaddwd xmm5, xmm5, xmm9",
        "vpaddd xmm0, xmm4, xmm5",
        "vpaddd xmm0, xmm0, xmm14",
        "vpsrad xmm0, xmm0, xmm15",
        "vmovdqu xmmword ptr [rdx], xmm0",
        "add rdi, rsi",
        "add rdx, 16",
        "dec r8",
        "jnz .L_fh_a_w4",
        "jmp .L_fh_a_done",
        ".L_fh_a_wide:",
        "mov r12, rcx",
        "cmp r12, 32",
        "mov eax, 32",
        "cmova r12, rax",
        "mov r13, rcx",
        "shl r13, 1",          // n_pairs * 4 = (w/2)*4 = w*2 bytes
        "lea r14, [r12 * 4]",  // tmp_row_stride_bytes = w_lim * 4
        ".L_fh_a_y:",
        "lea rax, [rdi + rsi]",
        "lea r10, [rax + rsi]",
        "lea r11, [r10 + rsi]",
        "mov rbx, rdx",
        "mov rbp, r9",
        "mov r15, r12",
        "shr r15, 3",
        ".L_fh_a_kb:",
        "vpxor ymm0, ymm0, ymm0",
        "vpxor ymm1, ymm1, ymm1",
        "vpxor ymm2, ymm2, ymm2",
        "vpxor ymm3, ymm3, ymm3",
        "xor ecx, ecx",
        ".L_fh_a_p:",
        "vmovdqu ymm4, ymmword ptr [rbp]",
        "add rbp, 32",
        "vpbroadcastd ymm5, dword ptr [rdi + rcx]",
        "vpbroadcastd ymm6, dword ptr [rax + rcx]",
        "vpbroadcastd ymm7, dword ptr [r10 + rcx]",
        "vpbroadcastd ymm8, dword ptr [r11 + rcx]",
        "vpmaddwd ymm5, ymm5, ymm4",
        "vpmaddwd ymm6, ymm6, ymm4",
        "vpmaddwd ymm7, ymm7, ymm4",
        "vpmaddwd ymm8, ymm8, ymm4",
        "vpaddd ymm0, ymm0, ymm5",
        "vpaddd ymm1, ymm1, ymm6",
        "vpaddd ymm2, ymm2, ymm7",
        "vpaddd ymm3, ymm3, ymm8",
        "add rcx, 4",
        "cmp rcx, r13",
        "jb .L_fh_a_p",
        "vpaddd ymm0, ymm0, ymm14",
        "vpaddd ymm1, ymm1, ymm14",
        "vpaddd ymm2, ymm2, ymm14",
        "vpaddd ymm3, ymm3, ymm14",
        "vpsrad ymm0, ymm0, xmm15",
        "vpsrad ymm1, ymm1, xmm15",
        "vpsrad ymm2, ymm2, xmm15",
        "vpsrad ymm3, ymm3, xmm15",
        "vmovdqu ymmword ptr [rbx], ymm0",
        "vmovdqu ymmword ptr [rbx + r14], ymm1",
        "vmovdqu ymmword ptr [rbx + r14 * 2], ymm2",
        "lea rcx, [r14 + r14 * 2]",
        "vmovdqu ymmword ptr [rbx + rcx], ymm3",
        "add rbx, 32",
        "dec r15",
        "jnz .L_fh_a_kb",
        "lea rdi, [r11 + rsi]",
        "lea rdx, [rdx + r14 * 4]",
        "sub r8, 4",
        "jnz .L_fh_a_y",
        ".L_fh_a_done:",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "vzeroupper",
        "ret",

        // =====================================================================
        // avs3_fwd_hor_vnni(rdi=res, rsi=stride_b, rdx=tmp, rcx=w, r8=h, r9=mat, [rsp+8]=sh1)
        // =====================================================================
        ".globl avs3_fwd_hor_vnni",
        ".p2align 4",
        "avs3_fwd_hor_vnni:",
        "push rbx",
        "push rbp",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "mov r11d, dword ptr [rsp + 56]",
        "vmovd xmm15, r11d",
        "xor r10d, r10d",
        "test r11d, r11d",
        "jz .L_fh_v_nr",
        "mov r12, rcx",
        "lea ecx, [r11 - 1]",
        "mov r10d, 1",
        "shl r10d, cl",
        "mov rcx, r12",
        ".L_fh_v_nr:",
        "vmovd xmm14, r10d",
        "vpbroadcastd ymm14, xmm14",
        "cmp rcx, 4",
        "jne .L_fh_v_wide",
        "vmovdqa xmm8, xmmword ptr [r9]",
        "vmovdqa xmm9, xmmword ptr [r9 + 16]",
        ".L_fh_v_w4:",
        "vmovq xmm0, qword ptr [rdi]",
        "vpshufd xmm4, xmm0, 0x00",
        "vpshufd xmm5, xmm0, 0x55",
        "vpmaddwd xmm0, xmm4, xmm8",
        "{{vex}} vpdpwssd xmm0, xmm5, xmm9",
        "vpaddd xmm0, xmm0, xmm14",
        "vpsrad xmm0, xmm0, xmm15",
        "vmovdqu xmmword ptr [rdx], xmm0",
        "add rdi, rsi",
        "add rdx, 16",
        "dec r8",
        "jnz .L_fh_v_w4",
        "jmp .L_fh_v_done",
        ".L_fh_v_wide:",
        "mov r12, rcx",
        "cmp r12, 32",
        "mov eax, 32",
        "cmova r12, rax",
        "mov r13, rcx",
        "shl r13, 1",
        "lea r14, [r12 * 4]",
        ".L_fh_v_y:",
        "lea rax, [rdi + rsi]",
        "lea r10, [rax + rsi]",
        "lea r11, [r10 + rsi]",
        "mov rbx, rdx",
        "mov rbp, r9",
        "mov r15, r12",
        "shr r15, 3",
        ".L_fh_v_kb:",
        "vpxor ymm0, ymm0, ymm0",
        "vpxor ymm1, ymm1, ymm1",
        "vpxor ymm2, ymm2, ymm2",
        "vpxor ymm3, ymm3, ymm3",
        "xor ecx, ecx",
        ".L_fh_v_p:",
        "vmovdqu ymm4, ymmword ptr [rbp]",
        "add rbp, 32",
        "vpbroadcastd ymm5, dword ptr [rdi + rcx]",
        "vpbroadcastd ymm6, dword ptr [rax + rcx]",
        "vpbroadcastd ymm7, dword ptr [r10 + rcx]",
        "vpbroadcastd ymm8, dword ptr [r11 + rcx]",
        "{{vex}} vpdpwssd ymm0, ymm5, ymm4",
        "{{vex}} vpdpwssd ymm1, ymm6, ymm4",
        "{{vex}} vpdpwssd ymm2, ymm7, ymm4",
        "{{vex}} vpdpwssd ymm3, ymm8, ymm4",
        "add rcx, 4",
        "cmp rcx, r13",
        "jb .L_fh_v_p",
        "vpaddd ymm0, ymm0, ymm14",
        "vpaddd ymm1, ymm1, ymm14",
        "vpaddd ymm2, ymm2, ymm14",
        "vpaddd ymm3, ymm3, ymm14",
        "vpsrad ymm0, ymm0, xmm15",
        "vpsrad ymm1, ymm1, xmm15",
        "vpsrad ymm2, ymm2, xmm15",
        "vpsrad ymm3, ymm3, xmm15",
        "vmovdqu ymmword ptr [rbx], ymm0",
        "vmovdqu ymmword ptr [rbx + r14], ymm1",
        "vmovdqu ymmword ptr [rbx + r14 * 2], ymm2",
        "lea rcx, [r14 + r14 * 2]",
        "vmovdqu ymmword ptr [rbx + rcx], ymm3",
        "add rbx, 32",
        "dec r15",
        "jnz .L_fh_v_kb",
        "lea rdi, [r11 + rsi]",
        "lea rdx, [rdx + r14 * 4]",
        "sub r8, 4",
        "jnz .L_fh_v_y",
        ".L_fh_v_done:",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "vzeroupper",
        "ret",

        // =====================================================================
        // avs3_fwd_ver_avx2(rdi=tmp, rsi=out, rdx=out_sb, rcx=w_lim, r8=h, r9=mat_i32, [rsp+8]=sh2, [rsp+16]=is_odd)
        // Zero-transpose vertical forward pass (4 output rows/iter, full i32 + exact mul181_shr8).
        // =====================================================================
        ".globl avs3_fwd_ver_avx2",
        ".p2align 4",
        "avs3_fwd_ver_avx2:",
        "push rbx",
        "push rbp",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "mov r11d, dword ptr [rsp + 56]",
        "vmovd xmm15, r11d",
        "xor r10d, r10d",
        "test r11d, r11d",
        "jz .L_fv_nr",
        "mov r12, rcx",
        "lea ecx, [r11 - 1]",
        "mov r10d, 1",
        "shl r10d, cl",
        "mov rcx, r12",
        ".L_fv_nr:",
        "vmovd xmm14, r10d",
        "vpbroadcastd ymm14, xmm14",
        "mov eax, 181",
        "vmovd xmm13, eax",
        "vpbroadcastq ymm13, xmm13",
        "mov eax, 128",
        "vmovd xmm12, eax",
        "vpbroadcastq ymm12, xmm12",
        "mov r12, r8",
        "cmp r12, 32",
        "mov eax, 32",
        "cmova r12, rax",        // h_lim
        "lea r14, [rcx * 4]",    // tmp_row_stride_bytes = w_lim * 4
        "lea r11, [r8 * 4]",     // mat_row_stride_bytes = h * 4
        "cmp rcx, 4",
        "jne .L_fv_wide",
        // w_lim == 4 (128-bit xmm path)
        "mov rbp, rsi",
        "mov r10, r9",
        "mov r15, r12",
        "shr r15, 2",
        "lea rax, [r11 + r11 * 2]",
        ".L_fv_w4_k:",
        "vpxor xmm0, xmm0, xmm0",
        "vpxor xmm1, xmm1, xmm1",
        "vpxor xmm2, xmm2, xmm2",
        "vpxor xmm3, xmm3, xmm3",
        "mov rbx, rdi",
        "mov rcx, r8",
        ".L_fv_w4_y:",
        "vmovdqu xmm4, xmmword ptr [rbx]",
        "vpbroadcastd xmm5, dword ptr [r10]",
        "vpbroadcastd xmm6, dword ptr [r10 + r11]",
        "vpbroadcastd xmm7, dword ptr [r10 + r11 * 2]",
        "vpbroadcastd xmm8, dword ptr [r10 + rax]",
        "vpmulld xmm5, xmm5, xmm4",
        "vpmulld xmm6, xmm6, xmm4",
        "vpmulld xmm7, xmm7, xmm4",
        "vpmulld xmm8, xmm8, xmm4",
        "vpaddd xmm0, xmm0, xmm5",
        "vpaddd xmm1, xmm1, xmm6",
        "vpaddd xmm2, xmm2, xmm7",
        "vpaddd xmm3, xmm3, xmm8",
        "add rbx, r14",
        "add r10, 4",
        "dec rcx",
        "jnz .L_fv_w4_y",
        "vpaddd xmm0, xmm0, xmm14",
        "vpaddd xmm1, xmm1, xmm14",
        "vpaddd xmm2, xmm2, xmm14",
        "vpaddd xmm3, xmm3, xmm14",
        "vpsrad xmm0, xmm0, xmm15",
        "vpsrad xmm1, xmm1, xmm15",
        "vpsrad xmm2, xmm2, xmm15",
        "vpsrad xmm3, xmm3, xmm15",
        "cmp dword ptr [rsp + 64], 0",
        "je .L_fv_w4_st",
        // Exact mul181_shr8_i64 on xmm0..xmm3
        "vpxor xmm9, xmm9, xmm9",
        "vpsrlq xmm4, xmm0, 32", "vpmuldq xmm5, xmm0, xmm13", "vpmuldq xmm4, xmm4, xmm13", "vpaddq xmm5, xmm5, xmm12", "vpaddq xmm4, xmm4, xmm12", "vpcmpgtq xmm6, xmm9, xmm5", "vpcmpgtq xmm7, xmm9, xmm4", "vpxor xmm5, xmm5, xmm6", "vpxor xmm4, xmm4, xmm7", "vpsrlq xmm5, xmm5, 8", "vpsrlq xmm4, xmm4, 8", "vpxor xmm5, xmm5, xmm6", "vpxor xmm4, xmm4, xmm7", "vpsllq xmm4, xmm4, 32", "vpblendd xmm0, xmm5, xmm4, 0x0A",
        "vpsrlq xmm4, xmm1, 32", "vpmuldq xmm5, xmm1, xmm13", "vpmuldq xmm4, xmm4, xmm13", "vpaddq xmm5, xmm5, xmm12", "vpaddq xmm4, xmm4, xmm12", "vpcmpgtq xmm6, xmm9, xmm5", "vpcmpgtq xmm7, xmm9, xmm4", "vpxor xmm5, xmm5, xmm6", "vpxor xmm4, xmm4, xmm7", "vpsrlq xmm5, xmm5, 8", "vpsrlq xmm4, xmm4, 8", "vpxor xmm5, xmm5, xmm6", "vpxor xmm4, xmm4, xmm7", "vpsllq xmm4, xmm4, 32", "vpblendd xmm1, xmm5, xmm4, 0x0A",
        "vpsrlq xmm4, xmm2, 32", "vpmuldq xmm5, xmm2, xmm13", "vpmuldq xmm4, xmm4, xmm13", "vpaddq xmm5, xmm5, xmm12", "vpaddq xmm4, xmm4, xmm12", "vpcmpgtq xmm6, xmm9, xmm5", "vpcmpgtq xmm7, xmm9, xmm4", "vpxor xmm5, xmm5, xmm6", "vpxor xmm4, xmm4, xmm7", "vpsrlq xmm5, xmm5, 8", "vpsrlq xmm4, xmm4, 8", "vpxor xmm5, xmm5, xmm6", "vpxor xmm4, xmm4, xmm7", "vpsllq xmm4, xmm4, 32", "vpblendd xmm2, xmm5, xmm4, 0x0A",
        "vpsrlq xmm4, xmm3, 32", "vpmuldq xmm5, xmm3, xmm13", "vpmuldq xmm4, xmm4, xmm13", "vpaddq xmm5, xmm5, xmm12", "vpaddq xmm4, xmm4, xmm12", "vpcmpgtq xmm6, xmm9, xmm5", "vpcmpgtq xmm7, xmm9, xmm4", "vpxor xmm5, xmm5, xmm6", "vpxor xmm4, xmm4, xmm7", "vpsrlq xmm5, xmm5, 8", "vpsrlq xmm4, xmm4, 8", "vpxor xmm5, xmm5, xmm6", "vpxor xmm4, xmm4, xmm7", "vpsllq xmm4, xmm4, 32", "vpblendd xmm3, xmm5, xmm4, 0x0A",
        ".L_fv_w4_st:",
        "vmovdqu xmmword ptr [rbp], xmm0",
        "vmovdqu xmmword ptr [rbp + rdx], xmm1",
        "vmovdqu xmmword ptr [rbp + rdx * 2], xmm2",
        "lea rcx, [rdx + rdx * 2]",
        "vmovdqu xmmword ptr [rbp + rcx], xmm3",
        "lea rbp, [rbp + rdx * 4]",
        "add r10, rax",
        "dec r15",
        "jnz .L_fv_w4_k",
        "jmp .L_fv_done",
        ".L_fv_wide:",
        "mov r13, rcx",
        "shr r13, 3",            // xb blocks = w_lim / 8
        "lea rax, [r11 + r11 * 2]",
        ".L_fv_x:",
        "mov rbp, rsi",
        "mov r10, r9",
        "mov r15, r12",
        "shr r15, 2",            // k blocks = h_lim / 4
        ".L_fv_k:",
        "vpxor ymm0, ymm0, ymm0",
        "vpxor ymm1, ymm1, ymm1",
        "vpxor ymm2, ymm2, ymm2",
        "vpxor ymm3, ymm3, ymm3",
        "mov rbx, rdi",
        "mov rcx, r8",
        ".L_fv_y:",
        "vmovdqu ymm4, ymmword ptr [rbx]",
        "vpbroadcastd ymm5, dword ptr [r10]",
        "vpbroadcastd ymm6, dword ptr [r10 + r11]",
        "vpbroadcastd ymm7, dword ptr [r10 + r11 * 2]",
        "vpbroadcastd ymm8, dword ptr [r10 + rax]",
        "vpmulld ymm5, ymm5, ymm4",
        "vpmulld ymm6, ymm6, ymm4",
        "vpmulld ymm7, ymm7, ymm4",
        "vpmulld ymm8, ymm8, ymm4",
        "vpaddd ymm0, ymm0, ymm5",
        "vpaddd ymm1, ymm1, ymm6",
        "vpaddd ymm2, ymm2, ymm7",
        "vpaddd ymm3, ymm3, ymm8",
        "add rbx, r14",
        "add r10, 4",
        "dec rcx",
        "jnz .L_fv_y",
        "vpaddd ymm0, ymm0, ymm14",
        "vpaddd ymm1, ymm1, ymm14",
        "vpaddd ymm2, ymm2, ymm14",
        "vpaddd ymm3, ymm3, ymm14",
        "vpsrad ymm0, ymm0, xmm15",
        "vpsrad ymm1, ymm1, xmm15",
        "vpsrad ymm2, ymm2, xmm15",
        "vpsrad ymm3, ymm3, xmm15",
        "cmp dword ptr [rsp + 64], 0",
        "je .L_fv_st",
        "vpxor ymm9, ymm9, ymm9",
        "vpsrlq ymm4, ymm0, 32", "vpmuldq ymm5, ymm0, ymm13", "vpmuldq ymm4, ymm4, ymm13", "vpaddq ymm5, ymm5, ymm12", "vpaddq ymm4, ymm4, ymm12", "vpcmpgtq ymm6, ymm9, ymm5", "vpcmpgtq ymm7, ymm9, ymm4", "vpxor ymm5, ymm5, ymm6", "vpxor ymm4, ymm4, ymm7", "vpsrlq ymm5, ymm5, 8", "vpsrlq ymm4, ymm4, 8", "vpxor ymm5, ymm5, ymm6", "vpxor ymm4, ymm4, ymm7", "vpsllq ymm4, ymm4, 32", "vpblendd ymm0, ymm5, ymm4, 0xAA",
        "vpsrlq ymm4, ymm1, 32", "vpmuldq ymm5, ymm1, ymm13", "vpmuldq ymm4, ymm4, ymm13", "vpaddq ymm5, ymm5, ymm12", "vpaddq ymm4, ymm4, ymm12", "vpcmpgtq ymm6, ymm9, ymm5", "vpcmpgtq ymm7, ymm9, ymm4", "vpxor ymm5, ymm5, ymm6", "vpxor ymm4, ymm4, ymm7", "vpsrlq ymm5, ymm5, 8", "vpsrlq ymm4, ymm4, 8", "vpxor ymm5, ymm5, ymm6", "vpxor ymm4, ymm4, ymm7", "vpsllq ymm4, ymm4, 32", "vpblendd ymm1, ymm5, ymm4, 0xAA",
        "vpsrlq ymm4, ymm2, 32", "vpmuldq ymm5, ymm2, ymm13", "vpmuldq ymm4, ymm4, ymm13", "vpaddq ymm5, ymm5, ymm12", "vpaddq ymm4, ymm4, ymm12", "vpcmpgtq ymm6, ymm9, ymm5", "vpcmpgtq ymm7, ymm9, ymm4", "vpxor ymm5, ymm5, ymm6", "vpxor ymm4, ymm4, ymm7", "vpsrlq ymm5, ymm5, 8", "vpsrlq ymm4, ymm4, 8", "vpxor ymm5, ymm5, ymm6", "vpxor ymm4, ymm4, ymm7", "vpsllq ymm4, ymm4, 32", "vpblendd ymm2, ymm5, ymm4, 0xAA",
        "vpsrlq ymm4, ymm3, 32", "vpmuldq ymm5, ymm3, ymm13", "vpmuldq ymm4, ymm4, ymm13", "vpaddq ymm5, ymm5, ymm12", "vpaddq ymm4, ymm4, ymm12", "vpcmpgtq ymm6, ymm9, ymm5", "vpcmpgtq ymm7, ymm9, ymm4", "vpxor ymm5, ymm5, ymm6", "vpxor ymm4, ymm4, ymm7", "vpsrlq ymm5, ymm5, 8", "vpsrlq ymm4, ymm4, 8", "vpxor ymm5, ymm5, ymm6", "vpxor ymm4, ymm4, ymm7", "vpsllq ymm4, ymm4, 32", "vpblendd ymm3, ymm5, ymm4, 0xAA",
        ".L_fv_st:",
        "vmovdqu ymmword ptr [rbp], ymm0",
        "vmovdqu ymmword ptr [rbp + rdx], ymm1",
        "vmovdqu ymmword ptr [rbp + rdx * 2], ymm2",
        "lea rcx, [rdx + rdx * 2]",
        "vmovdqu ymmword ptr [rbp + rcx], ymm3",
        "lea rbp, [rbp + rdx * 4]",
        "add r10, rax",
        "dec r15",
        "jnz .L_fv_k",
        "add rdi, 32",
        "add rsi, 32",
        "dec r13",
        "jnz .L_fv_x",
        ".L_fv_done:",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "vzeroupper",
        "ret",

        // =====================================================================
        // avs3_inv_ver_avx2(rdi=coeff, rsi=coeff_sb, rdx=tmp, rcx=w_lim, r8=h, r9=mat_t)
        // Zero-transpose vertical inverse pass (4 rows/iter, pure i16 vpmaddwd + vpackssdw).
        // =====================================================================
        ".globl avs3_inv_ver_avx2",
        ".p2align 4",
        "avs3_inv_ver_avx2:",
        "push rbx",
        "push rbp",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "mov eax, 16",
        "vmovd xmm14, eax",
        "vpbroadcastd ymm14, xmm14",
        "mov r13, r8",
        "cmp r13, 32",
        "mov eax, 32",
        "cmova r13, rax",        // h_lim
        "shl r13, 1",            // n_pairs * 4 = h_lim * 2 bytes
        "lea r14, [rcx * 2]",    // tmp_row_stride_bytes = w_lim * 2
        "lea r11, [r13 + r13 * 2]", // 3 * mat_row_bytes
        "cmp rcx, 4",
        "jne .L_iv_a_wide",
        // w_lim == 4 (128-bit xmm)
        "mov r10, r9",
        "mov rbp, rdx",
        "mov r15, r8",
        "shr r15, 2",
        ".L_iv_a_w4_y:",
        "vpxor xmm0, xmm0, xmm0",
        "vpxor xmm1, xmm1, xmm1",
        "vpxor xmm2, xmm2, xmm2",
        "vpxor xmm3, xmm3, xmm3",
        "mov rax, rdi",
        "xor ecx, ecx",
        ".L_iv_a_w4_p:",
        "vmovq xmm4, qword ptr [rax]",
        "vmovq xmm5, qword ptr [rax + rsi]",
        "vpunpcklwd xmm4, xmm4, xmm5",
        "lea rbx, [r10 + rcx]",
        "vpbroadcastd xmm5, dword ptr [rbx]",
        "vpbroadcastd xmm6, dword ptr [rbx + r13]",
        "vpbroadcastd xmm7, dword ptr [rbx + r13 * 2]",
        "vpbroadcastd xmm8, dword ptr [rbx + r11]",
        "vpmaddwd xmm5, xmm5, xmm4",
        "vpmaddwd xmm6, xmm6, xmm4",
        "vpmaddwd xmm7, xmm7, xmm4",
        "vpmaddwd xmm8, xmm8, xmm4",
        "vpaddd xmm0, xmm0, xmm5",
        "vpaddd xmm1, xmm1, xmm6",
        "vpaddd xmm2, xmm2, xmm7",
        "vpaddd xmm3, xmm3, xmm8",
        "lea rax, [rax + rsi * 2]",
        "add rcx, 4",
        "cmp rcx, r13",
        "jb .L_iv_a_w4_p",
        "vpaddd xmm0, xmm0, xmm14", "vpsrad xmm0, xmm0, 5", "vpackssdw xmm0, xmm0, xmm0", "vmovq qword ptr [rbp], xmm0",
        "vpaddd xmm1, xmm1, xmm14", "vpsrad xmm1, xmm1, 5", "vpackssdw xmm1, xmm1, xmm1", "vmovq qword ptr [rbp + 8], xmm1",
        "vpaddd xmm2, xmm2, xmm14", "vpsrad xmm2, xmm2, 5", "vpackssdw xmm2, xmm2, xmm2", "vmovq qword ptr [rbp + 16], xmm2",
        "vpaddd xmm3, xmm3, xmm14", "vpsrad xmm3, xmm3, 5", "vpackssdw xmm3, xmm3, xmm3", "vmovq qword ptr [rbp + 24], xmm3",
        "add rbp, 32",
        "lea r10, [r10 + r13 * 4]",
        "dec r15",
        "jnz .L_iv_a_w4_y",
        "jmp .L_iv_a_done",
        ".L_iv_a_wide:",
        "mov r12, rcx",
        "shr r12, 3",            // xb blocks = w_lim / 8
        ".L_iv_a_x:",
        "mov r10, r9",
        "mov rbp, rdx",
        "mov r15, r8",
        "shr r15, 2",            // y blocks = h / 4
        ".L_iv_a_y:",
        "vpxor ymm0, ymm0, ymm0",
        "vpxor ymm1, ymm1, ymm1",
        "vpxor ymm2, ymm2, ymm2",
        "vpxor ymm3, ymm3, ymm3",
        "mov rax, rdi",
        "xor ecx, ecx",
        ".L_iv_a_p:",
        "vmovdqu xmm4, xmmword ptr [rax]",
        "vmovdqu xmm5, xmmword ptr [rax + rsi]",
        "vpunpcklwd xmm6, xmm4, xmm5",
        "vpunpckhwd xmm7, xmm4, xmm5",
        "vinserti128 ymm4, ymm6, xmm7, 1",
        "lea rbx, [r10 + rcx]",
        "vpbroadcastd ymm5, dword ptr [rbx]",
        "vpbroadcastd ymm6, dword ptr [rbx + r13]",
        "vpbroadcastd ymm7, dword ptr [rbx + r13 * 2]",
        "vpbroadcastd ymm8, dword ptr [rbx + r11]",
        "vpmaddwd ymm5, ymm5, ymm4",
        "vpmaddwd ymm6, ymm6, ymm4",
        "vpmaddwd ymm7, ymm7, ymm4",
        "vpmaddwd ymm8, ymm8, ymm4",
        "vpaddd ymm0, ymm0, ymm5",
        "vpaddd ymm1, ymm1, ymm6",
        "vpaddd ymm2, ymm2, ymm7",
        "vpaddd ymm3, ymm3, ymm8",
        "lea rax, [rax + rsi * 2]",
        "add rcx, 4",
        "cmp rcx, r13",
        "jb .L_iv_a_p",
        "vpaddd ymm0, ymm0, ymm14", "vpsrad ymm0, ymm0, 5", "vpackssdw ymm0, ymm0, ymm0", "vpermq ymm0, ymm0, 0xD8", "vmovdqu xmmword ptr [rbp], xmm0",
        "vpaddd ymm1, ymm1, ymm14", "vpsrad ymm1, ymm1, 5", "vpackssdw ymm1, ymm1, ymm1", "vpermq ymm1, ymm1, 0xD8", "vmovdqu xmmword ptr [rbp + r14], xmm1",
        "vpaddd ymm2, ymm2, ymm14", "vpsrad ymm2, ymm2, 5", "vpackssdw ymm2, ymm2, ymm2", "vpermq ymm2, ymm2, 0xD8", "vmovdqu xmmword ptr [rbp + r14 * 2], xmm2",
        "lea rbx, [r14 + r14 * 2]",
        "vpaddd ymm3, ymm3, ymm14", "vpsrad ymm3, ymm3, 5", "vpackssdw ymm3, ymm3, ymm3", "vpermq ymm3, ymm3, 0xD8", "vmovdqu xmmword ptr [rbp + rbx], xmm3",
        "lea rbp, [rbp + r14 * 4]",
        "lea r10, [r10 + r13 * 4]",
        "dec r15",
        "jnz .L_iv_a_y",
        "add rdi, 16",
        "add rdx, 16",
        "dec r12",
        "jnz .L_iv_a_x",
        ".L_iv_a_done:",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "vzeroupper",
        "ret",

        // =====================================================================
        // avs3_inv_ver_vnni(rdi=coeff, rsi=coeff_sb, rdx=tmp, rcx=w_lim, r8=h, r9=mat_t)
        // =====================================================================
        ".globl avs3_inv_ver_vnni",
        ".p2align 4",
        "avs3_inv_ver_vnni:",
        "push rbx",
        "push rbp",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "mov eax, 16",
        "vmovd xmm14, eax",
        "vpbroadcastd ymm14, xmm14",
        "mov r13, r8",
        "cmp r13, 32",
        "mov eax, 32",
        "cmova r13, rax",
        "shl r13, 1",
        "lea r14, [rcx * 2]",
        "lea r11, [r13 + r13 * 2]",
        "cmp rcx, 4",
        "jne .L_iv_v_wide",
        "mov r10, r9",
        "mov rbp, rdx",
        "mov r15, r8",
        "shr r15, 2",
        ".L_iv_v_w4_y:",
        "vpxor xmm0, xmm0, xmm0",
        "vpxor xmm1, xmm1, xmm1",
        "vpxor xmm2, xmm2, xmm2",
        "vpxor xmm3, xmm3, xmm3",
        "mov rax, rdi",
        "xor ecx, ecx",
        ".L_iv_v_w4_p:",
        "vmovq xmm4, qword ptr [rax]",
        "vmovq xmm5, qword ptr [rax + rsi]",
        "vpunpcklwd xmm4, xmm4, xmm5",
        "lea rbx, [r10 + rcx]",
        "vpbroadcastd xmm5, dword ptr [rbx]",
        "vpbroadcastd xmm6, dword ptr [rbx + r13]",
        "vpbroadcastd xmm7, dword ptr [rbx + r13 * 2]",
        "vpbroadcastd xmm8, dword ptr [rbx + r11]",
        "{{vex}} vpdpwssd xmm0, xmm5, xmm4",
        "{{vex}} vpdpwssd xmm1, xmm6, xmm4",
        "{{vex}} vpdpwssd xmm2, xmm7, xmm4",
        "{{vex}} vpdpwssd xmm3, xmm8, xmm4",
        "lea rax, [rax + rsi * 2]",
        "add rcx, 4",
        "cmp rcx, r13",
        "jb .L_iv_v_w4_p",
        "vpaddd xmm0, xmm0, xmm14", "vpsrad xmm0, xmm0, 5", "vpackssdw xmm0, xmm0, xmm0", "vmovq qword ptr [rbp], xmm0",
        "vpaddd xmm1, xmm1, xmm14", "vpsrad xmm1, xmm1, 5", "vpackssdw xmm1, xmm1, xmm1", "vmovq qword ptr [rbp + 8], xmm1",
        "vpaddd xmm2, xmm2, xmm14", "vpsrad xmm2, xmm2, 5", "vpackssdw xmm2, xmm2, xmm2", "vmovq qword ptr [rbp + 16], xmm2",
        "vpaddd xmm3, xmm3, xmm14", "vpsrad xmm3, xmm3, 5", "vpackssdw xmm3, xmm3, xmm3", "vmovq qword ptr [rbp + 24], xmm3",
        "add rbp, 32",
        "lea r10, [r10 + r13 * 4]",
        "dec r15",
        "jnz .L_iv_v_w4_y",
        "jmp .L_iv_v_done",
        ".L_iv_v_wide:",
        "mov r12, rcx",
        "shr r12, 3",
        ".L_iv_v_x:",
        "mov r10, r9",
        "mov rbp, rdx",
        "mov r15, r8",
        "shr r15, 2",
        ".L_iv_v_y:",
        "vpxor ymm0, ymm0, ymm0",
        "vpxor ymm1, ymm1, ymm1",
        "vpxor ymm2, ymm2, ymm2",
        "vpxor ymm3, ymm3, ymm3",
        "mov rax, rdi",
        "xor ecx, ecx",
        ".L_iv_v_p:",
        "vmovdqu xmm4, xmmword ptr [rax]",
        "vmovdqu xmm5, xmmword ptr [rax + rsi]",
        "vpunpcklwd xmm6, xmm4, xmm5",
        "vpunpckhwd xmm7, xmm4, xmm5",
        "vinserti128 ymm4, ymm6, xmm7, 1",
        "lea rbx, [r10 + rcx]",
        "vpbroadcastd ymm5, dword ptr [rbx]",
        "vpbroadcastd ymm6, dword ptr [rbx + r13]",
        "vpbroadcastd ymm7, dword ptr [rbx + r13 * 2]",
        "vpbroadcastd ymm8, dword ptr [rbx + r11]",
        "{{vex}} vpdpwssd ymm0, ymm5, ymm4",
        "{{vex}} vpdpwssd ymm1, ymm6, ymm4",
        "{{vex}} vpdpwssd ymm2, ymm7, ymm4",
        "{{vex}} vpdpwssd ymm3, ymm8, ymm4",
        "lea rax, [rax + rsi * 2]",
        "add rcx, 4",
        "cmp rcx, r13",
        "jb .L_iv_v_p",
        "vpaddd ymm0, ymm0, ymm14", "vpsrad ymm0, ymm0, 5", "vpackssdw ymm0, ymm0, ymm0", "vpermq ymm0, ymm0, 0xD8", "vmovdqu xmmword ptr [rbp], xmm0",
        "vpaddd ymm1, ymm1, ymm14", "vpsrad ymm1, ymm1, 5", "vpackssdw ymm1, ymm1, ymm1", "vpermq ymm1, ymm1, 0xD8", "vmovdqu xmmword ptr [rbp + r14], xmm1",
        "vpaddd ymm2, ymm2, ymm14", "vpsrad ymm2, ymm2, 5", "vpackssdw ymm2, ymm2, ymm2", "vpermq ymm2, ymm2, 0xD8", "vmovdqu xmmword ptr [rbp + r14 * 2], xmm2",
        "lea rbx, [r14 + r14 * 2]",
        "vpaddd ymm3, ymm3, ymm14", "vpsrad ymm3, ymm3, 5", "vpackssdw ymm3, ymm3, ymm3", "vpermq ymm3, ymm3, 0xD8", "vmovdqu xmmword ptr [rbp + rbx], xmm3",
        "lea rbp, [rbp + r14 * 4]",
        "lea r10, [r10 + r13 * 4]",
        "dec r15",
        "jnz .L_iv_v_y",
        "add rdi, 16",
        "add rdx, 16",
        "dec r12",
        "jnz .L_iv_v_x",
        ".L_iv_v_done:",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "vzeroupper",
        "ret",

        // =====================================================================
        // avs3_inv_hor_avx2(rdi=tmp, rsi=res, rdx=res_sb, rcx=w, r8=h, r9=mat_t, [rsp+8]=sh1, [rsp+16]=max)
        // Zero-transpose horizontal inverse pass (4 rows/iter, pure i16 vpmaddwd + vpackssdw).
        // =====================================================================
        ".globl avs3_inv_hor_avx2",
        ".p2align 4",
        "avs3_inv_hor_avx2:",
        "push rbx",
        "push rbp",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "mov r11d, dword ptr [rsp + 56]",
        "vmovd xmm15, r11d",
        "mov r12, rcx",
        "lea ecx, [r11 - 1]",
        "mov eax, 1",
        "shl eax, cl",
        "mov rcx, r12",
        "vmovd xmm14, eax",
        "vpbroadcastd ymm14, xmm14",
        "mov eax, dword ptr [rsp + 64]",
        "vmovd xmm13, eax",
        "vpbroadcastd ymm13, xmm13",
        "not eax",
        "vmovd xmm12, eax",
        "vpbroadcastd ymm12, xmm12",
        "cmp rcx, 4",
        "jne .L_ih_a_wide",
        "vmovdqa xmm8, xmmword ptr [r9]",
        "vmovdqa xmm9, xmmword ptr [r9 + 16]",
        ".L_ih_a_w4:",
        "vmovq xmm0, qword ptr [rdi]",
        "vpshufd xmm4, xmm0, 0x00",
        "vpshufd xmm5, xmm0, 0x55",
        "vpmaddwd xmm4, xmm4, xmm8",
        "vpmaddwd xmm5, xmm5, xmm9",
        "vpaddd xmm0, xmm4, xmm5",
        "vpaddd xmm0, xmm0, xmm14",
        "vpsrad xmm0, xmm0, xmm15",
        "vpmaxsd xmm0, xmm0, xmm12",
        "vpminsd xmm0, xmm0, xmm13",
        "vpackssdw xmm0, xmm0, xmm0",
        "vmovq qword ptr [rsi], xmm0",
        "add rdi, 8",
        "add rsi, rdx",
        "dec r8",
        "jnz .L_ih_a_w4",
        "jmp .L_ih_a_done",
        ".L_ih_a_wide:",
        "mov r12, rcx",
        "cmp r12, 32",
        "mov eax, 32",
        "cmova r12, rax",        // w_lim
        "mov r13, r12",
        "shl r13, 1",            // n_pairs_lim * 4 = w_lim * 2 bytes
        "mov r14, r13",          // tmp_row_stride_bytes = w_lim * 2
        "mov [rsp + 64], rcx",   // save w
        ".L_ih_a_y:",
        "lea rax, [rdi + r14]",
        "lea r10, [rax + r14]",
        "lea r11, [r10 + r14]",
        "mov rbx, rsi",
        "mov rbp, r9",
        "mov r15, qword ptr [rsp + 64]",
        "shr r15, 3",            // kb = w / 8
        ".L_ih_a_kb:",
        "vpxor ymm0, ymm0, ymm0",
        "vpxor ymm1, ymm1, ymm1",
        "vpxor ymm2, ymm2, ymm2",
        "vpxor ymm3, ymm3, ymm3",
        "xor ecx, ecx",
        ".L_ih_a_p:",
        "vmovdqu ymm4, ymmword ptr [rbp]",
        "add rbp, 32",
        "vpbroadcastd ymm5, dword ptr [rdi + rcx]",
        "vpbroadcastd ymm6, dword ptr [rax + rcx]",
        "vpbroadcastd ymm7, dword ptr [r10 + rcx]",
        "vpbroadcastd ymm8, dword ptr [r11 + rcx]",
        "vpmaddwd ymm5, ymm5, ymm4",
        "vpmaddwd ymm6, ymm6, ymm4",
        "vpmaddwd ymm7, ymm7, ymm4",
        "vpmaddwd ymm8, ymm8, ymm4",
        "vpaddd ymm0, ymm0, ymm5",
        "vpaddd ymm1, ymm1, ymm6",
        "vpaddd ymm2, ymm2, ymm7",
        "vpaddd ymm3, ymm3, ymm8",
        "add rcx, 4",
        "cmp rcx, r13",
        "jb .L_ih_a_p",
        "vpaddd ymm0, ymm0, ymm14", "vpsrad ymm0, ymm0, xmm15", "vpmaxsd ymm0, ymm0, ymm12", "vpminsd ymm0, ymm0, ymm13", "vpackssdw ymm0, ymm0, ymm0", "vpermq ymm0, ymm0, 0xD8", "vmovdqu xmmword ptr [rbx], xmm0",
        "vpaddd ymm1, ymm1, ymm14", "vpsrad ymm1, ymm1, xmm15", "vpmaxsd ymm1, ymm1, ymm12", "vpminsd ymm1, ymm1, ymm13", "vpackssdw ymm1, ymm1, ymm1", "vpermq ymm1, ymm1, 0xD8", "vmovdqu xmmword ptr [rbx + rdx], xmm1",
        "vpaddd ymm2, ymm2, ymm14", "vpsrad ymm2, ymm2, xmm15", "vpmaxsd ymm2, ymm2, ymm12", "vpminsd ymm2, ymm2, ymm13", "vpackssdw ymm2, ymm2, ymm2", "vpermq ymm2, ymm2, 0xD8", "vmovdqu xmmword ptr [rbx + rdx * 2], xmm2",
        "lea rcx, [rdx + rdx * 2]",
        "vpaddd ymm3, ymm3, ymm14", "vpsrad ymm3, ymm3, xmm15", "vpmaxsd ymm3, ymm3, ymm12", "vpminsd ymm3, ymm3, ymm13", "vpackssdw ymm3, ymm3, ymm3", "vpermq ymm3, ymm3, 0xD8", "vmovdqu xmmword ptr [rbx + rcx], xmm3",
        "add rbx, 16",
        "dec r15",
        "jnz .L_ih_a_kb",
        "lea rdi, [r11 + r14]",
        "lea rsi, [rsi + rdx * 4]",
        "sub r8, 4",
        "jnz .L_ih_a_y",
        ".L_ih_a_done:",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "vzeroupper",
        "ret",

        // =====================================================================
        // avs3_inv_hor_vnni(rdi=tmp, rsi=res, rdx=res_sb, rcx=w, r8=h, r9=mat_t, [rsp+8]=sh1, [rsp+16]=max)
        // =====================================================================
        ".globl avs3_inv_hor_vnni",
        ".p2align 4",
        "avs3_inv_hor_vnni:",
        "push rbx",
        "push rbp",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "mov r11d, dword ptr [rsp + 56]",
        "vmovd xmm15, r11d",
        "mov r12, rcx",
        "lea ecx, [r11 - 1]",
        "mov eax, 1",
        "shl eax, cl",
        "mov rcx, r12",
        "vmovd xmm14, eax",
        "vpbroadcastd ymm14, xmm14",
        "mov eax, dword ptr [rsp + 64]",
        "vmovd xmm13, eax",
        "vpbroadcastd ymm13, xmm13",
        "not eax",
        "vmovd xmm12, eax",
        "vpbroadcastd ymm12, xmm12",
        "cmp rcx, 4",
        "jne .L_ih_v_wide",
        "vmovdqa xmm8, xmmword ptr [r9]",
        "vmovdqa xmm9, xmmword ptr [r9 + 16]",
        ".L_ih_v_w4:",
        "vmovq xmm0, qword ptr [rdi]",
        "vpshufd xmm4, xmm0, 0x00",
        "vpshufd xmm5, xmm0, 0x55",
        "vpmaddwd xmm0, xmm4, xmm8",
        "{{vex}} vpdpwssd xmm0, xmm5, xmm9",
        "vpaddd xmm0, xmm0, xmm14",
        "vpsrad xmm0, xmm0, xmm15",
        "vpmaxsd xmm0, xmm0, xmm12",
        "vpminsd xmm0, xmm0, xmm13",
        "vpackssdw xmm0, xmm0, xmm0",
        "vmovq qword ptr [rsi], xmm0",
        "add rdi, 8",
        "add rsi, rdx",
        "dec r8",
        "jnz .L_ih_v_w4",
        "jmp .L_ih_v_done",
        ".L_ih_v_wide:",
        "mov r12, rcx",
        "cmp r12, 32",
        "mov eax, 32",
        "cmova r12, rax",
        "mov r13, r12",
        "shl r13, 1",
        "mov r14, r13",
        "mov [rsp + 64], rcx",
        ".L_ih_v_y:",
        "lea rax, [rdi + r14]",
        "lea r10, [rax + r14]",
        "lea r11, [r10 + r14]",
        "mov rbx, rsi",
        "mov rbp, r9",
        "mov r15, qword ptr [rsp + 64]",
        "shr r15, 3",
        ".L_ih_v_kb:",
        "vpxor ymm0, ymm0, ymm0",
        "vpxor ymm1, ymm1, ymm1",
        "vpxor ymm2, ymm2, ymm2",
        "vpxor ymm3, ymm3, ymm3",
        "xor ecx, ecx",
        ".L_ih_v_p:",
        "vmovdqu ymm4, ymmword ptr [rbp]",
        "add rbp, 32",
        "vpbroadcastd ymm5, dword ptr [rdi + rcx]",
        "vpbroadcastd ymm6, dword ptr [rax + rcx]",
        "vpbroadcastd ymm7, dword ptr [r10 + rcx]",
        "vpbroadcastd ymm8, dword ptr [r11 + rcx]",
        "{{vex}} vpdpwssd ymm0, ymm5, ymm4",
        "{{vex}} vpdpwssd ymm1, ymm6, ymm4",
        "{{vex}} vpdpwssd ymm2, ymm7, ymm4",
        "{{vex}} vpdpwssd ymm3, ymm8, ymm4",
        "add rcx, 4",
        "cmp rcx, r13",
        "jb .L_ih_v_p",
        "vpaddd ymm0, ymm0, ymm14", "vpsrad ymm0, ymm0, xmm15", "vpmaxsd ymm0, ymm0, ymm12", "vpminsd ymm0, ymm0, ymm13", "vpackssdw ymm0, ymm0, ymm0", "vpermq ymm0, ymm0, 0xD8", "vmovdqu xmmword ptr [rbx], xmm0",
        "vpaddd ymm1, ymm1, ymm14", "vpsrad ymm1, ymm1, xmm15", "vpmaxsd ymm1, ymm1, ymm12", "vpminsd ymm1, ymm1, ymm13", "vpackssdw ymm1, ymm1, ymm1", "vpermq ymm1, ymm1, 0xD8", "vmovdqu xmmword ptr [rbx + rdx], xmm1",
        "vpaddd ymm2, ymm2, ymm14", "vpsrad ymm2, ymm2, xmm15", "vpmaxsd ymm2, ymm2, ymm12", "vpminsd ymm2, ymm2, ymm13", "vpackssdw ymm2, ymm2, ymm2", "vpermq ymm2, ymm2, 0xD8", "vmovdqu xmmword ptr [rbx + rdx * 2], xmm2",
        "lea rcx, [rdx + rdx * 2]",
        "vpaddd ymm3, ymm3, ymm14", "vpsrad ymm3, ymm3, xmm15", "vpmaxsd ymm3, ymm3, ymm12", "vpminsd ymm3, ymm3, ymm13", "vpackssdw ymm3, ymm3, ymm3", "vpermq ymm3, ymm3, 0xD8", "vmovdqu xmmword ptr [rbx + rcx], xmm3",
        "add rbx, 16",
        "dec r15",
        "jnz .L_ih_v_kb",
        "lea rdi, [r11 + r14]",
        "lea rsi, [rsi + rdx * 4]",
        "sub r8, 4",
        "jnz .L_ih_v_y",
        ".L_ih_v_done:",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "vzeroupper",
        "ret",
        options()
    );

    pub unsafe fn fwd_trans_2d_asm_avx2(
        res: &[i16],
        res_stride: usize,
        fwd_coeff: &mut [i32],
        w: usize,
        h: usize,
        tr_h: TrType,
        tr_v: TrType,
    ) {
        if tr_h == TrType::Dct2 && tr_v == TrType::Dct2 {
            if w == 4 && h == 4 {
                avs3_fwd_dct2_4x4_avx2(res.as_ptr(), res_stride * 2, fwd_coeff.as_mut_ptr(), FWD_DCT2_4_AB.0.as_ptr());
                return;
            }
            if w == 8 && h == 8 {
                avs3_fwd_dct2_8x8_avx2(res.as_ptr(), res_stride * 2, fwd_coeff.as_mut_ptr(), FWD_DCT2_8_PAIRS.0.as_ptr());
                return;
            }
        }
        fwd_trans_2d_asm_general(res, res_stride, fwd_coeff, w, h, tr_h, tr_v, false);
    }

    pub unsafe fn fwd_trans_2d_asm_vnni(
        res: &[i16],
        res_stride: usize,
        fwd_coeff: &mut [i32],
        w: usize,
        h: usize,
        tr_h: TrType,
        tr_v: TrType,
    ) {
        if tr_h == TrType::Dct2 && tr_v == TrType::Dct2 {
            if w == 4 && h == 4 {
                avs3_fwd_dct2_4x4_avx2(res.as_ptr(), res_stride * 2, fwd_coeff.as_mut_ptr(), FWD_DCT2_4_AB.0.as_ptr());
                return;
            }
            if w == 8 && h == 8 {
                avs3_fwd_dct2_8x8_vnni(res.as_ptr(), res_stride * 2, fwd_coeff.as_mut_ptr(), FWD_DCT2_8_PAIRS.0.as_ptr());
                return;
            }
        }
        fwd_trans_2d_asm_general(res, res_stride, fwd_coeff, w, h, tr_h, tr_v, true);
    }

    #[inline(never)]
    unsafe fn fwd_trans_2d_asm_general(
        res: &[i16],
        res_stride: usize,
        fwd_coeff: &mut [i32],
        w: usize,
        h: usize,
        tr_h: TrType,
        tr_v: TrType,
        use_vnni: bool,
    ) {
        let log2_w = crate::types::avs3_log2(w);
        let log2_h = crate::types::avs3_log2(h);
        let m = (log2_w + log2_h) >> 1;
        let is_odd = ((log2_w + log2_h) & 1) as u32;
        let sh1 = (log2_w - 1) as u32;
        let sh2 = (6 + m - log2_w) as u32;
        if w > 32 || h > 32 {
            fwd_coeff[..w * h].fill(0);
        }
        let mats = packed_mats();
        let mat_h = mats.fwd_hor[tr_h as usize][log2_w - 2].as_ptr();
        let mat_v = mats.fwd_ver[tr_v as usize][log2_h - 2].as_ptr();
        let w_lim = w.min(32);
        let mut tmp_buf = core::mem::MaybeUninit::<[i32; 64 * 32]>::uninit();
        let tmp_ptr = tmp_buf.as_mut_ptr() as *mut i32;
        if use_vnni {
            avs3_fwd_hor_vnni(res.as_ptr(), res_stride * 2, tmp_ptr, w, h, mat_h, sh1);
        } else {
            avs3_fwd_hor_avx2(res.as_ptr(), res_stride * 2, tmp_ptr, w, h, mat_h, sh1);
        }
        avs3_fwd_ver_avx2(tmp_ptr, fwd_coeff.as_mut_ptr(), w * 4, w_lim, h, mat_v, sh2, is_odd);
    }

    pub unsafe fn inv_trans_2d_asm_avx2(
        coeff: &[i16],
        res: &mut [i16],
        res_stride: usize,
        w: usize,
        h: usize,
        bit_depth: i32,
        tr_h: TrType,
        tr_v: TrType,
    ) {
        let shift1 = (20 - bit_depth) as u32;
        let max_val = (1i32 << bit_depth) - 1;
        if tr_h == TrType::Dct2 && tr_v == TrType::Dct2 {
            if w == 4 && h == 4 {
                avs3_inv_dct2_4x4_avx2(coeff.as_ptr(), res.as_mut_ptr(), res_stride * 2, INV_DCT2_4_AB.0.as_ptr(), shift1, max_val);
                return;
            }
            if w == 8 && h == 8 {
                avs3_inv_dct2_8x8_avx2(coeff.as_ptr(), res.as_mut_ptr(), res_stride * 2, INV_DCT2_8_TBL.0.as_ptr(), shift1, max_val);
                return;
            }
        }
        inv_trans_2d_asm_general(coeff, res, res_stride, w, h, shift1, max_val, tr_h, tr_v, false);
    }

    pub unsafe fn inv_trans_2d_asm_vnni(
        coeff: &[i16],
        res: &mut [i16],
        res_stride: usize,
        w: usize,
        h: usize,
        bit_depth: i32,
        tr_h: TrType,
        tr_v: TrType,
    ) {
        let shift1 = (20 - bit_depth) as u32;
        let max_val = (1i32 << bit_depth) - 1;
        if tr_h == TrType::Dct2 && tr_v == TrType::Dct2 {
            if w == 4 && h == 4 {
                avs3_inv_dct2_4x4_avx2(coeff.as_ptr(), res.as_mut_ptr(), res_stride * 2, INV_DCT2_4_AB.0.as_ptr(), shift1, max_val);
                return;
            }
            if w == 8 && h == 8 {
                avs3_inv_dct2_8x8_vnni(coeff.as_ptr(), res.as_mut_ptr(), res_stride * 2, INV_DCT2_8_TBL.0.as_ptr(), shift1, max_val);
                return;
            }
        }
        inv_trans_2d_asm_general(coeff, res, res_stride, w, h, shift1, max_val, tr_h, tr_v, true);
    }

    #[inline(never)]
    unsafe fn inv_trans_2d_asm_general(
        coeff: &[i16],
        res: &mut [i16],
        res_stride: usize,
        w: usize,
        h: usize,
        shift1: u32,
        max_val: i32,
        tr_h: TrType,
        tr_v: TrType,
        use_vnni: bool,
    ) {
        let log2_w = crate::types::avs3_log2(w);
        let log2_h = crate::types::avs3_log2(h);
        let mats = packed_mats();
        let mat_v = mats.inv_ver[tr_v as usize][log2_h - 2].as_ptr();
        let mat_h = mats.inv_hor[tr_h as usize][log2_w - 2].as_ptr();
        let w_lim = w.min(32);
        let mut tmp_buf = core::mem::MaybeUninit::<[i16; 64 * 32]>::uninit();
        let tmp_ptr = tmp_buf.as_mut_ptr() as *mut i16;
        if use_vnni {
            avs3_inv_ver_vnni(coeff.as_ptr(), w * 2, tmp_ptr, w_lim, h, mat_v);
            avs3_inv_hor_vnni(tmp_ptr, res.as_mut_ptr(), res_stride * 2, w, h, mat_h, shift1, max_val);
        } else {
            avs3_inv_ver_avx2(coeff.as_ptr(), w * 2, tmp_ptr, w_lim, h, mat_v);
            avs3_inv_hor_avx2(tmp_ptr, res.as_mut_ptr(), res_stride * 2, w, h, mat_h, shift1, max_val);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod vnni_dispatch {
    use super::{mc_luma_2d_scalar, mc_luma_h_scalar, mc_luma_v_scalar, sse_u16_scalar};
    use crate::types::Pel;
    use core::arch::x86_64::*;

    /// VEX-encoded 256-bit `vpdpwssd` (`acc += a_lo*b_lo + a_hi*b_hi`, signed 16x16->32).
    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn vpdpwssd(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        let mut out = acc;
        core::arch::asm!(
            "{{vex}} vpdpwssd {dst}, {a}, {b}",
            dst = inout(ymm_reg) out,
            a = in(ymm_reg) a,
            b = in(ymm_reg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
        out
    }

    #[allow(dead_code)]
    #[inline]
    #[target_feature(enable = "avx2,avxvnniint16")]
    unsafe fn vpdpwuud(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        let mut out = acc;
        core::arch::asm!(
            "vpdpwuud {dst}, {a}, {b}",
            dst = inout(ymm_reg) out,
            a = in(ymm_reg) a,
            b = in(ymm_reg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
        out
    }

    #[allow(dead_code)]
    #[inline]
    #[target_feature(enable = "avx2,avxvnniint16")]
    unsafe fn vpdpwusd(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        let mut out = acc;
        core::arch::asm!(
            "vpdpwusd {dst}, {a}, {b}",
            dst = inout(ymm_reg) out,
            a = in(ymm_reg) a,
            b = in(ymm_reg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
        out
    }

    #[allow(dead_code)]
    #[inline]
    #[target_feature(enable = "avx2,avxvnniint8")]
    unsafe fn vpdpbssd(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        let mut out = acc;
        core::arch::asm!(
            "vpdpbssd {dst}, {a}, {b}",
            dst = inout(ymm_reg) out,
            a = in(ymm_reg) a,
            b = in(ymm_reg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
        out
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_i32_to_i64(v: __m256i) -> i64 {
        let mut buf = [0i32; 8];
        _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, v);
        i64::from(buf[0])
            + i64::from(buf[1])
            + i64::from(buf[2])
            + i64::from(buf[3])
            + i64::from(buf[4])
            + i64::from(buf[5])
            + i64::from(buf[6])
            + i64::from(buf[7])
    }

    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn mc_8tap_h_8pel_vnni(
        p: *const u16,
        vf01: __m256i,
        vf23: __m256i,
        vf45: __m256i,
        vf67: __m256i,
    ) -> __m256i {
        let v0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.sub(3) as *const __m128i));
        let v1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.sub(2) as *const __m128i));
        let v2 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.sub(1) as *const __m128i));
        let v3 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i));
        let v4 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(1) as *const __m128i));
        let v5 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(2) as *const __m128i));
        let v6 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(3) as *const __m128i));
        let v7 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(4) as *const __m128i));

        let p01 = _mm256_or_si256(v0, _mm256_slli_epi32::<16>(v1));
        let p23 = _mm256_or_si256(v2, _mm256_slli_epi32::<16>(v3));
        let p45 = _mm256_or_si256(v4, _mm256_slli_epi32::<16>(v5));
        let p67 = _mm256_or_si256(v6, _mm256_slli_epi32::<16>(v7));

        let mut acc = _mm256_setzero_si256();
        acc = vpdpwssd(acc, p01, vf01);
        acc = vpdpwssd(acc, p23, vf23);
        acc = vpdpwssd(acc, p45, vf45);
        vpdpwssd(acc, p67, vf67)
    }

    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn sse_u16_vnni(src: &[u16], src_stride: usize, ref_buf: &[u16], ref_stride: usize, w: usize, h: usize) -> u64 {
        let mut total = 0u64;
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
                    row_acc = vpdpwssd(row_acc, vdiff, vdiff);
                    x += 16;
                }
                while x + 8 <= w {
                    let vs = _mm_loadu_si128(sptr.add(x) as *const __m128i);
                    let vr = _mm_loadu_si128(rptr.add(x) as *const __m128i);
                    let vdiff = _mm_sub_epi16(vs, vr);
                    row_acc = vpdpwssd(row_acc, _mm256_zextsi128_si256(vdiff), _mm256_zextsi128_si256(vdiff));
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
            let mut tmp = [0u64; 4];
            _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc64);
            return total + tmp[0] + tmp[1] + tmp[2] + tmp[3];
        }
        sse_u16_scalar(src, src_stride, ref_buf, ref_stride, w, h)
    }

    /// VEX-encoded 128-bit `vpdpwssd` (`acc += a_lo*b_lo + a_hi*b_hi`, signed 16x16->32).
    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn vpdpwssd_128(acc: __m128i, a: __m128i, b: __m128i) -> __m128i {
        let mut out = acc;
        core::arch::asm!(
            "{{vex}} vpdpwssd {dst}, {a}, {b}",
            dst = inout(xmm_reg) out,
            a = in(xmm_reg) a,
            b = in(xmm_reg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
        out
    }

    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn mc_8tap_h_4pel_vnni(
        p: *const u16,
        vf01: __m128i,
        vf23: __m128i,
        vf45: __m128i,
        vf67: __m128i,
    ) -> __m128i {
        let lo = _mm_loadu_si128(p.sub(3) as *const __m128i);
        let hi = _mm_loadu_si128(p as *const __m128i);
        let p01 = _mm_unpacklo_epi16(lo, _mm_srli_si128::<2>(lo));
        let p23 = _mm_unpacklo_epi16(_mm_srli_si128::<4>(lo), hi);
        let p45 = _mm_unpacklo_epi16(_mm_srli_si128::<2>(hi), _mm_srli_si128::<4>(hi));
        let p67 = _mm_unpacklo_epi16(_mm_srli_si128::<6>(hi), _mm_srli_si128::<8>(hi));
        let mut sum = _mm_setzero_si128();
        sum = vpdpwssd_128(sum, p01, vf01);
        sum = vpdpwssd_128(sum, p23, vf23);
        sum = vpdpwssd_128(sum, p45, vf45);
        vpdpwssd_128(sum, p67, vf67)
    }

    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn mc_luma_h_vnni(src: &[u16], ss: usize, base: usize, dst: &mut [u16], ds: usize, w: usize, h: usize, f: &[i32; 8], max_pel: i32) {
        let pack2 = |a: i32, b: i32| -> i32 { (a & 0xFFFF) | (b << 16) };
        let f01 = pack2(f[0], f[1]);
        let f23 = pack2(f[2], f[3]);
        let f45 = pack2(f[4], f[5]);
        let f67 = pack2(f[6], f[7]);
        let vf01 = _mm256_set1_epi32(f01);
        let vf23 = _mm256_set1_epi32(f23);
        let vf45 = _mm256_set1_epi32(f45);
        let vf67 = _mm256_set1_epi32(f67);
        let voff = _mm256_set1_epi32(32);
        let vzero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(max_pel);
        if w == 4 {
            let f01_4 = _mm_set1_epi32(f01);
            let f23_4 = _mm_set1_epi32(f23);
            let f45_4 = _mm_set1_epi32(f45);
            let f67_4 = _mm_set1_epi32(f67);
            let off_4 = _mm_set1_epi32(32);
            let z_4 = _mm_setzero_si128();
            let max_4 = _mm_set1_epi32(max_pel);
            for j in 0..h {
                let sptr = src.as_ptr().add(base + j * ss);
                let dptr = dst.as_mut_ptr().add(j * ds);
                let sum = mc_8tap_h_4pel_vnni(sptr, f01_4, f23_4, f45_4, f67_4);
                let shifted = _mm_srai_epi32::<6>(_mm_add_epi32(sum, off_4));
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, z_4), max_4);
                _mm_storel_epi64(dptr as *mut __m128i, _mm_packus_epi32(clipped, clipped));
            }
            return;
        }
        for j in 0..h {
            let sptr = src.as_ptr().add(base + j * ss);
            let dptr = dst.as_mut_ptr().add(j * ds);
            let mut i = 0usize;
            while i + 8 <= w {
                let sum = mc_8tap_h_8pel_vnni(sptr.add(i), vf01, vf23, vf45, vf67);
                let shifted = _mm256_srai_epi32::<6>(_mm256_add_epi32(sum, voff));
                let clipped = _mm256_min_epi32(_mm256_max_epi32(shifted, vzero), vmax);
                let pk = _mm_packus_epi32(_mm256_castsi256_si128(clipped), _mm256_extracti128_si256::<1>(clipped));
                _mm_storeu_si128(dptr.add(i) as *mut __m128i, pk);
                i += 8;
            }
            if i + 4 <= w {
                let sum = mc_8tap_h_4pel_vnni(
                    sptr.add(i),
                    _mm256_castsi256_si128(vf01),
                    _mm256_castsi256_si128(vf23),
                    _mm256_castsi256_si128(vf45),
                    _mm256_castsi256_si128(vf67),
                );
                let shifted = _mm_srai_epi32::<6>(_mm_add_epi32(sum, _mm256_castsi256_si128(voff)));
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, _mm256_castsi256_si128(vzero)), _mm256_castsi256_si128(vmax));
                _mm_storel_epi64(dptr.add(i) as *mut __m128i, _mm_packus_epi32(clipped, clipped));
                i += 4;
            }
            while i < w {
                let p = sptr.add(i);
                let sum = f[0] * (*p.sub(3) as i32) + f[1] * (*p.sub(2) as i32) + f[2] * (*p.sub(1) as i32) + f[3] * (*p as i32)
                    + f[4] * (*p.add(1) as i32) + f[5] * (*p.add(2) as i32) + f[6] * (*p.add(3) as i32) + f[7] * (*p.add(4) as i32);
                *dptr.add(i) = super::clip3(0, max_pel, (sum + 32) >> 6) as u16;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn mc_luma_v_vnni(src: &[u16], ss: usize, base: usize, dst: &mut [u16], ds: usize, w: usize, h: usize, f: &[i32; 8], max_pel: i32) {
        let pack2 = |a: i32, b: i32| -> i32 { (a & 0xFFFF) | (b << 16) };
        let f01 = pack2(f[0], f[1]);
        let f23 = pack2(f[2], f[3]);
        let f45 = pack2(f[4], f[5]);
        let f67 = pack2(f[6], f[7]);
        let vf01 = _mm256_set1_epi32(f01);
        let vf23 = _mm256_set1_epi32(f23);
        let vf45 = _mm256_set1_epi32(f45);
        let vf67 = _mm256_set1_epi32(f67);
        let voff = _mm256_set1_epi32(32);
        let vzero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(max_pel);
        if w == 4 {
            let f01_4 = _mm_set1_epi32(f01);
            let f23_4 = _mm_set1_epi32(f23);
            let f45_4 = _mm_set1_epi32(f45);
            let f67_4 = _mm_set1_epi32(f67);
            let off_4 = _mm_set1_epi32(32);
            let z_4 = _mm_setzero_si128();
            let max_4 = _mm_set1_epi32(max_pel);
            for j in 0..h {
                let p = src.as_ptr().add(base + j * ss);
                let dptr = dst.as_mut_ptr().add(j * ds);
                let p01 = _mm_unpacklo_epi16(_mm_loadl_epi64(p.sub(3 * ss) as *const __m128i), _mm_loadl_epi64(p.sub(2 * ss) as *const __m128i));
                let p23 = _mm_unpacklo_epi16(_mm_loadl_epi64(p.sub(ss) as *const __m128i), _mm_loadl_epi64(p as *const __m128i));
                let p45 = _mm_unpacklo_epi16(_mm_loadl_epi64(p.add(ss) as *const __m128i), _mm_loadl_epi64(p.add(2 * ss) as *const __m128i));
                let p67 = _mm_unpacklo_epi16(_mm_loadl_epi64(p.add(3 * ss) as *const __m128i), _mm_loadl_epi64(p.add(4 * ss) as *const __m128i));
                let mut sum = _mm_setzero_si128();
                sum = vpdpwssd_128(sum, p01, f01_4);
                sum = vpdpwssd_128(sum, p23, f23_4);
                sum = vpdpwssd_128(sum, p45, f45_4);
                sum = vpdpwssd_128(sum, p67, f67_4);
                let shifted = _mm_srai_epi32::<6>(_mm_add_epi32(sum, off_4));
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, z_4), max_4);
                _mm_storel_epi64(dptr as *mut __m128i, _mm_packus_epi32(clipped, clipped));
            }
            return;
        }
        for j in 0..h {
            let p = src.as_ptr().add(base + j * ss);
            let r0 = p.sub(3 * ss);
            let r1 = p.sub(2 * ss);
            let r2 = p.sub(ss);
            let r3 = p;
            let r4 = p.add(ss);
            let r5 = p.add(2 * ss);
            let r6 = p.add(3 * ss);
            let r7 = p.add(4 * ss);
            let dptr = dst.as_mut_ptr().add(j * ds);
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
                let mut sum = _mm256_setzero_si256();
                sum = vpdpwssd(sum, p01, vf01);
                sum = vpdpwssd(sum, p23, vf23);
                sum = vpdpwssd(sum, p45, vf45);
                sum = vpdpwssd(sum, p67, vf67);
                let shifted = _mm256_srai_epi32::<6>(_mm256_add_epi32(sum, voff));
                let clipped = _mm256_min_epi32(_mm256_max_epi32(shifted, vzero), vmax);
                let pk = _mm_packus_epi32(_mm256_castsi256_si128(clipped), _mm256_extracti128_si256::<1>(clipped));
                _mm_storeu_si128(dptr.add(i) as *mut __m128i, pk);
                i += 8;
            }
            if i + 4 <= w {
                let p01 = _mm_unpacklo_epi16(_mm_loadl_epi64(r0.add(i) as *const __m128i), _mm_loadl_epi64(r1.add(i) as *const __m128i));
                let p23 = _mm_unpacklo_epi16(_mm_loadl_epi64(r2.add(i) as *const __m128i), _mm_loadl_epi64(r3.add(i) as *const __m128i));
                let p45 = _mm_unpacklo_epi16(_mm_loadl_epi64(r4.add(i) as *const __m128i), _mm_loadl_epi64(r5.add(i) as *const __m128i));
                let p67 = _mm_unpacklo_epi16(_mm_loadl_epi64(r6.add(i) as *const __m128i), _mm_loadl_epi64(r7.add(i) as *const __m128i));
                let mut sum = _mm_setzero_si128();
                sum = vpdpwssd_128(sum, p01, _mm256_castsi256_si128(vf01));
                sum = vpdpwssd_128(sum, p23, _mm256_castsi256_si128(vf23));
                sum = vpdpwssd_128(sum, p45, _mm256_castsi256_si128(vf45));
                sum = vpdpwssd_128(sum, p67, _mm256_castsi256_si128(vf67));
                let shifted = _mm_srai_epi32::<6>(_mm_add_epi32(sum, _mm256_castsi256_si128(voff)));
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, _mm256_castsi256_si128(vzero)), _mm256_castsi256_si128(vmax));
                _mm_storel_epi64(dptr.add(i) as *mut __m128i, _mm_packus_epi32(clipped, clipped));
                i += 4;
            }
            while i < w {
                let sum = f[0] * (*r0.add(i) as i32) + f[1] * (*r1.add(i) as i32) + f[2] * (*r2.add(i) as i32) + f[3] * (*r3.add(i) as i32)
                    + f[4] * (*r4.add(i) as i32) + f[5] * (*r5.add(i) as i32) + f[6] * (*r6.add(i) as i32) + f[7] * (*r7.add(i) as i32);
                *dptr.add(i) = super::clip3(0, max_pel, (sum + 32) >> 6) as u16;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn mc_luma_2d_vnni(
        src: &[u16],
        ss: usize,
        base: usize,
        dst: &mut [u16],
        ds: usize,
        w: usize,
        h: usize,
        fh: &[i32; 8],
        fv: &[i32; 8],
        bd: i32,
        tmp: &mut [i32],
    ) {
        let tmp_h = h + 7;
        let shift1 = bd - 8;
        let offset1 = (1i32 << shift1) >> 1;
        let shift2 = 20 - bd;
        let offset2 = 1i32 << (19 - bd);
        let max_pel = (1i32 << bd) - 1;
        let pack2 = |a: i32, b: i32| -> i32 { (a & 0xFFFF) | (b << 16) };
        let vfh01 = _mm256_set1_epi32(pack2(fh[0], fh[1]));
        let vfh23 = _mm256_set1_epi32(pack2(fh[2], fh[3]));
        let vfh45 = _mm256_set1_epi32(pack2(fh[4], fh[5]));
        let vfh67 = _mm256_set1_epi32(pack2(fh[6], fh[7]));
        let vfv01 = _mm256_set1_epi32(pack2(fv[0], fv[1]));
        let vfv23 = _mm256_set1_epi32(pack2(fv[2], fv[3]));
        let vfv45 = _mm256_set1_epi32(pack2(fv[4], fv[5]));
        let vfv67 = _mm256_set1_epi32(pack2(fv[6], fv[7]));
        let voff1 = _mm256_set1_epi32(offset1);
        let vsh1 = _mm_cvtsi32_si128(shift1);
        let voff2 = _mm256_set1_epi32(offset2);
        let vsh2 = _mm_cvtsi32_si128(shift2);
        let vzero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(max_pel);

        if w == 4 {
            let fh01_4 = _mm256_castsi256_si128(vfh01);
            let fh23_4 = _mm256_castsi256_si128(vfh23);
            let fh45_4 = _mm256_castsi256_si128(vfh45);
            let fh67_4 = _mm256_castsi256_si128(vfh67);
            let off1_4 = _mm_set1_epi32(offset1);
            for j in 0..tmp_h {
                let sptr = src.as_ptr().add(base + j * ss);
                let tptr = tmp.as_mut_ptr().add(j * 4);
                let sum = mc_8tap_h_4pel_vnni(sptr, fh01_4, fh23_4, fh45_4, fh67_4);
                _mm_storeu_si128(tptr as *mut __m128i, _mm_sra_epi32(_mm_add_epi32(sum, off1_4), vsh1));
            }
            let fv01_4 = _mm256_castsi256_si128(vfv01);
            let fv23_4 = _mm256_castsi256_si128(vfv23);
            let fv45_4 = _mm256_castsi256_si128(vfv45);
            let fv67_4 = _mm256_castsi256_si128(vfv67);
            let off2_4 = _mm_set1_epi32(offset2);
            let z_4 = _mm_setzero_si128();
            let max_4 = _mm_set1_epi32(max_pel);
            for j in 0..h {
                let t0 = tmp.as_ptr().add(j * 4);
                let p01 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(t0 as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(4) as *const __m128i)),
                );
                let p23 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(t0.add(8) as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(12) as *const __m128i)),
                );
                let p45 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(t0.add(16) as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(20) as *const __m128i)),
                );
                let p67 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(t0.add(24) as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(28) as *const __m128i)),
                );
                let mut sum = _mm_setzero_si128();
                sum = vpdpwssd_128(sum, p01, fv01_4);
                sum = vpdpwssd_128(sum, p23, fv23_4);
                sum = vpdpwssd_128(sum, p45, fv45_4);
                sum = vpdpwssd_128(sum, p67, fv67_4);
                let shifted = _mm_sra_epi32(_mm_add_epi32(sum, off2_4), vsh2);
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, z_4), max_4);
                _mm_storel_epi64(dst.as_mut_ptr().add(j * ds) as *mut __m128i, _mm_packus_epi32(clipped, clipped));
            }
            return;
        }

        for j in 0..tmp_h {
            let sptr = src.as_ptr().add(base + j * ss);
            let tptr = tmp.as_mut_ptr().add(j * w);
            let mut i = 0usize;
            while i + 8 <= w {
                let sum = mc_8tap_h_8pel_vnni(sptr.add(i), vfh01, vfh23, vfh45, vfh67);
                _mm256_storeu_si256(tptr.add(i) as *mut __m256i, _mm256_sra_epi32(_mm256_add_epi32(sum, voff1), vsh1));
                i += 8;
            }
            if i + 4 <= w {
                let sum = mc_8tap_h_4pel_vnni(
                    sptr.add(i),
                    _mm256_castsi256_si128(vfh01),
                    _mm256_castsi256_si128(vfh23),
                    _mm256_castsi256_si128(vfh45),
                    _mm256_castsi256_si128(vfh67),
                );
                _mm_storeu_si128(tptr.add(i) as *mut __m128i, _mm_sra_epi32(_mm_add_epi32(sum, _mm256_castsi256_si128(voff1)), vsh1));
                i += 4;
            }
            while i < w {
                let p = sptr.add(i);
                let sum = fh[0] * (*p.sub(3) as i32) + fh[1] * (*p.sub(2) as i32) + fh[2] * (*p.sub(1) as i32) + fh[3] * (*p as i32)
                    + fh[4] * (*p.add(1) as i32) + fh[5] * (*p.add(2) as i32) + fh[6] * (*p.add(3) as i32) + fh[7] * (*p.add(4) as i32);
                *tptr.add(i) = (sum + offset1) >> shift1;
                i += 1;
            }
        }
        for j in 0..h {
            let t0 = tmp.as_ptr().add(j * w);
            let dptr = dst.as_mut_ptr().add(j * ds);
            let mut i = 0usize;
            while i + 8 <= w {
                let p01 = _mm256_blend_epi16::<0xAA>(
                    _mm256_loadu_si256(t0.add(i) as *const __m256i),
                    _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(w + i) as *const __m256i)),
                );
                let p23 = _mm256_blend_epi16::<0xAA>(
                    _mm256_loadu_si256(t0.add(2 * w + i) as *const __m256i),
                    _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(3 * w + i) as *const __m256i)),
                );
                let p45 = _mm256_blend_epi16::<0xAA>(
                    _mm256_loadu_si256(t0.add(4 * w + i) as *const __m256i),
                    _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(5 * w + i) as *const __m256i)),
                );
                let p67 = _mm256_blend_epi16::<0xAA>(
                    _mm256_loadu_si256(t0.add(6 * w + i) as *const __m256i),
                    _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(7 * w + i) as *const __m256i)),
                );
                let mut sum = _mm256_setzero_si256();
                sum = vpdpwssd(sum, p01, vfv01);
                sum = vpdpwssd(sum, p23, vfv23);
                sum = vpdpwssd(sum, p45, vfv45);
                sum = vpdpwssd(sum, p67, vfv67);
                let shifted = _mm256_sra_epi32(_mm256_add_epi32(sum, voff2), vsh2);
                let clipped = _mm256_min_epi32(_mm256_max_epi32(shifted, vzero), vmax);
                let pk = _mm_packus_epi32(_mm256_castsi256_si128(clipped), _mm256_extracti128_si256::<1>(clipped));
                _mm_storeu_si128(dptr.add(i) as *mut __m128i, pk);
                i += 8;
            }
            if i + 4 <= w {
                let p01 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(t0.add(i) as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(w + i) as *const __m128i)),
                );
                let p23 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(t0.add(2 * w + i) as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(3 * w + i) as *const __m128i)),
                );
                let p45 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(t0.add(4 * w + i) as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(5 * w + i) as *const __m128i)),
                );
                let p67 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(t0.add(6 * w + i) as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(7 * w + i) as *const __m128i)),
                );
                let mut sum = _mm_setzero_si128();
                sum = vpdpwssd_128(sum, p01, _mm256_castsi256_si128(vfv01));
                sum = vpdpwssd_128(sum, p23, _mm256_castsi256_si128(vfv23));
                sum = vpdpwssd_128(sum, p45, _mm256_castsi256_si128(vfv45));
                sum = vpdpwssd_128(sum, p67, _mm256_castsi256_si128(vfv67));
                let shifted = _mm_sra_epi32(_mm_add_epi32(sum, _mm256_castsi256_si128(voff2)), vsh2);
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, _mm256_castsi256_si128(vzero)), _mm256_castsi256_si128(vmax));
                _mm_storel_epi64(dptr.add(i) as *mut __m128i, _mm_packus_epi32(clipped, clipped));
                i += 4;
            }
            while i < w {
                let mut sum = 0i32;
                for k in 0..8usize {
                    sum += fv[k] * *t0.add(k * w + i);
                }
                *dptr.add(i) = super::clip3(0, max_pel, (sum + offset2) >> shift2) as u16;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn esao_luma_eval_lcu_sse_vnni(
        orig: &[i32],
        snap: &[i32],
        w_y: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        param: usize,
        luma_type: u8,
        coeffs: &[i8; 272],
        bit_depth: i32,
    ) -> (i64, i64) {
        let classes = if luma_type != 0 { 9usize } else { 17usize };
        let (lut0, lut1, lut_mode) = super::avx2_dispatch::load_lut_regs_272(coeffs, classes * param);
        let v_param = _mm256_set1_epi32(param as i32);
        let v_classes = _mm256_set1_epi32(classes as i32);
        let v_sh_bd = _mm_cvtsi32_si128(bit_depth);
        let v_zero = _mm256_setzero_si256();
        let max_pel = (1i32 << bit_depth) - 1;
        let v_max = _mm256_set1_epi32(max_pel);
        let mut sb = 0i64;
        let mut sa = 0i64;
        for y in y0..y1 {
            let s_row = snap.as_ptr().add(y * w_y);
            let o_row = orig.as_ptr().add(y * w_y);
            let mut row_sb = _mm256_setzero_si256();
            let mut row_sa = _mm256_setzero_si256();
            let mut x = x0;
            while x + 8 <= x1 {
                let (center, cls) = super::avx2_dispatch::esao_luma_class_8_i32(s_row.add(x), w_y, luma_type, v_param, v_classes, v_sh_bd);
                let off = super::avx2_dispatch::lut_i8_8lanes_avx2(cls, lut0, lut1, coeffs.as_ptr(), lut_mode);
                let pf = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(center, off), v_zero), v_max);
                let o = _mm256_loadu_si256(o_row.add(x) as *const __m256i);
                let db = _mm256_and_si256(_mm256_sub_epi32(o, center), _mm256_set1_epi32(0xFFFF));
                let da = _mm256_and_si256(_mm256_sub_epi32(o, pf), _mm256_set1_epi32(0xFFFF));
                row_sb = vpdpwssd(row_sb, db, db);
                row_sa = vpdpwssd(row_sa, da, da);
                x += 8;
            }
            sb += hsum_i32_to_i64(row_sb);
            sa += hsum_i32_to_i64(row_sa);
            while x < x1 {
                let p = *s_row.add(x);
                let o = *o_row.add(x);
                let c = super::lf_esao_luma_class(snap, w_y, x, y, param, luma_type, bit_depth);
                let pf = (p + i32::from(coeffs[c])).clamp(0, max_pel);
                let db = o - p;
                let da = o - pf;
                sb += i64::from(db * db);
                sa += i64::from(da * da);
                x += 1;
            }
        }
        (sb, sa)
    }

    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn esao_chroma_eval_lcu_sse_vnni(
        orig: &[i32],
        rec: &[i32],
        w_c: usize,
        cx0: usize,
        cx1: usize,
        cy0: usize,
        cy1: usize,
        tab_val: usize,
        eff_coeffs: &[i8; 272],
        bit_depth: i32,
    ) -> (i64, i64) {
        let (lut0, lut1, lut_mode) = super::avx2_dispatch::load_lut_regs_272(eff_coeffs, tab_val);
        let v_tab = _mm256_set1_epi32(tab_val as i32);
        let v_sh_bd = _mm_cvtsi32_si128(bit_depth);
        let v_zero = _mm256_setzero_si256();
        let max_pel = (1i32 << bit_depth) - 1;
        let v_max = _mm256_set1_epi32(max_pel);
        let mut sb = 0i64;
        let mut sa = 0i64;
        for y in cy0..cy1 {
            let r_row = rec.as_ptr().add(y * w_c);
            let o_row = orig.as_ptr().add(y * w_c);
            let mut row_sb = _mm256_setzero_si256();
            let mut row_sa = _mm256_setzero_si256();
            let mut x = cx0;
            while x + 8 <= cx1 {
                let p = _mm256_loadu_si256(r_row.add(x) as *const __m256i);
                let o = _mm256_loadu_si256(o_row.add(x) as *const __m256i);
                let cls = _mm256_sra_epi32(_mm256_mullo_epi32(p, v_tab), v_sh_bd);
                let off = super::avx2_dispatch::lut_i8_8lanes_avx2(cls, lut0, lut1, eff_coeffs.as_ptr(), lut_mode);
                let pf = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(p, off), v_zero), v_max);
                let db = _mm256_and_si256(_mm256_sub_epi32(o, p), _mm256_set1_epi32(0xFFFF));
                let da = _mm256_and_si256(_mm256_sub_epi32(o, pf), _mm256_set1_epi32(0xFFFF));
                row_sb = vpdpwssd(row_sb, db, db);
                row_sa = vpdpwssd(row_sa, da, da);
                x += 8;
            }
            sb += hsum_i32_to_i64(row_sb);
            sa += hsum_i32_to_i64(row_sa);
            while x < cx1 {
                let p = *r_row.add(x);
                let o = *o_row.add(x);
                let c = ((p as usize) * tab_val) >> bit_depth;
                let pf = (p + i32::from(eff_coeffs[c])).clamp(0, max_pel);
                let db = o - p;
                let da = o - pf;
                sb += i64::from(db * db);
                sa += i64::from(da * da);
                x += 1;
            }
        }
        (sb, sa)
    }

    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn ccsao_eval_lcu_sse_vnni(
        orig_c: &[i32],
        rec_c: &[i32],
        dbf_y: &[i32],
        w_y: usize,
        dbf_c: &[i32],
        w_c: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        is_bottom_lcu: bool,
        lcu_h_c: usize,
        mode: u8,
        param0: usize,
        param1: usize,
        param2: usize,
        class_num: usize,
        offsets: &[i8; 32],
        bit_depth: i32,
    ) -> (i64, i64) {
        let (lut0, lut1, lut_mode) = super::avx2_dispatch::load_lut_regs_32(offsets, class_num);
        let v_sh_bd = _mm_cvtsi32_si128(bit_depth);
        let v_zero = _mm256_setzero_si256();
        let max_pel = (1i32 << bit_depth) - 1;
        let v_max = _mm256_set1_epi32(max_pel);
        let safe_x1 = if w_y > 16 { x1.min((w_y - 16) >> 1) } else { x0 };
        let mut sb = 0i64;
        let mut sa = 0i64;
        for y_c in y0..y1 {
            let line_idx = super::lf_ccsao_line_index(y_c, lcu_h_c, is_bottom_lcu);
            let r_row = rec_c.as_ptr().add(y_c * w_c);
            let o_row = orig_c.as_ptr().add(y_c * w_c);
            let mut row_sb = _mm256_setzero_si256();
            let mut row_sa = _mm256_setzero_si256();
            let mut x_c = x0;
            while x_c + 8 <= safe_x1 {
                let cls = super::avx2_dispatch::ccsao_class_8_i32(dbf_y, w_y, dbf_c, w_c, x_c, y_c, line_idx, mode, param0, param1, param2, v_sh_bd);
                let off = super::avx2_dispatch::lut_i8_8lanes_avx2(cls, lut0, lut1, offsets.as_ptr(), lut_mode);
                let p = _mm256_loadu_si256(r_row.add(x_c) as *const __m256i);
                let o = _mm256_loadu_si256(o_row.add(x_c) as *const __m256i);
                let pf = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(p, off), v_zero), v_max);
                let db = _mm256_and_si256(_mm256_sub_epi32(o, p), _mm256_set1_epi32(0xFFFF));
                let da = _mm256_and_si256(_mm256_sub_epi32(o, pf), _mm256_set1_epi32(0xFFFF));
                row_sb = vpdpwssd(row_sb, db, db);
                row_sa = vpdpwssd(row_sa, da, da);
                x_c += 8;
            }
            sb += hsum_i32_to_i64(row_sb);
            sa += hsum_i32_to_i64(row_sa);
            while x_c < x1 {
                let p = *r_row.add(x_c);
                let o = *o_row.add(x_c);
                let cls = if mode == 0 {
                    super::lf_ccsao_band_class(dbf_y, w_y, dbf_c, w_c, x_c, y_c, line_idx, param0, param1, param2, bit_depth)
                } else {
                    super::lf_ccsao_edge_class(dbf_y, w_y, dbf_c, w_c, x_c, y_c, line_idx, param0, param1, param2, bit_depth)
                };
                let pf = (p + i32::from(offsets[cls])).clamp(0, max_pel);
                let db = o - p;
                let da = o - pf;
                sb += i64::from(db * db);
                sa += i64::from(da * da);
                x_c += 1;
            }
        }
        (sb, sa)
    }

    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn alf_filter_unit_vnni(
        snap: &[i32],
        dst_buf: &mut [Pel],
        stride: usize,
        margin: usize,
        plane_w: usize,
        unit: (usize, usize, usize, usize),
        dom: (usize, usize, usize, usize),
        coeffs: &[i16; 15],
        is_ealf: bool,
        shift: u32,
        max_pel: i32,
    ) {
        let (u_x0, u_x1, u_y0, u_y1) = unit;
        if u_x0 >= u_x1 || u_y0 >= u_y1 {
            return;
        }
        let taps = if is_ealf { 14usize } else { 8usize };
        let center_c = super::lf_alf_reconstruct_center(coeffs, taps, shift);
        if !(-32768..=32767).contains(&center_c) {
            super::alf_filter_unit_scalar(snap, dst_buf, stride, margin, plane_w, unit, dom, coeffs, is_ealf, shift, max_pel);
            return;
        }
        let offset = 1i32 << (shift - 1);
        let hor = if is_ealf { &super::LF_EALF_HOR[..] } else { &super::LF_ALF_HOR[..] };
        let ver = if is_ealf { &super::LF_EALF_VER[..] } else { &super::LF_ALF_VER[..] };
        let mut c_pairs = [_mm256_setzero_si256(); 7];
        for j in 0..(taps >> 1) {
            let c0 = i32::from(coeffs[2 * j]);
            let c1 = i32::from(coeffs[2 * j + 1]);
            c_pairs[j] = _mm256_set1_epi32((c0 & 0xFFFF) | (c1 << 16));
        }
        let v_center_c = _mm256_set1_epi32(center_c);
        let v_off = _mm256_set1_epi32(offset);
        let v_sh = _mm_cvtsi32_si128(shift as i32);
        let v_zero = _mm256_setzero_si256();
        let v_max = _mm256_set1_epi32(max_pel);
        let in_y0 = u_y0 + 3;
        let in_y1 = u_y1.saturating_sub(3);
        let in_x0 = u_x0 + 3;
        let in_x1 = u_x1.saturating_sub(3);
        let s_stride = plane_w as isize;
        let mut pair_off = [0isize; 14];
        for j in 0..taps {
            pair_off[j] = ver[j] * s_stride + hor[j];
        }
        for y in u_y0..u_y1 {
            let d_row = dst_buf.as_mut_ptr().add((y + margin) * stride + margin);
            let s_row = snap.as_ptr().add(y * plane_w);
            let yi = y as isize;
            let row_interior = y >= in_y0 && y < in_y1 && in_x0 + 8 <= in_x1;
            let mut x = u_x0;
            if row_interior {
                while x < in_x0 {
                    let xi = x as isize;
                    let mut acc = center_c * snap[y * plane_w + x];
                    for j in 0..taps {
                        let c = i32::from(coeffs[j]);
                        if c != 0 {
                            acc += c * (super::lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom)
                                + super::lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom));
                        }
                    }
                    *d_row.add(x) = super::clip3(0, max_pel, (acc + offset) >> shift) as Pel;
                    x += 1;
                }
                while x + 8 <= in_x1 {
                    let p_ptr = s_row.add(x);
                    let pc = _mm256_loadu_si256(p_ptr as *const __m256i);
                    let mut acc = _mm256_mullo_epi32(pc, v_center_c);
                    for j in 0..(taps >> 1) {
                        let o0 = pair_off[2 * j];
                        let o1 = pair_off[2 * j + 1];
                        let s0 = _mm256_add_epi32(
                            _mm256_loadu_si256(p_ptr.offset(-o0) as *const __m256i),
                            _mm256_loadu_si256(p_ptr.offset(o0) as *const __m256i),
                        );
                        let s1 = _mm256_add_epi32(
                            _mm256_loadu_si256(p_ptr.offset(-o1) as *const __m256i),
                            _mm256_loadu_si256(p_ptr.offset(o1) as *const __m256i),
                        );
                        let packed = _mm256_or_si256(s0, _mm256_slli_epi32::<16>(s1));
                        acc = vpdpwssd(acc, packed, c_pairs[j]);
                    }
                    let out = _mm256_min_epi32(
                        _mm256_max_epi32(_mm256_sra_epi32(_mm256_add_epi32(acc, v_off), v_sh), v_zero),
                        v_max,
                    );
                    let pk = _mm_packus_epi32(_mm256_castsi256_si128(out), _mm256_extracti128_si256::<1>(out));
                    _mm_storeu_si128(d_row.add(x) as *mut __m128i, pk);
                    x += 8;
                }
            }
            while x < u_x1 {
                let xi = x as isize;
                let mut acc = center_c * snap[y * plane_w + x];
                for j in 0..taps {
                    let c = i32::from(coeffs[j]);
                    if c != 0 {
                        acc += c * (super::lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom)
                            + super::lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom));
                    }
                }
                *d_row.add(x) = super::clip3(0, max_pel, (acc + offset) >> shift) as Pel;
                x += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn alf_eval_lcu_sse_vnni(
        orig: &[i32],
        snap: &[i32],
        plane_w: usize,
        ex1: usize,
        ey1: usize,
        unit: (usize, usize, usize, usize),
        dom: (usize, usize, usize, usize),
        coeffs: &[i16; 15],
        is_ealf: bool,
        shift: u32,
        max_pel: i32,
    ) -> (i64, i64) {
        let (u_x0, u_x1, u_y0, u_y1) = unit;
        if u_x0 >= ex1 || u_y0 >= ey1 {
            return (0, 0);
        }
        let taps = if is_ealf { 14usize } else { 8usize };
        let center_c = super::lf_alf_reconstruct_center(coeffs, taps, shift);
        if !(-32768..=32767).contains(&center_c) {
            return super::alf_eval_lcu_sse_scalar(orig, snap, plane_w, ex1, ey1, unit, dom, coeffs, is_ealf, shift, max_pel);
        }
        let offset = 1i32 << (shift - 1);
        let hor = if is_ealf { &super::LF_EALF_HOR[..] } else { &super::LF_ALF_HOR[..] };
        let ver = if is_ealf { &super::LF_EALF_VER[..] } else { &super::LF_ALF_VER[..] };
        let mut c_pairs = [_mm256_setzero_si256(); 7];
        for j in 0..(taps >> 1) {
            let c0 = i32::from(coeffs[2 * j]);
            let c1 = i32::from(coeffs[2 * j + 1]);
            c_pairs[j] = _mm256_set1_epi32((c0 & 0xFFFF) | (c1 << 16));
        }
        let v_center_c = _mm256_set1_epi32(center_c);
        let v_off = _mm256_set1_epi32(offset);
        let v_sh = _mm_cvtsi32_si128(shift as i32);
        let v_zero = _mm256_setzero_si256();
        let v_max = _mm256_set1_epi32(max_pel);
        let in_y0 = u_y0 + 3;
        let in_y1 = ey1.min(u_y1.saturating_sub(3));
        let in_x0 = u_x0 + 3;
        let in_x1 = ex1.min(u_x1.saturating_sub(3));
        let s_stride = plane_w as isize;
        let mut pair_off = [0isize; 14];
        for j in 0..taps {
            pair_off[j] = ver[j] * s_stride + hor[j];
        }
        let mut sb = 0i64;
        let mut sa = 0i64;
        for y in u_y0..ey1 {
            let s_row = snap.as_ptr().add(y * plane_w);
            let o_row = orig.as_ptr().add(y * plane_w);
            let yi = y as isize;
            let row_interior = y >= in_y0 && y < in_y1 && in_x0 + 8 <= in_x1;
            let mut row_sb = _mm256_setzero_si256();
            let mut row_sa = _mm256_setzero_si256();
            let mut x = u_x0;
            if row_interior {
                while x < in_x0 {
                    let xi = x as isize;
                    let p = *s_row.add(x);
                    let o = *o_row.add(x);
                    let mut acc = center_c * p;
                    for j in 0..taps {
                        let c = i32::from(coeffs[j]);
                        if c != 0 {
                            acc += c * (super::lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom)
                                + super::lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom));
                        }
                    }
                    let pf = ((acc + offset) >> shift).clamp(0, max_pel);
                    let db = o - p;
                    let da = o - pf;
                    sb += i64::from(db * db);
                    sa += i64::from(da * da);
                    x += 1;
                }
                while x + 8 <= in_x1 {
                    let p_ptr = s_row.add(x);
                    let pc = _mm256_loadu_si256(p_ptr as *const __m256i);
                    let o = _mm256_loadu_si256(o_row.add(x) as *const __m256i);
                    let mut acc = _mm256_mullo_epi32(pc, v_center_c);
                    for j in 0..(taps >> 1) {
                        let o0 = pair_off[2 * j];
                        let o1 = pair_off[2 * j + 1];
                        let s0 = _mm256_add_epi32(
                            _mm256_loadu_si256(p_ptr.offset(-o0) as *const __m256i),
                            _mm256_loadu_si256(p_ptr.offset(o0) as *const __m256i),
                        );
                        let s1 = _mm256_add_epi32(
                            _mm256_loadu_si256(p_ptr.offset(-o1) as *const __m256i),
                            _mm256_loadu_si256(p_ptr.offset(o1) as *const __m256i),
                        );
                        let packed = _mm256_or_si256(s0, _mm256_slli_epi32::<16>(s1));
                        acc = vpdpwssd(acc, packed, c_pairs[j]);
                    }
                    let pf = _mm256_min_epi32(
                        _mm256_max_epi32(_mm256_sra_epi32(_mm256_add_epi32(acc, v_off), v_sh), v_zero),
                        v_max,
                    );
                    let db = _mm256_and_si256(_mm256_sub_epi32(o, pc), _mm256_set1_epi32(0xFFFF));
                    let da = _mm256_and_si256(_mm256_sub_epi32(o, pf), _mm256_set1_epi32(0xFFFF));
                    row_sb = vpdpwssd(row_sb, db, db);
                    row_sa = vpdpwssd(row_sa, da, da);
                    x += 8;
                }
            }
            sb += hsum_i32_to_i64(row_sb);
            sa += hsum_i32_to_i64(row_sa);
            while x < ex1 {
                let xi = x as isize;
                let p = *s_row.add(x);
                let o = *o_row.add(x);
                let mut acc = center_c * p;
                for j in 0..taps {
                    let c = i32::from(coeffs[j]);
                    if c != 0 {
                        acc += c * (super::lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom)
                            + super::lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom));
                    }
                }
                let pf = ((acc + offset) >> shift).clamp(0, max_pel);
                let db = o - p;
                let da = o - pf;
                sb += i64::from(db * db);
                sa += i64::from(da * da);
                x += 1;
            }
        }
        (sb, sa)
    }

    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn alf_collect_lcu_stats_vnni(
        orig: &[i32],
        snap: &[i32],
        plane_w: usize,
        ex1: usize,
        ey1: usize,
        unit: (usize, usize, usize, usize),
        dom: (usize, usize, usize, usize),
        is_ealf: bool,
        out_a: &mut [[i64; 14]; 14],
        out_b: &mut [i64; 14],
        out_cnt: &mut u64,
    ) {
        let (u_x0, u_x1, u_y0, u_y1) = unit;
        if u_x0 >= ex1 || u_y0 >= ey1 {
            return;
        }
        let taps = if is_ealf { 14usize } else { 8usize };
        let hor = if is_ealf { &super::LF_EALF_HOR[..] } else { &super::LF_ALF_HOR[..] };
        let ver = if is_ealf { &super::LF_EALF_VER[..] } else { &super::LF_ALF_VER[..] };
        let in_y0 = u_y0 + 3;
        let in_y1 = ey1.min(u_y1.saturating_sub(3));
        let in_x0 = u_x0 + 3;
        let in_x1 = ex1.min(u_x1.saturating_sub(3));
        let s_stride = plane_w as isize;
        let mut pair_off = [0isize; 14];
        for j in 0..taps {
            pair_off[j] = ver[j] * s_stride + hor[j];
        }
        let mut phi_sc = [0i64; 14];
        let mut phi_p = [_mm256_setzero_si256(); 14];
        let mut a_row = [[_mm256_setzero_si256(); 14]; 14];
        let mut b_row = [_mm256_setzero_si256(); 14];

        for y in u_y0..ey1 {
            let s_row = snap.as_ptr().add(y * plane_w);
            let o_row = orig.as_ptr().add(y * plane_w);
            let yi = y as isize;
            let row_interior = y >= in_y0 && y < in_y1 && in_x0 + 16 <= in_x1;
            let mut x = u_x0;
            if row_interior {
                while x < in_x0 {
                    let xi = x as isize;
                    let p = *s_row.add(x);
                    let err = i64::from(*o_row.add(x) - p);
                    let two_p = 2 * p;
                    for j in 0..taps {
                        let s_m = super::lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom);
                        let s_p = super::lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom);
                        phi_sc[j] = i64::from(s_m + s_p - two_p);
                    }
                    *out_cnt += 1;
                    for i in 0..taps {
                        let pi = phi_sc[i];
                        out_b[i] += err * pi;
                        for j in i..taps {
                            out_a[i][j] += pi * phi_sc[j];
                        }
                    }
                    x += 1;
                }
                while x + 16 <= in_x1 {
                    let p_ptr = s_row.add(x);
                    let p0 = _mm256_loadu_si256(p_ptr as *const __m256i);
                    let p1 = _mm256_loadu_si256(p_ptr.add(8) as *const __m256i);
                    let two_p0 = _mm256_slli_epi32::<1>(p0);
                    let two_p1 = _mm256_slli_epi32::<1>(p1);
                    let err0 = _mm256_sub_epi32(_mm256_loadu_si256(o_row.add(x) as *const __m256i), p0);
                    let err1 = _mm256_sub_epi32(_mm256_loadu_si256(o_row.add(x + 8) as *const __m256i), p1);
                    let err_p = _mm256_packs_epi32(err0, err1);
                    for j in 0..taps {
                        let o = pair_off[j];
                        let d0 = _mm256_sub_epi32(
                            _mm256_add_epi32(
                                _mm256_loadu_si256(p_ptr.offset(-o) as *const __m256i),
                                _mm256_loadu_si256(p_ptr.offset(o) as *const __m256i),
                            ),
                            two_p0,
                        );
                        let d1 = _mm256_sub_epi32(
                            _mm256_add_epi32(
                                _mm256_loadu_si256(p_ptr.add(8).offset(-o) as *const __m256i),
                                _mm256_loadu_si256(p_ptr.add(8).offset(o) as *const __m256i),
                            ),
                            two_p1,
                        );
                        phi_p[j] = _mm256_packs_epi32(d0, d1);
                    }
                    for i in 0..taps {
                        let pi = phi_p[i];
                        b_row[i] = vpdpwssd(b_row[i], pi, err_p);
                        for j in i..taps {
                            a_row[i][j] = vpdpwssd(a_row[i][j], pi, phi_p[j]);
                        }
                    }
                    *out_cnt += 16;
                    x += 16;
                    if ((x - in_x0) & 0x7F) == 0 {
                        for i in 0..taps {
                            out_b[i] += hsum_i32_to_i64(b_row[i]);
                            b_row[i] = _mm256_setzero_si256();
                            for j in i..taps {
                                out_a[i][j] += hsum_i32_to_i64(a_row[i][j]);
                                a_row[i][j] = _mm256_setzero_si256();
                            }
                        }
                    }
                }
                for i in 0..taps {
                    out_b[i] += hsum_i32_to_i64(b_row[i]);
                    b_row[i] = _mm256_setzero_si256();
                    for j in i..taps {
                        out_a[i][j] += hsum_i32_to_i64(a_row[i][j]);
                        a_row[i][j] = _mm256_setzero_si256();
                    }
                }
            }
            while x < ex1 {
                let xi = x as isize;
                let p = *s_row.add(x);
                let err = i64::from(*o_row.add(x) - p);
                let two_p = 2 * p;
                for j in 0..taps {
                    let s_m = super::lf_alf_sample_clamped(snap, plane_w, xi - hor[j], yi - ver[j], unit, dom);
                    let s_p = super::lf_alf_sample_clamped(snap, plane_w, xi + hor[j], yi + ver[j], unit, dom);
                    phi_sc[j] = i64::from(s_m + s_p - two_p);
                }
                *out_cnt += 1;
                for i in 0..taps {
                    let pi = phi_sc[i];
                    out_b[i] += err * pi;
                    for j in i..taps {
                        out_a[i][j] += pi * phi_sc[j];
                    }
                }
                x += 1;
            }
        }
        for i in 0..taps {
            for j in 0..i {
                out_a[i][j] = out_a[j][i];
            }
        }
    }

    pub fn fwd_trans_2d(
        res: &[crate::types::Res],
        rs: usize,
        fwd_coeff: &mut [i32],
        w: usize,
        h: usize,
        tr_h: crate::transform::TrType,
        tr_v: crate::transform::TrType,
    ) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnni`.
        unsafe { super::stage_c_tr::fwd_trans_2d_asm_vnni(res, rs, fwd_coeff, w, h, tr_h, tr_v) };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inv_trans_2d(
        coeff: &[i16],
        res: &mut [crate::types::Res],
        rs: usize,
        w: usize,
        h: usize,
        bd: i32,
        tr_h: crate::transform::TrType,
        tr_v: crate::transform::TrType,
    ) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnni`.
        unsafe { super::stage_c_tr::inv_trans_2d_asm_vnni(coeff, res, rs, w, h, bd, tr_h, tr_v) };
    }

    pub fn sse_u16(src: &[Pel], ss: usize, r: &[Pel], rs: usize, w: usize, h: usize) -> u64 {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnni`.
        unsafe { sse_u16_vnni(src, ss, r, rs, w, h) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mc_luma_h(src: &[Pel], ss: usize, base: usize, dst: &mut [Pel], ds: usize, w: usize, h: usize, f: &[i32; 8], max_pel: i32) {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnni`.
            unsafe { mc_luma_h_vnni(src, ss, base, dst, ds, w, h, f, max_pel) };
        } else {
            mc_luma_h_scalar(src, ss, base, dst, ds, w, h, f, max_pel);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mc_luma_v(src: &[Pel], ss: usize, base: usize, dst: &mut [Pel], ds: usize, w: usize, h: usize, f: &[i32; 8], max_pel: i32) {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnni`.
            unsafe { mc_luma_v_vnni(src, ss, base, dst, ds, w, h, f, max_pel) };
        } else {
            mc_luma_v_scalar(src, ss, base, dst, ds, w, h, f, max_pel);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mc_luma_2d(src: &[Pel], ss: usize, base: usize, dst: &mut [Pel], ds: usize, w: usize, h: usize, fh: &[i32; 8], fv: &[i32; 8], bd: i32, tmp: &mut [i32]) {
        if w >= 4 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnni`.
            unsafe { mc_luma_2d_vnni(src, ss, base, dst, ds, w, h, fh, fv, bd, tmp) };
        } else {
            mc_luma_2d_scalar(src, ss, base, dst, ds, w, h, fh, fv, bd, tmp);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn esao_luma_eval_lcu_sse(orig: &[i32], snap: &[i32], w_y: usize, x0: usize, x1: usize, y0: usize, y1: usize, param: usize, luma_type: u8, coeffs: &[i8; 272], bit_depth: i32) -> (i64, i64) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnni`.
        unsafe { esao_luma_eval_lcu_sse_vnni(orig, snap, w_y, x0, x1, y0, y1, param, luma_type, coeffs, bit_depth) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn esao_chroma_eval_lcu_sse(orig: &[i32], rec: &[i32], w_c: usize, cx0: usize, cx1: usize, cy0: usize, cy1: usize, tab_val: usize, eff_coeffs: &[i8; 272], bit_depth: i32) -> (i64, i64) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnni`.
        unsafe { esao_chroma_eval_lcu_sse_vnni(orig, rec, w_c, cx0, cx1, cy0, cy1, tab_val, eff_coeffs, bit_depth) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ccsao_eval_lcu_sse(orig_c: &[i32], rec_c: &[i32], dbf_y: &[i32], w_y: usize, dbf_c: &[i32], w_c: usize, x0: usize, x1: usize, y0: usize, y1: usize, is_bottom_lcu: bool, lcu_h_c: usize, mode: u8, param0: usize, param1: usize, param2: usize, class_num: usize, offsets: &[i8; 32], bit_depth: i32) -> (i64, i64) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnni`.
        unsafe { ccsao_eval_lcu_sse_vnni(orig_c, rec_c, dbf_y, w_y, dbf_c, w_c, x0, x1, y0, y1, is_bottom_lcu, lcu_h_c, mode, param0, param1, param2, class_num, offsets, bit_depth) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alf_filter_unit(snap: &[i32], dst_buf: &mut [Pel], stride: usize, margin: usize, plane_w: usize, unit: (usize, usize, usize, usize), dom: (usize, usize, usize, usize), coeffs: &[i16; 15], is_ealf: bool, shift: u32, max_pel: i32) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnni`.
        unsafe { alf_filter_unit_vnni(snap, dst_buf, stride, margin, plane_w, unit, dom, coeffs, is_ealf, shift, max_pel) };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alf_eval_lcu_sse(orig: &[i32], snap: &[i32], plane_w: usize, ex1: usize, ey1: usize, unit: (usize, usize, usize, usize), dom: (usize, usize, usize, usize), coeffs: &[i16; 15], is_ealf: bool, shift: u32, max_pel: i32) -> (i64, i64) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnni`.
        unsafe { alf_eval_lcu_sse_vnni(orig, snap, plane_w, ex1, ey1, unit, dom, coeffs, is_ealf, shift, max_pel) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alf_collect_lcu_stats(orig: &[i32], snap: &[i32], plane_w: usize, ex1: usize, ey1: usize, unit: (usize, usize, usize, usize), dom: (usize, usize, usize, usize), is_ealf: bool, out_a: &mut [[i64; 14]; 14], out_b: &mut [i64; 14], out_cnt: &mut u64) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnni`.
        unsafe { alf_collect_lcu_stats_vnni(orig, snap, plane_w, ex1, ey1, unit, dom, is_ealf, out_a, out_b, out_cnt) };
    }

    /* ---------------- Wave B2 AVX2+VNNI BIO Kernels ---------------- */

    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn bio_grad_2d_vnni(
        src: &[Pel],
        src_stride: usize,
        src_tl: usize,
        w: usize,
        h: usize,
        xf: usize,
        yf: usize,
        grad_x: &mut [i32],
        grad_y: &mut [i32],
        grad_stride: usize,
        tmp_mc: &mut [i32],
    ) {
        let tmp_h = h + 7;
        let tmp = &mut tmp_mc[..tmp_h * w];
        let pack2 = |a: i32, b: i32| -> i32 { (a & 0xFFFF) | (b << 16) };
        let mask16 = _mm256_set1_epi32(0xFFFF);
        let voff_h = _mm256_set1_epi32(2);
        let voff_v = _mm256_set1_epi32(8192);
        let voff_y0 = _mm256_set1_epi32(128);

        let gx_f = &super::B2_BIO_GRAD_FILTER[xf];
        let gxf01 = _mm256_set1_epi32(pack2(gx_f[0], gx_f[1]));
        let gxf23 = _mm256_set1_epi32(pack2(gx_f[2], gx_f[3]));
        let gxf45 = _mm256_set1_epi32(pack2(gx_f[4], gx_f[5]));
        let gxf67 = _mm256_set1_epi32(pack2(gx_f[6], gx_f[7]));
        for j in 0..tmp_h {
            let sptr = src.as_ptr().add(src_tl + j * src_stride);
            let tptr = tmp.as_mut_ptr().add(j * w);
            let mut i = 0usize;
            while i + 8 <= w {
                let sum = mc_8tap_h_8pel_vnni(sptr.add(i), gxf01, gxf23, gxf45, gxf67);
                _mm256_storeu_si256(tptr.add(i) as *mut __m256i, _mm256_srai_epi32::<2>(_mm256_add_epi32(sum, voff_h)));
                i += 8;
            }
            while i < w {
                let p = sptr.add(i);
                let sum = gx_f[0] * i32::from(*p.sub(3)) + gx_f[1] * i32::from(*p.sub(2))
                    + gx_f[2] * i32::from(*p.sub(1)) + gx_f[3] * i32::from(*p)
                    + gx_f[4] * i32::from(*p.add(1)) + gx_f[5] * i32::from(*p.add(2))
                    + gx_f[6] * i32::from(*p.add(3)) + gx_f[7] * i32::from(*p.add(4));
                *tptr.add(i) = (sum + 2) >> 2;
                i += 1;
            }
        }
        if yf == 0 {
            for j in 0..h {
                let dptr = grad_x.as_mut_ptr().add(j * grad_stride);
                let tptr = tmp.as_ptr().add((j + 3) * w);
                let mut i = 0usize;
                while i + 8 <= w {
                    let v = _mm256_loadu_si256(tptr.add(i) as *const __m256i);
                    _mm256_storeu_si256(dptr.add(i) as *mut __m256i, _mm256_srai_epi32::<8>(_mm256_add_epi32(v, voff_y0)));
                    i += 8;
                }
                while i < w {
                    *dptr.add(i) = (*tptr.add(i) + 128) >> 8;
                    i += 1;
                }
            }
        } else {
            let fv = &super::B2_LUMA_FILTER[yf];
            let fv01 = _mm256_set1_epi32(pack2(fv[0], fv[1]));
            let fv23 = _mm256_set1_epi32(pack2(fv[2], fv[3]));
            let fv45 = _mm256_set1_epi32(pack2(fv[4], fv[5]));
            let fv67 = _mm256_set1_epi32(pack2(fv[6], fv[7]));
            for j in 0..h {
                let dptr = grad_x.as_mut_ptr().add(j * grad_stride);
                let t0 = tmp.as_ptr().add(j * w);
                let mut i = 0usize;
                while i + 8 <= w {
                    let p01 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(w + i) as *const __m256i)));
                    let p23 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(2 * w + i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(3 * w + i) as *const __m256i)));
                    let p45 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(4 * w + i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(5 * w + i) as *const __m256i)));
                    let p67 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(6 * w + i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(7 * w + i) as *const __m256i)));
                    let mut sum = _mm256_setzero_si256();
                    sum = vpdpwssd(sum, p01, fv01);
                    sum = vpdpwssd(sum, p23, fv23);
                    sum = vpdpwssd(sum, p45, fv45);
                    sum = vpdpwssd(sum, p67, fv67);
                    _mm256_storeu_si256(dptr.add(i) as *mut __m256i, _mm256_srai_epi32::<14>(_mm256_add_epi32(sum, voff_v)));
                    i += 8;
                }
                while i < w {
                    let mut sum = 0i32;
                    for k in 0..8usize {
                        sum += fv[k] * *t0.add(k * w + i);
                    }
                    *dptr.add(i) = (sum + 8192) >> 14;
                    i += 1;
                }
            }
        }

        if xf == 0 {
            for j in 0..tmp_h {
                let sptr = src.as_ptr().add(src_tl + j * src_stride);
                let tptr = tmp.as_mut_ptr().add(j * w);
                let mut i = 0usize;
                while i + 8 <= w {
                    let v = _mm256_cvtepu16_epi32(_mm_loadu_si128(sptr.add(i) as *const __m128i));
                    _mm256_storeu_si256(tptr.add(i) as *mut __m256i, _mm256_slli_epi32::<4>(v));
                    i += 8;
                }
                while i < w {
                    *tptr.add(i) = i32::from(*sptr.add(i)) << 4;
                    i += 1;
                }
            }
        } else {
            let fh = &super::B2_LUMA_FILTER[xf];
            let fh01 = _mm256_set1_epi32(pack2(fh[0], fh[1]));
            let fh23 = _mm256_set1_epi32(pack2(fh[2], fh[3]));
            let fh45 = _mm256_set1_epi32(pack2(fh[4], fh[5]));
            let fh67 = _mm256_set1_epi32(pack2(fh[6], fh[7]));
            for j in 0..tmp_h {
                let sptr = src.as_ptr().add(src_tl + j * src_stride);
                let tptr = tmp.as_mut_ptr().add(j * w);
                let mut i = 0usize;
                while i + 8 <= w {
                    let sum = mc_8tap_h_8pel_vnni(sptr.add(i), fh01, fh23, fh45, fh67);
                    _mm256_storeu_si256(tptr.add(i) as *mut __m256i, _mm256_srai_epi32::<2>(_mm256_add_epi32(sum, voff_h)));
                    i += 8;
                }
                while i < w {
                    let p = sptr.add(i);
                    let sum = fh[0] * i32::from(*p.sub(3)) + fh[1] * i32::from(*p.sub(2))
                        + fh[2] * i32::from(*p.sub(1)) + fh[3] * i32::from(*p)
                        + fh[4] * i32::from(*p.add(1)) + fh[5] * i32::from(*p.add(2))
                        + fh[6] * i32::from(*p.add(3)) + fh[7] * i32::from(*p.add(4));
                    *tptr.add(i) = (sum + 2) >> 2;
                    i += 1;
                }
            }
        }
        let gy_f = &super::B2_BIO_GRAD_FILTER[yf];
        let gyf01 = _mm256_set1_epi32(pack2(gy_f[0], gy_f[1]));
        let gyf23 = _mm256_set1_epi32(pack2(gy_f[2], gy_f[3]));
        let gyf45 = _mm256_set1_epi32(pack2(gy_f[4], gy_f[5]));
        let gyf67 = _mm256_set1_epi32(pack2(gy_f[6], gy_f[7]));
        for j in 0..h {
            let dptr = grad_y.as_mut_ptr().add(j * grad_stride);
            let t0 = tmp.as_ptr().add(j * w);
            let mut i = 0usize;
            while i + 8 <= w {
                let p01 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(w + i) as *const __m256i)));
                let p23 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(2 * w + i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(3 * w + i) as *const __m256i)));
                let p45 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(4 * w + i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(5 * w + i) as *const __m256i)));
                let p67 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(t0.add(6 * w + i) as *const __m256i), mask16), _mm256_slli_epi32::<16>(_mm256_loadu_si256(t0.add(7 * w + i) as *const __m256i)));
                let mut sum = _mm256_setzero_si256();
                sum = vpdpwssd(sum, p01, gyf01);
                sum = vpdpwssd(sum, p23, gyf23);
                sum = vpdpwssd(sum, p45, gyf45);
                sum = vpdpwssd(sum, p67, gyf67);
                _mm256_storeu_si256(dptr.add(i) as *mut __m256i, _mm256_srai_epi32::<14>(_mm256_add_epi32(sum, voff_v)));
                i += 8;
            }
            while i < w {
                let mut sum = 0i32;
                for k in 0..8usize {
                    sum += gy_f[k] * *t0.add(k * w + i);
                }
                *dptr.add(i) = (sum + 8192) >> 14;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn apply_bio_block_vnni(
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
        const LIMIT_BIO: i64 = 768;
        const DENOM_BIO: i64 = 2;
        let max_pel = (1i32 << bit_depth) - 1;
        let v32 = _mm_set1_epi32(32);
        let v1 = _mm_set1_epi32(1);
        let vz = _mm_setzero_si128();
        let vm = _mm_set1_epi32(max_pel);
        let v_lim = _mm256_set1_epi32(8191);
        let v_nlim = _mm256_set1_epi32(-8191);
        let z256 = _mm256_setzero_si256();

        for by in (0..h).step_by(4) {
            for bx in (0..w).step_by(4) {
                let load_4x4_i32 = |ptr: *const i32, st: usize| -> (__m256i, __m256i) {
                    let r0 = _mm_loadu_si128(ptr as *const __m128i);
                    let r1 = _mm_loadu_si128(ptr.add(st) as *const __m128i);
                    let r2 = _mm_loadu_si128(ptr.add(2 * st) as *const __m128i);
                    let r3 = _mm_loadu_si128(ptr.add(3 * st) as *const __m128i);
                    (_mm256_set_m128i(r1, r0), _mm256_set_m128i(r3, r2))
                };
                let (gx0_a, gx0_b) = load_4x4_i32(grad_x_l0.as_ptr().add(by * grad_stride + bx), grad_stride);
                let (gx1_a, gx1_b) = load_4x4_i32(grad_x_l1.as_ptr().add(by * grad_stride + bx), grad_stride);
                let (gy0_a, gy0_b) = load_4x4_i32(grad_y_l0.as_ptr().add(by * grad_stride + bx), grad_stride);
                let (gy1_a, gy1_b) = load_4x4_i32(grad_y_l1.as_ptr().add(by * grad_stride + bx), grad_stride);
                let gx_a = _mm256_add_epi32(gx0_a, gx1_a);
                let gx_b = _mm256_add_epi32(gx0_b, gx1_b);
                let gy_a = _mm256_add_epi32(gy0_a, gy1_a);
                let gy_b = _mm256_add_epi32(gy0_b, gy1_b);

                let out_x = _mm256_or_si256(
                    _mm256_or_si256(_mm256_cmpgt_epi32(gx_a, v_lim), _mm256_cmpgt_epi32(v_nlim, gx_a)),
                    _mm256_or_si256(_mm256_cmpgt_epi32(gx_b, v_lim), _mm256_cmpgt_epi32(v_nlim, gx_b)),
                );
                let out_y = _mm256_or_si256(
                    _mm256_or_si256(_mm256_cmpgt_epi32(gy_a, v_lim), _mm256_cmpgt_epi32(v_nlim, gy_a)),
                    _mm256_or_si256(_mm256_cmpgt_epi32(gy_b, v_lim), _mm256_cmpgt_epi32(v_nlim, gy_b)),
                );
                if _mm256_testz_si256(_mm256_or_si256(out_x, out_y), _mm256_set1_epi32(-1)) == 0 {
                    let (mut t1, mut t2, mut t3, mut t4, mut t5) = (0i64, 0i64, 0i64, 0i64, 0i64);
                    for j in by..(by + 4) {
                        for i in bx..(bx + 4) {
                            let t = i64::from(pred_l0[j * s0 + i]) - i64::from(pred_l1[j * s1 + i]);
                            let gx = i64::from(grad_x_l0[j * grad_stride + i]) + i64::from(grad_x_l1[j * grad_stride + i]);
                            let gy = i64::from(grad_y_l0[j * grad_stride + i]) + i64::from(grad_y_l1[j * grad_stride + i]);
                            t1 += gx * gx;
                            t2 += gx * gy;
                            t3 += -gx * t;
                            t4 += gy * gy;
                            t5 += -gy * t;
                        }
                    }
                    let vx = if t1 > DENOM_BIO { ((t3 << 5) >> (63 - ((t1 + DENOM_BIO) as u64).leading_zeros())).clamp(-LIMIT_BIO, LIMIT_BIO) } else { 0 };
                    let vy = if t4 > DENOM_BIO { (((t5 << 6) - vx * t2) >> (63 - (((t4 + DENOM_BIO) << 1) as u64).leading_zeros())).clamp(-LIMIT_BIO, LIMIT_BIO) } else { 0 };
                    for j in by..(by + 4) {
                        for i in bx..(bx + 4) {
                            let dgx = i64::from(grad_x_l0[j * grad_stride + i]) - i64::from(grad_x_l1[j * grad_stride + i]);
                            let dgy = i64::from(grad_y_l0[j * grad_stride + i]) - i64::from(grad_y_l1[j * grad_stride + i]);
                            let raw_b = vx * dgx + vy * dgy;
                            let b = if raw_b > 0 { (raw_b + 32) >> 6 } else { -((-raw_b + 32) >> 6) };
                            let val = (i64::from(pred_l0[j * s0 + i]) + i64::from(pred_l1[j * s1 + i]) + b + 1) >> 1;
                            dst[j * dst_stride + i] = super::clip3(0, max_pel, val as i32) as Pel;
                        }
                    }
                    continue;
                }

                let p0_0 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l0.as_ptr().add(by * s0 + bx) as *const __m128i));
                let p0_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l0.as_ptr().add((by + 1) * s0 + bx) as *const __m128i));
                let p0_2 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l0.as_ptr().add((by + 2) * s0 + bx) as *const __m128i));
                let p0_3 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l0.as_ptr().add((by + 3) * s0 + bx) as *const __m128i));
                let p1_0 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l1.as_ptr().add(by * s1 + bx) as *const __m128i));
                let p1_1 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l1.as_ptr().add((by + 1) * s1 + bx) as *const __m128i));
                let p1_2 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l1.as_ptr().add((by + 2) * s1 + bx) as *const __m128i));
                let p1_3 = _mm_cvtepu16_epi32(_mm_loadl_epi64(pred_l1.as_ptr().add((by + 3) * s1 + bx) as *const __m128i));

                let nt_a = _mm256_sub_epi32(_mm256_set_m128i(p1_1, p1_0), _mm256_set_m128i(p0_1, p0_0));
                let nt_b = _mm256_sub_epi32(_mm256_set_m128i(p1_3, p1_2), _mm256_set_m128i(p0_3, p0_2));

                let gx_p = _mm256_packs_epi32(gx_a, gx_b);
                let gy_p = _mm256_packs_epi32(gy_a, gy_b);
                let nt_p = _mm256_packs_epi32(nt_a, nt_b);

                let t1 = hsum_i32_to_i64(vpdpwssd(z256, gx_p, gx_p));
                let t2 = hsum_i32_to_i64(vpdpwssd(z256, gx_p, gy_p));
                let t3 = hsum_i32_to_i64(vpdpwssd(z256, gx_p, nt_p));
                let t4 = hsum_i32_to_i64(vpdpwssd(z256, gy_p, gy_p));
                let t5 = hsum_i32_to_i64(vpdpwssd(z256, gy_p, nt_p));

                let vx = if t1 > DENOM_BIO {
                    let sh = 63 - ((t1 + DENOM_BIO) as u64).leading_zeros();
                    ((t3 << 5) >> sh).clamp(-LIMIT_BIO, LIMIT_BIO)
                } else {
                    0
                };
                let vy = if t4 > DENOM_BIO {
                    let sh = 63 - (((t4 + DENOM_BIO) << 1) as u64).leading_zeros();
                    (((t5 << 6) - vx * t2) >> sh).clamp(-LIMIT_BIO, LIMIT_BIO)
                } else {
                    0
                };
                let v_vx = _mm_set1_epi32(vx as i32);
                let v_vy = _mm_set1_epi32(vy as i32);
                let p0_rows = [p0_0, p0_1, p0_2, p0_3];
                let p1_rows = [p1_0, p1_1, p1_2, p1_3];
                for r in 0..4usize {
                    let rg = (by + r) * grad_stride + bx;
                    let dgx = _mm_sub_epi32(
                        _mm_loadu_si128(grad_x_l0.as_ptr().add(rg) as *const __m128i),
                        _mm_loadu_si128(grad_x_l1.as_ptr().add(rg) as *const __m128i),
                    );
                    let dgy = _mm_sub_epi32(
                        _mm_loadu_si128(grad_y_l0.as_ptr().add(rg) as *const __m128i),
                        _mm_loadu_si128(grad_y_l1.as_ptr().add(rg) as *const __m128i),
                    );
                    let raw_b = _mm_add_epi32(_mm_mullo_epi32(v_vx, dgx), _mm_mullo_epi32(v_vy, dgy));
                    let b = _mm_sign_epi32(_mm_srai_epi32::<6>(_mm_add_epi32(_mm_abs_epi32(raw_b), v32)), raw_b);
                    let val = _mm_srai_epi32::<1>(_mm_add_epi32(_mm_add_epi32(p0_rows[r], p1_rows[r]), _mm_add_epi32(b, v1)));
                    let clamped = _mm_min_epi32(_mm_max_epi32(val, vz), vm);
                    _mm_storel_epi64(dst.as_mut_ptr().add((by + r) * dst_stride + bx) as *mut __m128i, _mm_packus_epi32(clamped, clamped));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bio_grad_2d(src: &[Pel], src_stride: usize, src_tl: usize, w: usize, h: usize, xf: usize, yf: usize, grad_x: &mut [i32], grad_y: &mut [i32], grad_stride: usize, tmp_mc: &mut [i32]) {
        if w == 4 {
            super::avx2_dispatch::bio_grad_2d(src, src_stride, src_tl, w, h, xf, yf, grad_x, grad_y, grad_stride, tmp_mc);
        } else {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnni`.
            unsafe { bio_grad_2d_vnni(src, src_stride, src_tl, w, h, xf, yf, grad_x, grad_y, grad_stride, tmp_mc) };
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_bio_block(pred_l0: &[Pel], s0: usize, pred_l1: &[Pel], s1: usize, grad_x_l0: &[i32], grad_y_l0: &[i32], grad_x_l1: &[i32], grad_y_l1: &[i32], grad_stride: usize, dst: &mut [Pel], dst_stride: usize, w: usize, h: usize, bit_depth: i32) {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnni`.
        unsafe { apply_bio_block_vnni(pred_l0, s0, pred_l1, s1, grad_x_l0, grad_y_l0, grad_x_l1, grad_y_l1, grad_stride, dst, dst_stride, w, h, bit_depth) };
    }

    /* ---------------- Wave B2 AVX2+VNNI-INT16 (`vpdpwuud`) Kernels ---------------- */

    #[target_feature(enable = "avx2,avxvnniint16")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn awp_blended_sad_vnni16(
        orig: &[Pel],
        orig_stride: usize,
        p0: &[Pel],
        p1: &[Pel],
        w_y: &[u8],
        w: usize,
        h: usize,
    ) -> u64 {
        let v8_256 = _mm256_set1_epi16(8);
        let v4_32 = _mm256_set1_epi32(4);
        let v1_256 = _mm256_set1_epi16(1);
        let mut total = 0u64;
        let mut y = 0usize;
        while y < h {
            let blk_h = (h - y).min(16);
            let mut acc16 = _mm256_setzero_si256();
            let mut tail_sad = 0u64;
            for r in 0..blk_h {
                let row_y = y + r;
                let op = orig.as_ptr().add(row_y * orig_stride);
                let p0p = p0.as_ptr().add(row_y * w);
                let p1p = p1.as_ptr().add(row_y * w);
                let wp = w_y.as_ptr().add(row_y * w);
                let mut x = 0usize;
                while x + 16 <= w {
                    let w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(wp.add(x) as *const __m128i));
                    let w1 = _mm256_sub_epi16(v8_256, w0);
                    let a = _mm256_loadu_si256(p0p.add(x) as *const __m256i);
                    let b = _mm256_loadu_si256(p1p.add(x) as *const __m256i);
                    let p_lo = _mm256_unpacklo_epi16(a, b);
                    let p_hi = _mm256_unpackhi_epi16(a, b);
                    let w_lo = _mm256_unpacklo_epi16(w0, w1);
                    let w_hi = _mm256_unpackhi_epi16(w0, w1);
                    let r_lo = _mm256_srli_epi32::<3>(vpdpwuud(v4_32, p_lo, w_lo));
                    let r_hi = _mm256_srli_epi32::<3>(vpdpwuud(v4_32, p_hi, w_hi));
                    let pred = _mm256_packus_epi32(r_lo, r_hi);
                    let ov = _mm256_loadu_si256(op.add(x) as *const __m256i);
                    acc16 = _mm256_add_epi16(acc16, _mm256_abs_epi16(_mm256_sub_epi16(ov, pred)));
                    x += 16;
                }
                if x < w {
                    let rem = w - x;
                    tail_sad += super::avx2_dispatch::awp_blended_sad(
                        &orig[row_y * orig_stride + x..],
                        rem,
                        &p0[row_y * w + x..],
                        &p1[row_y * w + x..],
                        &w_y[row_y * w + x..],
                        rem,
                        1,
                    );
                }
            }
            let sum32 = _mm256_madd_epi16(acc16, v1_256);
            let s128 = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256::<1>(sum32));
            let h1 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
            let h2 = _mm_add_epi32(h1, _mm_srli_si128::<4>(h1));
            total += (_mm_cvtsi128_si32(h2) as u32) as u64 + tail_sad;
            y += blk_h;
        }
        total
    }

    #[allow(clippy::too_many_arguments)]
    pub fn awp_blended_sad(
        orig: &[Pel],
        orig_stride: usize,
        p0: &[Pel],
        p1: &[Pel],
        w_y: &[u8],
        w: usize,
        h: usize,
    ) -> u64 {
        // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnniint16` is true.
        unsafe { awp_blended_sad_vnni16(orig, orig_stride, p0, p1, w_y, w, h) }
    }

    #[target_feature(enable = "avx2,avxvnniint16")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn awp_blend_plane_vnni16(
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
        let v8_256 = _mm256_set1_epi16(8);
        let v4_256 = _mm256_set1_epi32(4);
        for y in 0..ph {
            let p0 = pred0.as_ptr().add(y * s0);
            let p1 = pred1.as_ptr().add(y * s1);
            let dp = dst.as_mut_ptr().add(y * ds);
            let wp = weights.as_ptr().add(y * pw);
            let mut x = 0usize;
            while x + 16 <= pw {
                let w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(wp.add(x) as *const __m128i));
                let w1 = _mm256_sub_epi16(v8_256, w0);
                let a = _mm256_loadu_si256(p0.add(x) as *const __m256i);
                let b = _mm256_loadu_si256(p1.add(x) as *const __m256i);
                let p_lo = _mm256_unpacklo_epi16(a, b);
                let p_hi = _mm256_unpackhi_epi16(a, b);
                let w_lo = _mm256_unpacklo_epi16(w0, w1);
                let w_hi = _mm256_unpackhi_epi16(w0, w1);
                let r_lo = _mm256_srli_epi32::<3>(vpdpwuud(v4_256, p_lo, w_lo));
                let r_hi = _mm256_srli_epi32::<3>(vpdpwuud(v4_256, p_hi, w_hi));
                _mm256_storeu_si256(dp.add(x) as *mut __m256i, _mm256_packus_epi32(r_lo, r_hi));
                x += 16;
            }
            if x < pw {
                let rem = pw - x;
                super::avx2_dispatch::awp_blend_plane(
                    &pred0[y * s0 + x..],
                    rem,
                    &pred1[y * s1 + x..],
                    rem,
                    &mut dst[y * ds + x..],
                    rem,
                    &weights[y * pw + x..],
                    rem,
                    1,
                );
            }
        }
    }

    #[target_feature(enable = "avx2,avxvnniint16")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn obmc_blend_top_vnni16(
        dst: &mut [Pel],
        dst_stride: usize,
        obmc: &[Pel],
        obmc_stride: usize,
        weights: &[i32],
        w: usize,
        h: usize,
        max_pel: i32,
    ) {
        let v32 = _mm256_set1_epi32(32);
        let vmax = _mm256_set1_epi16(max_pel as i16);
        for y in 0..h {
            let wt = weights[y];
            let inv_wt = 64 - wt;
            let w_pair = _mm256_set1_epi32((wt & 0xFFFF) | (inv_wt << 16));
            let dp = dst.as_mut_ptr().add(y * dst_stride);
            let op = obmc.as_ptr().add(y * obmc_stride);
            let mut x = 0usize;
            while x + 16 <= w {
                let a = _mm256_loadu_si256(dp.add(x) as *const __m256i);
                let b = _mm256_loadu_si256(op.add(x) as *const __m256i);
                let r_lo = _mm256_srli_epi32::<6>(vpdpwuud(v32, _mm256_unpacklo_epi16(a, b), w_pair));
                let r_hi = _mm256_srli_epi32::<6>(vpdpwuud(v32, _mm256_unpackhi_epi16(a, b), w_pair));
                let pk = _mm256_min_epu16(_mm256_packus_epi32(r_lo, r_hi), vmax);
                _mm256_storeu_si256(dp.add(x) as *mut __m256i, pk);
                x += 16;
            }
            if x < w {
                super::avx2_dispatch::obmc_blend_top(
                    &mut dst[y * dst_stride + x..],
                    w - x,
                    &obmc[y * obmc_stride + x..],
                    w - x,
                    &weights[y..y + 1],
                    w - x,
                    1,
                    max_pel,
                );
            }
        }
    }

    #[target_feature(enable = "avx2,avxvnniint16")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn obmc_blend_left_vnni16(
        dst: &mut [Pel],
        dst_stride: usize,
        obmc: &[Pel],
        obmc_stride: usize,
        weights: &[i32],
        w: usize,
        h: usize,
        max_pel: i32,
    ) {
        let v32 = _mm256_set1_epi32(32);
        let v64 = _mm256_set1_epi16(64);
        let vmax = _mm256_set1_epi16(max_pel as i16);
        for y in 0..h {
            let dp = dst.as_mut_ptr().add(y * dst_stride);
            let op = obmc.as_ptr().add(y * obmc_stride);
            let mut x = 0usize;
            while x + 16 <= w {
                let w_lo_32 = _mm256_loadu_si256(weights.as_ptr().add(x) as *const __m256i);
                let w_hi_32 = _mm256_loadu_si256(weights.as_ptr().add(x + 8) as *const __m256i);
                let w0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(w_lo_32, w_hi_32));
                let w1 = _mm256_sub_epi16(v64, w0);
                let a = _mm256_loadu_si256(dp.add(x) as *const __m256i);
                let b = _mm256_loadu_si256(op.add(x) as *const __m256i);
                let r_lo = _mm256_srli_epi32::<6>(vpdpwuud(v32, _mm256_unpacklo_epi16(a, b), _mm256_unpacklo_epi16(w0, w1)));
                let r_hi = _mm256_srli_epi32::<6>(vpdpwuud(v32, _mm256_unpackhi_epi16(a, b), _mm256_unpackhi_epi16(w0, w1)));
                let pk = _mm256_min_epu16(_mm256_packus_epi32(r_lo, r_hi), vmax);
                _mm256_storeu_si256(dp.add(x) as *mut __m256i, pk);
                x += 16;
            }
            if x < w {
                super::avx2_dispatch::obmc_blend_left(
                    &mut dst[y * dst_stride + x..],
                    w - x,
                    &obmc[y * obmc_stride + x..],
                    w - x,
                    &weights[x..],
                    w - x,
                    1,
                    max_pel,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn awp_blend_plane(pred0: &[Pel], s0: usize, pred1: &[Pel], s1: usize, dst: &mut [Pel], ds: usize, weights: &[u8], pw: usize, ph: usize) {
        if pw >= 16 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnniint16`.
            unsafe { awp_blend_plane_vnni16(pred0, s0, pred1, s1, dst, ds, weights, pw, ph) };
        } else {
            super::avx2_dispatch::awp_blend_plane(pred0, s0, pred1, s1, dst, ds, weights, pw, ph);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn obmc_blend_top(dst: &mut [Pel], dst_stride: usize, obmc: &[Pel], obmc_stride: usize, weights: &[i32], w: usize, h: usize, max_pel: i32) {
        if w >= 16 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnniint16`.
            unsafe { obmc_blend_top_vnni16(dst, dst_stride, obmc, obmc_stride, weights, w, h, max_pel) };
        } else {
            super::avx2_dispatch::obmc_blend_top(dst, dst_stride, obmc, obmc_stride, weights, w, h, max_pel);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn obmc_blend_left(dst: &mut [Pel], dst_stride: usize, obmc: &[Pel], obmc_stride: usize, weights: &[i32], w: usize, h: usize, max_pel: i32) {
        if w >= 16 {
            // SAFETY: only installed in `HW_DSP` when `caps.avx2 && caps.avxvnniint16`.
            unsafe { obmc_blend_left_vnni16(dst, dst_stride, obmc, obmc_stride, weights, w, h, max_pel) };
        } else {
            super::avx2_dispatch::obmc_blend_left(dst, dst_stride, obmc, obmc_stride, weights, w, h, max_pel);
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
    #[cfg(test)]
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

    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn hadamard_4x4_quad_avx2(
        s0: *const u16,
        s1: *const u16,
        s2: *const u16,
        s3: *const u16,
        r0: *const u16,
        r1: *const u16,
        r2: *const u16,
        r3: *const u16,
    ) -> u32 {
        /* 4 side-by-side 4x4 blocks: low 128-bit lane holds B0|B1, high 128-bit lane holds B2|B3.
         * All unpack/transpose/add/sub/abs/madd ops stay strictly in-lane and match satd_4x4_scalar 0-LSB. */
        let d0 = _mm256_sub_epi16(
            _mm256_loadu_si256(s0 as *const __m256i),
            _mm256_loadu_si256(r0 as *const __m256i),
        );
        let d1 = _mm256_sub_epi16(
            _mm256_loadu_si256(s1 as *const __m256i),
            _mm256_loadu_si256(r1 as *const __m256i),
        );
        let d2 = _mm256_sub_epi16(
            _mm256_loadu_si256(s2 as *const __m256i),
            _mm256_loadu_si256(r2 as *const __m256i),
        );
        let d3 = _mm256_sub_epi16(
            _mm256_loadu_si256(s3 as *const __m256i),
            _mm256_loadu_si256(r3 as *const __m256i),
        );

        let a0 = _mm256_add_epi16(d0, d2);
        let a1 = _mm256_sub_epi16(d0, d2);
        let a2 = _mm256_add_epi16(d1, d3);
        let a3 = _mm256_sub_epi16(d1, d3);

        let v0 = _mm256_add_epi16(a0, a2);
        let v1 = _mm256_add_epi16(a1, a3);
        let v2 = _mm256_sub_epi16(a0, a2);
        let v3 = _mm256_sub_epi16(a1, a3);

        let t01l = _mm256_unpacklo_epi16(v0, v1);
        let t23l = _mm256_unpacklo_epi16(v2, v3);
        let t01h = _mm256_unpackhi_epi16(v0, v1);
        let t23h = _mm256_unpackhi_epi16(v2, v3);

        let col01_l = _mm256_unpacklo_epi32(t01l, t23l);
        let col23_l = _mm256_unpackhi_epi32(t01l, t23l);
        let col01_h = _mm256_unpacklo_epi32(t01h, t23h);
        let col23_h = _mm256_unpackhi_epi32(t01h, t23h);

        let row0 = _mm256_unpacklo_epi64(col01_l, col01_h);
        let row1 = _mm256_unpackhi_epi64(col01_l, col01_h);
        let row2 = _mm256_unpacklo_epi64(col23_l, col23_h);
        let row3 = _mm256_unpackhi_epi64(col23_l, col23_h);

        let b0 = _mm256_add_epi16(row0, row2);
        let b1 = _mm256_sub_epi16(row0, row2);
        let b2 = _mm256_add_epi16(row1, row3);
        let b3 = _mm256_sub_epi16(row1, row3);

        let h0 = _mm256_abs_epi16(_mm256_add_epi16(b0, b2));
        let h1 = _mm256_abs_epi16(_mm256_add_epi16(b1, b3));
        let h2 = _mm256_abs_epi16(_mm256_sub_epi16(b0, b2));
        let h3 = _mm256_abs_epi16(_mm256_sub_epi16(b1, b3));

        let ones = _mm256_set1_epi16(1);
        let s32 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_add_epi16(h0, h1), ones),
            _mm256_madd_epi16(_mm256_add_epi16(h2, h3), ones),
        );
        let lr_sum = _mm256_add_epi32(s32, _mm256_shuffle_epi32::<0xB1>(s32));
        let lo = _mm256_castsi256_si128(lr_sum);
        let hi = _mm256_extracti128_si256::<1>(lr_sum);
        let s0 = ((_mm_cvtsi128_si32(lo) as u32) + 1) >> 1;
        let s1 = ((_mm_extract_epi32::<2>(lo) as u32) + 1) >> 1;
        let s2 = ((_mm_cvtsi128_si32(hi) as u32) + 1) >> 1;
        let s3 = ((_mm_extract_epi32::<2>(hi) as u32) + 1) >> 1;
        s0 + s1 + s2 + s3
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn hadamard_4x4_single_sse41(
        s0: *const u16,
        s1: *const u16,
        s2: *const u16,
        s3: *const u16,
        r0: *const u16,
        r1: *const u16,
        r2: *const u16,
        r3: *const u16,
    ) -> u32 {
        let d0 = _mm_sub_epi16(_mm_loadl_epi64(s0 as *const __m128i), _mm_loadl_epi64(r0 as *const __m128i));
        let d1 = _mm_sub_epi16(_mm_loadl_epi64(s1 as *const __m128i), _mm_loadl_epi64(r1 as *const __m128i));
        let d2 = _mm_sub_epi16(_mm_loadl_epi64(s2 as *const __m128i), _mm_loadl_epi64(r2 as *const __m128i));
        let d3 = _mm_sub_epi16(_mm_loadl_epi64(s3 as *const __m128i), _mm_loadl_epi64(r3 as *const __m128i));

        let a0 = _mm_add_epi16(d0, d2);
        let a1 = _mm_sub_epi16(d0, d2);
        let a2 = _mm_add_epi16(d1, d3);
        let a3 = _mm_sub_epi16(d1, d3);

        let v0 = _mm_add_epi16(a0, a2);
        let v1 = _mm_add_epi16(a1, a3);
        let v2 = _mm_sub_epi16(a0, a2);
        let v3 = _mm_sub_epi16(a1, a3);

        let t01 = _mm_unpacklo_epi16(v0, v1);
        let t23 = _mm_unpacklo_epi16(v2, v3);
        let col01 = _mm_unpacklo_epi32(t01, t23); // [row0 | row1]
        let col23 = _mm_unpackhi_epi32(t01, t23); // [row2 | row3]

        let b02 = _mm_add_epi16(col01, col23); // [b0 | b2]
        let b13 = _mm_sub_epi16(col01, col23); // [b1 | b3]
        let b2 = _mm_srli_si128::<8>(b02);
        let b3 = _mm_srli_si128::<8>(b13);

        let h0 = _mm_abs_epi16(_mm_add_epi16(b02, b2));
        let h1 = _mm_abs_epi16(_mm_add_epi16(b13, b3));
        let h2 = _mm_abs_epi16(_mm_sub_epi16(b02, b2));
        let h3 = _mm_abs_epi16(_mm_sub_epi16(b13, b3));

        let ones = _mm_set1_epi16(1);
        let s32 = _mm_add_epi32(
            _mm_madd_epi16(_mm_add_epi16(h0, h1), ones),
            _mm_madd_epi16(_mm_add_epi16(h2, h3), ones),
        );
        let sum = _mm_add_epi32(s32, _mm_shuffle_epi32::<0xB1>(s32));
        ((_mm_cvtsi128_si32(sum) as u32) + 1) >> 1
    }

    #[inline]
    unsafe fn hadamard_ac_4x4_quad_avx2(
        s0: *const u16,
        s1: *const u16,
        s2: *const u16,
        s3: *const u16,
    ) -> [u32; 4] {
        /* 4 side-by-side 4x4 blocks: src in [0..=1023], outputs in [-8184..=16368] (i16-safe).
         * Zero (0,0) DC term in h0_raw before abs so each 4x4 block computes (sum_15_ac + 1) >> 1. */
        let d0 = _mm256_loadu_si256(s0 as *const __m256i);
        let d1 = _mm256_loadu_si256(s1 as *const __m256i);
        let d2 = _mm256_loadu_si256(s2 as *const __m256i);
        let d3 = _mm256_loadu_si256(s3 as *const __m256i);

        let a0 = _mm256_add_epi16(d0, d2);
        let a1 = _mm256_sub_epi16(d0, d2);
        let a2 = _mm256_add_epi16(d1, d3);
        let a3 = _mm256_sub_epi16(d1, d3);

        let v0 = _mm256_add_epi16(a0, a2);
        let v1 = _mm256_add_epi16(a1, a3);
        let v2 = _mm256_sub_epi16(a0, a2);
        let v3 = _mm256_sub_epi16(a1, a3);

        let t01l = _mm256_unpacklo_epi16(v0, v1);
        let t23l = _mm256_unpacklo_epi16(v2, v3);
        let t01h = _mm256_unpackhi_epi16(v0, v1);
        let t23h = _mm256_unpackhi_epi16(v2, v3);

        let col01_l = _mm256_unpacklo_epi32(t01l, t23l);
        let col23_l = _mm256_unpackhi_epi32(t01l, t23l);
        let col01_h = _mm256_unpacklo_epi32(t01h, t23h);
        let col23_h = _mm256_unpackhi_epi32(t01h, t23h);

        let row0 = _mm256_unpacklo_epi64(col01_l, col01_h);
        let row1 = _mm256_unpackhi_epi64(col01_l, col01_h);
        let row2 = _mm256_unpacklo_epi64(col23_l, col23_h);
        let row3 = _mm256_unpackhi_epi64(col23_l, col23_h);

        let b0 = _mm256_add_epi16(row0, row2);
        let b1 = _mm256_sub_epi16(row0, row2);
        let b2 = _mm256_add_epi16(row1, row3);
        let b3 = _mm256_sub_epi16(row1, row3);

        let dc_mask = _mm256_setr_epi16(0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1);
        let h0 = _mm256_abs_epi16(_mm256_and_si256(_mm256_add_epi16(b0, b2), dc_mask));
        let h1 = _mm256_abs_epi16(_mm256_add_epi16(b1, b3));
        let h2 = _mm256_abs_epi16(_mm256_sub_epi16(b0, b2));
        let h3 = _mm256_abs_epi16(_mm256_sub_epi16(b1, b3));

        let ones = _mm256_set1_epi16(1);
        let s32 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_add_epi16(h0, h1), ones),
            _mm256_madd_epi16(_mm256_add_epi16(h2, h3), ones),
        );
        let lr_sum = _mm256_add_epi32(s32, _mm256_shuffle_epi32::<0xB1>(s32));
        let lo = _mm256_castsi256_si128(lr_sum);
        let hi = _mm256_extracti128_si256::<1>(lr_sum);
        [
            ((_mm_cvtsi128_si32(lo) as u32) + 1) >> 1,
            ((_mm_extract_epi32::<2>(lo) as u32) + 1) >> 1,
            ((_mm_cvtsi128_si32(hi) as u32) + 1) >> 1,
            ((_mm_extract_epi32::<2>(hi) as u32) + 1) >> 1,
        ]
    }

    #[inline]
    unsafe fn hadamard_ac_4x4_single_sse41(
        s0: *const u16,
        s1: *const u16,
        s2: *const u16,
        s3: *const u16,
    ) -> u32 {
        let d0 = _mm_loadl_epi64(s0 as *const __m128i);
        let d1 = _mm_loadl_epi64(s1 as *const __m128i);
        let d2 = _mm_loadl_epi64(s2 as *const __m128i);
        let d3 = _mm_loadl_epi64(s3 as *const __m128i);

        let a0 = _mm_add_epi16(d0, d2);
        let a1 = _mm_sub_epi16(d0, d2);
        let a2 = _mm_add_epi16(d1, d3);
        let a3 = _mm_sub_epi16(d1, d3);

        let v0 = _mm_add_epi16(a0, a2);
        let v1 = _mm_add_epi16(a1, a3);
        let v2 = _mm_sub_epi16(a0, a2);
        let v3 = _mm_sub_epi16(a1, a3);

        let t01 = _mm_unpacklo_epi16(v0, v1);
        let t23 = _mm_unpacklo_epi16(v2, v3);
        let col01 = _mm_unpacklo_epi32(t01, t23); // [row0 | row1]
        let col23 = _mm_unpackhi_epi32(t01, t23); // [row2 | row3]

        let b02 = _mm_add_epi16(col01, col23); // [b0 | b2]
        let b13 = _mm_sub_epi16(col01, col23); // [b1 | b3]
        let b2 = _mm_srli_si128::<8>(b02);
        let b3 = _mm_srli_si128::<8>(b13);

        let dc_mask = _mm_setr_epi16(0, -1, -1, -1, 0, -1, -1, -1);
        let h0 = _mm_abs_epi16(_mm_and_si128(_mm_add_epi16(b02, b2), dc_mask));
        let h1 = _mm_abs_epi16(_mm_add_epi16(b13, b3));
        let h2 = _mm_abs_epi16(_mm_sub_epi16(b02, b2));
        let h3 = _mm_abs_epi16(_mm_sub_epi16(b13, b3));

        let ones = _mm_set1_epi16(1);
        let s32 = _mm_add_epi32(
            _mm_madd_epi16(_mm_add_epi16(h0, h1), ones),
            _mm_madd_epi16(_mm_add_epi16(h2, h3), ones),
        );
        let sum = _mm_add_epi32(s32, _mm_shuffle_epi32::<0xB1>(s32));
        ((_mm_cvtsi128_si32(sum) as u32) + 1) >> 1
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn ac_energy_u16_avx2(src: &[u16], stride: usize, w: usize, h: usize) -> u32 {
        let w_al = w & !3;
        let h_al = h & !3;
        let mut total = 0u32;
        let mut y = 0usize;
        while y < h_al {
            let s0 = src.as_ptr().add(y * stride);
            let s1 = s0.add(stride);
            let s2 = s1.add(stride);
            let s3 = s2.add(stride);
            let mut x = 0usize;
            while x + 16 <= w_al {
                let e = hadamard_ac_4x4_quad_avx2(s0.add(x), s1.add(x), s2.add(x), s3.add(x));
                total += e[0] + e[1] + e[2] + e[3];
                x += 16;
            }
            while x + 4 <= w_al {
                total += hadamard_ac_4x4_single_sse41(s0.add(x), s1.add(x), s2.add(x), s3.add(x));
                x += 4;
            }
            y += 4;
        }
        total
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn ac_energy_4x4_map_avx2(
        src: &[u16],
        stride: usize,
        w4: usize,
        h4: usize,
        out: &mut [u32],
    ) {
        debug_assert!(out.len() >= w4 * h4);
        for by in 0..h4 {
            let y = by << 2;
            let s0 = src.as_ptr().add(y * stride);
            let s1 = s0.add(stride);
            let s2 = s1.add(stride);
            let s3 = s2.add(stride);
            let row_out = out.as_mut_ptr().add(by * w4);
            let mut bx = 0usize;
            while bx + 4 <= w4 {
                let x = bx << 2;
                let e = hadamard_ac_4x4_quad_avx2(s0.add(x), s1.add(x), s2.add(x), s3.add(x));
                *row_out.add(bx) = e[0];
                *row_out.add(bx + 1) = e[1];
                *row_out.add(bx + 2) = e[2];
                *row_out.add(bx + 3) = e[3];
                bx += 4;
            }
            while bx < w4 {
                let x = bx << 2;
                *row_out.add(bx) =
                    hadamard_ac_4x4_single_sse41(s0.add(x), s1.add(x), s2.add(x), s3.add(x));
                bx += 1;
            }
        }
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
            while x + 16 <= w {
                total += hadamard_4x4_quad_avx2(
                    s0.add(x),
                    s1.add(x),
                    s2.add(x),
                    s3.add(x),
                    r0.add(x),
                    r1.add(x),
                    r2.add(x),
                    r3.add(x),
                );
                x += 16;
            }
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
                total += hadamard_4x4_single_sse41(
                    s0.add(x),
                    s1.add(x),
                    s2.add(x),
                    s3.add(x),
                    r0.add(x),
                    r1.add(x),
                    r2.add(x),
                    r3.add(x),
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
            while i + 4 <= w {
                let v0 = _mm_loadl_epi64(p0.add(i) as *const __m128i);
                let v1 = _mm_loadl_epi64(p1.add(i) as *const __m128i);
                _mm_storel_epi64(p0.add(i) as *mut __m128i, _mm_avg_epu16(v0, v1));
                i += 4;
            }
            while i < w {
                *p0.add(i) = ((*p0.add(i) as i32 + *p1.add(i) as i32 + 1) >> 1) as u16;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn avg_pel_u16_avx2(
        dst: &mut [u16],
        dst_stride: usize,
        p0: &[u16],
        s0: usize,
        p1: &[u16],
        s1: usize,
        w: usize,
        h: usize,
    ) {
        for j in 0..h {
            let pd = dst.as_mut_ptr().add(j * dst_stride);
            let a = p0.as_ptr().add(j * s0);
            let b = p1.as_ptr().add(j * s1);
            let mut i = 0usize;
            while i + 16 <= w {
                let v0 = _mm256_loadu_si256(a.add(i) as *const __m256i);
                let v1 = _mm256_loadu_si256(b.add(i) as *const __m256i);
                _mm256_storeu_si256(pd.add(i) as *mut __m256i, _mm256_avg_epu16(v0, v1));
                i += 16;
            }
            while i + 8 <= w {
                let v0 = _mm_loadu_si128(a.add(i) as *const __m128i);
                let v1 = _mm_loadu_si128(b.add(i) as *const __m128i);
                _mm_storeu_si128(pd.add(i) as *mut __m128i, _mm_avg_epu16(v0, v1));
                i += 8;
            }
            while i + 4 <= w {
                let v0 = _mm_loadl_epi64(a.add(i) as *const __m128i);
                let v1 = _mm_loadl_epi64(b.add(i) as *const __m128i);
                _mm_storel_epi64(pd.add(i) as *mut __m128i, _mm_avg_epu16(v0, v1));
                i += 4;
            }
            while i < w {
                *pd.add(i) = ((*a.add(i) as i32 + *b.add(i) as i32 + 1) >> 1) as u16;
                i += 1;
            }
        }
    }

    #[inline]
    unsafe fn hsum_epu64_m128(v: __m128i) -> u32 {
        let s = _mm_add_epi64(v, _mm_unpackhi_epi64(v, v));
        _mm_cvtsi128_si64(s) as u32
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn sad_x4_u8_avx2(
        src: &[u8],
        src_stride: usize,
        refs: [&[u8]; 4],
        ref_stride: usize,
        w: usize,
        h: usize,
    ) -> [u32; 4] {
        if w == 0 || h == 0 {
            return [0; 4];
        }
        let mut tot = [0u32; 4];
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();
        let mut a128_0 = _mm_setzero_si128();
        let mut a128_1 = _mm_setzero_si128();
        let mut a128_2 = _mm_setzero_si128();
        let mut a128_3 = _mm_setzero_si128();

        if w == 16 {
            let mut y = 0usize;
            while y + 2 <= h {
                let off_s0 = y * src_stride;
                let off_s1 = off_s0 + src_stride;
                let off_r0 = y * ref_stride;
                let off_r1 = off_r0 + ref_stride;
                let vs = _mm256_set_m128i(
                    _mm_loadu_si128(src.as_ptr().add(off_s1) as *const __m128i),
                    _mm_loadu_si128(src.as_ptr().add(off_s0) as *const __m128i),
                );
                let vr0 = _mm256_set_m128i(
                    _mm_loadu_si128(refs[0].as_ptr().add(off_r1) as *const __m128i),
                    _mm_loadu_si128(refs[0].as_ptr().add(off_r0) as *const __m128i),
                );
                let vr1 = _mm256_set_m128i(
                    _mm_loadu_si128(refs[1].as_ptr().add(off_r1) as *const __m128i),
                    _mm_loadu_si128(refs[1].as_ptr().add(off_r0) as *const __m128i),
                );
                let vr2 = _mm256_set_m128i(
                    _mm_loadu_si128(refs[2].as_ptr().add(off_r1) as *const __m128i),
                    _mm_loadu_si128(refs[2].as_ptr().add(off_r0) as *const __m128i),
                );
                let vr3 = _mm256_set_m128i(
                    _mm_loadu_si128(refs[3].as_ptr().add(off_r1) as *const __m128i),
                    _mm_loadu_si128(refs[3].as_ptr().add(off_r0) as *const __m128i),
                );
                acc0 = _mm256_add_epi64(acc0, _mm256_sad_epu8(vs, vr0));
                acc1 = _mm256_add_epi64(acc1, _mm256_sad_epu8(vs, vr1));
                acc2 = _mm256_add_epi64(acc2, _mm256_sad_epu8(vs, vr2));
                acc3 = _mm256_add_epi64(acc3, _mm256_sad_epu8(vs, vr3));
                y += 2;
            }
            if y < h {
                let s = _mm_loadu_si128(src.as_ptr().add(y * src_stride) as *const __m128i);
                let roff = y * ref_stride;
                a128_0 = _mm_add_epi64(a128_0, _mm_sad_epu8(s, _mm_loadu_si128(refs[0].as_ptr().add(roff) as *const __m128i)));
                a128_1 = _mm_add_epi64(a128_1, _mm_sad_epu8(s, _mm_loadu_si128(refs[1].as_ptr().add(roff) as *const __m128i)));
                a128_2 = _mm_add_epi64(a128_2, _mm_sad_epu8(s, _mm_loadu_si128(refs[2].as_ptr().add(roff) as *const __m128i)));
                a128_3 = _mm_add_epi64(a128_3, _mm_sad_epu8(s, _mm_loadu_si128(refs[3].as_ptr().add(roff) as *const __m128i)));
            }
        } else if w == 8 {
            let mut y = 0usize;
            while y + 2 <= h {
                let s = _mm_unpacklo_epi64(
                    _mm_loadl_epi64(src.as_ptr().add(y * src_stride) as *const __m128i),
                    _mm_loadl_epi64(src.as_ptr().add((y + 1) * src_stride) as *const __m128i),
                );
                let r0 = _mm_unpacklo_epi64(
                    _mm_loadl_epi64(refs[0].as_ptr().add(y * ref_stride) as *const __m128i),
                    _mm_loadl_epi64(refs[0].as_ptr().add((y + 1) * ref_stride) as *const __m128i),
                );
                let r1 = _mm_unpacklo_epi64(
                    _mm_loadl_epi64(refs[1].as_ptr().add(y * ref_stride) as *const __m128i),
                    _mm_loadl_epi64(refs[1].as_ptr().add((y + 1) * ref_stride) as *const __m128i),
                );
                let r2 = _mm_unpacklo_epi64(
                    _mm_loadl_epi64(refs[2].as_ptr().add(y * ref_stride) as *const __m128i),
                    _mm_loadl_epi64(refs[2].as_ptr().add((y + 1) * ref_stride) as *const __m128i),
                );
                let r3 = _mm_unpacklo_epi64(
                    _mm_loadl_epi64(refs[3].as_ptr().add(y * ref_stride) as *const __m128i),
                    _mm_loadl_epi64(refs[3].as_ptr().add((y + 1) * ref_stride) as *const __m128i),
                );
                a128_0 = _mm_add_epi64(a128_0, _mm_sad_epu8(s, r0));
                a128_1 = _mm_add_epi64(a128_1, _mm_sad_epu8(s, r1));
                a128_2 = _mm_add_epi64(a128_2, _mm_sad_epu8(s, r2));
                a128_3 = _mm_add_epi64(a128_3, _mm_sad_epu8(s, r3));
                y += 2;
            }
            if y < h {
                let s = _mm_loadl_epi64(src.as_ptr().add(y * src_stride) as *const __m128i);
                let roff = y * ref_stride;
                a128_0 = _mm_add_epi64(a128_0, _mm_sad_epu8(s, _mm_loadl_epi64(refs[0].as_ptr().add(roff) as *const __m128i)));
                a128_1 = _mm_add_epi64(a128_1, _mm_sad_epu8(s, _mm_loadl_epi64(refs[1].as_ptr().add(roff) as *const __m128i)));
                a128_2 = _mm_add_epi64(a128_2, _mm_sad_epu8(s, _mm_loadl_epi64(refs[2].as_ptr().add(roff) as *const __m128i)));
                a128_3 = _mm_add_epi64(a128_3, _mm_sad_epu8(s, _mm_loadl_epi64(refs[3].as_ptr().add(roff) as *const __m128i)));
            }
        } else if w == 4 {
            for y in 0..h {
                let s4 = core::ptr::read_unaligned(src.as_ptr().add(y * src_stride) as *const i32);
                let vs = _mm_cvtsi32_si128(s4);
                let roff = y * ref_stride;
                let r0 = core::ptr::read_unaligned(refs[0].as_ptr().add(roff) as *const i32);
                let r1 = core::ptr::read_unaligned(refs[1].as_ptr().add(roff) as *const i32);
                let r2 = core::ptr::read_unaligned(refs[2].as_ptr().add(roff) as *const i32);
                let r3 = core::ptr::read_unaligned(refs[3].as_ptr().add(roff) as *const i32);
                a128_0 = _mm_add_epi64(a128_0, _mm_sad_epu8(vs, _mm_cvtsi32_si128(r0)));
                a128_1 = _mm_add_epi64(a128_1, _mm_sad_epu8(vs, _mm_cvtsi32_si128(r1)));
                a128_2 = _mm_add_epi64(a128_2, _mm_sad_epu8(vs, _mm_cvtsi32_si128(r2)));
                a128_3 = _mm_add_epi64(a128_3, _mm_sad_epu8(vs, _mm_cvtsi32_si128(r3)));
            }
        } else {
            for y in 0..h {
                let sptr = src.as_ptr().add(y * src_stride);
                let r0 = refs[0].as_ptr().add(y * ref_stride);
                let r1 = refs[1].as_ptr().add(y * ref_stride);
                let r2 = refs[2].as_ptr().add(y * ref_stride);
                let r3 = refs[3].as_ptr().add(y * ref_stride);
                let mut x = 0usize;
                while x + 32 <= w {
                    let vs = _mm256_loadu_si256(sptr.add(x) as *const __m256i);
                    acc0 = _mm256_add_epi64(acc0, _mm256_sad_epu8(vs, _mm256_loadu_si256(r0.add(x) as *const __m256i)));
                    acc1 = _mm256_add_epi64(acc1, _mm256_sad_epu8(vs, _mm256_loadu_si256(r1.add(x) as *const __m256i)));
                    acc2 = _mm256_add_epi64(acc2, _mm256_sad_epu8(vs, _mm256_loadu_si256(r2.add(x) as *const __m256i)));
                    acc3 = _mm256_add_epi64(acc3, _mm256_sad_epu8(vs, _mm256_loadu_si256(r3.add(x) as *const __m256i)));
                    x += 32;
                }
                while x + 16 <= w {
                    let vs = _mm_loadu_si128(sptr.add(x) as *const __m128i);
                    a128_0 = _mm_add_epi64(a128_0, _mm_sad_epu8(vs, _mm_loadu_si128(r0.add(x) as *const __m128i)));
                    a128_1 = _mm_add_epi64(a128_1, _mm_sad_epu8(vs, _mm_loadu_si128(r1.add(x) as *const __m128i)));
                    a128_2 = _mm_add_epi64(a128_2, _mm_sad_epu8(vs, _mm_loadu_si128(r2.add(x) as *const __m128i)));
                    a128_3 = _mm_add_epi64(a128_3, _mm_sad_epu8(vs, _mm_loadu_si128(r3.add(x) as *const __m128i)));
                    x += 16;
                }
                while x + 8 <= w {
                    let vs = _mm_loadl_epi64(sptr.add(x) as *const __m128i);
                    a128_0 = _mm_add_epi64(a128_0, _mm_sad_epu8(vs, _mm_loadl_epi64(r0.add(x) as *const __m128i)));
                    a128_1 = _mm_add_epi64(a128_1, _mm_sad_epu8(vs, _mm_loadl_epi64(r1.add(x) as *const __m128i)));
                    a128_2 = _mm_add_epi64(a128_2, _mm_sad_epu8(vs, _mm_loadl_epi64(r2.add(x) as *const __m128i)));
                    a128_3 = _mm_add_epi64(a128_3, _mm_sad_epu8(vs, _mm_loadl_epi64(r3.add(x) as *const __m128i)));
                    x += 8;
                }
                while x + 4 <= w {
                    let vs = _mm_cvtsi32_si128(core::ptr::read_unaligned(sptr.add(x) as *const i32));
                    a128_0 = _mm_add_epi64(a128_0, _mm_sad_epu8(vs, _mm_cvtsi32_si128(core::ptr::read_unaligned(r0.add(x) as *const i32))));
                    a128_1 = _mm_add_epi64(a128_1, _mm_sad_epu8(vs, _mm_cvtsi32_si128(core::ptr::read_unaligned(r1.add(x) as *const i32))));
                    a128_2 = _mm_add_epi64(a128_2, _mm_sad_epu8(vs, _mm_cvtsi32_si128(core::ptr::read_unaligned(r2.add(x) as *const i32))));
                    a128_3 = _mm_add_epi64(a128_3, _mm_sad_epu8(vs, _mm_cvtsi32_si128(core::ptr::read_unaligned(r3.add(x) as *const i32))));
                    x += 4;
                }
                while x < w {
                    let s = *sptr.add(x) as i32;
                    tot[0] += (s - *r0.add(x) as i32).unsigned_abs();
                    tot[1] += (s - *r1.add(x) as i32).unsigned_abs();
                    tot[2] += (s - *r2.add(x) as i32).unsigned_abs();
                    tot[3] += (s - *r3.add(x) as i32).unsigned_abs();
                    x += 1;
                }
            }
        }

        [
            tot[0] + hsum_epu64_m256(acc0) as u32 + hsum_epu64_m128(a128_0),
            tot[1] + hsum_epu64_m256(acc1) as u32 + hsum_epu64_m128(a128_1),
            tot[2] + hsum_epu64_m256(acc2) as u32 + hsum_epu64_m128(a128_2),
            tot[3] + hsum_epu64_m256(acc3) as u32 + hsum_epu64_m128(a128_3),
        ]
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn sad_x4_u16_avx2(
        src: &[u16],
        src_stride: usize,
        refs: [&[u16]; 4],
        ref_stride: usize,
        w: usize,
        h: usize,
    ) -> [u32; 4] {
        if w == 0 || h == 0 {
            return [0; 4];
        }
        let ones256 = _mm256_set1_epi16(1);
        let ones128 = _mm_set1_epi16(1);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();
        let mut a128_0 = _mm_setzero_si128();
        let mut a128_1 = _mm_setzero_si128();
        let mut a128_2 = _mm_setzero_si128();
        let mut a128_3 = _mm_setzero_si128();
        let mut tot = [0u32; 4];

        for y in 0..h {
            let sptr = src.as_ptr().add(y * src_stride);
            let r0 = refs[0].as_ptr().add(y * ref_stride);
            let r1 = refs[1].as_ptr().add(y * ref_stride);
            let r2 = refs[2].as_ptr().add(y * ref_stride);
            let r3 = refs[3].as_ptr().add(y * ref_stride);
            let mut x = 0usize;
            while x + 16 <= w {
                let vs = _mm256_loadu_si256(sptr.add(x) as *const __m256i);
                let d0 = _mm256_abs_epi16(_mm256_sub_epi16(vs, _mm256_loadu_si256(r0.add(x) as *const __m256i)));
                let d1 = _mm256_abs_epi16(_mm256_sub_epi16(vs, _mm256_loadu_si256(r1.add(x) as *const __m256i)));
                let d2 = _mm256_abs_epi16(_mm256_sub_epi16(vs, _mm256_loadu_si256(r2.add(x) as *const __m256i)));
                let d3 = _mm256_abs_epi16(_mm256_sub_epi16(vs, _mm256_loadu_si256(r3.add(x) as *const __m256i)));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(d0, ones256));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(d1, ones256));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(d2, ones256));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(d3, ones256));
                x += 16;
            }
            while x + 8 <= w {
                let vs = _mm_loadu_si128(sptr.add(x) as *const __m128i);
                let d0 = _mm_abs_epi16(_mm_sub_epi16(vs, _mm_loadu_si128(r0.add(x) as *const __m128i)));
                let d1 = _mm_abs_epi16(_mm_sub_epi16(vs, _mm_loadu_si128(r1.add(x) as *const __m128i)));
                let d2 = _mm_abs_epi16(_mm_sub_epi16(vs, _mm_loadu_si128(r2.add(x) as *const __m128i)));
                let d3 = _mm_abs_epi16(_mm_sub_epi16(vs, _mm_loadu_si128(r3.add(x) as *const __m128i)));
                a128_0 = _mm_add_epi32(a128_0, _mm_madd_epi16(d0, ones128));
                a128_1 = _mm_add_epi32(a128_1, _mm_madd_epi16(d1, ones128));
                a128_2 = _mm_add_epi32(a128_2, _mm_madd_epi16(d2, ones128));
                a128_3 = _mm_add_epi32(a128_3, _mm_madd_epi16(d3, ones128));
                x += 8;
            }
            while x + 4 <= w {
                let vs = _mm_loadl_epi64(sptr.add(x) as *const __m128i);
                let d0 = _mm_abs_epi16(_mm_sub_epi16(vs, _mm_loadl_epi64(r0.add(x) as *const __m128i)));
                let d1 = _mm_abs_epi16(_mm_sub_epi16(vs, _mm_loadl_epi64(r1.add(x) as *const __m128i)));
                let d2 = _mm_abs_epi16(_mm_sub_epi16(vs, _mm_loadl_epi64(r2.add(x) as *const __m128i)));
                let d3 = _mm_abs_epi16(_mm_sub_epi16(vs, _mm_loadl_epi64(r3.add(x) as *const __m128i)));
                a128_0 = _mm_add_epi32(a128_0, _mm_madd_epi16(d0, ones128));
                a128_1 = _mm_add_epi32(a128_1, _mm_madd_epi16(d1, ones128));
                a128_2 = _mm_add_epi32(a128_2, _mm_madd_epi16(d2, ones128));
                a128_3 = _mm_add_epi32(a128_3, _mm_madd_epi16(d3, ones128));
                x += 4;
            }
            while x < w {
                let s = *sptr.add(x) as i32;
                tot[0] += (s - *r0.add(x) as i32).unsigned_abs();
                tot[1] += (s - *r1.add(x) as i32).unsigned_abs();
                tot[2] += (s - *r2.add(x) as i32).unsigned_abs();
                tot[3] += (s - *r3.add(x) as i32).unsigned_abs();
                x += 1;
            }
        }

        [
            tot[0] + hsum_epi32_m256(acc0) as u32 + hsum_epu32_m128(a128_0),
            tot[1] + hsum_epi32_m256(acc1) as u32 + hsum_epu32_m128(a128_1),
            tot[2] + hsum_epi32_m256(acc2) as u32 + hsum_epu32_m128(a128_2),
            tot[3] + hsum_epi32_m256(acc3) as u32 + hsum_epu32_m128(a128_3),
        ]
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bi_pred_sad_u8_avx2(
        orig: &[u8],
        orig_stride: usize,
        p0: &[u8],
        s0: usize,
        p1: &[u8],
        s1: usize,
        w: usize,
        h: usize,
    ) -> u32 {
        if w == 0 || h == 0 {
            return 0;
        }
        let mut acc = _mm256_setzero_si256();
        let mut acc128 = _mm_setzero_si128();
        let mut total = 0u32;

        for y in 0..h {
            let po = orig.as_ptr().add(y * orig_stride);
            let pa = p0.as_ptr().add(y * s0);
            let pb = p1.as_ptr().add(y * s1);
            let mut x = 0usize;
            while x + 32 <= w {
                let vo = _mm256_loadu_si256(po.add(x) as *const __m256i);
                let va = _mm256_loadu_si256(pa.add(x) as *const __m256i);
                let vb = _mm256_loadu_si256(pb.add(x) as *const __m256i);
                let vavg = _mm256_avg_epu8(va, vb);
                acc = _mm256_add_epi64(acc, _mm256_sad_epu8(vo, vavg));
                x += 32;
            }
            while x + 16 <= w {
                let vo = _mm_loadu_si128(po.add(x) as *const __m128i);
                let va = _mm_loadu_si128(pa.add(x) as *const __m128i);
                let vb = _mm_loadu_si128(pb.add(x) as *const __m128i);
                let vavg = _mm_avg_epu8(va, vb);
                acc128 = _mm_add_epi64(acc128, _mm_sad_epu8(vo, vavg));
                x += 16;
            }
            while x + 8 <= w {
                let vo = _mm_loadl_epi64(po.add(x) as *const __m128i);
                let va = _mm_loadl_epi64(pa.add(x) as *const __m128i);
                let vb = _mm_loadl_epi64(pb.add(x) as *const __m128i);
                let vavg = _mm_avg_epu8(va, vb);
                acc128 = _mm_add_epi64(acc128, _mm_sad_epu8(vo, vavg));
                x += 8;
            }
            while x + 4 <= w {
                let vo = _mm_cvtsi32_si128(core::ptr::read_unaligned(po.add(x) as *const i32));
                let va = _mm_cvtsi32_si128(core::ptr::read_unaligned(pa.add(x) as *const i32));
                let vb = _mm_cvtsi32_si128(core::ptr::read_unaligned(pb.add(x) as *const i32));
                let vavg = _mm_avg_epu8(va, vb);
                acc128 = _mm_add_epi64(acc128, _mm_sad_epu8(vo, vavg));
                x += 4;
            }
            while x < w {
                let avg = (*pa.add(x) as i32 + *pb.add(x) as i32 + 1) >> 1;
                total += (*po.add(x) as i32 - avg).unsigned_abs();
                x += 1;
            }
        }
        total + hsum_epu64_m256(acc) as u32 + hsum_epu64_m128(acc128)
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bi_pred_sad_u16_avx2(
        orig: &[u16],
        orig_stride: usize,
        p0: &[u16],
        s0: usize,
        p1: &[u16],
        s1: usize,
        w: usize,
        h: usize,
    ) -> u32 {
        if w == 0 || h == 0 {
            return 0;
        }
        let ones256 = _mm256_set1_epi16(1);
        let ones128 = _mm_set1_epi16(1);
        let mut acc = _mm256_setzero_si256();
        let mut acc128 = _mm_setzero_si128();
        let mut total = 0u32;

        for y in 0..h {
            let po = orig.as_ptr().add(y * orig_stride);
            let pa = p0.as_ptr().add(y * s0);
            let pb = p1.as_ptr().add(y * s1);
            let mut x = 0usize;
            while x + 16 <= w {
                let vo = _mm256_loadu_si256(po.add(x) as *const __m256i);
                let va = _mm256_loadu_si256(pa.add(x) as *const __m256i);
                let vb = _mm256_loadu_si256(pb.add(x) as *const __m256i);
                let vavg = _mm256_avg_epu16(va, vb);
                let diff = _mm256_abs_epi16(_mm256_sub_epi16(vo, vavg));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(diff, ones256));
                x += 16;
            }
            while x + 8 <= w {
                let vo = _mm_loadu_si128(po.add(x) as *const __m128i);
                let va = _mm_loadu_si128(pa.add(x) as *const __m128i);
                let vb = _mm_loadu_si128(pb.add(x) as *const __m128i);
                let vavg = _mm_avg_epu16(va, vb);
                let diff = _mm_abs_epi16(_mm_sub_epi16(vo, vavg));
                acc128 = _mm_add_epi32(acc128, _mm_madd_epi16(diff, ones128));
                x += 8;
            }
            while x + 4 <= w {
                let vo = _mm_loadl_epi64(po.add(x) as *const __m128i);
                let va = _mm_loadl_epi64(pa.add(x) as *const __m128i);
                let vb = _mm_loadl_epi64(pb.add(x) as *const __m128i);
                let vavg = _mm_avg_epu16(va, vb);
                let diff = _mm_abs_epi16(_mm_sub_epi16(vo, vavg));
                acc128 = _mm_add_epi32(acc128, _mm_madd_epi16(diff, ones128));
                x += 4;
            }
            while x < w {
                let avg = (*pa.add(x) as i32 + *pb.add(x) as i32 + 1) >> 1;
                total += (*po.add(x) as i32 - avg).unsigned_abs();
                x += 1;
            }
        }
        total + hsum_epi32_m256(acc) as u32 + hsum_epu32_m128(acc128)
    }

    #[inline]
    pub(super) unsafe fn mc_8tap_h_8pel_i32(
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

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn mc_8tap_h_4pel_i32(
        p: *const u16,
        vf01: __m128i,
        vf23: __m128i,
        vf45: __m128i,
        vf67: __m128i,
    ) -> __m128i {
        let lo = _mm_loadu_si128(p.sub(3) as *const __m128i);
        let hi = _mm_loadu_si128(p as *const __m128i);
        let p01 = _mm_unpacklo_epi16(lo, _mm_srli_si128::<2>(lo));
        let p23 = _mm_unpacklo_epi16(_mm_srli_si128::<4>(lo), hi);
        let p45 = _mm_unpacklo_epi16(_mm_srli_si128::<2>(hi), _mm_srli_si128::<4>(hi));
        let p67 = _mm_unpacklo_epi16(_mm_srli_si128::<6>(hi), _mm_srli_si128::<8>(hi));
        let s01 = _mm_madd_epi16(p01, vf01);
        let s23 = _mm_madd_epi16(p23, vf23);
        let s45 = _mm_madd_epi16(p45, vf45);
        let s67 = _mm_madd_epi16(p67, vf67);
        _mm_add_epi32(_mm_add_epi32(s01, s23), _mm_add_epi32(s45, s67))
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

        if w == 4 {
            let f01_4 = _mm256_castsi256_si128(vf01);
            let f23_4 = _mm256_castsi256_si128(vf23);
            let f45_4 = _mm256_castsi256_si128(vf45);
            let f67_4 = _mm256_castsi256_si128(vf67);
            let off_4 = _mm256_castsi256_si128(voff);
            let z_4 = _mm256_castsi256_si128(vzero);
            let max_4 = _mm256_castsi256_si128(vmax);
            for j in 0..h {
                let sptr = src.as_ptr().add(src_base + j * src_stride);
                let dptr = dst.as_mut_ptr().add(j * dst_stride);
                let sum = mc_8tap_h_4pel_i32(sptr, f01_4, f23_4, f45_4, f67_4);
                let shifted = _mm_srai_epi32::<6>(_mm_add_epi32(sum, off_4));
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, z_4), max_4);
                _mm_storel_epi64(dptr as *mut __m128i, _mm_packus_epi32(clipped, clipped));
            }
            return;
        }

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
            if i + 4 <= w {
                let sum = mc_8tap_h_4pel_i32(
                    sptr.add(i),
                    _mm256_castsi256_si128(vf01),
                    _mm256_castsi256_si128(vf23),
                    _mm256_castsi256_si128(vf45),
                    _mm256_castsi256_si128(vf67),
                );
                let shifted = _mm_srai_epi32::<6>(_mm_add_epi32(sum, _mm256_castsi256_si128(voff)));
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, _mm256_castsi256_si128(vzero)), _mm256_castsi256_si128(vmax));
                _mm_storel_epi64(dptr.add(i) as *mut __m128i, _mm_packus_epi32(clipped, clipped));
                i += 4;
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

        if w == 4 {
            let f01_4 = _mm256_castsi256_si128(vf01);
            let f23_4 = _mm256_castsi256_si128(vf23);
            let f45_4 = _mm256_castsi256_si128(vf45);
            let f67_4 = _mm256_castsi256_si128(vf67);
            let off_4 = _mm256_castsi256_si128(voff);
            let z_4 = _mm256_castsi256_si128(vzero);
            let max_4 = _mm256_castsi256_si128(vmax);
            for j in 0..h {
                let p = src.as_ptr().add(src_base + j * s);
                let p01 = _mm_unpacklo_epi16(_mm_loadl_epi64(p.sub(3 * s) as *const __m128i), _mm_loadl_epi64(p.sub(2 * s) as *const __m128i));
                let p23 = _mm_unpacklo_epi16(_mm_loadl_epi64(p.sub(s) as *const __m128i), _mm_loadl_epi64(p as *const __m128i));
                let p45 = _mm_unpacklo_epi16(_mm_loadl_epi64(p.add(s) as *const __m128i), _mm_loadl_epi64(p.add(2 * s) as *const __m128i));
                let p67 = _mm_unpacklo_epi16(_mm_loadl_epi64(p.add(3 * s) as *const __m128i), _mm_loadl_epi64(p.add(4 * s) as *const __m128i));
                let sum = _mm_add_epi32(
                    _mm_add_epi32(_mm_madd_epi16(p01, f01_4), _mm_madd_epi16(p23, f23_4)),
                    _mm_add_epi32(_mm_madd_epi16(p45, f45_4), _mm_madd_epi16(p67, f67_4)),
                );
                let shifted = _mm_srai_epi32::<6>(_mm_add_epi32(sum, off_4));
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, z_4), max_4);
                _mm_storel_epi64(dst.as_mut_ptr().add(j * dst_stride) as *mut __m128i, _mm_packus_epi32(clipped, clipped));
            }
            return;
        }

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
            if i + 4 <= w {
                let p01 = _mm_unpacklo_epi16(_mm_loadl_epi64(r0.add(i) as *const __m128i), _mm_loadl_epi64(r1.add(i) as *const __m128i));
                let p23 = _mm_unpacklo_epi16(_mm_loadl_epi64(r2.add(i) as *const __m128i), _mm_loadl_epi64(r3.add(i) as *const __m128i));
                let p45 = _mm_unpacklo_epi16(_mm_loadl_epi64(r4.add(i) as *const __m128i), _mm_loadl_epi64(r5.add(i) as *const __m128i));
                let p67 = _mm_unpacklo_epi16(_mm_loadl_epi64(r6.add(i) as *const __m128i), _mm_loadl_epi64(r7.add(i) as *const __m128i));
                let sum = _mm_add_epi32(
                    _mm_add_epi32(_mm_madd_epi16(p01, _mm256_castsi256_si128(vf01)), _mm_madd_epi16(p23, _mm256_castsi256_si128(vf23))),
                    _mm_add_epi32(_mm_madd_epi16(p45, _mm256_castsi256_si128(vf45)), _mm_madd_epi16(p67, _mm256_castsi256_si128(vf67))),
                );
                let shifted = _mm_srai_epi32::<6>(_mm_add_epi32(sum, _mm256_castsi256_si128(voff)));
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, _mm256_castsi256_si128(vzero)), _mm256_castsi256_si128(vmax));
                _mm_storel_epi64(dptr.add(i) as *mut __m128i, _mm_packus_epi32(clipped, clipped));
                i += 4;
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
        let vfv01 = _mm256_set1_epi32(pack2(fv[0], fv[1]));
        let vfv23 = _mm256_set1_epi32(pack2(fv[2], fv[3]));
        let vfv45 = _mm256_set1_epi32(pack2(fv[4], fv[5]));
        let vfv67 = _mm256_set1_epi32(pack2(fv[6], fv[7]));
        let voff1 = _mm256_set1_epi32(offset1);
        let vsh1 = _mm_cvtsi32_si128(shift1);
        let voff2 = _mm256_set1_epi32(offset2);
        let vsh2 = _mm_cvtsi32_si128(shift2);
        let vzero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(max_pel);

        if w == 4 {
            let fh01_4 = _mm256_castsi256_si128(vfh01);
            let fh23_4 = _mm256_castsi256_si128(vfh23);
            let fh45_4 = _mm256_castsi256_si128(vfh45);
            let fh67_4 = _mm256_castsi256_si128(vfh67);
            let off1_4 = _mm256_castsi256_si128(voff1);
            for j in 0..tmp_h {
                let sptr = src.as_ptr().add(src_top_left_base + j * src_stride);
                let tptr = tmp.as_mut_ptr().add(j * 4);
                let sum = mc_8tap_h_4pel_i32(sptr, fh01_4, fh23_4, fh45_4, fh67_4);
                _mm_storeu_si128(tptr as *mut __m128i, _mm_sra_epi32(_mm_add_epi32(sum, off1_4), vsh1));
            }
            let fv01_4 = _mm256_castsi256_si128(vfv01);
            let fv23_4 = _mm256_castsi256_si128(vfv23);
            let fv45_4 = _mm256_castsi256_si128(vfv45);
            let fv67_4 = _mm256_castsi256_si128(vfv67);
            let off2_4 = _mm256_castsi256_si128(voff2);
            let z_4 = _mm256_castsi256_si128(vzero);
            let max_4 = _mm256_castsi256_si128(vmax);
            for j in 0..h {
                let t0 = tmp.as_ptr().add(j * 4);
                let p01 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(t0 as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(4) as *const __m128i)),
                );
                let p23 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(t0.add(8) as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(12) as *const __m128i)),
                );
                let p45 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(t0.add(16) as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(20) as *const __m128i)),
                );
                let p67 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(t0.add(24) as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(t0.add(28) as *const __m128i)),
                );
                let sum = _mm_add_epi32(
                    _mm_add_epi32(_mm_madd_epi16(p01, fv01_4), _mm_madd_epi16(p23, fv23_4)),
                    _mm_add_epi32(_mm_madd_epi16(p45, fv45_4), _mm_madd_epi16(p67, fv67_4)),
                );
                let shifted = _mm_sra_epi32(_mm_add_epi32(sum, off2_4), vsh2);
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, z_4), max_4);
                _mm_storel_epi64(dst.as_mut_ptr().add(j * dst_stride) as *mut __m128i, _mm_packus_epi32(clipped, clipped));
            }
            return;
        }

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
            if i + 4 <= w {
                let sum = mc_8tap_h_4pel_i32(
                    sptr.add(i),
                    _mm256_castsi256_si128(vfh01),
                    _mm256_castsi256_si128(vfh23),
                    _mm256_castsi256_si128(vfh45),
                    _mm256_castsi256_si128(vfh67),
                );
                _mm_storeu_si128(tptr.add(i) as *mut __m128i, _mm_sra_epi32(_mm_add_epi32(sum, _mm256_castsi256_si128(voff1)), vsh1));
                i += 4;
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

        for j in 0..h {
            let tptr = tmp.as_ptr().add(j * w);
            let dptr = dst.as_mut_ptr().add(j * dst_stride);
            let mut i = 0usize;
            while i + 8 <= w {
                let p01 = _mm256_blend_epi16::<0xAA>(
                    _mm256_loadu_si256(tptr.add(i) as *const __m256i),
                    _mm256_slli_epi32::<16>(_mm256_loadu_si256(tptr.add(i + w) as *const __m256i)),
                );
                let p23 = _mm256_blend_epi16::<0xAA>(
                    _mm256_loadu_si256(tptr.add(i + 2 * w) as *const __m256i),
                    _mm256_slli_epi32::<16>(_mm256_loadu_si256(tptr.add(i + 3 * w) as *const __m256i)),
                );
                let p45 = _mm256_blend_epi16::<0xAA>(
                    _mm256_loadu_si256(tptr.add(i + 4 * w) as *const __m256i),
                    _mm256_slli_epi32::<16>(_mm256_loadu_si256(tptr.add(i + 5 * w) as *const __m256i)),
                );
                let p67 = _mm256_blend_epi16::<0xAA>(
                    _mm256_loadu_si256(tptr.add(i + 6 * w) as *const __m256i),
                    _mm256_slli_epi32::<16>(_mm256_loadu_si256(tptr.add(i + 7 * w) as *const __m256i)),
                );
                let sum = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(p01, vfv01), _mm256_madd_epi16(p23, vfv23)),
                    _mm256_add_epi32(_mm256_madd_epi16(p45, vfv45), _mm256_madd_epi16(p67, vfv67)),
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
            if i + 4 <= w {
                let p01 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(tptr.add(i) as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(tptr.add(i + w) as *const __m128i)),
                );
                let p23 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(tptr.add(i + 2 * w) as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(tptr.add(i + 3 * w) as *const __m128i)),
                );
                let p45 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(tptr.add(i + 4 * w) as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(tptr.add(i + 5 * w) as *const __m128i)),
                );
                let p67 = _mm_blend_epi16::<0xAA>(
                    _mm_loadu_si128(tptr.add(i + 6 * w) as *const __m128i),
                    _mm_slli_epi32::<16>(_mm_loadu_si128(tptr.add(i + 7 * w) as *const __m128i)),
                );
                let sum = _mm_add_epi32(
                    _mm_add_epi32(
                        _mm_madd_epi16(p01, _mm256_castsi256_si128(vfv01)),
                        _mm_madd_epi16(p23, _mm256_castsi256_si128(vfv23)),
                    ),
                    _mm_add_epi32(
                        _mm_madd_epi16(p45, _mm256_castsi256_si128(vfv45)),
                        _mm_madd_epi16(p67, _mm256_castsi256_si128(vfv67)),
                    ),
                );
                let shifted = _mm_sra_epi32(_mm_add_epi32(sum, _mm256_castsi256_si128(voff2)), vsh2);
                let clipped = _mm_min_epi32(_mm_max_epi32(shifted, _mm256_castsi256_si128(vzero)), _mm256_castsi256_si128(vmax));
                _mm_storel_epi64(dptr.add(i) as *mut __m128i, _mm_packus_epi32(clipped, clipped));
                i += 4;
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
        let idx = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);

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

                let p_lo = _mm256_permutevar8x32_epi32(prod_lo, idx);
                let p_hi = _mm256_permutevar8x32_epi32(prod_hi, idx);
                let ulev32 = _mm256_blend_epi32::<0xF0>(p_lo, p_hi);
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
            if x + 4 <= w_lim {
                let vc = _mm_loadu_si128(cptr.add(x) as *const __m128i);
                if _mm_movemask_epi8(_mm_cmpeq_epi32(vc, _mm_setzero_si128())) == 0xFFFF {
                    _mm_storel_epi64(qptr.add(x) as *mut __m128i, _mm_setzero_si128());
                } else {
                    let vabs = _mm_abs_epi32(vc);
                    let lo4 = _mm256_cvtepu32_epi64(vabs);
                    let prod_lo = _mm256_srl_epi64(_mm256_add_epi64(_mm256_mul_epu32(lo4, vscale), vdz), vsh);
                    let ulev32 = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(prod_lo, idx));
                    let ulev_clamped = _mm_min_epu32(ulev32, _mm256_castsi256_si128(vmax));
                    let signed32 = _mm_sign_epi32(ulev_clamped, vc);
                    let packed16 = _mm_packs_epi32(signed32, signed32);
                    _mm_storel_epi64(qptr.add(x) as *mut __m128i, packed16);
                    let eq_mask = (_mm_movemask_epi8(_mm_cmpeq_epi16(packed16, _mm_setzero_si128())) as u32) & 0xFFu32;
                    nnz += ((eq_mask ^ 0xFFu32).count_ones() as usize) >> 1;
                }
                x += 4;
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
            if x + 4 <= w_lim {
                let vq16 = _mm_loadl_epi64(qptr.add(x) as *const __m128i);
                if (_mm_movemask_epi8(_mm_cmpeq_epi16(vq16, vzero)) & 0xFF) == 0xFF {
                    _mm_storel_epi64(cptr.add(x) as *mut __m128i, vzero);
                } else {
                    let vq32 = _mm_cvtepi16_epi32(vq16);
                    let lo4 = _mm256_cvtepi32_epi64(vq32);
                    let mut s_lo = _mm256_add_epi64(_mm256_mul_epi32(lo4, vdq), vadd);
                    let sign_lo = _mm256_cmpgt_epi64(_mm256_setzero_si256(), s_lo);
                    s_lo = _mm256_xor_si256(_mm256_srl_epi64(_mm256_xor_si256(s_lo, sign_lo), vsh), sign_lo);
                    let clip_lo = _mm256_set1_epi64x(-32768);
                    let clip_hi = _mm256_set1_epi64x(32767);
                    s_lo = _mm256_blendv_epi8(s_lo, clip_hi, _mm256_cmpgt_epi64(s_lo, clip_hi));
                    s_lo = _mm256_blendv_epi8(s_lo, clip_lo, _mm256_cmpgt_epi64(clip_lo, s_lo));
                    let mut c32 = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(s_lo, idx));
                    c32 = _mm_min_epi32(
                        _mm_max_epi32(c32, _mm256_castsi256_si128(vmin)),
                        _mm256_castsi256_si128(vmax),
                    );
                    if is_odd {
                        c32 = _mm_srai_epi32::<8>(_mm_add_epi32(
                            _mm_mullo_epi32(c32, _mm256_castsi256_si128(v181)),
                            _mm256_castsi256_si128(v128),
                        ));
                    }
                    let packed = _mm_packs_epi32(c32, c32);
                    _mm_storel_epi64(cptr.add(x) as *mut __m128i, packed);
                }
                x += 4;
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

    #[target_feature(enable = "avx2")]
    pub unsafe fn rdoq_find_cand_sr_xy_avx2(
        fwd_coeff: &[i32],
        w: usize,
        w_lim: usize,
        h_lim: usize,
        thresh: i32,
    ) -> Option<(usize, usize)> {
        /* For any thresh >= 0, |c| > thresh is EXACTLY equivalent to (c > thresh) || (c < -thresh)
         * for ALL i32 values including i32::MIN (no vpabsd, no overflow)! */
        let vth256 = _mm256_set1_epi32(thresh);
        let vneg256 = _mm256_set1_epi32(-thresh);
        let vth128 = _mm256_castsi256_si128(vth256);
        let vneg128 = _mm256_castsi256_si128(vneg256);
        let th_u32 = thresh as u32;

        let mut sr_y: isize = -1;
        let mut sr_x: isize = -1;

        for y in (0..h_lim).rev() {
            let row_ptr = fwd_coeff.as_ptr().add(y * w);
            let min_x = (sr_x + 1) as usize;
            let mut end = w_lim;

            while end >= min_x + 8 {
                let x0 = end - 8;
                let vc = _mm256_loadu_si256(row_ptr.add(x0) as *const __m256i);
                let cmp = _mm256_or_si256(
                    _mm256_cmpgt_epi32(vc, vth256),
                    _mm256_cmpgt_epi32(vneg256, vc),
                );
                let m = _mm256_movemask_ps(_mm256_castsi256_ps(cmp)) as u32;
                if m != 0 {
                    let hi = 31 - m.leading_zeros() as usize;
                    sr_x = (x0 + hi) as isize;
                    if sr_y < 0 {
                        sr_y = y as isize;
                    }
                    end = min_x;
                    break;
                }
                end = x0;
            }
            while end >= min_x + 4 {
                let x0 = end - 4;
                let vc = _mm_loadu_si128(row_ptr.add(x0) as *const __m128i);
                let cmp = _mm_or_si128(
                    _mm_cmpgt_epi32(vc, vth128),
                    _mm_cmpgt_epi32(vneg128, vc),
                );
                let m = _mm_movemask_ps(_mm_castsi128_ps(cmp)) as u32;
                if m != 0 {
                    let hi = 31 - m.leading_zeros() as usize;
                    sr_x = (x0 + hi) as isize;
                    if sr_y < 0 {
                        sr_y = y as isize;
                    }
                    end = min_x;
                    break;
                }
                end = x0;
            }
            while end > min_x {
                end -= 1;
                if (*row_ptr.add(end)).unsigned_abs() > th_u32 {
                    sr_x = end as isize;
                    if sr_y < 0 {
                        sr_y = y as isize;
                    }
                    break;
                }
            }
            if sr_y >= 0 && (sr_x as usize) + 1 == w_lim {
                break;
            }
        }

        if sr_y >= 0 && sr_x >= 0 {
            Some((sr_x as usize, sr_y as usize))
        } else {
            None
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

    #[cfg(test)]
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

    #[cfg(test)]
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

    #[cfg(test)]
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

    #[cfg(test)]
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

    #[cfg(test)]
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

    #[cfg(test)]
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

    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    unsafe fn fwd_trans_4x4_dct2_avx2(res: &[i16], res_stride: usize, fwd_coeff: &mut [i32]) {
        let mut r = [
            _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr() as *const __m128i)),
            _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add(res_stride) as *const __m128i)),
            _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add(2 * res_stride) as *const __m128i)),
            _mm_cvtepi16_epi32(_mm_loadl_epi64(res.as_ptr().add(3 * res_stride) as *const __m128i)),
        ];
        transpose_4x4_i32(&mut r);

        let c42 = _mm_set1_epi32(42);
        let c17 = _mm_set1_epi32(17);
        let vrnd1 = _mm_set1_epi32(1);

        // Pass 1 (H, sh1 = 1, rnd1 = 1)
        let e0 = _mm_add_epi32(r[0], r[3]);
        let e1 = _mm_add_epi32(r[1], r[2]);
        let o0 = _mm_sub_epi32(r[0], r[3]);
        let o1 = _mm_sub_epi32(r[1], r[2]);
        let mut y = [
            _mm_srai_epi32::<1>(_mm_add_epi32(_mm_slli_epi32::<5>(_mm_add_epi32(e0, e1)), vrnd1)),
            _mm_srai_epi32::<1>(_mm_add_epi32(_mm_add_epi32(_mm_mullo_epi32(o0, c42), _mm_mullo_epi32(o1, c17)), vrnd1)),
            _mm_srai_epi32::<1>(_mm_add_epi32(_mm_slli_epi32::<5>(_mm_sub_epi32(e0, e1)), vrnd1)),
            _mm_srai_epi32::<1>(_mm_add_epi32(_mm_sub_epi32(_mm_mullo_epi32(o0, c17), _mm_mullo_epi32(o1, c42)), vrnd1)),
        ];
        transpose_4x4_i32(&mut y);

        // Pass 2 (V, sh2 = 6, rnd2 = 32)
        let vrnd2 = _mm_set1_epi32(32);
        let ve0 = _mm_add_epi32(y[0], y[3]);
        let ve1 = _mm_add_epi32(y[1], y[2]);
        let vo0 = _mm_sub_epi32(y[0], y[3]);
        let vo1 = _mm_sub_epi32(y[1], y[2]);
        let o_ptr = fwd_coeff.as_mut_ptr();
        _mm_storeu_si128(
            o_ptr as *mut __m128i,
            _mm_srai_epi32::<6>(_mm_add_epi32(_mm_slli_epi32::<5>(_mm_add_epi32(ve0, ve1)), vrnd2)),
        );
        _mm_storeu_si128(
            o_ptr.add(4) as *mut __m128i,
            _mm_srai_epi32::<6>(_mm_add_epi32(_mm_add_epi32(_mm_mullo_epi32(vo0, c42), _mm_mullo_epi32(vo1, c17)), vrnd2)),
        );
        _mm_storeu_si128(
            o_ptr.add(8) as *mut __m128i,
            _mm_srai_epi32::<6>(_mm_add_epi32(_mm_slli_epi32::<5>(_mm_sub_epi32(ve0, ve1)), vrnd2)),
        );
        _mm_storeu_si128(
            o_ptr.add(12) as *mut __m128i,
            _mm_srai_epi32::<6>(_mm_add_epi32(_mm_sub_epi32(_mm_mullo_epi32(vo0, c17), _mm_mullo_epi32(vo1, c42)), vrnd2)),
        );
    }

    #[cfg(test)]
    #[inline(always)]
    unsafe fn dct2_8_1d_8wide(inp: &mut [__m256i; 8], vrnd: __m256i, sh: i32) {
        let e0 = _mm256_add_epi32(inp[0], inp[7]);
        let e1 = _mm256_add_epi32(inp[1], inp[6]);
        let e2 = _mm256_add_epi32(inp[2], inp[5]);
        let e3 = _mm256_add_epi32(inp[3], inp[4]);
        let o0 = _mm256_sub_epi32(inp[0], inp[7]);
        let o1 = _mm256_sub_epi32(inp[1], inp[6]);
        let o2 = _mm256_sub_epi32(inp[2], inp[5]);
        let o3 = _mm256_sub_epi32(inp[3], inp[4]);

        let ee0 = _mm256_add_epi32(e0, e3);
        let ee1 = _mm256_add_epi32(e1, e2);
        let eo0 = _mm256_sub_epi32(e0, e3);
        let eo1 = _mm256_sub_epi32(e1, e2);

        let c42 = _mm256_set1_epi32(42);
        let c17 = _mm256_set1_epi32(17);
        let c44 = _mm256_set1_epi32(44);
        let c38 = _mm256_set1_epi32(38);
        let c25 = _mm256_set1_epi32(25);
        let c9 = _mm256_set1_epi32(9);

        let s0 = _mm256_slli_epi32::<5>(_mm256_add_epi32(ee0, ee1));
        let s4 = _mm256_slli_epi32::<5>(_mm256_sub_epi32(ee0, ee1));
        let s2 = _mm256_add_epi32(_mm256_mullo_epi32(eo0, c42), _mm256_mullo_epi32(eo1, c17));
        let s6 = _mm256_sub_epi32(_mm256_mullo_epi32(eo0, c17), _mm256_mullo_epi32(eo1, c42));

        let s1 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(o0, c44), _mm256_mullo_epi32(o1, c38)),
            _mm256_add_epi32(_mm256_mullo_epi32(o2, c25), _mm256_mullo_epi32(o3, c9)),
        );
        let s3 = _mm256_sub_epi32(
            _mm256_sub_epi32(_mm256_mullo_epi32(o0, c38), _mm256_mullo_epi32(o1, c9)),
            _mm256_add_epi32(_mm256_mullo_epi32(o2, c44), _mm256_mullo_epi32(o3, c25)),
        );
        let s5 = _mm256_add_epi32(
            _mm256_sub_epi32(_mm256_mullo_epi32(o0, c25), _mm256_mullo_epi32(o1, c44)),
            _mm256_add_epi32(_mm256_mullo_epi32(o2, c9), _mm256_mullo_epi32(o3, c38)),
        );
        let s7 = _mm256_add_epi32(
            _mm256_sub_epi32(_mm256_mullo_epi32(o0, c9), _mm256_mullo_epi32(o1, c25)),
            _mm256_sub_epi32(_mm256_mullo_epi32(o2, c38), _mm256_mullo_epi32(o3, c44)),
        );

        let vsh = _mm_cvtsi32_si128(sh);
        inp[0] = _mm256_sra_epi32(_mm256_add_epi32(s0, vrnd), vsh);
        inp[1] = _mm256_sra_epi32(_mm256_add_epi32(s1, vrnd), vsh);
        inp[2] = _mm256_sra_epi32(_mm256_add_epi32(s2, vrnd), vsh);
        inp[3] = _mm256_sra_epi32(_mm256_add_epi32(s3, vrnd), vsh);
        inp[4] = _mm256_sra_epi32(_mm256_add_epi32(s4, vrnd), vsh);
        inp[5] = _mm256_sra_epi32(_mm256_add_epi32(s5, vrnd), vsh);
        inp[6] = _mm256_sra_epi32(_mm256_add_epi32(s6, vrnd), vsh);
        inp[7] = _mm256_sra_epi32(_mm256_add_epi32(s7, vrnd), vsh);
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    unsafe fn fwd_trans_8x8_dct2_avx2(res: &[i16], res_stride: usize, fwd_coeff: &mut [i32]) {
        let mut blk = [_mm256_setzero_si256(); 8];
        for r in 0..8 {
            blk[r] = _mm256_cvtepi16_epi32(_mm_loadu_si128(
                res.as_ptr().add(r * res_stride) as *const __m128i
            ));
        }
        transpose_8x8_i32(&mut blk);
        dct2_8_1d_8wide(&mut blk, _mm256_set1_epi32(2), 2);
        transpose_8x8_i32(&mut blk);
        dct2_8_1d_8wide(&mut blk, _mm256_set1_epi32(32), 6);
        let o_ptr = fwd_coeff.as_mut_ptr();
        for r in 0..8 {
            _mm256_storeu_si256(o_ptr.add(r * 8) as *mut __m256i, blk[r]);
        }
    }

    #[cfg(test)]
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
        if tr_h == TrType::Dct2 && tr_v == TrType::Dct2 {
            if w == 4 && h == 4 {
                fwd_trans_4x4_dct2_avx2(res, res_stride, fwd_coeff);
                return;
            }
            if w == 8 && h == 8 {
                fwd_trans_8x8_dct2_avx2(res, res_stride, fwd_coeff);
                return;
            }
        }
        fwd_trans_2d_avx2_general(res, res_stride, fwd_coeff, w, h, tr_h, tr_v);
    }

    #[cfg(test)]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn fwd_trans_2d_avx2_general(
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

        let mut tmp_buf = core::mem::MaybeUninit::<[i32; 64 * 32]>::uninit();
        let tmp_ptr = tmp_buf.as_mut_ptr() as *mut i32;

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
                        _mm_storeu_si128(tmp_ptr.add((y + r) * 4) as *mut __m128i, o_lo[r]);
                        _mm_storeu_si128(tmp_ptr.add((y + 4 + r) * 4) as *mut __m128i, o_hi[r]);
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
                                tmp_ptr.add((y + r) * w_lim + xb) as *mut __m256i,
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
                        tmp_ptr.add(r * w_lim + xb) as *mut __m128i,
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
                v_in[y] = _mm_loadu_si128(tmp_ptr.add(y * 4) as *const __m128i);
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
                    v_in[y] = _mm256_loadu_si256(tmp_ptr.add(y * w_lim + xb) as *const __m256i);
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

    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    unsafe fn inv_trans_4x4_dct2_avx2(coeff: &[i16], res: &mut [i16], res_stride: usize, bit_depth: i32) {
        let c0 = _mm_cvtepi16_epi32(_mm_loadl_epi64(coeff.as_ptr() as *const __m128i));
        let c1 = _mm_cvtepi16_epi32(_mm_loadl_epi64(coeff.as_ptr().add(4) as *const __m128i));
        let c2 = _mm_cvtepi16_epi32(_mm_loadl_epi64(coeff.as_ptr().add(8) as *const __m128i));
        let c3 = _mm_cvtepi16_epi32(_mm_loadl_epi64(coeff.as_ptr().add(12) as *const __m128i));
        let vor = _mm_or_si128(_mm_or_si128(c0, c1), _mm_or_si128(c2, c3));
        if _mm_testz_si128(vor, vor) != 0 {
            let z = _mm_setzero_si128();
            for r in 0..4 {
                _mm_storel_epi64(res.as_mut_ptr().add(r * res_stride) as *mut __m128i, z);
            }
            return;
        }
        let c42 = _mm_set1_epi32(42);
        let c17 = _mm_set1_epi32(17);
        let v16 = _mm_set1_epi32(16);
        let v_i16_min = _mm_set1_epi32(-32768);
        let v_i16_max = _mm_set1_epi32(32767);

        // Step 1: Vertical inverse DCT-2
        let dc = _mm_slli_epi32::<5>(c0);
        let eo = _mm_slli_epi32::<5>(c2);
        let se0 = _mm_add_epi32(dc, eo);
        let se1 = _mm_sub_epi32(dc, eo);
        let so0 = _mm_add_epi32(_mm_mullo_epi32(c1, c42), _mm_mullo_epi32(c3, c17));
        let so1 = _mm_sub_epi32(_mm_mullo_epi32(c1, c17), _mm_mullo_epi32(c3, c42));
        let mut blk = [
            _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32::<5>(_mm_add_epi32(_mm_add_epi32(se0, so0), v16)), v_i16_min), v_i16_max),
            _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32::<5>(_mm_add_epi32(_mm_add_epi32(se1, so1), v16)), v_i16_min), v_i16_max),
            _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32::<5>(_mm_add_epi32(_mm_sub_epi32(se1, so1), v16)), v_i16_min), v_i16_max),
            _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32::<5>(_mm_add_epi32(_mm_sub_epi32(se0, so0), v16)), v_i16_min), v_i16_max),
        ];
        transpose_4x4_i32(&mut blk);

        // Step 2: Horizontal inverse DCT-2
        let shift1 = (20 - bit_depth) as u32;
        let vrnd = _mm_set1_epi32(1i32 << (shift1 - 1));
        let vsh1 = _mm_cvtsi32_si128(shift1 as i32);
        let max_val = (1i32 << bit_depth) - 1;
        let vmin = _mm_set1_epi32(-max_val - 1);
        let vmax = _mm_set1_epi32(max_val);

        let hdc = _mm_slli_epi32::<5>(blk[0]);
        let heo = _mm_slli_epi32::<5>(blk[2]);
        let hse0 = _mm_add_epi32(hdc, heo);
        let hse1 = _mm_sub_epi32(hdc, heo);
        let hso0 = _mm_add_epi32(_mm_mullo_epi32(blk[1], c42), _mm_mullo_epi32(blk[3], c17));
        let hso1 = _mm_sub_epi32(_mm_mullo_epi32(blk[1], c17), _mm_mullo_epi32(blk[3], c42));
        let mut out = [
            _mm_min_epi32(_mm_max_epi32(_mm_sra_epi32(_mm_add_epi32(_mm_add_epi32(hse0, hso0), vrnd), vsh1), vmin), vmax),
            _mm_min_epi32(_mm_max_epi32(_mm_sra_epi32(_mm_add_epi32(_mm_add_epi32(hse1, hso1), vrnd), vsh1), vmin), vmax),
            _mm_min_epi32(_mm_max_epi32(_mm_sra_epi32(_mm_add_epi32(_mm_sub_epi32(hse1, hso1), vrnd), vsh1), vmin), vmax),
            _mm_min_epi32(_mm_max_epi32(_mm_sra_epi32(_mm_add_epi32(_mm_sub_epi32(hse0, hso0), vrnd), vsh1), vmin), vmax),
        ];
        transpose_4x4_i32(&mut out);
        for r in 0..4 {
            let pk = _mm_packs_epi32(out[r], out[r]);
            _mm_storel_epi64(res.as_mut_ptr().add(r * res_stride) as *mut __m128i, pk);
        }
    }

    #[cfg(test)]
    #[inline(always)]
    unsafe fn idct2_8_1d_8wide(c: &mut [__m256i; 8]) {
        let c42 = _mm256_set1_epi32(42);
        let c17 = _mm256_set1_epi32(17);
        let c44 = _mm256_set1_epi32(44);
        let c38 = _mm256_set1_epi32(38);
        let c25 = _mm256_set1_epi32(25);
        let c9 = _mm256_set1_epi32(9);

        let dc = _mm256_slli_epi32::<5>(c[0]);
        let t4 = _mm256_slli_epi32::<5>(c[4]);
        let ee0 = _mm256_add_epi32(dc, t4);
        let ee1 = _mm256_sub_epi32(dc, t4);
        let eo0 = _mm256_add_epi32(_mm256_mullo_epi32(c[2], c42), _mm256_mullo_epi32(c[6], c17));
        let eo1 = _mm256_sub_epi32(_mm256_mullo_epi32(c[2], c17), _mm256_mullo_epi32(c[6], c42));

        let o0 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(c[1], c44), _mm256_mullo_epi32(c[3], c38)),
            _mm256_add_epi32(_mm256_mullo_epi32(c[5], c25), _mm256_mullo_epi32(c[7], c9)),
        );
        let o1 = _mm256_sub_epi32(
            _mm256_sub_epi32(_mm256_mullo_epi32(c[1], c38), _mm256_mullo_epi32(c[3], c9)),
            _mm256_add_epi32(_mm256_mullo_epi32(c[5], c44), _mm256_mullo_epi32(c[7], c25)),
        );
        let o2 = _mm256_add_epi32(
            _mm256_sub_epi32(_mm256_mullo_epi32(c[1], c25), _mm256_mullo_epi32(c[3], c44)),
            _mm256_add_epi32(_mm256_mullo_epi32(c[5], c9), _mm256_mullo_epi32(c[7], c38)),
        );
        let o3 = _mm256_add_epi32(
            _mm256_sub_epi32(_mm256_mullo_epi32(c[1], c9), _mm256_mullo_epi32(c[3], c25)),
            _mm256_sub_epi32(_mm256_mullo_epi32(c[5], c38), _mm256_mullo_epi32(c[7], c44)),
        );

        let se0 = _mm256_add_epi32(ee0, eo0);
        let se3 = _mm256_sub_epi32(ee0, eo0);
        let se1 = _mm256_add_epi32(ee1, eo1);
        let se2 = _mm256_sub_epi32(ee1, eo1);

        c[0] = _mm256_add_epi32(se0, o0);
        c[7] = _mm256_sub_epi32(se0, o0);
        c[1] = _mm256_add_epi32(se1, o1);
        c[6] = _mm256_sub_epi32(se1, o1);
        c[2] = _mm256_add_epi32(se2, o2);
        c[5] = _mm256_sub_epi32(se2, o2);
        c[3] = _mm256_add_epi32(se3, o3);
        c[4] = _mm256_sub_epi32(se3, o3);
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    unsafe fn inv_trans_8x8_dct2_avx2(coeff: &[i16], res: &mut [i16], res_stride: usize, bit_depth: i32) {
        let mut blk = [_mm256_setzero_si256(); 8];
        let mut vor = _mm256_setzero_si256();
        for k in 0..8 {
            let vk = _mm256_cvtepi16_epi32(_mm_loadu_si128(
                coeff.as_ptr().add(k * 8) as *const __m128i
            ));
            blk[k] = vk;
            vor = _mm256_or_si256(vor, vk);
        }
        if _mm256_testz_si256(vor, vor) != 0 {
            let z = _mm_setzero_si128();
            for r in 0..8 {
                _mm_storeu_si128(res.as_mut_ptr().add(r * res_stride) as *mut __m128i, z);
            }
            return;
        }
        idct2_8_1d_8wide(&mut blk);
        let v16 = _mm256_set1_epi32(16);
        let v_i16_min = _mm256_set1_epi32(-32768);
        let v_i16_max = _mm256_set1_epi32(32767);
        for v in &mut blk {
            let kv = _mm256_srai_epi32::<5>(_mm256_add_epi32(*v, v16));
            *v = _mm256_min_epi32(_mm256_max_epi32(kv, v_i16_min), v_i16_max);
        }
        transpose_8x8_i32(&mut blk);
        idct2_8_1d_8wide(&mut blk);
        let shift1 = (20 - bit_depth) as u32;
        let vrnd = _mm256_set1_epi32(1i32 << (shift1 - 1));
        let vsh1 = _mm_cvtsi32_si128(shift1 as i32);
        let max_val = (1i32 << bit_depth) - 1;
        let vmin = _mm256_set1_epi32(-max_val - 1);
        let vmax = _mm256_set1_epi32(max_val);
        for v in &mut blk {
            let hv = _mm256_sra_epi32(_mm256_add_epi32(*v, vrnd), vsh1);
            *v = _mm256_min_epi32(_mm256_max_epi32(hv, vmin), vmax);
        }
        transpose_8x8_i32(&mut blk);
        for r in 0..8 {
            let pk = _mm_packs_epi32(
                _mm256_castsi256_si128(blk[r]),
                _mm256_extracti128_si256::<1>(blk[r]),
            );
            _mm_storeu_si128(res.as_mut_ptr().add(r * res_stride) as *mut __m128i, pk);
        }
    }

    #[cfg(test)]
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
        if tr_h == TrType::Dct2 && tr_v == TrType::Dct2 {
            if w == 4 && h == 4 {
                inv_trans_4x4_dct2_avx2(coeff, res, res_stride, bit_depth);
                return;
            }
            if w == 8 && h == 8 {
                inv_trans_8x8_dct2_avx2(coeff, res, res_stride, bit_depth);
                return;
            }
        }
        inv_trans_2d_avx2_general(coeff, res, res_stride, w, h, bit_depth, tr_h, tr_v);
    }

    #[inline(never)]
    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn inv_trans_2d_avx2_general(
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
        let mut tmp_buf = core::mem::MaybeUninit::<[i16; 64 * 32]>::uninit();
        let tmp_ptr = tmp_buf.as_mut_ptr() as *mut i16;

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
                std::ptr::write_bytes(tmp_ptr, 0, h * 4);
            } else {
                inv_1d_4wide(&v_in[..h_lim], &mut v_out[..h], h, h_lim, tr_v);
                let v16 = _mm_set1_epi32(16);
                for y in 0..h {
                    let kv = _mm_srai_epi32::<5>(_mm_add_epi32(v_out[y], v16));
                    let pk = _mm_packs_epi32(kv, kv);
                    _mm_storel_epi64(tmp_ptr.add(y * 4) as *mut __m128i, pk);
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
                            tmp_ptr.add(y * w_lim + xb) as *mut __m128i,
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
                            tmp_ptr.add(y * w_lim + xb) as *mut __m128i,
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
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_ptr.add(y * 4) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_ptr.add((y + 1) * 4) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_ptr.add((y + 2) * 4) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_ptr.add((y + 3) * 4) as *const __m128i)),
                    ];
                    let mut m_hi = [
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_ptr.add((y + 4) * 4) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_ptr.add((y + 5) * 4) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_ptr.add((y + 6) * 4) as *const __m128i)),
                        _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_ptr.add((y + 7) * 4) as *const __m128i)),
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
                            let p = tmp_ptr.add((y + r) * w_lim + xb);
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
                    _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_ptr.add(xb) as *const __m128i)),
                    _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_ptr.add(w_lim + xb) as *const __m128i)),
                    _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_ptr.add(2 * w_lim + xb) as *const __m128i)),
                    _mm_cvtepi16_epi32(_mm_loadl_epi64(tmp_ptr.add(3 * w_lim + xb) as *const __m128i)),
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
    pub unsafe fn intra_bilinear_avx2(
        ref_s: &IntraRef,
        ia: i32,
        ib: i32,
        ic: i32,
        pred: &mut [u16],
        stride: usize,
    ) {
        let neg = crate::intra_pred::INTRA_REF_NEG;
        let w = ref_s.w;
        let h = ref_s.h;
        let log2_w = avs3_log2(w);
        let log2_h = avs3_log2(h);
        let log2_wh = log2_w + log2_h;
        let bd = ref_s.bit_depth;
        let max_pel = (1i32 << bd) - 1;
        let c_xy = (ic << 1) - ia - ib;
        let rnd = 1i32 << log2_wh;
        let sh = (log2_wh + 1) as i32;
        let r_base = ref_s.r_buf.as_ptr().add(neg + 1);

        if w >= 8 {
            let vzero = _mm256_setzero_si256();
            let vmax = _mm256_set1_epi32(max_pel);
            let vsh = _mm_cvtsi32_si128(sh);
            let vx_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            for y in 0..h {
                let cy_val = ref_s.c_buf[neg + y + 1] as i32;
                let yi = y as i32;
                let d_sh = (ia - cy_val) << log2_h;
                let row_base = d_sh + ((ib * (yi + 1)) << log2_w) + (cy_val << log2_wh) + rnd;
                let x_step = d_sh + c_xy * yi;
                let rx_coeff = (h as i32 - (yi + 1)) << log2_w;
                let v_step = _mm256_set1_epi32(x_step);
                let v_step8 = _mm256_set1_epi32(x_step << 3);
                let v_rx_c = _mm256_set1_epi32(rx_coeff);
                let mut v_lin = _mm256_add_epi32(
                    _mm256_set1_epi32(row_base),
                    _mm256_mullo_epi32(vx_idx, v_step),
                );
                let dptr = pred.as_mut_ptr().add(y * stride);
                let mut x = 0usize;
                while x + 8 <= w {
                    let rx = _mm256_cvtepu16_epi32(_mm_loadu_si128(r_base.add(x) as *const __m128i));
                    let sum = _mm256_add_epi32(v_lin, _mm256_mullo_epi32(rx, v_rx_c));
                    let s = _mm256_sra_epi32(sum, vsh);
                    let c = _mm256_min_epi32(_mm256_max_epi32(s, vzero), vmax);
                    let pk = _mm_packus_epi32(
                        _mm256_castsi256_si128(c),
                        _mm256_extracti128_si256::<1>(c),
                    );
                    _mm_storeu_si128(dptr.add(x) as *mut __m128i, pk);
                    v_lin = _mm256_add_epi32(v_lin, v_step8);
                    x += 8;
                }
            }
        } else {
            // w == 4: SSE4.1 128-bit lane-exact path
            let vzero = _mm_setzero_si128();
            let vmax = _mm_set1_epi32(max_pel);
            let vsh = _mm_cvtsi32_si128(sh);
            let vx_idx = _mm_setr_epi32(0, 1, 2, 3);
            let rx = _mm_cvtepu16_epi32(_mm_loadl_epi64(r_base as *const __m128i));
            for y in 0..h {
                let cy_val = ref_s.c_buf[neg + y + 1] as i32;
                let yi = y as i32;
                let d_sh = (ia - cy_val) << log2_h;
                let row_base = d_sh + ((ib * (yi + 1)) << log2_w) + (cy_val << log2_wh) + rnd;
                let x_step = d_sh + c_xy * yi;
                let rx_coeff = (h as i32 - (yi + 1)) << log2_w;
                let v_lin = _mm_add_epi32(
                    _mm_set1_epi32(row_base),
                    _mm_mullo_epi32(vx_idx, _mm_set1_epi32(x_step)),
                );
                let sum = _mm_add_epi32(v_lin, _mm_mullo_epi32(rx, _mm_set1_epi32(rx_coeff)));
                let s = _mm_sra_epi32(sum, vsh);
                let c = _mm_min_epi32(_mm_max_epi32(s, vzero), vmax);
                let pk = _mm_packus_epi32(c, c);
                _mm_storel_epi64(pred.as_mut_ptr().add(y * stride) as *mut __m128i, pk);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn pack_u16_to_u8_avx2(src: &[u16], dst: &mut [u8]) {
        let n = src.len().min(dst.len());
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mask = _mm256_set1_epi16(0x00FF);
        let mut i = 0usize;
        while i + 32 <= n {
            let v0 = _mm256_and_si256(_mm256_loadu_si256(sp.add(i) as *const __m256i), mask);
            let v1 = _mm256_and_si256(_mm256_loadu_si256(sp.add(i + 16) as *const __m256i), mask);
            let pk = _mm256_packus_epi16(v0, v1);
            let ordered = _mm256_permute4x64_epi64::<0xD8>(pk);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, ordered);
            i += 32;
        }
        while i + 16 <= n {
            let v0 = _mm256_and_si256(_mm256_loadu_si256(sp.add(i) as *const __m256i), mask);
            let pk = _mm256_packus_epi16(v0, v0);
            let ordered = _mm256_permute4x64_epi64::<0xD8>(pk);
            _mm_storeu_si128(dp.add(i) as *mut __m128i, _mm256_castsi256_si128(ordered));
            i += 16;
        }
        while i < n {
            *dp.add(i) = *sp.add(i) as u8;
            i += 1;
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
 * Public Dispatched Wrappers (Single Relaxed Load via Static `DspTable`)
 * ========================================================================= */

#[inline]
pub fn crc32c_u32(crc: u32, v: u32) -> u32 {
    (active_dsp().crc32c_u32)(crc, v)
}

#[inline]
pub fn crc32c_u64(crc: u32, v: u64) -> u32 {
    (active_dsp().crc32c_u64)(crc, v)
}

#[inline]
pub fn crc32c_4pel_u16(p0: Pel, p1: Pel, p2: Pel, p3: Pel) -> u32 {
    let packed = (p0 as u64) | ((p1 as u64) << 16) | ((p2 as u64) << 32) | ((p3 as u64) << 48);
    (active_dsp().crc32c_u64)(0, packed)
}

#[inline]
pub fn crc32c_bytes(crc: u32, data: &[u8]) -> u32 {
    (active_dsp().crc32c_bytes)(crc, data)
}

#[inline]
pub fn match_len_u16(a: &[Pel], b: &[Pel], len: usize) -> usize {
    (active_dsp().match_len_u16)(a, b, len)
}

#[inline]
pub fn sad_u8(
    src: &[u8],
    src_stride: usize,
    ref_buf: &[u8],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    (active_dsp().sad_u8)(src, src_stride, ref_buf, ref_stride, w, h)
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
    (active_dsp().sad_u16)(src, src_stride, ref_buf, ref_stride, w, h)
}

#[inline]
pub fn sad_x4_u8(
    src: &[u8],
    src_stride: usize,
    refs: [&[u8]; 4],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> [u32; 4] {
    (active_dsp().sad_x4_u8)(src, src_stride, refs, ref_stride, w, h)
}

#[inline]
pub fn sad_x4_u16(
    src: &[Pel],
    src_stride: usize,
    refs: [&[Pel]; 4],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> [u32; 4] {
    (active_dsp().sad_x4_u16)(src, src_stride, refs, ref_stride, w, h)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn bi_pred_sad_u8(
    orig: &[u8],
    orig_stride: usize,
    p0: &[u8],
    s0: usize,
    p1: &[u8],
    s1: usize,
    w: usize,
    h: usize,
) -> u32 {
    (active_dsp().bi_pred_sad_u8)(orig, orig_stride, p0, s0, p1, s1, w, h)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn bi_pred_sad_u16(
    orig: &[Pel],
    orig_stride: usize,
    p0: &[Pel],
    s0: usize,
    p1: &[Pel],
    s1: usize,
    w: usize,
    h: usize,
) -> u32 {
    (active_dsp().bi_pred_sad_u16)(orig, orig_stride, p0, s0, p1, s1, w, h)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn avg_pel_u16(
    dst: &mut [Pel],
    dst_stride: usize,
    p0: &[Pel],
    s0: usize,
    p1: &[Pel],
    s1: usize,
    w: usize,
    h: usize,
) {
    (active_dsp().avg_pel_u16)(dst, dst_stride, p0, s0, p1, s1, w, h);
}

#[inline]
pub fn rdoq_find_cand_sr_xy(
    fwd_coeff: &[i32],
    w: usize,
    w_lim: usize,
    h_lim: usize,
    thresh: i32,
) -> Option<(usize, usize)> {
    (active_dsp().rdoq_find_cand_sr_xy)(fwd_coeff, w, w_lim, h_lim, thresh)
}

#[inline]
pub fn ac_energy_u16(src: &[Pel], stride: usize, w: usize, h: usize) -> u32 {
    (active_dsp().ac_energy_u16)(src, stride, w, h)
}

#[inline]
pub fn ac_energy_4x4_map(src: &[Pel], stride: usize, w4: usize, h4: usize, out: &mut [u32]) {
    (active_dsp().ac_energy_4x4_map)(src, stride, w4, h4, out);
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
    (active_dsp().sse_u16)(src, src_stride, ref_buf, ref_stride, w, h)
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
    (active_dsp().satd_u16)(src, src_stride, ref_buf, ref_stride, w, h)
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
    (active_dsp().sub_block_i16)(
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
    (active_dsp().recon_block_u16)(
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
    (active_dsp().bi_pred_avg)(pred0, pred0_stride, pred1, pred1_stride, w, h);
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
    (active_dsp().mc_luma_h)(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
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
    (active_dsp().mc_luma_v)(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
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
    (active_dsp().mc_luma_2d)(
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
    (active_dsp().mc_chroma_h)(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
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
    (active_dsp().mc_chroma_v)(src, src_stride, src_base, dst, dst_stride, w, h, f, max_pel);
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
    (active_dsp().mc_chroma_2d)(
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
    (active_dsp().quant_block)(fwd_coeff, qcoeff, w, w_lim, h_lim, q_scale, q_shift, dz)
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
    (active_dsp().dequant_block)(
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
    if let Some(f) = active_dsp().fwd_trans_2d {
        f(res, res_stride, fwd_coeff, w, h, tr_h, tr_v);
        true
    } else {
        false
    }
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
    if let Some(f) = active_dsp().inv_trans_2d {
        f(coeff, res, res_stride, w, h, bit_depth, tr_h, tr_v);
        true
    } else {
        false
    }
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
    if w >= 4 && h >= 4 {
        if let Some(f) = active_dsp().intra_plane {
            f(ia, ib, ic, half_w_m1, half_h_m1, w, h, bd, pred, stride);
            return true;
        }
    }
    false
}

#[inline]
pub(crate) fn intra_bilinear_try_avx2(
    ref_s: &crate::intra_pred::IntraRef,
    ia: i32,
    ib: i32,
    ic: i32,
    pred: &mut [Pel],
    stride: usize,
) -> bool {
    if ref_s.w >= 4 && ref_s.h >= 4 && (ref_s.w & 3) == 0 && (ref_s.w < 8 || (ref_s.w & 7) == 0) {
        if let Some(f) = active_dsp().intra_bilinear {
            f(ref_s, ia, ib, ic, pred, stride);
            return true;
        }
    }
    false
}

#[inline]
pub fn pack_u16_to_u8(src: &[u16], dst: &mut [u8]) {
    (active_dsp().pack_u16_to_u8)(src, dst);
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
    if ref_s.w >= 4 && ref_s.h >= 4 {
        if let Some(f) = active_dsp().intra_angular {
            f(ref_s, mode, mipf_enable, is_chroma, pred, stride);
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
    (active_dsp().dbf_luma_hor_edge_batch)(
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
    (active_dsp().dbf_luma_ver_edge_batch)(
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
    (active_dsp().dbf_chroma_hor_edge_batch)(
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
    (active_dsp().dbf_chroma_ver_edge_batch)(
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

/* =========================================================================
 * Stage B Wave B1: Public Loop-Filter Dispatched Wrappers
 * ========================================================================= */

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn esao_luma_filter_unit(
    snap: &[i32],
    dst_buf: &mut [Pel],
    stride: usize,
    margin: usize,
    w_y: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    param: usize,
    luma_type: u8,
    coeffs: &[i8; 272],
    bit_depth: i32,
) {
    (active_dsp().esao_luma_filter)(
        snap, dst_buf, stride, margin, w_y, x0, x1, y0, y1, param, luma_type, coeffs, bit_depth,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn esao_luma_eval_lcu_sse(
    orig: &[i32],
    snap: &[i32],
    w_y: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    param: usize,
    luma_type: u8,
    coeffs: &[i8; 272],
    bit_depth: i32,
) -> (i64, i64) {
    (active_dsp().esao_luma_eval_sse)(
        orig, snap, w_y, x0, x1, y0, y1, param, luma_type, coeffs, bit_depth,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn esao_chroma_filter_unit(
    buf: &mut [Pel],
    stride: usize,
    margin: usize,
    cx0: usize,
    cx1: usize,
    cy0: usize,
    cy1: usize,
    tab_val: usize,
    eff_coeffs: &[i8; 272],
    bit_depth: i32,
) {
    (active_dsp().esao_chroma_filter)(
        buf, stride, margin, cx0, cx1, cy0, cy1, tab_val, eff_coeffs, bit_depth,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn esao_chroma_eval_lcu_sse(
    orig: &[i32],
    rec: &[i32],
    w_c: usize,
    cx0: usize,
    cx1: usize,
    cy0: usize,
    cy1: usize,
    tab_val: usize,
    eff_coeffs: &[i8; 272],
    bit_depth: i32,
) -> (i64, i64) {
    (active_dsp().esao_chroma_eval_sse)(
        orig, rec, w_c, cx0, cx1, cy0, cy1, tab_val, eff_coeffs, bit_depth,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ccsao_filter_unit(
    dbf_y: &[i32],
    w_y: usize,
    dbf_c: &[i32],
    w_c: usize,
    dst_buf: &mut [Pel],
    stride_c: usize,
    margin_c: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    is_bottom_lcu: bool,
    lcu_h_c: usize,
    mode: u8,
    param0: usize,
    param1: usize,
    param2: usize,
    class_num: usize,
    offsets: &[i8; 32],
    bit_depth: i32,
) {
    (active_dsp().ccsao_filter)(
        dbf_y, w_y, dbf_c, w_c, dst_buf, stride_c, margin_c, x0, x1, y0, y1,
        is_bottom_lcu, lcu_h_c, mode, param0, param1, param2, class_num, offsets, bit_depth,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ccsao_eval_lcu_sse(
    orig_c: &[i32],
    rec_c: &[i32],
    dbf_y: &[i32],
    w_y: usize,
    dbf_c: &[i32],
    w_c: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    is_bottom_lcu: bool,
    lcu_h_c: usize,
    mode: u8,
    param0: usize,
    param1: usize,
    param2: usize,
    class_num: usize,
    offsets: &[i8; 32],
    bit_depth: i32,
) -> (i64, i64) {
    (active_dsp().ccsao_eval_sse)(
        orig_c, rec_c, dbf_y, w_y, dbf_c, w_c, x0, x1, y0, y1,
        is_bottom_lcu, lcu_h_c, mode, param0, param1, param2, class_num, offsets, bit_depth,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn alf_filter_unit(
    snap: &[i32],
    dst_buf: &mut [Pel],
    stride: usize,
    margin: usize,
    plane_w: usize,
    unit: (usize, usize, usize, usize),
    dom: (usize, usize, usize, usize),
    coeffs: &[i16; 15],
    is_ealf: bool,
    shift: u32,
    max_pel: i32,
) {
    (active_dsp().alf_filter)(
        snap, dst_buf, stride, margin, plane_w, unit, dom, coeffs, is_ealf, shift, max_pel,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn alf_eval_lcu_sse(
    orig: &[i32],
    snap: &[i32],
    plane_w: usize,
    ex1: usize,
    ey1: usize,
    unit: (usize, usize, usize, usize),
    dom: (usize, usize, usize, usize),
    coeffs: &[i16; 15],
    is_ealf: bool,
    shift: u32,
    max_pel: i32,
) -> (i64, i64) {
    (active_dsp().alf_eval_sse)(
        orig, snap, plane_w, ex1, ey1, unit, dom, coeffs, is_ealf, shift, max_pel,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn alf_collect_lcu_stats(
    orig: &[i32],
    snap: &[i32],
    plane_w: usize,
    ex1: usize,
    ey1: usize,
    unit: (usize, usize, usize, usize),
    dom: (usize, usize, usize, usize),
    is_ealf: bool,
    out_a: &mut [[i64; 14]; 14],
    out_b: &mut [i64; 14],
    out_cnt: &mut u64,
) {
    (active_dsp().alf_stats)(
        orig, snap, plane_w, ex1, ey1, unit, dom, is_ealf, out_a, out_b, out_cnt,
    );
}

/* =========================================================================
 * Stage B Wave B2: Public Inter Refinement Dispatched Wrappers
 * ========================================================================= */

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn awp_blend_plane(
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
    (active_dsp().awp_blend_plane)(pred0, s0, pred1, s1, dst, ds, weights, pw, ph);
}

#[inline]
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
    (active_dsp().apply_bgc_block_strided)(pred_l0, s0, pred_l1, s1, pred_comb, sc, w, h, bgc_idx, bit_depth);
}

#[inline]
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
    (active_dsp().bi_pred_avg_bgc)(dst_p0, s0, p1_buf, s1, w, h, bgc_idx, bit_depth);
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn obmc_blend_top(
    dst: &mut [Pel],
    dst_stride: usize,
    obmc: &[Pel],
    obmc_stride: usize,
    weights: &[i32],
    w: usize,
    h: usize,
    max_pel: i32,
) {
    (active_dsp().obmc_blend_top)(dst, dst_stride, obmc, obmc_stride, weights, w, h, max_pel);
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn obmc_blend_left(
    dst: &mut [Pel],
    dst_stride: usize,
    obmc: &[Pel],
    obmc_stride: usize,
    weights: &[i32],
    w: usize,
    h: usize,
    max_pel: i32,
) {
    (active_dsp().obmc_blend_left)(dst, dst_stride, obmc, obmc_stride, weights, w, h, max_pel);
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn bio_grad_2d(
    src: &[Pel],
    src_stride: usize,
    src_tl: usize,
    w: usize,
    h: usize,
    xf: usize,
    yf: usize,
    grad_x: &mut [i32],
    grad_y: &mut [i32],
    grad_stride: usize,
    tmp_mc: &mut [i32],
) {
    (active_dsp().bio_grad_2d)(src, src_stride, src_tl, w, h, xf, yf, grad_x, grad_y, grad_stride, tmp_mc);
}

#[inline]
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
    (active_dsp().apply_bio_block)(
        pred_l0, s0, pred_l1, s1, grad_x_l0, grad_y_l0, grad_x_l1, grad_y_l1,
        grad_stride, dst, dst_stride, w, h, bit_depth,
    );
}

#[inline]
pub fn awp_blended_sad(
    orig: &[Pel],
    orig_stride: usize,
    p0: &[Pel],
    p1: &[Pel],
    w_y: &[u8],
    w: usize,
    h: usize,
) -> u64 {
    (active_dsp().awp_blended_sad)(orig, orig_stride, p0, p1, w_y, w, h)
}

#[inline]
pub fn dmvr_sad_21(
    win_l0: &[Pel],
    win_l1: &[Pel],
    search_w: usize,
    sub_w: usize,
    sub_h: usize,
) -> [[i32; 5]; 5] {
    (active_dsp().dmvr_sad_21)(win_l0, win_l1, search_w, sub_w, sub_h)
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

    #[test]
    fn test_stage_a_dsp_table_and_aligned_vec() {
        let caps = cpu_caps();
        assert_eq!(active_dsp_tier(), if simd_flag() { caps.preferred_tier() } else { DspTier::Scalar });
        set_simd_enabled(false);
        assert_eq!(active_dsp_tier(), DspTier::Scalar);
        assert_eq!(active_dsp_tier().as_str(), "scalar");
        assert!(!simd_enabled());
        set_simd_enabled(true);
        assert_eq!(active_dsp_tier(), caps.preferred_tier());
        assert_eq!(simd_enabled(), caps.avx2);

        // AlignedVec empty / zeroed / with_value / resize / clone / clear / fill / alignment
        let empty: AlignedVec<u16> = AlignedVec::new();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!((empty.as_ptr() as usize) % SIMD_ALIGN, 0);

        let mut z_u8: AlignedVec<u8> = AlignedVec::zeroed(137);
        assert_eq!(z_u8.len(), 137);
        assert_eq!((z_u8.as_ptr() as usize) % SIMD_ALIGN, 0);
        assert!(z_u8.iter().all(|&b| b == 0));
        z_u8.fill(42);
        assert!(z_u8.iter().all(|&b| b == 42));
        z_u8.resize(256, 7);
        assert_eq!((z_u8.as_ptr() as usize) % SIMD_ALIGN, 0);
        assert_eq!(z_u8[136], 42);
        assert_eq!(z_u8[137], 7);
        assert_eq!(z_u8[255], 7);
        z_u8.resize(16, 0);
        assert_eq!(z_u8.len(), 16);
        assert!(z_u8.iter().all(|&b| b == 42));

        let mut v_u16 = AlignedVec::with_value(65, 512u16);
        assert_eq!((v_u16.as_ptr() as usize) % SIMD_ALIGN, 0);
        let cloned = v_u16.clone();
        assert_eq!(cloned, v_u16);
        assert_eq!((cloned.as_ptr() as usize) % SIMD_ALIGN, 0);
        v_u16.clear();
        assert!(v_u16.is_empty());
        v_u16.resize(0, 0);
        assert!(v_u16.is_empty());
        let z0: AlignedVec<i32> = AlignedVec::zeroed(0);
        assert!(z0.is_empty());
        assert_eq!((z0.as_ptr() as usize) % SIMD_ALIGN, 0);
    }

    #[test]
    fn test_stage_a_crc32c_bit_exact_scalar_vs_sse42() {
        let mut rng = 0xC0FF_EE42u32;
        // Standard RFC 3720 check vector: crc32c("123456789") == 0xE3069283 (with pre/post invert)
        let rfc_vec = b"123456789";
        let scalar_rfc = !crc32c_bytes_scalar(!0u32, rfc_vec);
        assert_eq!(scalar_rfc, 0xE306_9283);

        set_simd_enabled(true);
        assert_eq!(!crc32c_bytes(!0u32, rfc_vec), 0xE306_9283);

        // 10,000+ randomized u32 / u64 / 4-pel checks
        for i in 0..12_000usize {
            let crc = if i == 0 {
                0
            } else if i == 1 {
                u32::MAX
            } else {
                next_rng(&mut rng)
            };
            let v32 = if i == 0 {
                0
            } else if i == 1 {
                u32::MAX
            } else {
                next_rng(&mut rng)
            };
            let v64 = (v32 as u64) | ((next_rng(&mut rng) as u64) << 32);

            assert_eq!(crc32c_u32(crc, v32), crc32c_u32_scalar(crc, v32));
            assert_eq!(crc32c_u64(crc, v64), crc32c_u64_scalar(crc, v64));

            let p0 = (next_rng(&mut rng) & 0x3FF) as Pel;
            let p1 = (next_rng(&mut rng) & 0x3FF) as Pel;
            let p2 = (next_rng(&mut rng) & 0x3FF) as Pel;
            let p3 = (next_rng(&mut rng) & 0x3FF) as Pel;
            let packed =
                (p0 as u64) | ((p1 as u64) << 16) | ((p2 as u64) << 32) | ((p3 as u64) << 48);
            assert_eq!(crc32c_4pel_u16(p0, p1, p2, p3), crc32c_u64_scalar(0, packed));
        }

        // Byte slices across every tail length 0..=40
        let mut buf = [0u8; 40];
        for b in &mut buf {
            *b = (next_rng(&mut rng) & 0xFF) as u8;
        }
        for len in 0..=40 {
            let seed = next_rng(&mut rng);
            assert_eq!(
                crc32c_bytes(seed, &buf[..len]),
                crc32c_bytes_scalar(seed, &buf[..len])
            );
        }
    }

    #[test]
    fn test_stage_a_match_len_u16_bit_exact() {
        let mut rng = 0x51A6_E401u32;
        set_simd_enabled(true);
        let mut a = AlignedVec::zeroed(160);
        let mut b = AlignedVec::zeroed(160);
        for i in 0..160 {
            let v = (next_rng(&mut rng) & 0x3FF) as Pel;
            a[i] = v;
            b[i] = v;
        }

        for len in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 64, 128, 159] {
            assert_eq!(match_len_u16(&a, &b, len), len);
            assert_eq!(match_len_u16_scalar(&a, &b, len), len);
            if len > 0 {
                for off in [0usize, 1, 7, 15, 16, len / 2, len - 1] {
                    if off >= len {
                        continue;
                    }
                    let orig = b[off];
                    b[off] = orig ^ 1;
                    assert_eq!(
                        match_len_u16(&a, &b, len),
                        match_len_u16_scalar(&a, &b, len),
                        "len={len} off={off}"
                    );
                    assert_eq!(match_len_u16(&a, &b, len), off);
                    // Unaligned slice start check
                    if off >= 1 && len + 1 <= 160 {
                        assert_eq!(
                            match_len_u16(&a[1..], &b[1..], len - 1),
                            match_len_u16_scalar(&a[1..], &b[1..], len - 1)
                        );
                    }
                    b[off] = orig;
                }
            }
        }
    }

    #[test]
    fn test_stage_b_w1_three_tier_bit_exact_loop_filters_and_vnni() {
        let caps = cpu_caps();
        assert!(caps.avx2, "expected AVX2 on test host");
        let mut rng = 0xB105_F117u32;

        // 1. Hot-path SSE & MC Luma 3-tier exact check (8-bit & 10-bit)
        for &bd in &[8i32, 10i32] {
            let max_pel = (1i32 << bd) - 1;
            let mask = max_pel as u32;
            let w_src = 96usize;
            let h_src = 96usize;
            let mut src = vec![0 as Pel; w_src * h_src];
            let mut rf = vec![0 as Pel; w_src * h_src];
            for i in 0..src.len() {
                src[i] = (next_rng(&mut rng) & mask) as Pel;
                rf[i] = (next_rng(&mut rng) & mask) as Pel;
            }
            for &(w, h) in &[(4usize, 8usize), (8, 8), (16, 16), (24, 12), (32, 16), (64, 32)] {
                let s0 = sse_u16_scalar(&src, w_src, &rf, w_src, w, h);
                let s1 = avx2_dispatch::sse_u16(&src, w_src, &rf, w_src, w, h);
                assert_eq!(s0, s1, "sse_u16 avx2 bd={bd} {w}x{h}");
                if caps.avxvnni {
                    let s2 = vnni_dispatch::sse_u16(&src, w_src, &rf, w_src, w, h);
                    assert_eq!(s0, s2, "sse_u16 vnni bd={bd} {w}x{h}");
                }
            }
            let f_h = [-1i32, 4, -10, 57, 19, -7, 3, -1];
            let f_v = [-1i32, 3, -7, 19, 57, -10, 4, -1];
            let base = 4 * w_src + 4;
            for &(w, h) in &[(8usize, 8usize), (16, 8), (24, 16), (32, 16)] {
                let mut d0 = vec![0 as Pel; w * h];
                let mut d1 = vec![0 as Pel; w * h];
                let mut d2 = vec![0 as Pel; w * h];
                mc_luma_h_scalar(&src, w_src, base, &mut d0, w, w, h, &f_h, max_pel);
                avx2_dispatch::mc_luma_h(&src, w_src, base, &mut d1, w, w, h, &f_h, max_pel);
                assert_eq!(d0, d1, "mc_luma_h avx2 bd={bd} {w}x{h}");
                if caps.avxvnni {
                    vnni_dispatch::mc_luma_h(&src, w_src, base, &mut d2, w, w, h, &f_h, max_pel);
                    assert_eq!(d0, d2, "mc_luma_h vnni bd={bd} {w}x{h}");
                }
                mc_luma_v_scalar(&src, w_src, base, &mut d0, w, w, h, &f_v, max_pel);
                avx2_dispatch::mc_luma_v(&src, w_src, base, &mut d1, w, w, h, &f_v, max_pel);
                assert_eq!(d0, d1, "mc_luma_v avx2 bd={bd} {w}x{h}");
                if caps.avxvnni {
                    vnni_dispatch::mc_luma_v(&src, w_src, base, &mut d2, w, w, h, &f_v, max_pel);
                    assert_eq!(d0, d2, "mc_luma_v vnni bd={bd} {w}x{h}");
                }
                let mut t0 = vec![0i32; (h + 7) * w];
                let mut t1 = vec![0i32; (h + 7) * w];
                let mut t2 = vec![0i32; (h + 7) * w];
                mc_luma_2d_scalar(&src, w_src, base - 3 * w_src, &mut d0, w, w, h, &f_h, &f_v, bd, &mut t0);
                avx2_dispatch::mc_luma_2d(&src, w_src, base - 3 * w_src, &mut d1, w, w, h, &f_h, &f_v, bd, &mut t1);
                assert_eq!(d0, d1, "mc_luma_2d avx2 bd={bd} {w}x{h}");
                if caps.avxvnni {
                    vnni_dispatch::mc_luma_2d(&src, w_src, base - 3 * w_src, &mut d2, w, w, h, &f_h, &f_v, bd, &mut t2);
                    assert_eq!(d0, d2, "mc_luma_2d vnni bd={bd} {w}x{h}");
                }
            }

            // 2. ESAO Luma & Chroma (<=16, 17..=32, >32 LUT paths)
            let w_y = 64usize;
            let h_y = 48usize;
            let margin = 8usize;
            let stride_y = w_y + 2 * margin;
            let mut snap_y = vec![0i32; w_y * h_y];
            let mut orig_y = vec![0i32; w_y * h_y];
            for i in 0..snap_y.len() {
                snap_y[i] = (next_rng(&mut rng) & mask) as i32;
                orig_y[i] = (next_rng(&mut rng) & mask) as i32;
            }
            let mut esao_c = [0i8; 272];
            for c in &mut esao_c {
                *c = ((next_rng(&mut rng) % 31) as i32 - 15) as i8;
            }
            for &(luma_type, param) in &[(1u8, 1usize), (1, 3), (0, 1), (0, 12)] {
                let mut d0 = vec![0 as Pel; stride_y * (h_y + 2 * margin)];
                let mut d1 = d0.clone();
                esao_luma_filter_unit_scalar(&snap_y, &mut d0, stride_y, margin, w_y, 1, w_y - 1, 1, h_y - 1, param, luma_type, &esao_c, bd);
                avx2_dispatch::esao_luma_filter_unit(&snap_y, &mut d1, stride_y, margin, w_y, 1, w_y - 1, 1, h_y - 1, param, luma_type, &esao_c, bd);
                assert_eq!(d0, d1, "esao_luma_filter bd={bd} type={luma_type} param={param}");

                let e0 = esao_luma_eval_lcu_sse_scalar(&orig_y, &snap_y, w_y, 1, w_y - 1, 1, h_y - 1, param, luma_type, &esao_c, bd);
                let e1 = avx2_dispatch::esao_luma_eval_lcu_sse(&orig_y, &snap_y, w_y, 1, w_y - 1, 1, h_y - 1, param, luma_type, &esao_c, bd);
                assert_eq!(e0, e1, "esao_luma_sse avx2 bd={bd} type={luma_type} param={param}");
                if caps.avxvnni {
                    let e2 = vnni_dispatch::esao_luma_eval_lcu_sse(&orig_y, &snap_y, w_y, 1, w_y - 1, 1, h_y - 1, param, luma_type, &esao_c, bd);
                    assert_eq!(e0, e2, "esao_luma_sse vnni bd={bd} type={luma_type} param={param}");
                }
            }

            let w_c = 32usize;
            let h_c = 24usize;
            let stride_c = w_c + 2 * margin;
            let mut rec_c = vec![0i32; w_c * h_c];
            let mut orig_c = vec![0i32; w_c * h_c];
            let mut buf_c0 = vec![0 as Pel; stride_c * (h_c + 2 * margin)];
            for y in 0..h_c {
                for x in 0..w_c {
                    let v = (next_rng(&mut rng) & mask) as i32;
                    rec_c[y * w_c + x] = v;
                    orig_c[y * w_c + x] = (next_rng(&mut rng) & mask) as i32;
                    buf_c0[(y + margin) * stride_c + margin + x] = v as Pel;
                }
            }
            for &tab_val in &[8usize, 24, 64] {
                let mut d0 = buf_c0.clone();
                let mut d1 = buf_c0.clone();
                esao_chroma_filter_unit_scalar(&mut d0, stride_c, margin, 0, w_c - 1, 0, h_c - 1, tab_val, &esao_c, bd);
                avx2_dispatch::esao_chroma_filter_unit(&mut d1, stride_c, margin, 0, w_c - 1, 0, h_c - 1, tab_val, &esao_c, bd);
                assert_eq!(d0, d1, "esao_chroma_filter bd={bd} tab={tab_val}");

                let e0 = esao_chroma_eval_lcu_sse_scalar(&orig_c, &rec_c, w_c, 0, w_c - 1, 0, h_c - 1, tab_val, &esao_c, bd);
                let e1 = avx2_dispatch::esao_chroma_eval_lcu_sse(&orig_c, &rec_c, w_c, 0, w_c - 1, 0, h_c - 1, tab_val, &esao_c, bd);
                assert_eq!(e0, e1, "esao_chroma_sse avx2 bd={bd} tab={tab_val}");
                if caps.avxvnni {
                    let e2 = vnni_dispatch::esao_chroma_eval_lcu_sse(&orig_c, &rec_c, w_c, 0, w_c - 1, 0, h_c - 1, tab_val, &esao_c, bd);
                    assert_eq!(e0, e2, "esao_chroma_sse vnni bd={bd} tab={tab_val}");
                }
            }

            // 3. CCSAO Mode 0 (Band) & Mode 1 (Edge), 16-entry & 32-entry LUTs
            let mut cc_off = [0i8; 32];
            for o in &mut cc_off {
                *o = ((next_rng(&mut rng) % 31) as i32 - 15) as i8;
            }
            for &(mode, p0, p1, p2, cn) in &[
                (0u8, 4usize, 8usize, 2usize, 16usize),
                (0, 0, 16, 2, 32),
                (1, 0, 0, 3, 16),
                (1, 2, 1, 5, 32),
                (1, 3, 3, 7, 32),
            ] {
                let mut d0 = buf_c0.clone();
                let mut d1 = buf_c0.clone();
                ccsao_filter_unit_scalar(&snap_y, w_y, &rec_c, w_c, &mut d0, stride_c, margin, 1, w_c - 1, 1, h_c - 1, false, h_c, mode, p0, p1, p2, cn, &cc_off, bd);
                avx2_dispatch::ccsao_filter_unit(&snap_y, w_y, &rec_c, w_c, &mut d1, stride_c, margin, 1, w_c - 1, 1, h_c - 1, false, h_c, mode, p0, p1, p2, cn, &cc_off, bd);
                assert_eq!(d0, d1, "ccsao_filter bd={bd} mode={mode} p0={p0} p1={p1}");

                let e0 = ccsao_eval_lcu_sse_scalar(&orig_c, &rec_c, &snap_y, w_y, &rec_c, w_c, 1, w_c - 1, 1, h_c - 1, false, h_c, mode, p0, p1, p2, cn, &cc_off, bd);
                let e1 = avx2_dispatch::ccsao_eval_lcu_sse(&orig_c, &rec_c, &snap_y, w_y, &rec_c, w_c, 1, w_c - 1, 1, h_c - 1, false, h_c, mode, p0, p1, p2, cn, &cc_off, bd);
                assert_eq!(e0, e1, "ccsao_sse avx2 bd={bd} mode={mode} p0={p0} p1={p1}");
                if caps.avxvnni {
                    let e2 = vnni_dispatch::ccsao_eval_lcu_sse(&orig_c, &rec_c, &snap_y, w_y, &rec_c, w_c, 1, w_c - 1, 1, h_c - 1, false, h_c, mode, p0, p1, p2, cn, &cc_off, bd);
                    assert_eq!(e0, e2, "ccsao_sse vnni bd={bd} mode={mode} p0={p0} p1={p1}");
                }
            }

            // 4. ALF (9-tap) & EALF (15-tap) filter + SSE + exact integer stats across shifts 5/6/7
            for &is_ealf in &[false, true] {
                for &shift in &[5u32, 6, 7] {
                    let mut coeffs = [0i16; 15];
                    let taps = if is_ealf { 14 } else { 8 };
                    for j in 0..taps {
                        coeffs[j] = ((next_rng(&mut rng) % 41) as i32 - 20) as i16;
                    }
                    coeffs[taps] = ((next_rng(&mut rng) % 31) as i32 - 15) as i16;
                    let unit = (0, w_y, 0, h_y);
                    let dom = unit;

                    let mut d0 = vec![0 as Pel; stride_y * (h_y + 2 * margin)];
                    let mut d1 = d0.clone();
                    let mut d2 = d0.clone();
                    alf_filter_unit_scalar(&snap_y, &mut d0, stride_y, margin, w_y, unit, dom, &coeffs, is_ealf, shift, max_pel);
                    avx2_dispatch::alf_filter_unit(&snap_y, &mut d1, stride_y, margin, w_y, unit, dom, &coeffs, is_ealf, shift, max_pel);
                    assert_eq!(d0, d1, "alf_filter avx2 bd={bd} ealf={is_ealf} sh={shift}");
                    if caps.avxvnni {
                        vnni_dispatch::alf_filter_unit(&snap_y, &mut d2, stride_y, margin, w_y, unit, dom, &coeffs, is_ealf, shift, max_pel);
                        assert_eq!(d0, d2, "alf_filter vnni bd={bd} ealf={is_ealf} sh={shift}");
                    }

                    let e0 = alf_eval_lcu_sse_scalar(&orig_y, &snap_y, w_y, w_y - 3, h_y - 2, unit, dom, &coeffs, is_ealf, shift, max_pel);
                    let e1 = avx2_dispatch::alf_eval_lcu_sse(&orig_y, &snap_y, w_y, w_y - 3, h_y - 2, unit, dom, &coeffs, is_ealf, shift, max_pel);
                    assert_eq!(e0, e1, "alf_sse avx2 bd={bd} ealf={is_ealf} sh={shift}");
                if caps.avxvnni {
                    let e2 = vnni_dispatch::alf_eval_lcu_sse(&orig_y, &snap_y, w_y, w_y - 3, h_y - 2, unit, dom, &coeffs, is_ealf, shift, max_pel);
                    assert_eq!(e0, e2, "alf_sse vnni bd={bd} ealf={is_ealf} sh={shift}");
                }
            }

            let unit = (0, w_y, 0, h_y);
            let (mut a0, mut b0, mut c0) = ([[0i64; 14]; 14], [0i64; 14], 0u64);
            let (mut a1, mut b1, mut c1) = ([[0i64; 14]; 14], [0i64; 14], 0u64);
            let (mut a2, mut b2, mut c2) = ([[0i64; 14]; 14], [0i64; 14], 0u64);
            alf_collect_lcu_stats_scalar(&orig_y, &snap_y, w_y, w_y - 3, h_y - 2, unit, unit, is_ealf, &mut a0, &mut b0, &mut c0);
            avx2_dispatch::alf_collect_lcu_stats(&orig_y, &snap_y, w_y, w_y - 3, h_y - 2, unit, unit, is_ealf, &mut a1, &mut b1, &mut c1);
            assert_eq!((a0, b0, c0), (a1, b1, c1), "alf_stats avx2 bd={bd} ealf={is_ealf}");
            if caps.avxvnni {
                vnni_dispatch::alf_collect_lcu_stats(&orig_y, &snap_y, w_y, w_y - 3, h_y - 2, unit, unit, is_ealf, &mut a2, &mut b2, &mut c2);
                assert_eq!((a0, b0, c0), (a2, b2, c2), "alf_stats vnni bd={bd} ealf={is_ealf}");
            }
        }
        }
    }

    #[test]
    fn test_stage_b_w2_three_tier_bit_exact_inter_kernels() {
        let caps = cpu_caps();
        assert!(caps.avx2, "expected AVX2 on test host");
        let mut rng = 0xB217_EA75u32;

        for &bd in &[8i32, 10i32] {
            let max_pel = (1i32 << bd) - 1;
            let mask = max_pel as u32;

            // 1. AWP blend plane across narrow (4) & wide (8, 16, 32, 64) + extreme [0, max_pel]
            for &(w, h) in &[(2usize, 4usize), (4, 8), (4, 16), (8, 8), (16, 4), (16, 16), (32, 8), (64, 4), (64, 64)] {
                let mut p0 = vec![0 as Pel; w * h];
                let mut p1 = vec![0 as Pel; w * h];
                let mut wt = vec![0u8; w * h];
                for i in 0..(w * h) {
                    p0[i] = if i == 0 { max_pel as Pel } else if i == 1 { 0 } else { (next_rng(&mut rng) & mask) as Pel };
                    p1[i] = if i == 0 { 0 } else if i == 1 { max_pel as Pel } else { (next_rng(&mut rng) & mask) as Pel };
                    wt[i] = (next_rng(&mut rng) % 9) as u8;
                }
                let mut d0 = vec![0 as Pel; w * h];
                let mut d1 = vec![0 as Pel; w * h];
                let mut d2 = vec![0 as Pel; w * h];
                awp_blend_plane_scalar(&p0, w, &p1, w, &mut d0, w, &wt, w, h);
                avx2_dispatch::awp_blend_plane(&p0, w, &p1, w, &mut d1, w, &wt, w, h);
                assert_eq!(d0, d1, "awp_blend_plane avx2 bd={bd} {w}x{h}");
                if caps.avxvnniint16 {
                    vnni_dispatch::awp_blend_plane(&p0, w, &p1, w, &mut d2, w, &wt, w, h);
                    assert_eq!(d0, d2, "awp_blend_plane vnni16 bd={bd} {w}x{h}");
                }
            }

            // 2. BGC (strided & fused) including odd widths & floor negative shift
            for &(w, h) in &[(2usize, 1usize), (4, 4), (8, 8), (16, 12), (32, 16)] {
                let mut p0 = vec![0 as Pel; w * h];
                let mut p1 = vec![0 as Pel; w * h];
                let mut c_init = vec![0 as Pel; w * h];
                for i in 0..(w * h) {
                    p0[i] = if i < 2 { max_pel as Pel } else { (next_rng(&mut rng) & mask) as Pel };
                    p1[i] = if i < 2 { 0 } else { (next_rng(&mut rng) & mask) as Pel };
                    c_init[i] = (next_rng(&mut rng) & mask) as Pel;
                }
                for bgc_idx in 0u8..=1u8 {
                    let (mut c0, mut c1) = (c_init.clone(), c_init.clone());
                    apply_bgc_block_strided_scalar(&p0, w, &p1, w, &mut c0, w, w, h, bgc_idx, bd);
                    avx2_dispatch::apply_bgc_block_strided(&p0, w, &p1, w, &mut c1, w, w, h, bgc_idx, bd);
                    assert_eq!(c0, c1, "bgc_strided bd={bd} {w}x{h} idx={bgc_idx}");

                    let (mut f0, mut f1) = (p0.clone(), p0.clone());
                    bi_pred_avg_bgc_scalar(&mut f0, w, &p1, w, w, h, bgc_idx, bd);
                    avx2_dispatch::bi_pred_avg_bgc(&mut f1, w, &p1, w, w, h, bgc_idx, bd);
                    assert_eq!(f0, f1, "bi_pred_avg_bgc bd={bd} {w}x{h} idx={bgc_idx}");
                }
            }

            // 3. OBMC top & left (unsigned u16 overflow check at max_pel=1023, wt=64!)
            let wts_64: Vec<i32> = (0..64).map(|i| 40 + ((i * 25) % 25)).collect();
            for &(w, h) in &[(2usize, 16usize), (4, 16), (4, 64), (8, 8), (16, 4), (32, 4), (64, 2)] {
                let mut d_init = vec![0 as Pel; w * h];
                let mut ob = vec![0 as Pel; w * h];
                for i in 0..(w * h) {
                    d_init[i] = if i % 7 == 0 { max_pel as Pel } else { (next_rng(&mut rng) & mask) as Pel };
                    ob[i] = if i % 5 == 0 { max_pel as Pel } else { (next_rng(&mut rng) & mask) as Pel };
                }
                if h <= 64 {
                    let (mut d0, mut d1, mut d2) = (d_init.clone(), d_init.clone(), d_init.clone());
                    obmc_blend_top_scalar(&mut d0, w, &ob, w, &wts_64[..h], w, h, max_pel);
                    avx2_dispatch::obmc_blend_top(&mut d1, w, &ob, w, &wts_64[..h], w, h, max_pel);
                    assert_eq!(d0, d1, "obmc_top avx2 bd={bd} {w}x{h}");
                    if caps.avxvnniint16 {
                        vnni_dispatch::obmc_blend_top(&mut d2, w, &ob, w, &wts_64[..h], w, h, max_pel);
                        assert_eq!(d0, d2, "obmc_top vnni16 bd={bd} {w}x{h}");
                    }
                }
                if w <= 64 {
                    let (mut d0, mut d1, mut d2) = (d_init.clone(), d_init.clone(), d_init.clone());
                    obmc_blend_left_scalar(&mut d0, w, &ob, w, &wts_64[..w], w, h, max_pel);
                    avx2_dispatch::obmc_blend_left(&mut d1, w, &ob, w, &wts_64[..w], w, h, max_pel);
                    assert_eq!(d0, d1, "obmc_left avx2 bd={bd} {w}x{h}");
                    if caps.avxvnniint16 {
                        vnni_dispatch::obmc_blend_left(&mut d2, w, &ob, w, &wts_64[..w], w, h, max_pel);
                        assert_eq!(d0, d2, "obmc_left vnni16 bd={bd} {w}x{h}");
                    }
                }
            }

            // 4. BIO grad 2D + apply_bio_block (Scalar == AVX2 == AVX2+VNNI, incl. large-grad fallback!)
            let sw = 48usize;
            let sh = 48usize;
            let mut src = vec![0 as Pel; sw * sh];
            for v in &mut src {
                *v = (next_rng(&mut rng) & mask) as Pel;
            }
            for &(w, h) in &[(4usize, 4usize), (8, 8), (16, 16), (24, 12)] {
                let src_tl = 4 * sw + 4;
                for xf in 0..4usize {
                    for yf in 0..4usize {
                        let (mut gx0, mut gy0) = (vec![0i32; w * h], vec![0i32; w * h]);
                        let (mut gx1, mut gy1) = (vec![0i32; w * h], vec![0i32; w * h]);
                        let (mut gx2, mut gy2) = (vec![0i32; w * h], vec![0i32; w * h]);
                        let (mut t0, mut t1, mut t2) = (vec![0i32; (h + 7) * w], vec![0i32; (h + 7) * w], vec![0i32; (h + 7) * w]);
                        bio_grad_2d_scalar(&src, sw, src_tl, w, h, xf, yf, &mut gx0, &mut gy0, w, &mut t0);
                        avx2_dispatch::bio_grad_2d(&src, sw, src_tl, w, h, xf, yf, &mut gx1, &mut gy1, w, &mut t1);
                        assert_eq!((&gx0, &gy0), (&gx1, &gy1), "bio_grad avx2 bd={bd} {w}x{h} {xf},{yf}");
                        if caps.avxvnni {
                            vnni_dispatch::bio_grad_2d(&src, sw, src_tl, w, h, xf, yf, &mut gx2, &mut gy2, w, &mut t2);
                            assert_eq!((&gx0, &gy0), (&gx2, &gy2), "bio_grad vnni bd={bd} {w}x{h} {xf},{yf}");
                        }
                    }
                }
                let mut p0 = vec![0 as Pel; w * h];
                let mut p1 = vec![0 as Pel; w * h];
                let (mut gx0, mut gy0, mut gx1, mut gy1) = (vec![0i32; w * h], vec![0i32; w * h], vec![0i32; w * h], vec![0i32; w * h]);
                for i in 0..(w * h) {
                    p0[i] = (next_rng(&mut rng) & mask) as Pel;
                    p1[i] = (next_rng(&mut rng) & mask) as Pel;
                    gx0[i] = (next_rng(&mut rng) % 401) as i32 - 200;
                    gy0[i] = (next_rng(&mut rng) % 401) as i32 - 200;
                    gx1[i] = (next_rng(&mut rng) % 401) as i32 - 200;
                    gy1[i] = (next_rng(&mut rng) % 401) as i32 - 200;
                }
                // Inject one extreme gradient > 8191 to exercise safe fallback path
                if w == 8 && h == 8 {
                    gx0[0] = 10000;
                }
                let (mut d0, mut d1, mut d2) = (vec![0 as Pel; w * h], vec![0 as Pel; w * h], vec![0 as Pel; w * h]);
                apply_bio_block_scalar(&p0, w, &p1, w, &gx0, &gy0, &gx1, &gy1, w, &mut d0, w, w, h, bd);
                avx2_dispatch::apply_bio_block(&p0, w, &p1, w, &gx0, &gy0, &gx1, &gy1, w, &mut d1, w, w, h, bd);
                assert_eq!(d0, d1, "apply_bio avx2 bd={bd} {w}x{h}");
                if caps.avxvnni {
                    vnni_dispatch::apply_bio_block(&p0, w, &p1, w, &gx0, &gy0, &gx1, &gy1, w, &mut d2, w, w, h, bd);
                    assert_eq!(d0, d2, "apply_bio vnni bd={bd} {w}x{h}");
                }
            }

            // 5. DMVR 21-point SAD across {4, 8, 16} x {4, 8, 16}
            for &sub_w in &[4usize, 8, 16] {
                for &sub_h in &[4usize, 8, 16] {
                    let sw = sub_w + 12;
                    let sh = sub_h + 12;
                    let mut w0 = vec![0 as Pel; sw * sh];
                    let mut w1 = vec![0 as Pel; sw * sh];
                    for i in 0..(sw * sh) {
                        w0[i] = if i % 11 == 0 { max_pel as Pel } else { (next_rng(&mut rng) & mask) as Pel };
                        w1[i] = if i % 13 == 0 { 0 } else { (next_rng(&mut rng) & mask) as Pel };
                    }
                    let s0 = dmvr_sad_21_scalar(&w0, &w1, sw, sub_w, sub_h);
                    let s1 = avx2_dispatch::dmvr_sad_21(&w0, &w1, sw, sub_w, sub_h);
                    assert_eq!(s0, s1, "dmvr_sad_21 bd={bd} {sub_w}x{sub_h}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_stage_b_plus_three_tier_bit_exact_kernels() {
        let caps = cpu_caps();
        assert!(caps.avx2, "expected AVX2 on test host");
        let mut rng = 0x57A6_EB01u32;

        // 1. pack_u16_to_u8 (incl. values > 255 & tail lengths)
        for &len in &[0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 129, 1024] {
            let src: Vec<u16> = (0..len).map(|i| (next_rng(&mut rng) ^ (i as u32 * 257)) as u16).collect();
            let mut d0 = vec![0xAAu8; len];
            let mut d1 = vec![0x55u8; len];
            pack_u16_to_u8_scalar(&src, &mut d0);
            avx2_dispatch::pack_u16_to_u8(&src, &mut d1);
            assert_eq!(d0, d1, "pack_u16_to_u8 len={len}");
        }

        for &bd in &[8i32, 10] {
            let max_pel = (1i32 << bd) - 1;
            let mask = max_pel as u32;

            // 2. intra_bilinear across all square & legal rectangular sizes (ratio <= 4)
            let dims = [4usize, 8, 16, 32, 64, 128];
            for &w in &dims {
                for &h in &dims {
                    let ratio = w.max(h) / w.min(h);
                    if ratio > 4 {
                        continue;
                    }
                    let mut ref_s = IntraRef::default();
                    ref_s.w = w;
                    ref_s.h = h;
                    ref_s.bit_depth = bd;
                    for v in &mut ref_s.r_buf {
                        *v = (next_rng(&mut rng) & mask) as Pel;
                    }
                    for v in &mut ref_s.c_buf {
                        *v = (next_rng(&mut rng) & mask) as Pel;
                    }
                    let neg = crate::intra_pred::INTRA_REF_NEG;
                    let ia = ref_s.r_buf[neg + w] as i32;
                    let ib = ref_s.c_buf[neg + h] as i32;
                    let ic = if w == h {
                        (ia + ib + 1) >> 1
                    } else {
                        let log2_w = crate::types::avs3_log2(w);
                        let log2_h = crate::types::avs3_log2(h);
                        let ratio_idx = crate::types::avs3_log2(ratio) - 1;
                        let wt = [21i32, 13, 7][ratio_idx];
                        let ishift = crate::types::avs3_log2(w.min(h));
                        (((ia << log2_w) + (ib << log2_h)) * wt + (1 << (ishift + 5))) >> (ishift + 6)
                    };
                    let stride = w + 7;
                    let mut p0 = vec![0 as Pel; h * stride];
                    let mut p1 = vec![0 as Pel; h * stride];
                    crate::intra_pred::pred_bilinear_scalar(&ref_s, ia, ib, ic, &mut p0, stride);
                    avx2_dispatch::intra_bilinear(&ref_s, ia, ib, ic, &mut p1, stride);
                    assert_eq!(p0, p1, "intra_bilinear bd={bd} {w}x{h}");
                }
            }

            // 3. awp_blended_sad (Scalar == AVX2 == VNNI-INT16)
            for &(w, h) in &[(4usize, 4usize), (8, 8), (12, 6), (16, 16), (32, 16), (64, 64)] {
                let orig_stride = w + 5;
                let mut orig = vec![0 as Pel; h * orig_stride];
                let mut p0 = vec![0 as Pel; w * h];
                let mut p1 = vec![0 as Pel; w * h];
                let mut wt = vec![0u8; w * h];
                for i in 0..orig.len() {
                    orig[i] = (next_rng(&mut rng) & mask) as Pel;
                }
                for i in 0..(w * h) {
                    p0[i] = if i % 17 == 0 { max_pel as Pel } else { (next_rng(&mut rng) & mask) as Pel };
                    p1[i] = if i % 19 == 0 { 0 } else { (next_rng(&mut rng) & mask) as Pel };
                    wt[i] = (next_rng(&mut rng) % 9) as u8;
                }
                let s0 = awp_blended_sad_scalar(&orig, orig_stride, &p0, &p1, &wt, w, h);
                let s1 = avx2_dispatch::awp_blended_sad(&orig, orig_stride, &p0, &p1, &wt, w, h);
                assert_eq!(s0, s1, "awp_blended_sad avx2 bd={bd} {w}x{h}");
                if caps.avxvnniint16 {
                    let s2 = vnni_dispatch::awp_blended_sad(&orig, orig_stride, &p0, &p1, &wt, w, h);
                    assert_eq!(s0, s2, "awp_blended_sad vnni16 bd={bd} {w}x{h}");
                }
            }

            // 4. mc_luma_{h,v,2d} across ALL 15 non-zero 1/16-pel affine phases & w=4/8/12/16
            let sw = 40usize;
            let sh = 40usize;
            let mut src = vec![0 as Pel; sw * sh];
            for i in 0..src.len() {
                src[i] = if i % 13 == 0 { max_pel as Pel } else if i % 11 == 0 { 0 } else { (next_rng(&mut rng) & mask) as Pel };
            }
            let base = 8 * sw + 8;
            let tl = 5 * sw + 8;
            for &(w, h) in &[(4usize, 4usize), (4, 8), (8, 4), (8, 8), (12, 4), (16, 8), (16, 16)] {
                let ds = w + 3;
                for phase in 1..16usize {
                    let f = crate::tables::AVS3_LUMA_FILTER_16[phase];
                    let (mut d0, mut d1, mut d2) = (vec![0 as Pel; h * ds], vec![0 as Pel; h * ds], vec![0 as Pel; h * ds]);
                    mc_luma_h_scalar(&src, sw, base, &mut d0, ds, w, h, &f, max_pel);
                    avx2_dispatch::mc_luma_h(&src, sw, base, &mut d1, ds, w, h, &f, max_pel);
                    assert_eq!(d0, d1, "mc_luma_h16 avx2 bd={bd} {w}x{h} p={phase}");
                    if caps.avxvnni {
                        vnni_dispatch::mc_luma_h(&src, sw, base, &mut d2, ds, w, h, &f, max_pel);
                        assert_eq!(d0, d2, "mc_luma_h16 vnni bd={bd} {w}x{h} p={phase}");
                    }
                    mc_luma_v_scalar(&src, sw, base, &mut d0, ds, w, h, &f, max_pel);
                    avx2_dispatch::mc_luma_v(&src, sw, base, &mut d1, ds, w, h, &f, max_pel);
                    assert_eq!(d0, d1, "mc_luma_v16 avx2 bd={bd} {w}x{h} p={phase}");
                    if caps.avxvnni {
                        vnni_dispatch::mc_luma_v(&src, sw, base, &mut d2, ds, w, h, &f, max_pel);
                        assert_eq!(d0, d2, "mc_luma_v16 vnni bd={bd} {w}x{h} p={phase}");
                    }
                    let fv = crate::tables::AVS3_LUMA_FILTER_16[(phase * 7) % 15 + 1];
                    let (mut t0, mut t1, mut t2) = (vec![0i32; (h + 7) * w], vec![0i32; (h + 7) * w], vec![0i32; (h + 7) * w]);
                    mc_luma_2d_scalar(&src, sw, tl, &mut d0, ds, w, h, &f, &fv, bd, &mut t0);
                    avx2_dispatch::mc_luma_2d(&src, sw, tl, &mut d1, ds, w, h, &f, &fv, bd, &mut t1);
                    assert_eq!(d0, d1, "mc_luma_2d16 avx2 bd={bd} {w}x{h} p={phase}");
                    if caps.avxvnni {
                        vnni_dispatch::mc_luma_2d(&src, sw, tl, &mut d2, ds, w, h, &f, &fv, bd, &mut t2);
                        assert_eq!(d0, d2, "mc_luma_2d16 vnni bd={bd} {w}x{h} p={phase}");
                    }
                }
            }

            // 5. mc_chroma_{h,v,2d} across ALL 31 non-zero 1/32-pel affine phases & 2x2/4x4/8x4
            for &(cw, ch) in &[(2usize, 2usize), (4, 4), (8, 4)] {
                let ds = cw + 3;
                let ctl = 7 * sw + 8;
                for phase in 1..32usize {
                    let f = crate::tables::AVS3_CHROMA_FILTER_32[phase];
                    let (mut d0, mut d1) = (vec![0 as Pel; ch * ds], vec![0 as Pel; ch * ds]);
                    mc_chroma_h_scalar(&src, sw, base, &mut d0, ds, cw, ch, &f, max_pel);
                    avx2_dispatch::mc_chroma_h(&src, sw, base, &mut d1, ds, cw, ch, &f, max_pel);
                    assert_eq!(d0, d1, "mc_chroma_h32 bd={bd} {cw}x{ch} p={phase}");
                    mc_chroma_v_scalar(&src, sw, base, &mut d0, ds, cw, ch, &f, max_pel);
                    avx2_dispatch::mc_chroma_v(&src, sw, base, &mut d1, ds, cw, ch, &f, max_pel);
                    assert_eq!(d0, d1, "mc_chroma_v32 bd={bd} {cw}x{ch} p={phase}");
                    let fv = crate::tables::AVS3_CHROMA_FILTER_32[(phase * 11) % 31 + 1];
                    let (mut t0, mut t1) = (vec![0i32; (ch + 3) * cw], vec![0i32; (ch + 3) * cw]);
                    mc_chroma_2d_scalar(&src, sw, ctl, &mut d0, ds, cw, ch, &f, &fv, bd, &mut t0);
                    avx2_dispatch::mc_chroma_2d(&src, sw, ctl, &mut d1, ds, cw, ch, &f, &fv, bd, &mut t1);
                    assert_eq!(d0, d1, "mc_chroma_2d32 bd={bd} {cw}x{ch} p={phase}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_stage_c_three_tier_global_asm_transforms() {
        let caps = cpu_caps();
        assert!(caps.avx2, "expected AVX2 on test host");
        let mut rng = 0xC0DE_57ACu32;
        let sizes = [4usize, 8, 16, 32, 64];
        let valid_tr = |tr: TrType, n: usize| match tr {
            TrType::Dct2 => true,
            TrType::Dst7 => n <= 32,
            TrType::Dct8 => n <= 16,
        };
        let all_trs = [TrType::Dct2, TrType::Dst7, TrType::Dct8];

        for &bd in &[8i32, 10] {
            let max_pel = (1i32 << bd) - 1;
            for &w in &sizes {
                for &h in &sizes {
                    for &tr_h in &all_trs {
                        if !valid_tr(tr_h, w) {
                            continue;
                        }
                        for &tr_v in &all_trs {
                            if !valid_tr(tr_v, h) {
                                continue;
                            }
                            let stride = w + 11; // unaligned stride > w
                            let mut patterns: Vec<Vec<Res>> = Vec::with_capacity(5);
                            // 1. Random residual
                            let mut r_rand = vec![0 as Res; h * stride];
                            for y in 0..h {
                                for x in 0..w {
                                    let v = ((next_rng(&mut rng) % ((max_pel * 2 + 1) as u32)) as i32) - max_pel;
                                    r_rand[y * stride + x] = v as Res;
                                }
                            }
                            patterns.push(r_rand);
                            // 2. All zero
                            patterns.push(vec![0 as Res; h * stride]);
                            // 3. All +max_pel
                            patterns.push(vec![max_pel as Res; h * stride]);
                            // 4. All -max_pel
                            patterns.push(vec![(-max_pel) as Res; h * stride]);
                            // 5. Checkerboard ±max_pel
                            let mut r_chk = vec![0 as Res; h * stride];
                            for y in 0..h {
                                for x in 0..w {
                                    r_chk[y * stride + x] = if (x ^ y) & 1 == 0 { max_pel as Res } else { (-max_pel) as Res };
                                }
                            }
                            patterns.push(r_chk);

                            for (pi, pat) in patterns.iter().enumerate() {
                                let (mut f0, mut f1, mut f2) = (vec![0x1234i32; w * h], vec![0x5678i32; w * h], vec![0x9ABCi32; w * h]);
                                crate::transform::fwd_trans_2d_scalar(pat, stride, &mut f0, w, h, tr_h, tr_v);
                                unsafe {
                                    stage_c_tr::fwd_trans_2d_asm_avx2(pat, stride, &mut f1, w, h, tr_h, tr_v);
                                }
                                assert_eq!(f0, f1, "fwd avx2 bd={bd} {w}x{h} {tr_h:?}/{tr_v:?} pat={pi}");
                                if caps.avxvnni {
                                    unsafe {
                                        stage_c_tr::fwd_trans_2d_asm_vnni(pat, stride, &mut f2, w, h, tr_h, tr_v);
                                    }
                                    assert_eq!(f0, f2, "fwd vnni bd={bd} {w}x{h} {tr_h:?}/{tr_v:?} pat={pi}");
                                }
                            }

                            // Inverse transform tests: random + extreme ±32767 / -32768 + zero
                            let mut c_rand = vec![0i16; w * h];
                            let mut c_ext = vec![0i16; w * h];
                            for y in 0..h.min(32) {
                                for x in 0..w.min(32) {
                                    c_rand[y * w + x] = ((next_rng(&mut rng) % 4001) as i32 - 2000) as i16;
                                    c_ext[y * w + x] = match (x + y * 3) % 3 {
                                        0 => i16::MAX,
                                        1 => i16::MIN,
                                        _ => 0,
                                    };
                                }
                            }
                            let c_zero = vec![0i16; w * h];
                            for (ci, cbuf) in [c_rand, c_ext, c_zero].iter().enumerate() {
                                let (mut d0, mut d1, mut d2) = (vec![0x77 as Res; h * stride], vec![0x77 as Res; h * stride], vec![0x77 as Res; h * stride]);
                                crate::transform::inv_trans_2d_scalar(cbuf, &mut d0, stride, w, h, bd, tr_h, tr_v);
                                unsafe {
                                    stage_c_tr::inv_trans_2d_asm_avx2(cbuf, &mut d1, stride, w, h, bd, tr_h, tr_v);
                                }
                                assert_eq!(d0, d1, "inv avx2 bd={bd} {w}x{h} {tr_h:?}/{tr_v:?} c={ci}");
                                if caps.avxvnni {
                                    unsafe {
                                        stage_c_tr::inv_trans_2d_asm_vnni(cbuf, &mut d2, stride, w, h, bd, tr_h, tr_v);
                                    }
                                    assert_eq!(d0, d2, "inv vnni bd={bd} {w}x{h} {tr_h:?}/{tr_v:?} c={ci}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_512_me_simd_kernels_exact() {
        let caps = detect_cpu_caps();
        if !caps.avx2 {
            return;
        }
        let mut rng = 0x5120_BEEFu64;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };

        let widths = [4usize, 8, 12, 16, 24, 32, 48, 64, 128];
        let heights = [4usize, 8, 16, 32];

        for &w in &widths {
            for &h in &heights {
                let s_src = w + 7; // unaligned stride
                let s_r0 = w + 11;
                let s_r1 = w + 5;
                let s_dst = w + 9;

                /* 8-bit random + extreme (0, 255) */
                let mut src8 = vec![0u8; h * s_src];
                let mut refs8: [Vec<u8>; 4] = [
                    vec![0u8; h * s_r0],
                    vec![0u8; h * s_r0],
                    vec![0u8; h * s_r0],
                    vec![0u8; h * s_r0],
                ];
                let mut p1_8 = vec![0u8; h * s_r1];
                for y in 0..h {
                    for x in 0..w {
                        src8[y * s_src + x] = match (x + y) % 7 {
                            0 => 0,
                            1 => 255,
                            _ => (next_u32(&mut rng) & 0xFF) as u8,
                        };
                        for k in 0..4 {
                            refs8[k][y * s_r0 + x] = match (x + y + k) % 7 {
                                0 => 255,
                                1 => 0,
                                _ => (next_u32(&mut rng) & 0xFF) as u8,
                            };
                        }
                        p1_8[y * s_r1 + x] = (next_u32(&mut rng) & 0xFF) as u8;
                    }
                }
                let ref_slices8 = [
                    refs8[0].as_slice(),
                    refs8[1].as_slice(),
                    refs8[2].as_slice(),
                    refs8[3].as_slice(),
                ];
                let sx4_8_sc = sad_x4_u8_scalar(&src8, s_src, ref_slices8, s_r0, w, h);
                let sx4_8_av = avx2_dispatch::sad_x4_u8(&src8, s_src, ref_slices8, s_r0, w, h);
                assert_eq!(sx4_8_sc, sx4_8_av, "sad_x4_u8 mismatch {w}x{h}");

                let bi8_sc = bi_pred_sad_u8_scalar(&src8, s_src, &refs8[0], s_r0, &p1_8, s_r1, w, h);
                let bi8_av = avx2_dispatch::bi_pred_sad_u8(&src8, s_src, &refs8[0], s_r0, &p1_8, s_r1, w, h);
                assert_eq!(bi8_sc, bi8_av, "bi_pred_sad_u8 mismatch {w}x{h}");

                /* 8-bit & 10-bit u16 (0..=255 and 0..=1023 extremes) */
                for &max_pel in &[255u16, 1023u16] {
                    let mut src16 = vec![0 as Pel; h * s_src];
                    let mut refs16: [Vec<Pel>; 4] = [
                        vec![0 as Pel; h * s_r0],
                        vec![0 as Pel; h * s_r0],
                        vec![0 as Pel; h * s_r0],
                        vec![0 as Pel; h * s_r0],
                    ];
                    let mut p1_16 = vec![0 as Pel; h * s_r1];
                    for y in 0..h {
                        for x in 0..w {
                            src16[y * s_src + x] = match (x + y) % 7 {
                                0 => 0,
                                1 => max_pel,
                                _ => (next_u32(&mut rng) as u16) & max_pel,
                            };
                            for k in 0..4 {
                                refs16[k][y * s_r0 + x] = match (x + y + k) % 7 {
                                    0 => max_pel,
                                    1 => 0,
                                    _ => (next_u32(&mut rng) as u16) & max_pel,
                                };
                            }
                            p1_16[y * s_r1 + x] = (next_u32(&mut rng) as u16) & max_pel;
                        }
                    }
                    let ref_slices16 = [
                        refs16[0].as_slice(),
                        refs16[1].as_slice(),
                        refs16[2].as_slice(),
                        refs16[3].as_slice(),
                    ];
                    let sx4_16_sc = sad_x4_u16_scalar(&src16, s_src, ref_slices16, s_r0, w, h);
                    let sx4_16_av = avx2_dispatch::sad_x4_u16(&src16, s_src, ref_slices16, s_r0, w, h);
                    assert_eq!(sx4_16_sc, sx4_16_av, "sad_x4_u16 mismatch max={max_pel} {w}x{h}");

                    let bi16_sc = bi_pred_sad_u16_scalar(&src16, s_src, &refs16[0], s_r0, &p1_16, s_r1, w, h);
                    let bi16_av = avx2_dispatch::bi_pred_sad_u16(&src16, s_src, &refs16[0], s_r0, &p1_16, s_r1, w, h);
                    assert_eq!(bi16_sc, bi16_av, "bi_pred_sad_u16 mismatch max={max_pel} {w}x{h}");

                    let mut dst_sc = vec![0x5555 as Pel; h * s_dst];
                    let mut dst_av = vec![0x5555 as Pel; h * s_dst];
                    avg_pel_u16_scalar(&mut dst_sc, s_dst, &refs16[0], s_r0, &p1_16, s_r1, w, h);
                    avx2_dispatch::avg_pel_u16(&mut dst_av, s_dst, &refs16[0], s_r0, &p1_16, s_r1, w, h);
                    assert_eq!(dst_sc, dst_av, "avg_pel_u16 mismatch max={max_pel} {w}x{h}");

                    let mut ip_sc = refs16[0].clone();
                    let mut ip_av = refs16[0].clone();
                    bi_pred_avg_scalar(&mut ip_sc, s_r0, &p1_16, s_r1, w, h);
                    avx2_dispatch::bi_pred_avg(&mut ip_av, s_r0, &p1_16, s_r1, w, h);
                    assert_eq!(ip_sc, ip_av, "bi_pred_avg mismatch max={max_pel} {w}x{h}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_513_satd_quant_rdoq_simd_exact() {
        let caps = detect_cpu_caps();
        if !caps.avx2 {
            return;
        }
        let mut rng = 0x5130_CAFEu64;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };

        /* 1. satd_u16: 4x4 quad AVX2 + pair + single SSE4.1 across w in {4,8,12,16,24,32,48,64} */
        let widths = [4usize, 8, 12, 16, 24, 32, 48, 64];
        let heights = [4usize, 8, 16, 32];
        for &w in &widths {
            for &h in &heights {
                let s0 = w + 5;
                let s1 = w + 9;
                for &max_pel in &[255u16, 1023u16] {
                    let mut a = vec![0 as Pel; h * s0];
                    let mut b = vec![0 as Pel; h * s1];
                    /* Pattern 0: random + extremes; Pattern 1: worst-case 0 vs max_pel checkerboard */
                    for pat in 0..2 {
                        for y in 0..h {
                            for x in 0..w {
                                if pat == 0 {
                                    a[y * s0 + x] = (next_u32(&mut rng) as u16) & max_pel;
                                    b[y * s1 + x] = (next_u32(&mut rng) as u16) & max_pel;
                                } else {
                                    let c = ((x + y) & 1) == 0;
                                    a[y * s0 + x] = if c { max_pel } else { 0 };
                                    b[y * s1 + x] = if c { 0 } else { max_pel };
                                }
                            }
                        }
                        let sc = satd_u16_scalar(&a, s0, &b, s1, w, h);
                        let av = avx2_dispatch::satd_u16(&a, s0, &b, s1, w, h);
                        assert_eq!(sc, av, "satd_u16 mismatch max={max_pel} {w}x{h} pat={pat}");
                    }
                }
            }
        }

        /* 2. quant_block & dequant_block 4-wide single YMM + 8-wide AVX2 across TU sizes */
        let tu_dims = [4usize, 8, 16, 32, 64];
        for &w in &tu_dims {
            for &h in &tu_dims {
                let w_lim = w.min(32);
                let h_lim = h.min(32);
                let n = w * h;
                let mut fwd = vec![0i32; n];
                let mut qc_in = vec![0i16; n];
                for y in 0..h_lim {
                    for x in 0..w_lim {
                        let v = (next_u32(&mut rng) as i32) % 250_000;
                        fwd[y * w + x] = if (x + y) % 5 == 0 { 0 } else { v };
                        qc_in[y * w + x] = match (x + y) % 9 {
                            0 => 0,
                            1 => i16::MAX,
                            2 => i16::MIN,
                            _ => ((next_u32(&mut rng) % 4001) as i32 - 2000) as i16,
                        };
                    }
                }
                for &(q_scale, q_shift, dz) in &[(32768u64, 20u32, 349525u64), (19484, 25, 5570560)] {
                    let mut q_sc = vec![0i16; n];
                    let mut q_av = vec![0i16; n];
                    let n_sc = quant_block_scalar(&fwd, &mut q_sc, w, w_lim, h_lim, q_scale, q_shift, dz);
                    let n_av = avx2_dispatch::quant_block(&fwd, &mut q_av, w, w_lim, h_lim, q_scale, q_shift, dz);
                    assert_eq!((n_sc, q_sc), (n_av, q_av), "quant_block mismatch {w}x{h}");
                }
                for &is_odd in &[false, true] {
                    for &(dq, sh) in &[(32768i64, 12i32), (65535, 7), (59933, 5)] {
                        let add = 1i64 << (sh - 1);
                        let mut c_sc = vec![0i16; n];
                        let mut c_av = vec![0i16; n];
                        dequant_block_scalar(&qc_in, &mut c_sc, w, w_lim, h_lim, dq, add, sh, is_odd);
                        avx2_dispatch::dequant_block(&qc_in, &mut c_av, w, w_lim, h_lim, dq, add, sh, is_odd);
                        assert_eq!(c_sc, c_av, "dequant_block mismatch {w}x{h} odd={is_odd}");
                    }
                }
            }
        }

        /* 3. rdoq_find_cand_sr_xy: all shapes, empty, sparse, dense, i32::MIN/MAX, thresh=0 & >0 */
        for &w in &widths {
            for &h in &heights {
                let w_lim = w.min(32);
                let h_lim = h.min(32);
                let n = w * h;
                let mut buf = vec![0i32; n];
                /* Empty block */
                assert_eq!(
                    rdoq_find_cand_sr_xy_scalar(&buf, w, w_lim, h_lim, 0),
                    avx2_dispatch::rdoq_find_cand_sr_xy(&buf, w, w_lim, h_lim, 0)
                );
                /* Exact i32::MIN and i32::MAX extremes at corners */
                buf[(h_lim - 1) * w + (w_lim - 1)] = i32::MIN;
                assert_eq!(
                    avx2_dispatch::rdoq_find_cand_sr_xy(&buf, w, w_lim, h_lim, i32::MAX),
                    Some((w_lim - 1, h_lim - 1)),
                    "i32::MIN failed at ({w_lim},{h_lim})"
                );
                assert_eq!(
                    rdoq_find_cand_sr_xy_scalar(&buf, w, w_lim, h_lim, i32::MAX),
                    avx2_dispatch::rdoq_find_cand_sr_xy(&buf, w, w_lim, h_lim, i32::MAX)
                );
                /* Random sparse/dense across thresholds */
                for &thresh in &[0i32, 1, 50, 500, 10_000, i32::MAX] {
                    buf.fill(0);
                    for y in 0..h_lim {
                        for x in 0..w_lim {
                            let r = next_u32(&mut rng);
                            buf[y * w + x] = if r & 7 == 0 {
                                match r % 5 {
                                    0 => i32::MIN,
                                    1 => i32::MAX,
                                    2 => thresh,
                                    3 => -thresh,
                                    _ => (r as i32) % 2000,
                                }
                            } else {
                                0
                            };
                        }
                    }
                    let sc = rdoq_find_cand_sr_xy_scalar(&buf, w, w_lim, h_lim, thresh);
                    let av = avx2_dispatch::rdoq_find_cand_sr_xy(&buf, w, w_lim, h_lim, thresh);
                    assert_eq!(sc, av, "rdoq_find_cand_sr_xy mismatch {w}x{h} thresh={thresh}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_ac_energy_simd_exact() {
        let caps = detect_cpu_caps();
        if !caps.avx2 {
            return;
        }
        let mut rng = 0x5220_AC44u64;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };

        let dims = [4usize, 8, 12, 16, 20, 24, 32, 48, 64, 128];
        for &w in &dims {
            for &h in &[4usize, 8, 12, 16, 20, 24, 32] {
                let stride = w + 7; // unaligned stride
                let w4 = w >> 2;
                let h4 = h >> 2;
                for &max_pel in &[255u16, 1023u16] {
                    /* Patterns: 0=all-0, 1=all-max_pel, 2=flat-mid, 3=checkerboard, 4=gradient, 5=random */
                    let mut buf = vec![0 as Pel; h * stride];
                    for pat in 0..6 {
                        for y in 0..h {
                            for x in 0..w {
                                buf[y * stride + x] = match pat {
                                    0 => 0,
                                    1 => max_pel,
                                    2 => max_pel / 3,
                                    3 => if ((x + y) & 1) == 0 { max_pel } else { 0 },
                                    4 => ((x * 13 + y * 29) as u16) & max_pel,
                                    _ => (next_u32(&mut rng) as u16) & max_pel,
                                };
                            }
                        }
                        let e_sc = ac_energy_u16_scalar(&buf, stride, w, h);
                        let e_av = avx2_dispatch::ac_energy_u16(&buf, stride, w, h);
                        assert_eq!(e_sc, e_av, "ac_energy_u16 mismatch {w}x{h} max={max_pel} pat={pat}");
                        if pat <= 2 {
                            assert_eq!(e_av, 0, "flat block must have 0 AC energy");
                        }

                        let mut map_sc = vec![0xDEAD_BEEFu32; w4 * h4];
                        let mut map_av = vec![0xDEAD_BEEFu32; w4 * h4];
                        ac_energy_4x4_map_scalar(&buf, stride, w4, h4, &mut map_sc);
                        avx2_dispatch::ac_energy_4x4_map(&buf, stride, w4, h4, &mut map_av);
                        assert_eq!(map_sc, map_av, "ac_energy_4x4_map mismatch {w}x{h} max={max_pel} pat={pat}");
                        let sum_map: u32 = map_av.iter().copied().sum();
                        assert_eq!(sum_map, e_av, "map sum != ac_energy_u16 {w}x{h} max={max_pel} pat={pat}");
                    }
                }
            }
        }
        /* Also test large 128x128 (with unaligned stride) and non-multiple-of-4 truncation */
        let stride128 = 128 + 13;
        let mut big = vec![0 as Pel; 128 * stride128];
        for y in 0..128 {
            for x in 0..128 {
                big[y * stride128 + x] = (next_u32(&mut rng) as u16) & 1023;
            }
        }
        assert_eq!(
            ac_energy_u16_scalar(&big, stride128, 128, 128),
            avx2_dispatch::ac_energy_u16(&big, stride128, 128, 128)
        );
        assert_eq!(
            ac_energy_u16_scalar(&big, stride128, 19, 15),
            avx2_dispatch::ac_energy_u16(&big, stride128, 19, 15)
        );
        let mut m1 = vec![0u32; 32 * 32];
        let mut m2 = vec![0u32; 32 * 32];
        ac_energy_4x4_map_scalar(&big, stride128, 32, 32, &mut m1);
        avx2_dispatch::ac_energy_4x4_map(&big, stride128, 32, 32, &mut m2);
        assert_eq!(m1, m2);
        assert_eq!(m2.iter().copied().sum::<u32>(), avx2_dispatch::ac_energy_u16(&big, stride128, 128, 128));
    }
}
