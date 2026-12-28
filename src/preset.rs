//! Dual preset families (Universal `ultrafast..placebo` and Zerolatency
//! `zl-ultrafast..zl-placebo`) and `--tune zerolatency` configuration resolver.

use crate::types::{Avs3Cfg, AVS3_MAX_HMVP_CAND, AVS3_MAX_INTRA_HMVP_CAND};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tune {
    #[default]
    Default,
    Zerolatency,
    Scc,
    ZerolatencyScc,
    Psnr,
    ZerolatencyPsnr,
}

impl Tune {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" | "none" => Ok(Self::Default),
            "zerolatency" | "zl" => Ok(Self::Zerolatency),
            "scc" | "screen" => Ok(Self::Scc),
            "zl-scc" | "zerolatency-scc" | "scc-zl" | "screen-zl" => Ok(Self::ZerolatencyScc),
            "psnr" => Ok(Self::Psnr),
            "zl-psnr" | "zerolatency-psnr" | "psnr-zl" => Ok(Self::ZerolatencyPsnr),
            _ => Err(format!(
                "unknown tune '{s}' (expected: default, zerolatency, scc, zl-scc, psnr, zl-psnr)"
            )),
        }
    }

    #[inline]
    pub const fn is_zerolatency(self) -> bool {
        matches!(
            self,
            Self::Zerolatency | Self::ZerolatencyScc | Self::ZerolatencyPsnr
        )
    }

    #[inline]
    pub const fn is_scc(self) -> bool {
        matches!(self, Self::Scc | Self::ZerolatencyScc)
    }

    #[inline]
    pub const fn is_psnr(self) -> bool {
        matches!(self, Self::Psnr | Self::ZerolatencyPsnr)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RdoqMode {
    #[default]
    Off,
    WinnerOnly,
    Top2,
    Full,
}

impl RdoqMode {
    #[inline]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::WinnerOnly => "winner",
            Self::Top2 => "top2",
            Self::Full => "full",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MeSubpel {
    None,
    Half4,
    #[default]
    Qpel4,
    Qpel8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Preset {
    Ultrafast,
    Superfast,
    Veryfast,
    Fast,
    #[default]
    Medium,
    Slow,
    Veryslow,
    Placebo,
    ZlUltrafast,
    ZlSuperfast,
    ZlVeryfast,
    ZlFast,
    ZlMedium,
    ZlSlow,
    ZlVeryslow,
    ZlPlacebo,
}

impl Preset {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ultrafast" => Ok(Self::Ultrafast),
            "superfast" => Ok(Self::Superfast),
            "veryfast" => Ok(Self::Veryfast),
            "fast" => Ok(Self::Fast),
            "medium" => Ok(Self::Medium),
            "slow" => Ok(Self::Slow),
            "veryslow" => Ok(Self::Veryslow),
            "placebo" => Ok(Self::Placebo),
            "zl-ultrafast" => Ok(Self::ZlUltrafast),
            "zl-superfast" => Ok(Self::ZlSuperfast),
            "zl-veryfast" => Ok(Self::ZlVeryfast),
            "zl-fast" => Ok(Self::ZlFast),
            "zl-medium" => Ok(Self::ZlMedium),
            "zl-slow" => Ok(Self::ZlSlow),
            "zl-veryslow" => Ok(Self::ZlVeryslow),
            "zl-placebo" => Ok(Self::ZlPlacebo),
            _ => Err(format!(
                "unknown preset '{s}' (expected ultrafast..placebo or zl-ultrafast..zl-placebo)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Ultrafast => "ultrafast",
            Self::Superfast => "superfast",
            Self::Veryfast => "veryfast",
            Self::Fast => "fast",
            Self::Medium => "medium",
            Self::Slow => "slow",
            Self::Veryslow => "veryslow",
            Self::Placebo => "placebo",
            Self::ZlUltrafast => "zl-ultrafast",
            Self::ZlSuperfast => "zl-superfast",
            Self::ZlVeryfast => "zl-veryfast",
            Self::ZlFast => "zl-fast",
            Self::ZlMedium => "zl-medium",
            Self::ZlSlow => "zl-slow",
            Self::ZlVeryslow => "zl-veryslow",
            Self::ZlPlacebo => "zl-placebo",
        }
    }

    pub fn is_zerolatency(self) -> bool {
        matches!(
            self,
            Self::ZlUltrafast
                | Self::ZlSuperfast
                | Self::ZlVeryfast
                | Self::ZlFast
                | Self::ZlMedium
                | Self::ZlSlow
                | Self::ZlVeryslow
                | Self::ZlPlacebo
        )
    }

    pub fn with_tune(self, tune: Tune) -> Self {
        match tune {
            Tune::Default | Tune::Scc | Tune::Psnr => self,
            Tune::Zerolatency | Tune::ZerolatencyScc | Tune::ZerolatencyPsnr => match self {
                Self::Ultrafast | Self::ZlUltrafast => Self::ZlUltrafast,
                Self::Superfast | Self::ZlSuperfast => Self::ZlSuperfast,
                Self::Veryfast | Self::ZlVeryfast => Self::ZlVeryfast,
                Self::Fast | Self::ZlFast => Self::ZlFast,
                Self::Medium | Self::ZlMedium => Self::ZlMedium,
                Self::Slow | Self::ZlSlow => Self::ZlSlow,
                Self::Veryslow | Self::ZlVeryslow => Self::ZlVeryslow,
                Self::Placebo | Self::ZlPlacebo => Self::ZlPlacebo,
            },
        }
    }

    pub fn base_level(self) -> Self {
        match self {
            Self::ZlUltrafast => Self::Ultrafast,
            Self::ZlSuperfast => Self::Superfast,
            Self::ZlVeryfast => Self::Veryfast,
            Self::ZlFast => Self::Fast,
            Self::ZlMedium => Self::Medium,
            Self::ZlSlow => Self::Slow,
            Self::ZlVeryslow => Self::Veryslow,
            Self::ZlPlacebo => Self::Placebo,
            other => other,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PresetParams {
    pub max_rdo_depth: i32,
    pub mtt_max_depth: u8,
    pub allow_bt: bool,
    pub allow_eqt: bool,
    pub max_eqt_size: usize,
    pub min_cu_size_rdo: usize,
    pub intra_rmd_modes: usize,
    pub intra_rdo_top_k: usize,
    pub fast_rmd_bits: bool,
    pub skip_top_k: usize,
    pub skip_early_exit_scale: f64,
    pub intra_in_inter_thresh: f64,
    pub max_refs_l0: usize,
    pub max_refs_l1: usize,
    pub me_search_range: i32,
    pub me_subpel: MeSubpel,
    pub bi_refine_iters: usize,
    pub try_ist_top_k: usize,
    pub try_sbt: bool,
    pub default_dbf: bool,
    pub default_tscpm: bool,
    pub default_ist: bool,
    pub default_sbt: bool,
    pub default_cudqp: bool,
    pub auto_patch_for_mt: bool,
    pub is_zerolatency: bool,
    pub default_amvr: bool,
    pub default_umve: bool,
    pub default_ibc: bool,
    pub default_isc: bool,
    pub isc_evs_enable: bool,
    pub amvr_max_modes: usize,
    pub umve_max_steps: usize,
    pub ibc_search_range: usize,
    pub ibc_rdo_top_k: usize,
    pub single_pass_commit: bool,
    pub hierarchical_me: bool,
    pub default_lookahead: usize,
    pub default_scenecut: u32,
    pub default_aq_mode: u8,
    pub default_aq_strength: f32,
    pub default_psy_rd: f32,
    pub default_psy_rdoq: f32,
    pub default_chroma_qp_adapt: bool,
    pub default_row_mt: bool,
    pub default_frame_threads: bool,
    pub default_async_io: bool,
    pub rdoq_enable: bool,
    pub rdoq_mode: RdoqMode,
    pub tree_prune_level: u8,
    pub cu_cache_enable: bool,
    pub skip_screen_k: usize,
    pub awp_step: usize,
    pub awp_rdo_k: usize,
    pub affine_search_level: u8,
    pub affine_amvr_modes: usize,
    pub bgc_screen_only: bool,
    pub sbt_modes_mask: u8,
    pub isc_rdo_level: u8,
    pub smvd_enable: bool,
    pub esao_enable: bool,
    pub alf_enable: bool,
    pub ealf_enable: bool,
    pub awp_enable: bool,
    pub affine_enable: bool,
    pub ccsao_enable: bool,
    pub bgc_enable: bool,
    pub bio_enable: bool,
    pub dmvr_enable: bool,
    pub obmc_enable: bool,
    pub emvr_enable: bool,
    pub weight_quant_enable: bool,
}

impl PresetParams {
    /// Resolve effective `RdoqMode` combining preset default with CLI `--rdoq 0|1` override.
    #[inline]
    pub const fn resolve_rdoq_mode(self, rdoq_enable: bool) -> RdoqMode {
        if !rdoq_enable {
            RdoqMode::Off
        } else {
            match self.rdoq_mode {
                RdoqMode::Off => RdoqMode::WinnerOnly,
                mode => mode,
            }
        }
    }

    pub fn from_preset(preset: Preset, tune: Tune) -> Self {
        let resolved = preset.with_tune(tune);
        let is_zl = resolved.is_zerolatency();
        let is_scc = tune.is_scc();
        let is_psnr = tune.is_psnr();
        let base = resolved.base_level();

        let mut p = match base {
            Preset::Ultrafast => Self {
                max_rdo_depth: 3,
                mtt_max_depth: 0,
                allow_bt: false,
                allow_eqt: false,
                max_eqt_size: 32,
                min_cu_size_rdo: 16,
                intra_rmd_modes: 5,
                intra_rdo_top_k: 1,
                fast_rmd_bits: true,
                skip_top_k: 2,
                skip_early_exit_scale: 0.35,
                intra_in_inter_thresh: 4.0,
                max_refs_l0: 1,
                max_refs_l1: 1,
                me_search_range: 16,
                me_subpel: MeSubpel::None,
                bi_refine_iters: 0,
                try_ist_top_k: 0,
                try_sbt: false,
                default_dbf: true,
                default_tscpm: false,
                default_ist: false,
                default_sbt: false,
                default_cudqp: false,
                auto_patch_for_mt: true,
                is_zerolatency: is_zl,
                default_amvr: false,
                default_umve: false,
                default_ibc: false,
                default_isc: false,
                isc_evs_enable: false,
                amvr_max_modes: 2,
                umve_max_steps: 2,
                ibc_search_range: 32,
                ibc_rdo_top_k: 1,
                single_pass_commit: true,
                hierarchical_me: false,
                default_lookahead: 0,
                default_scenecut: 0,
                default_aq_mode: 0,
                default_aq_strength: 1.0,
                default_psy_rd: 0.0,
                default_psy_rdoq: 0.0,
                default_chroma_qp_adapt: false,
                default_row_mt: false,
                default_frame_threads: !is_zl,
                default_async_io: !is_zl,
                rdoq_enable: false,
                rdoq_mode: RdoqMode::Off,
                tree_prune_level: 4,
                cu_cache_enable: false,
                skip_screen_k: 2,
                awp_step: 4,
                awp_rdo_k: 1,
                affine_search_level: 0,
                affine_amvr_modes: 1,
                bgc_screen_only: true,
                sbt_modes_mask: 1,
                isc_rdo_level: 0,
                smvd_enable: false,
                esao_enable: false,
                alf_enable: false,
                ealf_enable: false,
                awp_enable: false,
                affine_enable: false,
                ccsao_enable: false,
                bgc_enable: false,
                bio_enable: false,
                dmvr_enable: false,
                obmc_enable: false,
                emvr_enable: false,
                weight_quant_enable: false,
            },
            Preset::Superfast => Self {
                max_rdo_depth: 3,
                mtt_max_depth: 0,
                allow_bt: false,
                allow_eqt: false,
                max_eqt_size: 32,
                min_cu_size_rdo: 16,
                intra_rmd_modes: 9,
                intra_rdo_top_k: 1,
                fast_rmd_bits: true,
                skip_top_k: 3,
                skip_early_exit_scale: 0.25,
                intra_in_inter_thresh: 3.0,
                max_refs_l0: 1,
                max_refs_l1: 1,
                me_search_range: 16,
                me_subpel: MeSubpel::Half4,
                bi_refine_iters: 0,
                try_ist_top_k: 0,
                try_sbt: false,
                default_dbf: true,
                default_tscpm: true,
                default_ist: false,
                default_sbt: false,
                default_cudqp: false,
                auto_patch_for_mt: true,
                is_zerolatency: is_zl,
                default_amvr: true,
                default_umve: true,
                default_ibc: false,
                default_isc: false,
                isc_evs_enable: false,
                amvr_max_modes: 2,
                umve_max_steps: 2,
                ibc_search_range: 48,
                ibc_rdo_top_k: 1,
                single_pass_commit: false,
                hierarchical_me: false,
                default_lookahead: 0,
                default_scenecut: 0,
                default_aq_mode: 0,
                default_aq_strength: 1.0,
                default_psy_rd: 0.0,
                default_psy_rdoq: 0.0,
                default_chroma_qp_adapt: false,
                default_row_mt: true,
                default_frame_threads: !is_zl,
                default_async_io: !is_zl,
                rdoq_enable: false,
                rdoq_mode: RdoqMode::Off,
                tree_prune_level: 3,
                cu_cache_enable: true,
                skip_screen_k: 2,
                awp_step: 4,
                awp_rdo_k: 1,
                affine_search_level: 0,
                affine_amvr_modes: 1,
                bgc_screen_only: true,
                sbt_modes_mask: 1,
                isc_rdo_level: 0,
                smvd_enable: false,
                esao_enable: false,
                alf_enable: false,
                ealf_enable: false,
                awp_enable: false,
                affine_enable: false,
                ccsao_enable: false,
                bgc_enable: false,
                bio_enable: false,
                dmvr_enable: false,
                obmc_enable: false,
                emvr_enable: false,
                weight_quant_enable: false,
            },
            Preset::Veryfast => Self {
                max_rdo_depth: 4,
                mtt_max_depth: 1,
                allow_bt: true,
                allow_eqt: false,
                max_eqt_size: 32,
                min_cu_size_rdo: 8,
                intra_rmd_modes: 13,
                intra_rdo_top_k: 2,
                fast_rmd_bits: true,
                skip_top_k: 4,
                skip_early_exit_scale: 0.15,
                intra_in_inter_thresh: 2.0,
                max_refs_l0: 1,
                max_refs_l1: 1,
                me_search_range: 24,
                me_subpel: MeSubpel::Qpel4,
                bi_refine_iters: 1,
                try_ist_top_k: 1,
                try_sbt: false,
                default_dbf: true,
                default_tscpm: true,
                default_ist: false,
                default_sbt: false,
                default_cudqp: true,
                auto_patch_for_mt: true,
                is_zerolatency: is_zl,
                default_amvr: true,
                default_umve: true,
                default_ibc: false,
                default_isc: false,
                isc_evs_enable: false,
                amvr_max_modes: 3,
                umve_max_steps: 3,
                ibc_search_range: 64,
                ibc_rdo_top_k: 1,
                single_pass_commit: false,
                hierarchical_me: false,
                default_lookahead: 8,
                default_scenecut: 40,
                default_aq_mode: 1,
                default_aq_strength: 1.0,
                default_psy_rd: 0.0,
                default_psy_rdoq: 0.0,
                default_chroma_qp_adapt: false,
                default_row_mt: true,
                default_frame_threads: !is_zl,
                default_async_io: !is_zl,
                rdoq_enable: false,
                rdoq_mode: RdoqMode::Off,
                tree_prune_level: 3,
                cu_cache_enable: true,
                skip_screen_k: 3,
                awp_step: 4,
                awp_rdo_k: 1,
                affine_search_level: 0,
                affine_amvr_modes: 1,
                bgc_screen_only: true,
                sbt_modes_mask: 1,
                isc_rdo_level: 0,
                smvd_enable: true,
                esao_enable: true,
                alf_enable: false,
                ealf_enable: false,
                awp_enable: false,
                affine_enable: false,
                ccsao_enable: false,
                bgc_enable: false,
                bio_enable: false,
                dmvr_enable: false,
                obmc_enable: false,
                emvr_enable: false,
                weight_quant_enable: false,
            },
            Preset::Fast => Self {
                max_rdo_depth: 4,
                mtt_max_depth: 1,
                allow_bt: true,
                allow_eqt: false,
                max_eqt_size: 32,
                min_cu_size_rdo: 8,
                intra_rmd_modes: 17,
                intra_rdo_top_k: 2,
                fast_rmd_bits: true,
                skip_top_k: 4,
                skip_early_exit_scale: 0.08,
                intra_in_inter_thresh: 1.5,
                max_refs_l0: 2,
                max_refs_l1: 1,
                me_search_range: 32,
                me_subpel: MeSubpel::Qpel4,
                bi_refine_iters: 1,
                try_ist_top_k: 1,
                try_sbt: false,
                default_dbf: true,
                default_tscpm: true,
                default_ist: false,
                default_sbt: false,
                default_cudqp: true,
                auto_patch_for_mt: true,
                is_zerolatency: is_zl,
                default_amvr: true,
                default_umve: true,
                default_ibc: false,
                default_isc: false,
                isc_evs_enable: false,
                amvr_max_modes: 3,
                umve_max_steps: 4,
                ibc_search_range: 96,
                ibc_rdo_top_k: 1,
                single_pass_commit: false,
                hierarchical_me: true,
                default_lookahead: 12,
                default_scenecut: 40,
                default_aq_mode: 1,
                default_aq_strength: 1.0,
                default_psy_rd: 0.0,
                default_psy_rdoq: 0.0,
                default_chroma_qp_adapt: false,
                default_row_mt: true,
                default_frame_threads: !is_zl,
                default_async_io: !is_zl,
                rdoq_enable: false,
                rdoq_mode: RdoqMode::Off,
                tree_prune_level: 3,
                cu_cache_enable: true,
                skip_screen_k: 3,
                awp_step: 4,
                awp_rdo_k: 1,
                affine_search_level: 0,
                affine_amvr_modes: 1,
                bgc_screen_only: true,
                sbt_modes_mask: 1,
                isc_rdo_level: 0,
                smvd_enable: true,
                esao_enable: true,
                alf_enable: true,
                ealf_enable: false,
                awp_enable: false,
                affine_enable: false,
                ccsao_enable: true,
                bgc_enable: false,
                bio_enable: false,
                dmvr_enable: false,
                obmc_enable: true,
                emvr_enable: false,
                weight_quant_enable: false,
            },
            Preset::Medium => Self {
                max_rdo_depth: 5,
                mtt_max_depth: 2,
                allow_bt: true,
                allow_eqt: false,
                max_eqt_size: 32,
                min_cu_size_rdo: 8,
                intra_rmd_modes: 25,
                intra_rdo_top_k: 3,
                fast_rmd_bits: true,
                skip_top_k: 6,
                skip_early_exit_scale: 0.0,
                intra_in_inter_thresh: 1.0,
                max_refs_l0: 2,
                max_refs_l1: 2,
                me_search_range: 40,
                me_subpel: MeSubpel::Qpel4,
                bi_refine_iters: 1,
                try_ist_top_k: 1,
                try_sbt: false,
                default_dbf: true,
                default_tscpm: true,
                default_ist: true,
                default_sbt: false,
                default_cudqp: true,
                auto_patch_for_mt: true,
                is_zerolatency: is_zl,
                default_amvr: true,
                default_umve: true,
                default_ibc: false,
                default_isc: false,
                isc_evs_enable: false,
                amvr_max_modes: 5,
                umve_max_steps: 5,
                ibc_search_range: 128,
                ibc_rdo_top_k: 2,
                single_pass_commit: false,
                hierarchical_me: true,
                default_lookahead: 16,
                default_scenecut: 40,
                default_aq_mode: 2,
                default_aq_strength: 1.0,
                default_psy_rd: 0.8,
                default_psy_rdoq: 0.5,
                default_chroma_qp_adapt: true,
                default_row_mt: true,
                default_frame_threads: !is_zl,
                default_async_io: !is_zl,
                rdoq_enable: true,
                rdoq_mode: RdoqMode::WinnerOnly,
                tree_prune_level: 2,
                cu_cache_enable: true,
                skip_screen_k: 4,
                awp_step: 4,
                awp_rdo_k: 1,
                affine_search_level: 0,
                affine_amvr_modes: 1,
                bgc_screen_only: true,
                sbt_modes_mask: 1,
                isc_rdo_level: 0,
                smvd_enable: true,
                esao_enable: true,
                alf_enable: true,
                ealf_enable: false,
                awp_enable: false,
                affine_enable: true,
                ccsao_enable: true,
                bgc_enable: true,
                bio_enable: true,
                dmvr_enable: false,
                obmc_enable: true,
                emvr_enable: false,
                weight_quant_enable: false,
            },
            Preset::Slow => Self {
                max_rdo_depth: 5,
                mtt_max_depth: 2,
                allow_bt: true,
                allow_eqt: true,
                max_eqt_size: 32,
                min_cu_size_rdo: 4,
                intra_rmd_modes: 33,
                intra_rdo_top_k: 4,
                fast_rmd_bits: false,
                skip_top_k: 8,
                skip_early_exit_scale: 0.0,
                intra_in_inter_thresh: 0.5,
                max_refs_l0: 3,
                max_refs_l1: 2,
                me_search_range: 48,
                me_subpel: MeSubpel::Qpel8,
                bi_refine_iters: 2,
                try_ist_top_k: 2,
                try_sbt: true,
                default_dbf: true,
                default_tscpm: true,
                default_ist: true,
                default_sbt: true,
                default_cudqp: true,
                auto_patch_for_mt: true,
                is_zerolatency: is_zl,
                default_amvr: true,
                default_umve: true,
                default_ibc: false,
                default_isc: false,
                isc_evs_enable: false,
                amvr_max_modes: 5,
                umve_max_steps: 5,
                ibc_search_range: 128,
                ibc_rdo_top_k: 2,
                single_pass_commit: false,
                hierarchical_me: true,
                default_lookahead: 24,
                default_scenecut: 40,
                default_aq_mode: 2,
                default_aq_strength: 1.0,
                default_psy_rd: 1.0,
                default_psy_rdoq: 0.8,
                default_chroma_qp_adapt: true,
                default_row_mt: true,
                default_frame_threads: !is_zl,
                default_async_io: !is_zl,
                rdoq_enable: true,
                rdoq_mode: RdoqMode::WinnerOnly,
                tree_prune_level: 2,
                cu_cache_enable: true,
                skip_screen_k: 5,
                awp_step: 4,
                awp_rdo_k: 1,
                affine_search_level: 1,
                affine_amvr_modes: 1,
                bgc_screen_only: true,
                sbt_modes_mask: 1,
                isc_rdo_level: 0,
                smvd_enable: true,
                esao_enable: true,
                alf_enable: true,
                ealf_enable: true,
                awp_enable: true,
                affine_enable: true,
                ccsao_enable: true,
                bgc_enable: true,
                bio_enable: true,
                dmvr_enable: true,
                obmc_enable: true,
                emvr_enable: true,
                weight_quant_enable: false,
            },
            Preset::Veryslow => Self {
                max_rdo_depth: 6,
                mtt_max_depth: 3,
                allow_bt: true,
                allow_eqt: true,
                max_eqt_size: 64,
                min_cu_size_rdo: 4,
                intra_rmd_modes: 49,
                intra_rdo_top_k: 5,
                fast_rmd_bits: false,
                skip_top_k: 12,
                skip_early_exit_scale: 0.0,
                intra_in_inter_thresh: 0.25,
                max_refs_l0: 4,
                max_refs_l1: 2,
                me_search_range: 64,
                me_subpel: MeSubpel::Qpel8,
                bi_refine_iters: 3,
                try_ist_top_k: 4,
                try_sbt: true,
                default_dbf: true,
                default_tscpm: true,
                default_ist: true,
                default_sbt: true,
                default_cudqp: true,
                auto_patch_for_mt: true,
                is_zerolatency: is_zl,
                default_amvr: true,
                default_umve: true,
                default_ibc: false,
                default_isc: false,
                isc_evs_enable: false,
                amvr_max_modes: 5,
                umve_max_steps: 8,
                ibc_search_range: 128,
                ibc_rdo_top_k: 2,
                single_pass_commit: false,
                hierarchical_me: true,
                default_lookahead: 32,
                default_scenecut: 40,
                default_aq_mode: 2,
                default_aq_strength: 1.0,
                default_psy_rd: 1.0,
                default_psy_rdoq: 1.0,
                default_chroma_qp_adapt: true,
                default_row_mt: true,
                default_frame_threads: !is_zl,
                default_async_io: !is_zl,
                rdoq_enable: true,
                rdoq_mode: RdoqMode::Top2,
                tree_prune_level: 1,
                cu_cache_enable: true,
                skip_screen_k: 6,
                awp_step: 2,
                awp_rdo_k: 1,
                affine_search_level: 1,
                affine_amvr_modes: 2,
                bgc_screen_only: true,
                sbt_modes_mask: 3,
                isc_rdo_level: 0,
                smvd_enable: true,
                esao_enable: true,
                alf_enable: true,
                ealf_enable: true,
                awp_enable: true,
                affine_enable: true,
                ccsao_enable: true,
                bgc_enable: true,
                bio_enable: true,
                dmvr_enable: true,
                obmc_enable: true,
                emvr_enable: true,
                weight_quant_enable: false,
            },
            Preset::Placebo => Self {
                max_rdo_depth: 6,
                mtt_max_depth: 6,
                allow_bt: true,
                allow_eqt: true,
                max_eqt_size: 64,
                min_cu_size_rdo: 4,
                intra_rmd_modes: 65,
                intra_rdo_top_k: 8,
                fast_rmd_bits: false,
                skip_top_k: 16,
                skip_early_exit_scale: 0.0,
                intra_in_inter_thresh: 0.0,
                max_refs_l0: 4,
                max_refs_l1: 4,
                me_search_range: 96,
                me_subpel: MeSubpel::Qpel8,
                bi_refine_iters: 4,
                try_ist_top_k: 8,
                try_sbt: true,
                default_dbf: true,
                default_tscpm: true,
                default_ist: true,
                default_sbt: true,
                default_cudqp: true,
                auto_patch_for_mt: false,
                is_zerolatency: is_zl,
                default_amvr: true,
                default_umve: true,
                default_ibc: false,
                default_isc: false,
                isc_evs_enable: false,
                amvr_max_modes: 5,
                umve_max_steps: 8,
                ibc_search_range: 128,
                ibc_rdo_top_k: 4,
                single_pass_commit: false,
                hierarchical_me: true,
                default_lookahead: 40,
                default_scenecut: 40,
                default_aq_mode: 2,
                default_aq_strength: 1.0,
                default_psy_rd: 1.0,
                default_psy_rdoq: 1.0,
                default_chroma_qp_adapt: true,
                default_row_mt: true,
                default_frame_threads: !is_zl,
                default_async_io: !is_zl,
                rdoq_enable: true,
                rdoq_mode: RdoqMode::Full,
                tree_prune_level: 0,
                cu_cache_enable: false,
                skip_screen_k: 0,
                awp_step: 1,
                awp_rdo_k: 2,
                affine_search_level: 2,
                affine_amvr_modes: 3,
                bgc_screen_only: false,
                sbt_modes_mask: 3,
                isc_rdo_level: 0,
                smvd_enable: true,
                esao_enable: true,
                alf_enable: true,
                ealf_enable: true,
                awp_enable: true,
                affine_enable: true,
                ccsao_enable: true,
                bgc_enable: true,
                bio_enable: true,
                dmvr_enable: true,
                obmc_enable: true,
                emvr_enable: true,
                weight_quant_enable: false,
            },
            _ => unreachable!(),
        };

        /* Zerolatency specialization: P-only refs, 0 lookahead, B-only tools off;
         * keep zl-ultrafast/zl-superfast single-pass DBF-only, unlock P-valid M7/M8 tools on zl-veryfast+. */
        if is_zl {
            p.max_refs_l1 = 0;
            p.bi_refine_iters = 0;
            p.try_sbt = p.default_sbt;
            p.auto_patch_for_mt = true;
            p.default_lookahead = 0;
            p.default_scenecut = 0;
            p.default_frame_threads = false;
            p.default_async_io = false;
            p.smvd_enable = false;
            p.bgc_enable = false;
            p.bio_enable = false;
            p.dmvr_enable = false;
            if matches!(base, Preset::Ultrafast | Preset::Superfast) {
                p.esao_enable = false;
                p.ccsao_enable = false;
                p.alf_enable = false;
                p.ealf_enable = false;
                p.single_pass_commit = true;
            }
            if matches!(
                base,
                Preset::Ultrafast | Preset::Superfast | Preset::Veryfast | Preset::Fast | Preset::Medium
            ) {
                p.max_refs_l0 = 1;
            } else {
                p.max_refs_l0 = 2;
            }
        }

        if is_scc {
            p.default_ibc = true;
            p.default_isc = true;
            p.default_amvr = true;
            p.default_umve = true;
            p.default_aq_mode = 0;
            p.default_psy_rd = 0.0;
            p.default_psy_rdoq = 0.0;
            p.default_cudqp = false;
            p.default_chroma_qp_adapt = false;
            p.isc_rdo_level = if matches!(base, Preset::Slow | Preset::Veryslow | Preset::Placebo) {
                2
            } else {
                1
            };
            if matches!(base, Preset::Fast | Preset::Medium) {
                p.awp_enable = false;
                p.dmvr_enable = false;
            }
        }

        if is_psnr {
            p.default_aq_mode = 0;
            p.default_psy_rd = 0.0;
            p.default_psy_rdoq = 0.0;
            p.default_cudqp = false;
            p.default_chroma_qp_adapt = false;
        }

        p
    }
}

/// Resolve effective thread count (`0` -> `std::thread::available_parallelism()`).
pub fn resolve_threads(threads: usize) -> usize {
    if threads > 0 {
        threads
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1)
    }
}

/// Apply preset + tune defaults onto `Avs3Cfg` (called before applying explicit CLI overrides).
pub fn apply_preset_to_cfg(cfg: &mut Avs3Cfg, preset: Preset, tune: Tune) {
    let resolved = preset.with_tune(tune);
    let is_zl = resolved.is_zerolatency() || tune.is_zerolatency();
    let is_scc = tune.is_scc();
    let is_psnr = tune.is_psnr();
    let resolved_tune = match (is_zl, is_scc, is_psnr) {
        (true, true, _) => Tune::ZerolatencyScc,
        (true, false, true) => Tune::ZerolatencyPsnr,
        (true, false, false) => Tune::Zerolatency,
        (false, true, _) => Tune::Scc,
        (false, false, true) => Tune::Psnr,
        (false, false, false) => Tune::Default,
    };
    let params = PresetParams::from_preset(resolved, resolved_tune);

    cfg.preset = resolved;
    cfg.tune = resolved_tune;

    cfg.dbf_enable = params.default_dbf;
    cfg.tscpm_enable = params.default_tscpm;
    cfg.ist_enable = params.default_ist;
    cfg.sbt_enable = params.default_sbt;
    cfg.cudqp_enable = params.default_cudqp;
    cfg.amvr_enable = params.default_amvr || is_scc;
    cfg.umve_enable = params.default_umve || is_scc;
    cfg.umve_step_set = if is_scc { 1 } else { 0 };
    cfg.ibc_enable = params.default_ibc || is_scc;
    cfg.isc_enable = params.default_isc || is_scc;
    cfg.isc_evs_enable = params.isc_evs_enable;
    cfg.rdoq_enable = params.rdoq_enable;
    cfg.smvd_enable = params.smvd_enable;
    cfg.esao_enable = params.esao_enable;
    cfg.alf_enable = params.alf_enable || params.ealf_enable;
    cfg.ealf_enable = params.ealf_enable;
    cfg.awp_enable = params.awp_enable;
    cfg.affine_enable = params.affine_enable;
    cfg.ccsao_enable = params.ccsao_enable;
    cfg.bgc_enable = params.bgc_enable;
    cfg.bio_enable = params.bio_enable;
    cfg.dmvr_enable = params.dmvr_enable;
    cfg.obmc_enable = params.obmc_enable;
    cfg.emvr_enable = params.emvr_enable;
    cfg.weight_quant_enable = params.weight_quant_enable;
    cfg.scenecut_thresh = if params.is_zerolatency || cfg.intra_period == 1 || cfg.intra_refresh {
        0
    } else {
        params.default_scenecut
    };
    cfg.dynamic_gop = cfg.scenecut_thresh > 0;
    cfg.aq_mode = params.default_aq_mode;
    cfg.aq_strength = params.default_aq_strength;
    cfg.psy_rd = params.default_psy_rd;
    cfg.psy_rdoq = params.default_psy_rdoq;
    cfg.chroma_qp_adapt = params.default_chroma_qp_adapt;
    cfg.row_mt = params.default_row_mt;
    cfg.frame_threads = params.default_frame_threads;
    cfg.async_io = params.default_async_io;
    if cfg.aq_mode > 0 && cfg.aq_strength > 0.0 {
        cfg.cudqp_enable = true;
    }
    cfg.num_intra_hmvp_cand = if cfg.ibc_enable || cfg.isc_enable {
        AVS3_MAX_INTRA_HMVP_CAND
    } else {
        0
    };

    if params.is_zerolatency {
        cfg.low_delay = true;
        cfg.gop_size = 1;
        cfg.smvd_enable = false;
        cfg.bgc_enable = false;
        cfg.bio_enable = false;
        cfg.dmvr_enable = false;
        if matches!(
            resolved.base_level(),
            Preset::Ultrafast | Preset::Superfast
        ) {
            cfg.esao_enable = false;
            cfg.ccsao_enable = false;
            cfg.alf_enable = false;
            cfg.ealf_enable = false;
        }
        cfg.max_dpb_size = match resolved.base_level() {
            Preset::Slow | Preset::Veryslow | Preset::Placebo => 3,
            _ => 2,
        };
        cfg.repeat_headers = true;
        cfg.emit_md5 = false;
        cfg.flush_per_frame = true;
        cfg.cross_patch_lf = false;
        if cfg.intra_period == 1 {
            cfg.intra_period = 0; // P-stream unless explicit --intra-period
        }
        cfg.num_hmvp_cand = AVS3_MAX_HMVP_CAND;
        cfg.lookahead = 0;
        cfg.cutree = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_preset_parse_and_zl_invariants() {
        for name in [
            "ultrafast",
            "superfast",
            "veryfast",
            "fast",
            "medium",
            "slow",
            "veryslow",
            "placebo",
        ] {
            let p = Preset::parse(name).expect("parse universal");
            assert!(!p.is_zerolatency());
            let zl = Preset::parse(&format!("zl-{name}")).expect("parse zl");
            assert!(zl.is_zerolatency());
            assert_eq!(p.with_tune(Tune::Zerolatency), zl);

            let mut cfg = Avs3Cfg::default();
            apply_preset_to_cfg(&mut cfg, p, Tune::Zerolatency);
            assert!(cfg.low_delay);
            assert_eq!(cfg.gop_size, 1);
            assert!(cfg.repeat_headers);
            assert!(cfg.flush_per_frame);
            assert!(!cfg.cross_patch_lf);
            assert!(!cfg.emit_md5);
            assert!(cfg.max_dpb_size <= 3);
        }

        let pl = PresetParams::from_preset(Preset::Placebo, Tune::Default);
        assert_eq!(pl.max_rdo_depth, 6);
        assert!(pl.allow_bt && pl.allow_eqt);
        assert_eq!(pl.max_eqt_size, 64);
        assert_eq!(pl.intra_rmd_modes, 65);
        assert_eq!(pl.intra_rdo_top_k, 8);
        assert_eq!(pl.skip_early_exit_scale, 0.0);
        assert_eq!(pl.intra_in_inter_thresh, 0.0);
        assert!(!pl.fast_rmd_bits);

        assert_eq!(Tune::parse("scc").unwrap(), Tune::Scc);
        assert_eq!(Tune::parse("zl-scc").unwrap(), Tune::ZerolatencyScc);
        assert!(Tune::ZerolatencyScc.is_zerolatency());
        assert!(Tune::ZerolatencyScc.is_scc());
        assert_eq!(Preset::Fast.with_tune(Tune::Scc), Preset::Fast);
        assert_eq!(
            Preset::Fast.with_tune(Tune::ZerolatencyScc),
            Preset::ZlFast
        );

        let mut cfg_zlscc = Avs3Cfg::default();
        apply_preset_to_cfg(&mut cfg_zlscc, Preset::Ultrafast, Tune::ZerolatencyScc);
        assert_eq!(cfg_zlscc.preset, Preset::ZlUltrafast);
        assert_eq!(cfg_zlscc.tune, Tune::ZerolatencyScc);
        assert!(cfg_zlscc.ibc_enable);
        assert!(cfg_zlscc.isc_enable);
        assert!(cfg_zlscc.amvr_enable);
        assert!(cfg_zlscc.umve_enable);
        assert_eq!(cfg_zlscc.umve_step_set, 1);
        assert_eq!(cfg_zlscc.num_intra_hmvp_cand, AVS3_MAX_INTRA_HMVP_CAND);
        assert!(cfg_zlscc.low_delay);
        assert_eq!(cfg_zlscc.gop_size, 1);

        let p_zlscc = PresetParams::from_preset(Preset::Ultrafast, Tune::ZerolatencyScc);
        assert!(p_zlscc.default_ibc);
        assert!(p_zlscc.default_isc);
        assert!(p_zlscc.default_amvr);
        assert!(p_zlscc.default_umve);
        assert!(p_zlscc.is_zerolatency);
        assert_eq!(p_zlscc.amvr_max_modes, 2);
        assert_eq!(p_zlscc.umve_max_steps, 2);
        assert_eq!(p_zlscc.ibc_search_range, 32);

        let uf = PresetParams::from_preset(Preset::Ultrafast, Tune::Default);
        assert!(uf.single_pass_commit);
        assert!(uf.default_dbf);
        assert!(!uf.hierarchical_me);
        assert_eq!(uf.max_rdo_depth, 3);
        assert_eq!(uf.mtt_max_depth, 0);
        assert_eq!(uf.default_lookahead, 0);
        assert_eq!(uf.default_scenecut, 0);
        assert_eq!(uf.tree_prune_level, 4);
        assert!(!uf.cu_cache_enable);
        assert_eq!(uf.rdoq_mode, RdoqMode::Off);

        let sf = PresetParams::from_preset(Preset::Superfast, Tune::Default);
        assert!(!sf.single_pass_commit);
        assert!(!sf.allow_bt && !sf.allow_eqt);
        assert_eq!(sf.max_rdo_depth, 3);
        assert_eq!(sf.mtt_max_depth, 0);
        assert_eq!(sf.min_cu_size_rdo, 16);
        assert_eq!(sf.intra_rdo_top_k, 1);
        assert!(sf.cu_cache_enable);
        assert!(sf.default_dbf && sf.default_tscpm);
        assert_eq!(sf.tree_prune_level, 3);
        assert_eq!(sf.rdoq_mode, RdoqMode::Off);

        let vf = PresetParams::from_preset(Preset::Veryfast, Tune::Default);
        assert!(!vf.hierarchical_me);
        assert!(vf.cu_cache_enable);
        assert_eq!(vf.mtt_max_depth, 1);
        assert_eq!(vf.tree_prune_level, 3);
        assert_eq!(vf.default_scenecut, 40);
        assert_eq!(vf.rdoq_mode, RdoqMode::Off);
        assert!(vf.esao_enable && vf.smvd_enable);
        assert!(!vf.obmc_enable && !vf.alf_enable && !vf.ccsao_enable);

        let fast = PresetParams::from_preset(Preset::Fast, Tune::Default);
        assert!(fast.hierarchical_me);
        assert!(fast.cu_cache_enable);
        assert_eq!(fast.mtt_max_depth, 1);
        assert_eq!(fast.tree_prune_level, 3);
        assert_eq!(fast.rdoq_mode, RdoqMode::Off);
        assert!(!fast.rdoq_enable);
        assert!(fast.smvd_enable && fast.esao_enable && fast.ccsao_enable && fast.alf_enable && fast.obmc_enable);
        assert!(!fast.bio_enable && !fast.bgc_enable && !fast.affine_enable && !fast.dmvr_enable && !fast.awp_enable);

        let med = PresetParams::from_preset(Preset::Medium, Tune::Default);
        assert_eq!(med.default_lookahead, 16);
        assert_eq!(med.max_rdo_depth, 5);
        assert_eq!(med.mtt_max_depth, 2);
        assert!(!med.allow_eqt);
        assert_eq!(med.min_cu_size_rdo, 8);
        assert_eq!(med.intra_rmd_modes, 25);
        assert_eq!(med.intra_rdo_top_k, 3);
        assert_eq!(med.skip_top_k, 6);
        assert_eq!(med.tree_prune_level, 2);
        assert!(med.cu_cache_enable);
        assert_eq!(med.rdoq_mode, RdoqMode::WinnerOnly);
        assert_eq!(med.skip_screen_k, 4);
        assert_eq!(med.affine_search_level, 0);
        assert!(med.rdoq_enable && med.smvd_enable && med.esao_enable && med.ccsao_enable);
        assert!(med.alf_enable && !med.ealf_enable && !med.awp_enable && med.affine_enable);
        assert!(med.bgc_enable && med.bgc_screen_only && med.bio_enable && !med.dmvr_enable && med.obmc_enable);
        assert!(med.default_ist && !med.default_sbt && !med.try_sbt);
        assert!(!med.emvr_enable && !med.weight_quant_enable);

        let slow = PresetParams::from_preset(Preset::Slow, Tune::Default);
        assert_eq!(slow.max_rdo_depth, 5);
        assert_eq!(slow.mtt_max_depth, 2);
        assert!(slow.allow_eqt);
        assert_eq!(slow.max_eqt_size, 32);
        assert_eq!(slow.min_cu_size_rdo, 4);
        assert_eq!(slow.rdoq_mode, RdoqMode::WinnerOnly);
        assert_eq!(slow.skip_screen_k, 5);
        assert_eq!(slow.awp_step, 4);
        assert_eq!(slow.awp_rdo_k, 1);
        assert_eq!(slow.affine_search_level, 1);
        assert_eq!(slow.affine_amvr_modes, 1);
        assert_eq!(slow.sbt_modes_mask, 1);
        assert!(slow.ealf_enable && slow.ccsao_enable && slow.dmvr_enable && slow.awp_enable && slow.bgc_screen_only);
        assert!(slow.emvr_enable && !slow.weight_quant_enable);
        let zl_slow = PresetParams::from_preset(Preset::ZlSlow, Tune::Default);
        assert!(zl_slow.emvr_enable && !zl_slow.weight_quant_enable);

        let vs = PresetParams::from_preset(Preset::Veryslow, Tune::Default);
        assert_eq!(vs.max_rdo_depth, 6);
        assert_eq!(vs.mtt_max_depth, 3);
        assert_eq!(vs.max_eqt_size, 64);
        assert_eq!(vs.intra_rmd_modes, 49);
        assert_eq!(vs.tree_prune_level, 1);
        assert!(vs.cu_cache_enable);
        assert_eq!(vs.rdoq_mode, RdoqMode::Top2);
        assert_eq!(vs.skip_screen_k, 6);
        assert_eq!(vs.awp_step, 2);
        assert_eq!(vs.awp_rdo_k, 1);
        assert_eq!(vs.affine_search_level, 1);
        assert_eq!(vs.affine_amvr_modes, 2);
        assert!(vs.bgc_screen_only);
        assert_eq!(vs.sbt_modes_mask, 3);
        assert!(vs.default_cudqp);

        assert_eq!(pl.mtt_max_depth, 6);
        assert_eq!(pl.tree_prune_level, 0);
        assert!(!pl.cu_cache_enable);
        assert_eq!(pl.rdoq_mode, RdoqMode::Full);
        assert_eq!(pl.skip_screen_k, 0);
        assert_eq!(pl.awp_step, 1);
        assert_eq!(pl.awp_rdo_k, 2);
        assert_eq!(pl.affine_search_level, 2);
        assert_eq!(pl.affine_amvr_modes, 3);
        assert!(!pl.bgc_screen_only);
        assert_eq!(pl.sbt_modes_mask, 3);
        assert_eq!(pl.ibc_rdo_top_k, 4);
        assert_eq!(pl.me_search_range, 96);
        assert_eq!(pl.default_lookahead, 40);

        // CLI --rdoq override resolver check
        assert_eq!(vf.resolve_rdoq_mode(false), RdoqMode::Off);
        assert_eq!(vf.resolve_rdoq_mode(true), RdoqMode::WinnerOnly);
        assert_eq!(slow.resolve_rdoq_mode(true), RdoqMode::WinnerOnly);
        assert_eq!(vs.resolve_rdoq_mode(true), RdoqMode::Top2);
        assert_eq!(vs.resolve_rdoq_mode(false), RdoqMode::Off);
        assert_eq!(pl.resolve_rdoq_mode(true), RdoqMode::Full);

        // Zerolatency invariants: zl-uf/sf stay single-pass DBF-only; zl-vf+ unlock P-valid tools
        let zl_uf = PresetParams::from_preset(Preset::ZlUltrafast, Tune::Default);
        assert!(zl_uf.single_pass_commit && !zl_uf.esao_enable && !zl_uf.alf_enable);
        let zl_sf = PresetParams::from_preset(Preset::ZlSuperfast, Tune::Default);
        assert!(zl_sf.single_pass_commit && !zl_sf.esao_enable && !zl_sf.alf_enable);
        let zl_med = PresetParams::from_preset(Preset::ZlMedium, Tune::Default);
        assert_eq!(zl_med.default_lookahead, 0);
        assert_eq!(zl_med.default_scenecut, 0);
        assert!(zl_med.esao_enable && zl_med.ccsao_enable && zl_med.alf_enable);
        assert!(!zl_med.awp_enable && zl_med.affine_enable);
        assert!(!zl_med.smvd_enable && !zl_med.bgc_enable && !zl_med.bio_enable && !zl_med.dmvr_enable);

        let mut cfg_zl_reset = Avs3Cfg::default();
        cfg_zl_reset.lookahead = 16;
        cfg_zl_reset.cutree = true;
        apply_preset_to_cfg(&mut cfg_zl_reset, Preset::Medium, Tune::Zerolatency);
        assert_eq!(cfg_zl_reset.lookahead, 0);
        assert!(!cfg_zl_reset.cutree);
        assert!(!cfg_zl_reset.smvd_enable);
        assert!(!cfg_zl_reset.bgc_enable);
        assert!(!cfg_zl_reset.bio_enable);
        assert!(!cfg_zl_reset.dmvr_enable);
        assert!(cfg_zl_reset.rdoq_enable);
        assert!(cfg_zl_reset.esao_enable && cfg_zl_reset.ccsao_enable && cfg_zl_reset.alf_enable);
        assert!(!cfg_zl_reset.awp_enable && cfg_zl_reset.affine_enable);
        assert!(!cfg_zl_reset.isc_enable);

        let mut cfg_scc = Avs3Cfg::default();
        apply_preset_to_cfg(&mut cfg_scc, Preset::Medium, Tune::Scc);
        assert!(cfg_scc.ibc_enable);
        assert!(cfg_scc.isc_enable);
        assert_eq!(cfg_scc.num_intra_hmvp_cand, AVS3_MAX_INTRA_HMVP_CAND);
        assert!(!cfg_scc.awp_enable && !cfg_scc.dmvr_enable);
        assert_eq!(
            PresetParams::from_preset(Preset::Medium, Tune::Scc).isc_rdo_level,
            1
        );
        assert_eq!(
            PresetParams::from_preset(Preset::Slow, Tune::Scc).isc_rdo_level,
            2
        );
        assert_eq!(
            PresetParams::from_preset(Preset::Fast, Tune::Scc).isc_rdo_level,
            1
        );

        // 5.2.2: Tune::Psnr / ZerolatencyPsnr & per-preset VAQ/Psy defaults
        assert_eq!(Tune::parse("psnr").unwrap(), Tune::Psnr);
        assert_eq!(Tune::parse("zl-psnr").unwrap(), Tune::ZerolatencyPsnr);
        assert!(Tune::Psnr.is_psnr() && !Tune::Psnr.is_zerolatency());
        assert!(Tune::ZerolatencyPsnr.is_psnr() && Tune::ZerolatencyPsnr.is_zerolatency());
        assert_eq!(Preset::Medium.with_tune(Tune::Psnr), Preset::Medium);
        assert_eq!(
            Preset::Medium.with_tune(Tune::ZerolatencyPsnr),
            Preset::ZlMedium
        );
        assert_eq!(uf.default_aq_mode, 0);
        assert_eq!(uf.default_psy_rd, 0.0);
        assert_eq!(sf.default_aq_mode, 0);
        assert_eq!(vf.default_aq_mode, 1);
        assert!(vf.default_cudqp && vf.default_psy_rd == 0.0 && vf.default_psy_rdoq == 0.0);
        assert_eq!(fast.default_aq_mode, 1);
        assert!(fast.default_cudqp);
        assert_eq!(med.default_aq_mode, 2);
        assert!(med.default_cudqp);
        assert_eq!(med.default_psy_rd, 0.8);
        assert_eq!(med.default_psy_rdoq, 0.5);
        assert_eq!(slow.default_aq_mode, 2);
        assert!(slow.default_cudqp);
        assert_eq!(slow.default_psy_rd, 1.0);
        assert_eq!(slow.default_psy_rdoq, 0.8);
        assert_eq!(vs.default_aq_mode, 2);
        assert_eq!(vs.default_psy_rd, 1.0);
        assert_eq!(vs.default_psy_rdoq, 1.0);
        assert_eq!(pl.default_aq_mode, 2);
        assert_eq!(pl.default_psy_rd, 1.0);
        assert_eq!(pl.default_psy_rdoq, 1.0);
        assert_eq!(zl_uf.default_aq_mode, 0);
        assert_eq!(zl_med.default_aq_mode, 2);
        assert_eq!(zl_med.default_psy_rd, 0.8);
        assert_eq!(zl_med.default_psy_rdoq, 0.5);

        let mut cfg_psnr = Avs3Cfg::default();
        apply_preset_to_cfg(&mut cfg_psnr, Preset::Slow, Tune::Psnr);
        assert_eq!(cfg_psnr.tune, Tune::Psnr);
        assert_eq!(cfg_psnr.aq_mode, 0);
        assert_eq!(cfg_psnr.psy_rd, 0.0);
        assert_eq!(cfg_psnr.psy_rdoq, 0.0);
        assert!(!cfg_psnr.cudqp_enable);

        let mut cfg_zl_psnr = Avs3Cfg::default();
        apply_preset_to_cfg(&mut cfg_zl_psnr, Preset::Medium, Tune::ZerolatencyPsnr);
        assert_eq!(cfg_zl_psnr.preset, Preset::ZlMedium);
        assert_eq!(cfg_zl_psnr.tune, Tune::ZerolatencyPsnr);
        assert!(cfg_zl_psnr.low_delay);
        assert_eq!(cfg_zl_psnr.aq_mode, 0);
        assert_eq!(cfg_zl_psnr.psy_rd, 0.0);
        assert_eq!(cfg_zl_psnr.psy_rdoq, 0.0);
        assert!(!cfg_zl_psnr.cudqp_enable);

        // SCC disables VAQ/Psy/CUDQP to protect text/UI edges & exact IBC/ISC matches
        assert_eq!(cfg_scc.aq_mode, 0);
        assert_eq!(cfg_scc.psy_rd, 0.0);
        assert_eq!(cfg_scc.psy_rdoq, 0.0);
        assert!(!cfg_scc.cudqp_enable);

        // 5.2.3: default_chroma_qp_adapt across universal, zl-*, psnr, scc
        assert!(!uf.default_chroma_qp_adapt);
        assert!(!sf.default_chroma_qp_adapt);
        assert!(!vf.default_chroma_qp_adapt);
        assert!(!fast.default_chroma_qp_adapt);
        assert!(med.default_chroma_qp_adapt);
        assert!(slow.default_chroma_qp_adapt);
        assert!(vs.default_chroma_qp_adapt);
        assert!(pl.default_chroma_qp_adapt);
        assert!(!zl_uf.default_chroma_qp_adapt);
        assert!(zl_med.default_chroma_qp_adapt);
        assert!(!cfg_psnr.chroma_qp_adapt);
        assert!(!cfg_zl_psnr.chroma_qp_adapt);
        assert!(!cfg_scc.chroma_qp_adapt);

        // 5.3.1: default_row_mt & default_frame_threads
        assert!(!uf.default_row_mt && uf.default_frame_threads);
        assert!(sf.default_row_mt && sf.default_frame_threads);
        assert!(vf.default_row_mt && vf.default_frame_threads);
        assert!(fast.default_row_mt && fast.default_frame_threads);
        assert!(med.default_row_mt && med.default_frame_threads);
        assert!(slow.default_row_mt && slow.default_frame_threads);
        assert!(vs.default_row_mt && vs.default_frame_threads);
        assert!(pl.default_row_mt && pl.default_frame_threads);
        assert!(!zl_uf.default_row_mt && !zl_uf.default_frame_threads);
        assert!(zl_med.default_row_mt && !zl_med.default_frame_threads);
        assert!(zl_slow.default_row_mt && !zl_slow.default_frame_threads);
        assert!(cfg_zl_reset.row_mt && !cfg_zl_reset.frame_threads);

        // 5.3.2: default_async_io (true on universal, false on zerolatency & bare default)
        assert!(!Avs3Cfg::default().async_io);
        assert!(uf.default_async_io);
        assert!(sf.default_async_io);
        assert!(vf.default_async_io);
        assert!(fast.default_async_io);
        assert!(med.default_async_io);
        assert!(slow.default_async_io);
        assert!(vs.default_async_io);
        assert!(pl.default_async_io);
        assert!(!zl_uf.default_async_io);
        assert!(!zl_sf.default_async_io);
        assert!(!zl_med.default_async_io);
        assert!(!zl_slow.default_async_io);
        assert!(!cfg_zl_reset.async_io);
        let mut cfg_univ = Avs3Cfg::default();
        apply_preset_to_cfg(&mut cfg_univ, Preset::Medium, Tune::Default);
        assert!(cfg_univ.async_io);
        let mut cfg_zlscc_aio = Avs3Cfg::default();
        apply_preset_to_cfg(&mut cfg_zlscc_aio, Preset::Fast, Tune::ZerolatencyScc);
        assert!(!cfg_zlscc_aio.async_io);
    }
}
