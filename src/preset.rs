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
}

impl Tune {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" | "none" => Ok(Self::Default),
            "zerolatency" | "zl" => Ok(Self::Zerolatency),
            "scc" | "screen" => Ok(Self::Scc),
            "zl-scc" | "zerolatency-scc" | "scc-zl" | "screen-zl" => Ok(Self::ZerolatencyScc),
            _ => Err(format!(
                "unknown tune '{s}' (expected: default, zerolatency, scc, zl-scc)"
            )),
        }
    }

    #[inline]
    pub const fn is_zerolatency(self) -> bool {
        matches!(self, Self::Zerolatency | Self::ZerolatencyScc)
    }

    #[inline]
    pub const fn is_scc(self) -> bool {
        matches!(self, Self::Scc | Self::ZerolatencyScc)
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
            Tune::Default | Tune::Scc => self,
            Tune::Zerolatency | Tune::ZerolatencyScc => match self {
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
    pub amvr_max_modes: usize,
    pub umve_max_steps: usize,
    pub ibc_search_range: usize,
    pub ibc_rdo_top_k: usize,
    pub single_pass_commit: bool,
    pub hierarchical_me: bool,
    pub default_lookahead: usize,
    pub rdoq_enable: bool,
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
}

impl PresetParams {
    pub fn from_preset(preset: Preset, tune: Tune) -> Self {
        let resolved = preset.with_tune(tune);
        let is_zl = resolved.is_zerolatency();
        let is_scc = tune.is_scc();
        let base = resolved.base_level();

        let mut p = match base {
            Preset::Ultrafast => Self {
                max_rdo_depth: 2,
                allow_bt: false,
                allow_eqt: false,
                max_eqt_size: 32,
                min_cu_size_rdo: 16,
                intra_rmd_modes: 5,
                intra_rdo_top_k: 1,
                fast_rmd_bits: true,
                skip_top_k: 2,
                skip_early_exit_scale: 0.35,
                intra_in_inter_thresh: 1.15,
                max_refs_l0: 1,
                max_refs_l1: 1,
                me_search_range: 16,
                me_subpel: MeSubpel::None,
                bi_refine_iters: 0,
                try_ist_top_k: 0,
                try_sbt: false,
                default_dbf: false,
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
                amvr_max_modes: 2,
                umve_max_steps: 2,
                ibc_search_range: 32,
                ibc_rdo_top_k: 1,
                single_pass_commit: true,
                hierarchical_me: false,
                default_lookahead: 8,
                rdoq_enable: false,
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
            },
            Preset::Superfast => Self {
                max_rdo_depth: 3,
                allow_bt: true,
                allow_eqt: false,
                max_eqt_size: 32,
                min_cu_size_rdo: 16,
                intra_rmd_modes: 9,
                intra_rdo_top_k: 2,
                fast_rmd_bits: true,
                skip_top_k: 3,
                skip_early_exit_scale: 0.25,
                intra_in_inter_thresh: 1.25,
                max_refs_l0: 1,
                max_refs_l1: 1,
                me_search_range: 16,
                me_subpel: MeSubpel::Half4,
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
                amvr_max_modes: 2,
                umve_max_steps: 3,
                ibc_search_range: 48,
                ibc_rdo_top_k: 1,
                single_pass_commit: false,
                hierarchical_me: false,
                default_lookahead: 8,
                rdoq_enable: false,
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
            },
            Preset::Veryfast => Self {
                max_rdo_depth: 3,
                allow_bt: true,
                allow_eqt: false,
                max_eqt_size: 32,
                min_cu_size_rdo: 8,
                intra_rmd_modes: 13,
                intra_rdo_top_k: 2,
                fast_rmd_bits: true,
                skip_top_k: 4,
                skip_early_exit_scale: 0.15,
                intra_in_inter_thresh: 1.35,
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
                default_cudqp: false,
                auto_patch_for_mt: true,
                is_zerolatency: is_zl,
                default_amvr: true,
                default_umve: true,
                default_ibc: false,
                default_isc: false,
                amvr_max_modes: 3,
                umve_max_steps: 4,
                ibc_search_range: 64,
                ibc_rdo_top_k: 1,
                single_pass_commit: false,
                hierarchical_me: false,
                default_lookahead: 8,
                rdoq_enable: false,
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
            },
            Preset::Fast => Self {
                max_rdo_depth: 4,
                allow_bt: true,
                allow_eqt: false,
                max_eqt_size: 32,
                min_cu_size_rdo: 8,
                intra_rmd_modes: 17,
                intra_rdo_top_k: 3,
                fast_rmd_bits: true,
                skip_top_k: 5,
                skip_early_exit_scale: 0.08,
                intra_in_inter_thresh: 1.5,
                max_refs_l0: 2,
                max_refs_l1: 1,
                me_search_range: 24,
                me_subpel: MeSubpel::Qpel4,
                bi_refine_iters: 1,
                try_ist_top_k: 1,
                try_sbt: true,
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
                amvr_max_modes: 3,
                umve_max_steps: 4,
                ibc_search_range: 96,
                ibc_rdo_top_k: 1,
                single_pass_commit: false,
                hierarchical_me: true,
                default_lookahead: 8,
                rdoq_enable: false,
                smvd_enable: true,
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
            },
            Preset::Medium => Self {
                max_rdo_depth: 5,
                allow_bt: true,
                allow_eqt: true,
                max_eqt_size: 32,
                min_cu_size_rdo: 8,
                intra_rmd_modes: 33,
                intra_rdo_top_k: 4,
                fast_rmd_bits: true,
                skip_top_k: 8,
                skip_early_exit_scale: 0.0,
                intra_in_inter_thresh: 0.0,
                max_refs_l0: 2,
                max_refs_l1: 2,
                me_search_range: 32,
                me_subpel: MeSubpel::Qpel4,
                bi_refine_iters: 1,
                try_ist_top_k: 2,
                try_sbt: true,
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
                amvr_max_modes: 5,
                umve_max_steps: 5,
                ibc_search_range: 128,
                ibc_rdo_top_k: 2,
                single_pass_commit: false,
                hierarchical_me: true,
                default_lookahead: 16,
                rdoq_enable: true,
                smvd_enable: true,
                esao_enable: true,
                alf_enable: true,
                ealf_enable: false,
                awp_enable: false,
                affine_enable: false,
                ccsao_enable: false,
                bgc_enable: false,
                bio_enable: false,
                dmvr_enable: false,
                obmc_enable: false,
            },
            Preset::Slow => Self {
                max_rdo_depth: 6,
                allow_bt: true,
                allow_eqt: true,
                max_eqt_size: 64,
                min_cu_size_rdo: 4,
                intra_rmd_modes: 33,
                intra_rdo_top_k: 5,
                fast_rmd_bits: false,
                skip_top_k: 12,
                skip_early_exit_scale: 0.0,
                intra_in_inter_thresh: 0.0,
                max_refs_l0: 3,
                max_refs_l1: 2,
                me_search_range: 48,
                me_subpel: MeSubpel::Qpel8,
                bi_refine_iters: 2,
                try_ist_top_k: 3,
                try_sbt: true,
                default_dbf: true,
                default_tscpm: true,
                default_ist: true,
                default_sbt: true,
                default_cudqp: false,
                auto_patch_for_mt: true,
                is_zerolatency: is_zl,
                default_amvr: true,
                default_umve: true,
                default_ibc: false,
                default_isc: false,
                amvr_max_modes: 5,
                umve_max_steps: 8,
                ibc_search_range: 128,
                ibc_rdo_top_k: 2,
                single_pass_commit: false,
                hierarchical_me: true,
                default_lookahead: 16,
                rdoq_enable: true,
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
            },
            Preset::Veryslow => Self {
                max_rdo_depth: 6,
                allow_bt: true,
                allow_eqt: true,
                max_eqt_size: 64,
                min_cu_size_rdo: 4,
                intra_rmd_modes: 65,
                intra_rdo_top_k: 6,
                fast_rmd_bits: false,
                skip_top_k: 16,
                skip_early_exit_scale: 0.0,
                intra_in_inter_thresh: 0.0,
                max_refs_l0: 4,
                max_refs_l1: 2,
                me_search_range: 56,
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
                amvr_max_modes: 5,
                umve_max_steps: 8,
                ibc_search_range: 128,
                ibc_rdo_top_k: 2,
                single_pass_commit: false,
                hierarchical_me: true,
                default_lookahead: 16,
                rdoq_enable: true,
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
            },
            Preset::Placebo => Self {
                max_rdo_depth: 6,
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
                max_refs_l1: 2,
                me_search_range: 64,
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
                amvr_max_modes: 5,
                umve_max_steps: 8,
                ibc_search_range: 128,
                ibc_rdo_top_k: 2,
                single_pass_commit: false,
                hierarchical_me: true,
                default_lookahead: 16,
                rdoq_enable: true,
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
            },
            _ => unreachable!(),
        };

        /* Zerolatency specialization: tighter sub-frame latency & P-only refs */
        if is_zl {
            p.max_refs_l1 = 0;
            p.bi_refine_iters = 0;
            p.try_sbt = p.default_sbt;
            p.auto_patch_for_mt = true;
            p.default_lookahead = 0;
            p.smvd_enable = false;
            p.esao_enable = false;
            p.alf_enable = false;
            p.ealf_enable = false;
            p.awp_enable = false;
            p.affine_enable = false;
            p.ccsao_enable = false;
            p.bgc_enable = false;
            p.bio_enable = false;
            p.dmvr_enable = false;
            p.obmc_enable = false;
            if matches!(base, Preset::Ultrafast | Preset::Superfast | Preset::Veryfast | Preset::Fast) {
                p.max_refs_l0 = 1;
            } else if matches!(base, Preset::Medium) {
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
    let resolved_tune = match (is_zl, is_scc) {
        (true, true) => Tune::ZerolatencyScc,
        (true, false) => Tune::Zerolatency,
        (false, true) => Tune::Scc,
        (false, false) => Tune::Default,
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
    cfg.num_intra_hmvp_cand = if cfg.ibc_enable || cfg.isc_enable {
        AVS3_MAX_INTRA_HMVP_CAND
    } else {
        0
    };

    if params.is_zerolatency {
        cfg.low_delay = true;
        cfg.gop_size = 1;
        cfg.smvd_enable = false;
        cfg.esao_enable = false;
        cfg.alf_enable = false;
        cfg.ealf_enable = false;
        cfg.awp_enable = false;
        cfg.affine_enable = false;
        cfg.ccsao_enable = false;
        cfg.bgc_enable = false;
        cfg.bio_enable = false;
        cfg.dmvr_enable = false;
        cfg.obmc_enable = false;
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
        assert!(!uf.hierarchical_me);
        assert_eq!(uf.default_lookahead, 8);
        assert!(!PresetParams::from_preset(Preset::Superfast, Tune::Default).single_pass_commit);
        assert!(!PresetParams::from_preset(Preset::Veryfast, Tune::Default).hierarchical_me);
        assert!(PresetParams::from_preset(Preset::Fast, Tune::Default).hierarchical_me);
        assert_eq!(
            PresetParams::from_preset(Preset::Medium, Tune::Default).default_lookahead,
            16
        );
        let zl_med = PresetParams::from_preset(Preset::ZlMedium, Tune::Default);
        assert_eq!(zl_med.default_lookahead, 0);

        let mut cfg_zl_reset = Avs3Cfg::default();
        cfg_zl_reset.lookahead = 16;
        cfg_zl_reset.cutree = true;
        apply_preset_to_cfg(&mut cfg_zl_reset, Preset::Medium, Tune::Zerolatency);
        assert_eq!(cfg_zl_reset.lookahead, 0);
        assert!(!cfg_zl_reset.cutree);
        assert!(!cfg_zl_reset.smvd_enable);
        assert!(cfg_zl_reset.rdoq_enable);

        assert!(!PresetParams::from_preset(Preset::Fast, Tune::Default).rdoq_enable);
        assert!(PresetParams::from_preset(Preset::Fast, Tune::Default).smvd_enable);
        assert!(PresetParams::from_preset(Preset::Medium, Tune::Default).rdoq_enable);
        assert!(PresetParams::from_preset(Preset::Medium, Tune::Default).smvd_enable);
        assert!(PresetParams::from_preset(Preset::Medium, Tune::Default).esao_enable);
        assert!(PresetParams::from_preset(Preset::Medium, Tune::Default).alf_enable);
        assert!(!PresetParams::from_preset(Preset::Medium, Tune::Default).ealf_enable);
        assert!(PresetParams::from_preset(Preset::Slow, Tune::Default).ealf_enable);
        assert!(!PresetParams::from_preset(Preset::Medium, Tune::Default).awp_enable);
        assert!(!PresetParams::from_preset(Preset::Medium, Tune::Default).affine_enable);
        assert!(PresetParams::from_preset(Preset::Slow, Tune::Default).awp_enable);
        assert!(PresetParams::from_preset(Preset::Slow, Tune::Default).affine_enable);
        assert!(!cfg_zl_reset.esao_enable);
        assert!(!cfg_zl_reset.alf_enable);
        assert!(!cfg_zl_reset.ealf_enable);
        assert!(!cfg_zl_reset.awp_enable);
        assert!(!cfg_zl_reset.affine_enable);
        assert!(!PresetParams::from_preset(Preset::Medium, Tune::Default).ccsao_enable);
        assert!(!PresetParams::from_preset(Preset::Medium, Tune::Default).bgc_enable);
        assert!(PresetParams::from_preset(Preset::Slow, Tune::Default).ccsao_enable);
        assert!(PresetParams::from_preset(Preset::Slow, Tune::Default).bgc_enable);
        assert!(!cfg_zl_reset.ccsao_enable);
        assert!(!cfg_zl_reset.bgc_enable);
        assert!(!PresetParams::from_preset(Preset::Medium, Tune::Default).bio_enable);
        assert!(!PresetParams::from_preset(Preset::Medium, Tune::Default).dmvr_enable);
        assert!(!PresetParams::from_preset(Preset::Medium, Tune::Default).obmc_enable);
        assert!(PresetParams::from_preset(Preset::Slow, Tune::Default).bio_enable);
        assert!(PresetParams::from_preset(Preset::Slow, Tune::Default).dmvr_enable);
        assert!(PresetParams::from_preset(Preset::Slow, Tune::Default).obmc_enable);
        assert!(!cfg_zl_reset.bio_enable);
        assert!(!cfg_zl_reset.dmvr_enable);
        assert!(!cfg_zl_reset.obmc_enable);
        assert!(!cfg_zl_reset.isc_enable);

        let mut cfg_scc = Avs3Cfg::default();
        apply_preset_to_cfg(&mut cfg_scc, Preset::Medium, Tune::Scc);
        assert!(cfg_scc.ibc_enable);
        assert!(cfg_scc.isc_enable);
        assert_eq!(cfg_scc.num_intra_hmvp_cand, AVS3_MAX_INTRA_HMVP_CAND);
    }
}
