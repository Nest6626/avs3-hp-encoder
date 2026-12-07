//! Clean-room AVS3 High Profile CBR + VBV/BBV + CRF Rate Control (T/AI 109.2-2021).
//!
//! Features:
//! - Frame-level R-Q complexity tracking using AVS3's exact QP scaling (+8 QP = 2x Qstep, Table 100)
//! - Leaky-bucket BBV/VBV buffer fullness tracking with strict underflow protection
//! - Exact per-frame 90 kHz `bbv_delay` (Appendix C Method 1, Eq. C.2) with $R(n) \le R_{\max}$ guard
//! - Lookahead-driven CRF (`--crf`) with optional VBV cap (`--vbv-maxrate` / `--vbv-bufsize`)
//! - Per-picture-type (I / P / B hierarchical) target bit allocation + PIR flat-rate support
//! - Patch-local LCU-row QP adjustment helper (deterministic across `--threads 1` and `--threads N`).

use crate::tables::frame_rate_code_to_fps;
use crate::types::{clip3, Avs3Sqh, PicType};

#[derive(Debug, Clone)]
pub struct RateControl {
    pub enabled: bool,
    pub crf: Option<f32>,
    pub vbv_capped: bool,
    pub bbv_delay_enable: bool,
    pub bitrate_bps: f64,
    pub maxrate_bps: f64,
    pub buf_size_bits: f64,
    pub sqh_r_max_bps: f64,
    pub sqh_bbs_bits: f64,
    pub fps: f64,
    pub avg_bits_per_frame: f64,
    pub bbv_level: f64,
    pub min_qp: i32,
    pub max_qp: i32,
    pub qp_bd_offset: i32,
    pub num_pixels: f64,
    pub intra_period: i32,
    pub intra_refresh: bool,
    pub is_zerolatency: bool,

    /* Appendix C Method 1 90 kHz bbv_delay tracking */
    pub last_bbv_delay_ticks: u32,
    pub prev_pic_after_sc_bytes: usize,
    has_bbv_delay_prev: bool,

    /* Per-picture-type smoothed complexity: [I, P, B] */
    cplx: [f64; 3],
    has_cplx: [bool; 3],
    last_qp: [i32; 3],
    has_last_qp: [bool; 3],

    /* CRF running reference complexity */
    crf_ref_cplx: f64,
    has_crf_ref_cplx: bool,

    /* Current frame state */
    pub cur_target_bits: f64,
    pub cur_frame_qp: i32,

    /* Cumulative stats */
    pub total_bits: u64,
    pub total_frames: usize,
    pub underflow_cnt: usize,
}

impl RateControl {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sqh: &Avs3Sqh,
        bitrate_kbps: u32,
        vbv_maxrate_kbps: u32,
        vbv_bufsize_kbits: u32,
        intra_period: i32,
        intra_refresh: bool,
        is_zerolatency: bool,
        base_qp: i32,
    ) -> Self {
        Self::new_with_crf(
            sqh,
            bitrate_kbps,
            None,
            vbv_maxrate_kbps,
            vbv_bufsize_kbits,
            intra_period,
            intra_refresh,
            is_zerolatency,
            false,
            base_qp,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_crf(
        sqh: &Avs3Sqh,
        bitrate_kbps: u32,
        crf: Option<f32>,
        vbv_maxrate_kbps: u32,
        vbv_bufsize_kbits: u32,
        intra_period: i32,
        intra_refresh: bool,
        is_zerolatency: bool,
        bbv_delay_enable: bool,
        base_qp: i32,
    ) -> Self {
        let qp_bd_offset = 8 * (sqh.bit_depth - 8);
        let min_qp = qp_bd_offset + 4;
        let max_qp = 63 + qp_bd_offset;
        let fps = (frame_rate_code_to_fps(sqh.frame_rate_code).max(1)) as f64;
        let num_pixels = (sqh.horizontal_size as f64) * (sqh.vertical_size as f64);
        let sqh_r_max_bps = ((sqh.bit_rate as u64).max(1) * 400) as f64;
        let sqh_bbs_bits = ((sqh.bbv_buffer_size as u64).max(1) * 16384) as f64;
        let eff_bbv_delay = bbv_delay_enable && sqh.temporal_id_enable_flag == 0;

        let is_cbr = bitrate_kbps > 0;
        let is_crf = !is_cbr && crf.is_some();
        let vbv_capped = is_crf && (vbv_maxrate_kbps > 0 || vbv_bufsize_kbits > 0);

        if !is_cbr && !vbv_capped {
            return Self {
                enabled: false,
                crf: if is_crf { crf } else { None },
                vbv_capped: false,
                bbv_delay_enable: eff_bbv_delay,
                bitrate_bps: 0.0,
                maxrate_bps: 0.0,
                buf_size_bits: sqh_bbs_bits,
                sqh_r_max_bps,
                sqh_bbs_bits,
                fps,
                avg_bits_per_frame: 0.0,
                bbv_level: sqh_bbs_bits * if is_zerolatency { 0.80 } else { 0.75 },
                min_qp,
                max_qp,
                qp_bd_offset,
                num_pixels,
                intra_period,
                intra_refresh,
                is_zerolatency,
                last_bbv_delay_ticks: 0,
                prev_pic_after_sc_bytes: 0,
                has_bbv_delay_prev: false,
                cplx: [0.0; 3],
                has_cplx: [false; 3],
                last_qp: [base_qp; 3],
                has_last_qp: [false; 3],
                crf_ref_cplx: 0.0,
                has_crf_ref_cplx: false,
                cur_target_bits: 0.0,
                cur_frame_qp: base_qp,
                total_bits: 0,
                total_frames: 0,
                underflow_cnt: 0,
            };
        }

        let bitrate_bps = if is_cbr {
            (bitrate_kbps as f64) * 1000.0
        } else {
            0.0
        };
        let maxrate_bps = if vbv_maxrate_kbps > 0 {
            (vbv_maxrate_kbps as f64) * 1000.0
        } else if is_cbr {
            bitrate_bps
        } else {
            sqh_r_max_bps
        };
        let rate_ref_kbps = if is_cbr {
            bitrate_kbps
        } else if vbv_maxrate_kbps > 0 {
            vbv_maxrate_kbps
        } else {
            (sqh_r_max_bps / 1000.0) as u32
        };
        let default_buf_kbits = if is_zerolatency {
            (rate_ref_kbps / 2).max(64)
        } else {
            rate_ref_kbps.max(128)
        };
        let req_buf_bits = if vbv_bufsize_kbits > 0 {
            (vbv_bufsize_kbits as f64) * 1000.0
        } else {
            (default_buf_kbits as f64) * 1000.0
        };
        let eff_rate_bps = if is_cbr { bitrate_bps } else { maxrate_bps };
        let avg_bits_per_frame = eff_rate_bps / fps;
        let buf_size_bits = req_buf_bits
            .min(sqh_bbs_bits.max(avg_bits_per_frame * 2.0))
            .max(avg_bits_per_frame * 2.0);
        let init_fullness = buf_size_bits * if is_zerolatency { 0.80 } else { 0.75 };

        Self {
            enabled: is_cbr,
            crf: if is_crf { crf } else { None },
            vbv_capped,
            bbv_delay_enable: eff_bbv_delay,
            bitrate_bps,
            maxrate_bps,
            buf_size_bits,
            sqh_r_max_bps,
            sqh_bbs_bits,
            fps,
            avg_bits_per_frame,
            bbv_level: init_fullness,
            min_qp,
            max_qp,
            qp_bd_offset,
            num_pixels,
            intra_period,
            intra_refresh,
            is_zerolatency,
            last_bbv_delay_ticks: 0,
            prev_pic_after_sc_bytes: 0,
            has_bbv_delay_prev: false,
            cplx: [0.0; 3],
            has_cplx: [false; 3],
            last_qp: [base_qp; 3],
            has_last_qp: [false; 3],
            crf_ref_cplx: 0.0,
            has_crf_ref_cplx: false,
            cur_target_bits: avg_bits_per_frame,
            cur_frame_qp: clip3(min_qp, max_qp, base_qp),
            total_bits: 0,
            total_frames: 0,
            underflow_cnt: 0,
        }
    }

    #[inline]
    fn pic_type_idx(pt: PicType) -> usize {
        match pt {
            PicType::I => 0,
            PicType::P => 1,
            PicType::B => 2,
        }
    }

    /// AVS3 normative quantizer step scale: +8 QP doubles Qstep (Table 100).
    #[inline]
    fn qp_to_qstep(&self, qp: i32) -> f64 {
        2.0_f64.powf((qp - self.qp_bd_offset) as f64 / 8.0)
    }

    #[inline]
    fn qstep_to_qp(&self, qstep: f64) -> f64 {
        self.qp_bd_offset as f64 + 8.0 * qstep.max(0.125).log2()
    }

    /// Channel input rate capped slightly below `sqh_r_max_bps` so quantized 90 kHz
    /// `bbv_delay` ticks never violate $R(n) \le R_{\max}$ (Appendix C Eq. C.2).
    #[inline]
    pub fn r_chan(&self) -> f64 {
        let cap = self.sqh_r_max_bps * 0.995;
        if self.bitrate_bps > 0.0 {
            self.bitrate_bps.min(cap).max(1000.0)
        } else if self.maxrate_bps > 0.0 {
            self.maxrate_bps.min(cap).max(1000.0)
        } else {
            (self.sqh_r_max_bps * 0.95).max(1000.0)
        }
    }

    /// Compute exact per-frame 90 kHz `bbv_delay` per T/AI 109.2-2021 Appendix C Method 1.
    ///
    /// `sqh_prefix_bytes` is the exact byte count emitted BEFORE this picture's 4-byte
    /// `00 00 01 B3/B6` start code (e.g., SQH on frame 0 or `--repeat-headers 1` I-frames,
    /// `0` on normal frames).
    pub fn compute_bbv_delay(&mut self, sqh_prefix_bytes: usize) -> u32 {
        let r_chan = self.r_chan();
        let prefix_bits = ((sqh_prefix_bytes + 4) * 8) as f64;
        let max_ticks = (((self.sqh_bbs_bits * 0.92 - prefix_bits).max(1024.0)) * 90000.0
            / self.sqh_r_max_bps)
            .floor()
            .max(1.0);

        if !self.has_bbv_delay_prev {
            let init_fullness = (self.sqh_bbs_bits * if self.is_zerolatency { 0.80 } else { 0.75 })
                .min(self.sqh_bbs_bits - 4096.0);
            let ticks = (((init_fullness - prefix_bits).max(4096.0) / r_chan) * 90000.0)
                .floor()
                .min(max_ticks)
                .max(1.0) as u32;
            let actual_init_bits = prefix_bits + (ticks as f64 / 90000.0) * r_chan;
            self.bbv_level = if self.buf_size_bits > 0.0 {
                actual_init_bits.min(self.buf_size_bits)
            } else {
                actual_init_bits.min(self.sqh_bbs_bits)
            };
            self.last_bbv_delay_ticks = ticks;
            self.has_bbv_delay_prev = true;
            return ticks;
        }

        let d_star_n_bits = 8.0 * (self.prev_pic_after_sc_bytes + sqh_prefix_bytes + 4) as f64;
        let dt_ticks = 90000.0 / self.fps;
        let raw_ticks = (self.last_bbv_delay_ticks as f64) + dt_ticks
            - (d_star_n_bits * 90000.0 / r_chan);
        let mut ticks = raw_ticks.min(max_ticks).floor().max(1.0) as u32;

        /* Strict Appendix C Eq. (C.2) guard: guarantee R(n) <= R_max */
        while ticks > 1 {
            let denom =
                ((self.last_bbv_delay_ticks as f64 - ticks as f64) + dt_ticks) / 90000.0;
            if denom > 0.0 && (d_star_n_bits / denom) <= self.sqh_r_max_bps * 0.999 {
                break;
            }
            ticks -= 1;
        }

        self.last_bbv_delay_ticks = ticks;
        ticks
    }

    /// Maximum safe frame payload bits (after the 4-byte pic start code) that will not
    /// underflow BBV for the currently active `last_bbv_delay_ticks`.
    #[inline]
    pub fn current_bbv_budget_bits(&self) -> f64 {
        if self.has_bbv_delay_prev {
            ((self.last_bbv_delay_ticks as f64) / 90000.0) * self.r_chan()
        } else {
            self.bbv_level
        }
    }

    /// Choose picture-level QP and target bit budget before encoding a frame.
    pub fn choose_frame_qp(&mut self, pic_type: PicType, temporal_id: u8, fallback_qp: i32) -> i32 {
        self.choose_frame_qp_with_cplx(pic_type, temporal_id, fallback_qp, None)
    }

    /// Choose picture-level QP with optional lookahead frame complexity (`CRF` + VBV cap / `CBR` / `CQP`).
    pub fn choose_frame_qp_with_cplx(
        &mut self,
        pic_type: PicType,
        temporal_id: u8,
        fallback_qp: i32,
        lookahead_cplx: Option<f64>,
    ) -> i32 {
        /* CRF mode (with optional VBV cap) */
        if let Some(crf_val) = self.crf {
            let ti = Self::pic_type_idx(pic_type);
            let base_anchor = (crf_val as f64) + (self.qp_bd_offset as f64);
            let pt_off = match pic_type {
                PicType::I => {
                    if self.intra_period == 1 {
                        0.0
                    } else {
                        -2.0
                    }
                }
                PicType::P => 0.0,
                PicType::B => match temporal_id {
                    0 => 1.0,
                    1 => 2.0,
                    2 => 3.0,
                    _ => 4.0,
                },
            };

            let cplx_delta = if let Some(fc) = lookahead_cplx.filter(|&v| v > 1.0) {
                if self.has_crf_ref_cplx {
                    self.crf_ref_cplx = 0.85 * self.crf_ref_cplx + 0.15 * fc;
                } else {
                    self.crf_ref_cplx = fc;
                    self.has_crf_ref_cplx = true;
                }
                /* AVS3 exact +8 QP = 2x Qstep scaling with qcomp = 0.6 */
                let qcomp = 0.6_f64;
                (8.0 * (1.0 - qcomp) * (fc / self.crf_ref_cplx.max(1.0)).log2()).clamp(-8.0, 10.0)
            } else {
                0.0
            };

            let mut qp = (base_anchor + pt_off + cplx_delta).round() as i32;

            /* Optional VBV underflow clamp for VBV-capped CRF */
            if self.vbv_capped {
                let max_safe_bits = (self.bbv_level * 0.68).max(self.avg_bits_per_frame * 0.30);
                self.cur_target_bits = max_safe_bits;
                let est_cplx = if self.has_cplx[ti] {
                    Some(self.cplx[ti])
                } else if pic_type == PicType::P && self.has_cplx[0] {
                    Some(self.cplx[0] * 0.35)
                } else if pic_type == PicType::B && self.has_cplx[1] {
                    Some(self.cplx[1] * 0.75)
                } else {
                    None
                };
                if let Some(c) = est_cplx {
                    let est_bits = c / self.qp_to_qstep(qp).powf(1.25);
                    if est_bits > max_safe_bits {
                        let min_qstep = (c / max_safe_bits.max(256.0)).powf(1.0 / 1.25);
                        let vbv_qp = self.qstep_to_qp(min_qstep).ceil() as i32;
                        qp = qp.max(vbv_qp);
                    }
                }
            }

            qp = clip3(self.min_qp, self.max_qp, qp);
            self.cur_frame_qp = qp;
            return qp;
        }

        if !self.enabled {
            self.cur_frame_qp = clip3(0, self.max_qp, fallback_qp);
            return self.cur_frame_qp;
        }

        let ti = Self::pic_type_idx(pic_type);
        let weight = match pic_type {
            PicType::I => {
                if self.intra_period == 1 {
                    1.0
                } else if self.intra_refresh || self.is_zerolatency {
                    2.2
                } else {
                    3.0
                }
            }
            PicType::P => 1.0,
            PicType::B => match temporal_id {
                0 => 1.15,
                1 => 0.80,
                _ => 0.60,
            },
        };

        let target_fill = self.buf_size_bits * if self.is_zerolatency { 0.80 } else { 0.75 };
        let fill_err = (self.bbv_level - target_fill) / self.buf_size_bits.max(1.0);
        let fill_scale = (1.0 + 1.1 * fill_err).clamp(0.35, 1.85);

        let mut target_bits = self.avg_bits_per_frame * weight * fill_scale;
        /* Hard BBV underflow protection: never allocate more than 70% of current BBV fullness */
        let max_safe_bits = (self.bbv_level * 0.70).max(self.avg_bits_per_frame * 0.25);
        target_bits = target_bits.min(max_safe_bits).max(256.0);
        self.cur_target_bits = target_bits;

        let raw_qp = if self.has_cplx[ti] {
            let desired_qstep = (self.cplx[ti] / target_bits).powf(1.0 / 1.25);
            self.qstep_to_qp(desired_qstep)
        } else if pic_type == PicType::P && self.has_cplx[0] {
            /* Bootstrap first P-frame complexity from I-frame */
            let est_p_cplx = self.cplx[0] * 0.35;
            let desired_qstep = (est_p_cplx / target_bits).powf(1.0 / 1.25);
            self.qstep_to_qp(desired_qstep)
        } else if pic_type == PicType::B && (self.has_cplx[1] || self.has_cplx[0]) {
            let base_c = if self.has_cplx[1] {
                self.cplx[1] * 0.75
            } else {
                self.cplx[0] * 0.30
            };
            let desired_qstep = (base_c / target_bits).powf(1.0 / 1.25);
            self.qstep_to_qp(desired_qstep)
        } else {
            /* Cold start: estimate QP from bits-per-pixel */
            let bpp = (target_bits / self.num_pixels.max(1.0)).clamp(0.005, 4.0);
            self.qp_bd_offset as f64 + (28.0 - 6.0 * (bpp / 0.15).log2())
        };

        let mut qp = raw_qp.round() as i32;
        if self.has_last_qp[ti] {
            let panic = self.bbv_level < self.buf_size_bits * 0.35;
            let max_step_up = if panic { 12 } else { 6 };
            let max_step_down = if self.bbv_level > self.buf_size_bits * 0.90 {
                8
            } else {
                5
            };
            qp = clip3(
                self.last_qp[ti] - max_step_down,
                self.last_qp[ti] + max_step_up,
                qp,
            );
        }

        qp = clip3(self.min_qp, self.max_qp, qp);
        self.cur_frame_qp = qp;
        qp
    }

    /// Compute a deterministic patch-local QP adjustment during LCU-row encoding when CUDQP is active.
    /// Depends ONLY on the patch's own proportional target & bit usage, so multi-patch MT
    /// (`--threads N`) stays 100% bit-identical to `--threads 1`!
    pub fn patch_row_qp_offset(
        &self,
        patch_lcu_area_frac: f64,
        lcus_done_in_patch: usize,
        total_lcus_in_patch: usize,
        patch_bits_so_far: u64,
    ) -> i32 {
        if !self.enabled || lcus_done_in_patch == 0 || total_lcus_in_patch == 0 {
            return 0;
        }
        let patch_target = (self.cur_target_bits * patch_lcu_area_frac).max(128.0);
        let expected_so_far =
            patch_target * (lcus_done_in_patch as f64) / (total_lcus_in_patch as f64);
        let ratio = (patch_bits_so_far as f64) / expected_so_far.max(64.0);
        if ratio > 1.80 {
            4
        } else if ratio > 1.45 {
            3
        } else if ratio > 1.25 {
            2
        } else if ratio > 1.12 {
            1
        } else if ratio < 0.55 {
            -3
        } else if ratio < 0.72 {
            -2
        } else if ratio < 0.86 {
            -1
        } else {
            0
        }
    }

    /// Update complexity model and BBV/VBV buffer fullness after a frame is encoded.
    pub fn update_after_frame(&mut self, pic_type: PicType, actual_qp: i32, actual_bytes: usize) {
        self.update_after_frame_with_sc(
            pic_type,
            actual_qp,
            actual_bytes,
            actual_bytes.saturating_sub(4),
        );
    }

    /// Update complexity model, BBV/VBV buffer fullness, and exact Appendix C `d*_n`
    /// byte count (`pic_after_sc_bytes` = bytes after the 4-byte `00 00 01 B3/B6` start code).
    pub fn update_after_frame_with_sc(
        &mut self,
        pic_type: PicType,
        actual_qp: i32,
        actual_bytes: usize,
        pic_after_sc_bytes: usize,
    ) {
        let actual_bits = (actual_bytes as u64) * 8;
        self.total_bits += actual_bits;
        self.total_frames += 1;
        self.prev_pic_after_sc_bytes = pic_after_sc_bytes;

        if !self.enabled && !self.vbv_capped {
            return;
        }

        let ti = Self::pic_type_idx(pic_type);
        let qstep = self.qp_to_qstep(actual_qp);
        let cur_cplx = (actual_bits.max(64) as f64) * qstep.powf(1.25);
        if self.has_cplx[ti] {
            self.cplx[ti] = 0.65 * self.cplx[ti] + 0.35 * cur_cplx;
        } else {
            self.cplx[ti] = cur_cplx;
            self.has_cplx[ti] = true;
        }
        self.last_qp[ti] = actual_qp;
        self.has_last_qp[ti] = true;

        /* Update decoder-side BBV fullness */
        let after_remove = self.bbv_level - (actual_bits as f64);
        if after_remove < 0.0 {
            self.underflow_cnt += 1;
        }
        let inflow = if self.enabled {
            self.avg_bits_per_frame.min(self.maxrate_bps / self.fps)
        } else {
            self.maxrate_bps / self.fps
        };
        self.bbv_level = (after_remove.max(0.0) + inflow).min(self.buf_size_bits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hls::sqh_init;
    use crate::types::Avs3Cfg;

    #[test]
    fn test_rc_cbr_convergence_and_bbv() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 128;
        cfg.fps = 30;
        let sqh = sqh_init(&cfg).unwrap();

        let mut rc = RateControl::new(&sqh, 500, 500, 250, 30, false, true, 32);
        assert!(rc.enabled);

        /* Synthetic R-Q feedback loop: verify QP stabilizes & BBV never underflows */
        for f in 0..60 {
            let pt = if f % 30 == 0 { PicType::I } else { PicType::P };
            let qp = rc.choose_frame_qp(pt, 0, 32);
            assert!(qp >= rc.min_qp && qp <= rc.max_qp);
            let qstep = rc.qp_to_qstep(qp);
            let base_c = if pt == PicType::I { 180_000.0 } else { 65_000.0 };
            let sim_bits = (base_c / qstep.powf(1.25)).max(512.0);
            let sim_bytes = (sim_bits / 8.0) as usize;
            rc.update_after_frame(pt, qp, sim_bytes);
        }

        assert_eq!(rc.underflow_cnt, 0);
        let avg_kbps = (rc.total_bits as f64) * 30.0 / (rc.total_frames as f64) / 1000.0;
        assert!(
            (avg_kbps - 500.0).abs() < 80.0,
            "expected ~500 kbps, got {avg_kbps:.1} kbps"
        );
    }

    #[test]
    fn test_rc_appendix_c_bbv_delay_60f() {
        for repeat_headers in [false, true] {
            let mut cfg = Avs3Cfg::default();
            cfg.width = 512;
            cfg.height = 256;
            cfg.fps = 30;
            cfg.bitrate_kbps = 1000;
            cfg.vbv_maxrate_kbps = 1000;
            cfg.vbv_bufsize_kbits = 500;
            cfg.intra_period = 15;
            cfg.repeat_headers = repeat_headers;
            cfg.bbv_delay_enable = true;
            let sqh = sqh_init(&cfg).unwrap();

            let mut rc = RateControl::new_with_crf(
                &sqh,
                cfg.bitrate_kbps,
                None,
                cfg.vbv_maxrate_kbps,
                cfg.vbv_bufsize_kbits,
                cfg.intra_period,
                false,
                true,
                true,
                30,
            );

            let r_max = (sqh.bit_rate as f64) * 400.0;
            let bbs = (sqh.bbv_buffer_size as f64) * 16384.0;
            let dt = 1.0 / 30.0;

            let mut delays = Vec::new();
            let mut prefixes = Vec::new();
            let mut bodies = Vec::new();

            for f in 0..60usize {
                let pt = if f % 15 == 0 { PicType::I } else { PicType::P };
                let sqh_prefix = if f == 0 || (repeat_headers && pt == PicType::I) {
                    31usize
                } else {
                    0usize
                };
                let qp = rc.choose_frame_qp(pt, 0, 30);
                let delay = rc.compute_bbv_delay(sqh_prefix);
                assert_ne!(delay, 0xFFFF_FFFF);
                assert!(delay >= 1);

                let qstep = rc.qp_to_qstep(qp);
                let base_c = if pt == PicType::I { 360_000.0 } else { 130_000.0 };
                let budget_bits = rc.current_bbv_budget_bits();
                let body_bits = (base_c / qstep.powf(1.25))
                    .min(budget_bits * 0.85)
                    .max(512.0);
                let body_bytes = (body_bits / 8.0) as usize;
                let total_bytes = sqh_prefix + 4 + body_bytes;

                rc.update_after_frame_with_sc(pt, qp, total_bytes, body_bytes);
                delays.push(delay);
                prefixes.push(sqh_prefix);
                bodies.push(body_bytes);
            }

            /* Verify Appendix C Eq. (C.2) across all 59 transitions */
            for n in 0..59 {
                let tau_n = (delays[n] as f64) / 90000.0;
                let tau_n1 = (delays[n + 1] as f64) / 90000.0;
                let d_star_bits = 8.0 * (bodies[n] + prefixes[n + 1] + 4) as f64;
                let denom = tau_n - tau_n1 + dt;
                assert!(denom > 0.0, "repeat={repeat_headers} n={n} denom={denom}");
                let r_n = d_star_bits / denom;
                assert!(
                    r_n <= r_max + 1e-3,
                    "repeat={repeat_headers} n={n} R(n)={r_n:.1} > R_max={r_max:.1}"
                );
                let b_n = 8.0 * (prefixes[n] + 4) as f64 + r_n * tau_n;
                let f_n = 8.0 * (prefixes[n] + 4 + bodies[n]) as f64;
                assert!(
                    b_n < bbs,
                    "repeat={repeat_headers} n={n} overflow B(n)={b_n:.1} >= BBS={bbs:.1}"
                );
                assert!(
                    b_n >= f_n - 1e-3,
                    "repeat={repeat_headers} n={n} underflow B(n)={b_n:.1} < f(n)={f_n:.1}"
                );
            }
        }
    }

    #[test]
    fn test_rc_crf_and_vbv_cap() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 256;
        cfg.height = 128;
        cfg.fps = 30;
        cfg.crf = Some(26.0);
        cfg.vbv_maxrate_kbps = 400;
        cfg.vbv_bufsize_kbits = 200;
        let sqh = sqh_init(&cfg).unwrap();

        let mut rc = RateControl::new_with_crf(
            &sqh,
            0,
            cfg.crf,
            cfg.vbv_maxrate_kbps,
            cfg.vbv_bufsize_kbits,
            30,
            false,
            false,
            false,
            26,
        );
        assert!(rc.crf.is_some());
        assert!(rc.vbv_capped);

        let qp_i = rc.choose_frame_qp_with_cplx(PicType::I, 0, 26, Some(1000.0));
        assert_eq!(qp_i, 24); // CRF 26 - 2 (I offset) on initial reference complexity
        let qp_hi = rc.choose_frame_qp_with_cplx(PicType::P, 0, 26, Some(4000.0));
        let qp_lo = rc.choose_frame_qp_with_cplx(PicType::P, 0, 26, Some(250.0));
        assert!(qp_hi > qp_lo, "higher complexity should raise CRF QP: hi={qp_hi} lo={qp_lo}");
    }
}
