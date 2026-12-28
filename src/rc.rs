//! Clean-room AVS3 High Profile CBR + VBV/BBV + CRF Rate Control (T/AI 109.2-2021).
//!
//! Features:
//! - Frame-level R-Q complexity tracking using AVS3's exact QP scaling (+8 QP = 2x Qstep, Table 100)
//! - Leaky-bucket BBV/VBV buffer fullness tracking with strict underflow protection
//! - Exact per-frame 90 kHz `bbv_delay` (Appendix C Method 1, Eq. C.2) with $R(n) \le R_{\max}$ guard
//! - Lookahead-driven CRF (`--crf`) with optional VBV cap (`--vbv-maxrate` / `--vbv-bufsize`)
//! - Per-picture-type (I / P / B hierarchical) target bit allocation + PIR flat-rate support
//! - Patch-local LCU-row QP adjustment helper (deterministic across `--threads 1` and `--threads N`).

use std::fs::File;
use std::io::{BufWriter, Write};

use crate::tables::frame_rate_code_to_fps;
use crate::types::{clip3, Avs3Sqh, PicType};

const RC_ALPHA: f64 = 1.25;

/// Deterministic per-frame Pass-1 statistics record for 2-pass VBR/ABR rate control.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pass1FrameStat {
    pub doi: i32,
    pub poi: i32,
    pub pic_type: PicType,
    pub temporal_id: u8,
    pub qp: i32,
    pub bytes: usize,
    pub sc_bytes: usize,
    pub cplx: f64,
}

/// Write Pass-1 statistics in strict ascending DOI order (deterministic ASCII, LF line endings).
pub fn write_pass1_stats_file(
    path: &str,
    sqh: &Avs3Sqh,
    gop_size: i32,
    intra_period: i32,
    stats: &[Pass1FrameStat],
) -> Result<(), String> {
    let file =
        File::create(path).map_err(|e| format!("failed to create 2-pass stats file '{path}': {e}"))?;
    let mut w = BufWriter::new(file);
    let fps = frame_rate_code_to_fps(sqh.frame_rate_code).max(1);
    writeln!(
        w,
        "# avs3enc-2pass v1 w={} h={} bd={} fps={} gop={} ip={}",
        sqh.horizontal_size, sqh.vertical_size, sqh.bit_depth, fps, gop_size, intra_period
    )
    .map_err(|e| format!("failed to write header to '{path}': {e}"))?;

    let mut ordered = stats.to_vec();
    ordered.sort_by_key(|s| s.doi);
    for s in &ordered {
        let pt_ch = match s.pic_type {
            PicType::I => 'I',
            PicType::P => 'P',
            PicType::B => 'B',
        };
        writeln!(
            w,
            "doi={} poi={} type={} tid={} qp={} bytes={} sc_bytes={} cplx={:.4}",
            s.doi, s.poi, pt_ch, s.temporal_id, s.qp, s.bytes, s.sc_bytes, s.cplx
        )
        .map_err(|e| format!("failed to write frame stat to '{path}': {e}"))?;
    }
    w.flush()
        .map_err(|e| format!("failed to flush 2-pass stats file '{path}': {e}"))?;
    Ok(())
}

/// Read Pass-1 statistics file robustly, ignoring `#` comments and empty lines.
pub fn read_pass1_stats_file(path: &str) -> Result<Vec<Pass1FrameStat>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read 2-pass stats file '{path}': {e}"))?;
    let mut out = Vec::new();

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line_no = line_idx + 1;
        let mut doi: Option<i32> = None;
        let mut poi: Option<i32> = None;
        let mut pic_type: Option<PicType> = None;
        let mut temporal_id: Option<u8> = None;
        let mut qp: Option<i32> = None;
        let mut bytes: Option<usize> = None;
        let mut sc_bytes: Option<usize> = None;
        let mut cplx: Option<f64> = None;

        for tok in line.split_whitespace() {
            let Some((k, v)) = tok.split_once('=') else {
                return Err(format!(
                    "malformed token '{tok}' on line {line_no} of 2-pass stats '{path}'"
                ));
            };
            match k {
                "doi" => {
                    doi = Some(v.parse::<i32>().map_err(|_| {
                        format!("invalid doi '{v}' on line {line_no} of '{path}'")
                    })?);
                }
                "poi" => {
                    poi = Some(v.parse::<i32>().map_err(|_| {
                        format!("invalid poi '{v}' on line {line_no} of '{path}'")
                    })?);
                }
                "type" => {
                    pic_type = Some(match v {
                        "I" => PicType::I,
                        "P" => PicType::P,
                        "B" => PicType::B,
                        _ => {
                            return Err(format!(
                                "invalid type '{v}' on line {line_no} of '{path}'"
                            ));
                        }
                    });
                }
                "tid" => {
                    temporal_id = Some(v.parse::<u8>().map_err(|_| {
                        format!("invalid tid '{v}' on line {line_no} of '{path}'")
                    })?);
                }
                "qp" => {
                    qp = Some(v.parse::<i32>().map_err(|_| {
                        format!("invalid qp '{v}' on line {line_no} of '{path}'")
                    })?);
                }
                "bytes" => {
                    bytes = Some(v.parse::<usize>().map_err(|_| {
                        format!("invalid bytes '{v}' on line {line_no} of '{path}'")
                    })?);
                }
                "sc_bytes" => {
                    sc_bytes = Some(v.parse::<usize>().map_err(|_| {
                        format!("invalid sc_bytes '{v}' on line {line_no} of '{path}'")
                    })?);
                }
                "cplx" => {
                    let c = v.parse::<f64>().map_err(|_| {
                        format!("invalid cplx '{v}' on line {line_no} of '{path}'")
                    })?;
                    if !c.is_finite() || c < 0.0 {
                        return Err(format!(
                            "non-finite/negative cplx '{v}' on line {line_no} of '{path}'"
                        ));
                    }
                    cplx = Some(c);
                }
                _ => {
                    return Err(format!(
                        "unknown key '{k}' on line {line_no} of 2-pass stats '{path}'"
                    ));
                }
            }
        }

        let stat = Pass1FrameStat {
            doi: doi.ok_or_else(|| format!("missing 'doi' on line {line_no} of '{path}'"))?,
            poi: poi.ok_or_else(|| format!("missing 'poi' on line {line_no} of '{path}'"))?,
            pic_type: pic_type
                .ok_or_else(|| format!("missing 'type' on line {line_no} of '{path}'"))?,
            temporal_id: temporal_id
                .ok_or_else(|| format!("missing 'tid' on line {line_no} of '{path}'"))?,
            qp: qp.ok_or_else(|| format!("missing 'qp' on line {line_no} of '{path}'"))?,
            bytes: bytes
                .ok_or_else(|| format!("missing 'bytes' on line {line_no} of '{path}'"))?,
            sc_bytes: sc_bytes
                .ok_or_else(|| format!("missing 'sc_bytes' on line {line_no} of '{path}'"))?,
            cplx: cplx.ok_or_else(|| format!("missing 'cplx' on line {line_no} of '{path}'"))?,
        };
        out.push(stat);
    }

    if out.is_empty() {
        return Err(format!("2-pass stats file '{path}' contains no frame records"));
    }
    out.sort_by_key(|s| s.doi);
    Ok(out)
}

/// Global 2-pass VBR/ABR bit allocation plan solved from Pass-1 frame complexities.
#[derive(Debug, Clone)]
pub struct TwoPassPlan {
    pub p1_cplx: Vec<f64>,
    pub target_bits: Vec<f64>,
    pub planned_qp: Vec<i32>,
    pub total_target_bits: f64,
}

impl TwoPassPlan {
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        stats: &[Pass1FrameStat],
        target_bitrate_bps: f64,
        fps: f64,
        qp_bd_offset: i32,
        min_qp: i32,
        max_qp: i32,
        intra_period: i32,
        qcomp: f64,
        vbv_enforced: bool,
        maxrate_bps: f64,
        buf_size_bits: f64,
        init_fullness_bits: f64,
    ) -> Result<Self, String> {
        if stats.is_empty() {
            return Err("cannot solve 2-pass plan from empty Pass-1 stats".to_string());
        }
        if target_bitrate_bps <= 0.0 || fps <= 0.0 {
            return Err("2-pass plan requires positive bitrate and fps".to_string());
        }

        let n = stats.len();
        let qcomp = qcomp.clamp(0.0, 1.0);
        let q_min = 2.0_f64.powf((min_qp - qp_bd_offset) as f64 / 8.0);
        let q_max = 2.0_f64.powf((max_qp - qp_bd_offset) as f64 / 8.0);

        let mut p1_cplx = Vec::with_capacity(n);
        let mut qscale_raw = Vec::with_capacity(n);
        for s in stats {
            let c = if s.cplx > 1.0 {
                s.cplx
            } else {
                let qstep = 2.0_f64.powf((s.qp - qp_bd_offset) as f64 / 8.0);
                ((s.bytes as u64 * 8).max(64) as f64) * qstep.powf(RC_ALPHA)
            }
            .max(64.0);
            let ipb_factor = match s.pic_type {
                PicType::I => {
                    if intra_period != 1 {
                        2.0_f64.powf(-2.0 / 8.0)
                    } else {
                        1.0
                    }
                }
                PicType::P => 1.0,
                PicType::B => {
                    let off = match s.temporal_id {
                        0 => 1.0,
                        1 => 2.0,
                        2 => 3.0,
                        _ => 4.0,
                    };
                    2.0_f64.powf(off / 8.0)
                }
            };
            p1_cplx.push(c);
            qscale_raw.push(c.powf((1.0 - qcomp) / RC_ALPHA) * ipb_factor);
        }

        let desired_total_bits = (n as f64) * target_bitrate_bps / fps;

        /* 60-iteration deterministic log-space bisection for global scale S */
        let eval_sum = |s_scale: f64| -> f64 {
            let mut sum = 0.0f64;
            for i in 0..n {
                let q = (s_scale * qscale_raw[i]).clamp(q_min, q_max);
                sum += p1_cplx[i] / q.powf(RC_ALPHA);
            }
            sum
        };
        let mut log_lo = -40.0_f64;
        let mut log_hi = 40.0_f64;
        for _ in 0..60 {
            let mid = 0.5 * (log_lo + log_hi);
            let s_scale = 2.0_f64.powf(mid);
            if eval_sum(s_scale) > desired_total_bits {
                log_lo = mid;
            } else {
                log_hi = mid;
            }
        }
        let s_opt = 2.0_f64.powf(0.5 * (log_lo + log_hi));

        let mut target_bits = Vec::with_capacity(n);
        for i in 0..n {
            let q = (s_opt * qscale_raw[i]).clamp(q_min, q_max);
            target_bits.push((p1_cplx[i] / q.powf(RC_ALPHA)).max(256.0));
        }

        /* Optional VBV/BBV forward leaky-bucket simulation & excess redistribution (up to 8 passes):
         * guarantees planned curve keeps bbv >= 25% and every frame <= 70% * bbv. */
        if vbv_enforced && buf_size_bits > 0.0 {
            let eff_inflow_rate = if maxrate_bps > 0.0 {
                target_bitrate_bps.min(maxrate_bps)
            } else {
                target_bitrate_bps
            };
            let inflow = (eff_inflow_rate / fps).max(256.0);
            let bbv_floor = buf_size_bits * 0.25;
            let init_bbv = init_fullness_bits.clamp(bbv_floor, buf_size_bits);

            for _ in 0..8 {
                let mut bbv = init_bbv;
                let mut excess = 0.0f64;
                let mut clamped = vec![false; n];

                for i in 0..n {
                    let cap_70 = bbv * 0.70;
                    let cap_floor = (bbv + inflow - bbv_floor).max(inflow * 0.25);
                    let frame_cap = cap_70.min(cap_floor).max(256.0);
                    if target_bits[i] > frame_cap {
                        excess += target_bits[i] - frame_cap;
                        target_bits[i] = frame_cap;
                        clamped[i] = true;
                    }
                    bbv = ((bbv - target_bits[i]).max(0.0) + inflow).min(buf_size_bits);
                }

                if excess <= 1.0 {
                    break;
                }
                let mut free_sum = 0.0f64;
                for i in 0..n {
                    if !clamped[i] {
                        free_sum += target_bits[i];
                    }
                }
                if free_sum <= 1.0 {
                    break;
                }
                let scale = 1.0 + excess / free_sum;
                for i in 0..n {
                    if !clamped[i] {
                        let max_by_qmin = (p1_cplx[i] / q_min.powf(RC_ALPHA)).max(256.0);
                        target_bits[i] = (target_bits[i] * scale).min(max_by_qmin);
                    }
                }
            }
        }

        let mut planned_qp = Vec::with_capacity(n);
        let mut total_target_bits = 0.0f64;
        for i in 0..n {
            total_target_bits += target_bits[i];
            let qstep = (p1_cplx[i] / target_bits[i].max(256.0)).powf(1.0 / RC_ALPHA);
            let qp = (qp_bd_offset as f64 + 8.0 * qstep.max(0.125).log2()).round() as i32;
            planned_qp.push(clip3(min_qp, max_qp, qp));
        }

        Ok(Self {
            p1_cplx,
            target_bits,
            planned_qp,
            total_target_bits,
        })
    }
}

#[derive(Debug, Clone)]
pub struct RateControl {
    pub enabled: bool,
    pub crf: Option<f32>,
    pub vbv_capped: bool,
    pub vbv_constrained: bool,
    pub bbv_delay_enable: bool,
    pub qcomp: f64,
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

    /* 2-Pass VBR/ABR state */
    pass1_stats: Vec<Pass1FrameStat>,
    pass2_plan: Option<TwoPassPlan>,
    pass2_idx: usize,
    pass2_planned_bits_done: f64,
    pass2_cplx_ratio: [f64; 3],
    pass2_cur_p1_cplx: f64,
    pass2_cur_planned_bits: f64,
    pass2_cur_active: bool,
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
        let vbv_constrained =
            vbv_capped || eff_bbv_delay || vbv_maxrate_kbps > 0 || vbv_bufsize_kbits > 0;

        if !is_cbr && !vbv_capped {
            return Self {
                enabled: false,
                crf: if is_crf { crf } else { None },
                vbv_capped: false,
                vbv_constrained,
                bbv_delay_enable: eff_bbv_delay,
                qcomp: 0.60,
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
                pass1_stats: Vec::new(),
                pass2_plan: None,
                pass2_idx: 0,
                pass2_planned_bits_done: 0.0,
                pass2_cplx_ratio: [1.0; 3],
                pass2_cur_p1_cplx: 0.0,
                pass2_cur_planned_bits: 0.0,
                pass2_cur_active: false,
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
            vbv_constrained,
            bbv_delay_enable: eff_bbv_delay,
            qcomp: 0.60,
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
            pass1_stats: Vec::new(),
            pass2_plan: None,
            pass2_idx: 0,
            pass2_planned_bits_done: 0.0,
            pass2_cplx_ratio: [1.0; 3],
            pass2_cur_p1_cplx: 0.0,
            pass2_cur_planned_bits: 0.0,
            pass2_cur_active: false,
        }
    }

    #[inline]
    pub fn set_qcomp(&mut self, qcomp: f32) {
        self.qcomp = (qcomp as f64).clamp(0.0, 1.0);
    }

    pub fn attach_pass2_plan(&mut self, plan: TwoPassPlan) {
        self.pass2_plan = Some(plan);
        self.pass2_idx = 0;
        self.pass2_planned_bits_done = 0.0;
        self.pass2_cplx_ratio = [1.0; 3];
        self.pass2_cur_p1_cplx = 0.0;
        self.pass2_cur_planned_bits = 0.0;
        self.pass2_cur_active = false;
        self.enabled = true;
    }

    #[inline]
    pub fn is_pass2(&self) -> bool {
        self.pass2_plan.is_some()
    }

    #[inline]
    pub fn record_pass1_stat(&mut self, stat: Pass1FrameStat) {
        self.pass1_stats.push(stat);
    }

    #[inline]
    pub fn pass1_stats(&self) -> &[Pass1FrameStat] {
        &self.pass1_stats
    }

    #[inline]
    pub fn compute_frame_cplx(&self, actual_qp: i32, actual_bytes: usize) -> f64 {
        let actual_bits = (actual_bytes as u64) * 8;
        (actual_bits.max(64) as f64) * self.qp_to_qstep(actual_qp).powf(RC_ALPHA)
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
                /* AVS3 exact +8 QP = 2x Qstep scaling with configurable qcomp (default 0.60) */
                let qcomp = self.qcomp;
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

        /* 2-Pass VBR/ABR global plan with closed-loop drift & cross-preset EMA tracking */
        if let Some(ref plan) = self.pass2_plan {
            if self.pass2_idx < plan.target_bits.len() {
                let i = self.pass2_idx;
                let ti = Self::pic_type_idx(pic_type);
                let planned_bits = plan.target_bits[i];
                let p1_c = plan.p1_cplx[i];

                let rem_actual = (plan.total_target_bits - (self.total_bits as f64)).max(256.0);
                let rem_planned =
                    (plan.total_target_bits - self.pass2_planned_bits_done).max(256.0);
                let drift_scale = (rem_actual / rem_planned).clamp(0.45, 2.20);

                let mut target_bits = (planned_bits * drift_scale).max(256.0);
                if self.vbv_constrained || self.vbv_capped || self.bbv_delay_enable {
                    let max_safe_bits =
                        (self.bbv_level * 0.70).max(self.avg_bits_per_frame * 0.25);
                    target_bits = target_bits.min(max_safe_bits).max(256.0);
                }
                self.cur_target_bits = target_bits;

                let eff_cplx = (p1_c * self.pass2_cplx_ratio[ti]).max(64.0);
                let desired_qstep = (eff_cplx / target_bits).powf(1.0 / RC_ALPHA);
                let mut qp = self.qstep_to_qp(desired_qstep).round() as i32;

                if (self.vbv_constrained || self.vbv_capped || self.bbv_delay_enable)
                    && self.buf_size_bits > 0.0
                    && self.bbv_level < self.buf_size_bits * 0.25
                    && self.has_last_qp[ti]
                {
                    qp = qp.max(self.last_qp[ti] + 1);
                }

                qp = clip3(self.min_qp, self.max_qp, qp);
                self.cur_frame_qp = qp;
                self.pass2_cur_p1_cplx = p1_c;
                self.pass2_cur_planned_bits = planned_bits;
                self.pass2_cur_active = true;
                return qp;
            }
            self.pass2_cur_active = false;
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
        let cur_cplx = (actual_bits.max(64) as f64) * qstep.powf(RC_ALPHA);
        if self.has_cplx[ti] {
            self.cplx[ti] = 0.65 * self.cplx[ti] + 0.35 * cur_cplx;
        } else {
            self.cplx[ti] = cur_cplx;
            self.has_cplx[ti] = true;
        }
        self.last_qp[ti] = actual_qp;
        self.has_last_qp[ti] = true;

        if self.pass2_cur_active {
            let obs_ratio = (cur_cplx / self.pass2_cur_p1_cplx.max(64.0)).clamp(0.25, 4.0);
            self.pass2_cplx_ratio[ti] = 0.70 * self.pass2_cplx_ratio[ti] + 0.30 * obs_ratio;
            self.pass2_planned_bits_done += self.pass2_cur_planned_bits;
            self.pass2_idx += 1;
            self.pass2_cur_active = false;
        }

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

    #[test]
    fn test_rc_2pass_stats_roundtrip() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 320;
        cfg.height = 192;
        cfg.fps = 30;
        let sqh = sqh_init(&cfg).unwrap();

        let stats = vec![
            Pass1FrameStat {
                doi: 0,
                poi: 0,
                pic_type: PicType::I,
                temporal_id: 0,
                qp: 28,
                bytes: 4200,
                sc_bytes: 4165,
                cplx: 543210.125,
            },
            Pass1FrameStat {
                doi: 1,
                poi: 4,
                pic_type: PicType::B,
                temporal_id: 0,
                qp: 29,
                bytes: 1850,
                sc_bytes: 1846,
                cplx: 267890.5,
            },
            Pass1FrameStat {
                doi: 2,
                poi: 2,
                pic_type: PicType::B,
                temporal_id: 1,
                qp: 30,
                bytes: 1120,
                sc_bytes: 1116,
                cplx: 179012.25,
            },
            Pass1FrameStat {
                doi: 3,
                poi: 1,
                pic_type: PicType::P,
                temporal_id: 0,
                qp: 31,
                bytes: 980,
                sc_bytes: 976,
                cplx: 165432.0,
            },
        ];

        let tmp_dir = std::env::temp_dir();
        let path = tmp_dir.join(format!("avs3_2pass_rt_{}.log", std::process::id()));
        let path_s = path.to_string_lossy().into_owned();
        write_pass1_stats_file(&path_s, &sqh, 4, 32, &stats).expect("write stats");
        let loaded = read_pass1_stats_file(&path_s).expect("read stats");
        assert_eq!(loaded.len(), stats.len());
        for (a, b) in stats.iter().zip(loaded.iter()) {
            assert_eq!(a.doi, b.doi);
            assert_eq!(a.poi, b.poi);
            assert_eq!(a.pic_type, b.pic_type);
            assert_eq!(a.temporal_id, b.temporal_id);
            assert_eq!(a.qp, b.qp);
            assert_eq!(a.bytes, b.bytes);
            assert_eq!(a.sc_bytes, b.sc_bytes);
            assert!((a.cplx - b.cplx).abs() < 1e-3);
        }
        let _ = std::fs::remove_file(&path);

        /* Error handling on missing and malformed files */
        let missing = tmp_dir.join("avs3_nonexistent_2pass_stats_xyz.log");
        assert!(read_pass1_stats_file(&missing.to_string_lossy()).is_err());

        let bad_path = tmp_dir.join(format!("avs3_2pass_bad_{}.log", std::process::id()));
        std::fs::write(&bad_path, "# header\ndoi=0 poi=0 type=X tid=0 qp=28 bytes=100 sc_bytes=96 cplx=10.0\n")
            .unwrap();
        assert!(read_pass1_stats_file(&bad_path.to_string_lossy()).is_err());
        let _ = std::fs::remove_file(&bad_path);
    }

    #[test]
    fn test_rc_2pass_global_allocation_and_convergence() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 320;
        cfg.height = 192;
        cfg.fps = 30;
        cfg.bitrate_kbps = 600;
        cfg.vbv_maxrate_kbps = 600;
        cfg.vbv_bufsize_kbits = 600;
        cfg.intra_period = 30;
        let sqh = sqh_init(&cfg).unwrap();

        /* 60-frame two-segment sequence: frames 0..30 low complexity, 30..60 high complexity (4x) */
        let mut p1_stats = Vec::with_capacity(60);
        for f in 0..60usize {
            let pt = if f % 30 == 0 { PicType::I } else { PicType::P };
            let cplx = if f < 30 {
                if pt == PicType::I { 220_000.0 } else { 75_000.0 }
            } else if pt == PicType::I {
                760_000.0
            } else {
                300_000.0
            };
            let p1_qp = 30;
            let qstep = 2.0_f64.powf(p1_qp as f64 / 8.0);
            let bytes = ((cplx / qstep.powf(RC_ALPHA)) / 8.0).round().max(16.0) as usize;
            p1_stats.push(Pass1FrameStat {
                doi: f as i32,
                poi: f as i32,
                pic_type: pt,
                temporal_id: 0,
                qp: p1_qp,
                bytes,
                sc_bytes: bytes.saturating_sub(4),
                cplx,
            });
        }

        /* Verify BOTH matched efficiency (1.0x) and cross-preset efficiency bias (0.8x) */
        for eff_bias in [1.0_f64, 0.80_f64] {
            let mut rc = RateControl::new_with_crf(
                &sqh,
                cfg.bitrate_kbps,
                None,
                cfg.vbv_maxrate_kbps,
                cfg.vbv_bufsize_kbits,
                cfg.intra_period,
                false,
                false,
                true,
                30,
            );
            rc.set_qcomp(0.60);
            let plan = TwoPassPlan::solve(
                &p1_stats,
                rc.bitrate_bps,
                rc.fps,
                rc.qp_bd_offset,
                rc.min_qp,
                rc.max_qp,
                rc.intra_period,
                rc.qcomp,
                true,
                rc.maxrate_bps,
                rc.buf_size_bits,
                rc.bbv_level,
            )
            .expect("solve 2-pass plan");

            let low_plan_bits: f64 = plan.target_bits[1..30].iter().sum();
            let hi_plan_bits: f64 = plan.target_bits[31..60].iter().sum();
            assert!(
                hi_plan_bits > low_plan_bits * 1.4,
                "high-complexity segment must receive significantly more planned bits ({hi_plan_bits:.0} vs {low_plan_bits:.0})"
            );

            rc.attach_pass2_plan(plan);
            let mut low_bits = 0u64;
            let mut hi_bits = 0u64;
            let mut qps = Vec::with_capacity(60);

            for (f, st) in p1_stats.iter().enumerate() {
                let qp = rc.choose_frame_qp(st.pic_type, st.temporal_id, 30);
                qps.push(qp);
                let qstep = rc.qp_to_qstep(qp);
                let sim_bits = ((st.cplx * eff_bias) / qstep.powf(RC_ALPHA)).max(256.0);
                let sim_bytes = (sim_bits / 8.0).round() as usize;
                rc.update_after_frame(st.pic_type, qp, sim_bytes);
                if f > 0 && f < 30 {
                    low_bits += (sim_bytes as u64) * 8;
                } else if f > 30 {
                    hi_bits += (sim_bytes as u64) * 8;
                }
            }

            assert_eq!(rc.underflow_cnt, 0, "BBV must not underflow (bias={eff_bias})");
            let avg_kbps = (rc.total_bits as f64) * 30.0 / (rc.total_frames as f64) / 1000.0;
            let rel_err = (avg_kbps - 600.0).abs() / 600.0;
            assert!(
                rel_err < 0.03,
                "Pass-2 bitrate convergence > 3% (bias={eff_bias}): got {avg_kbps:.2} kbps (err={:.2}%)",
                rel_err * 100.0
            );
            assert!(
                (hi_bits as f64) > (low_bits as f64) * 1.3,
                "high-complexity segment should receive more actual bits ({hi_bits} vs {low_bits})"
            );
            /* Within each steady P-frame segment, adjacent P-frame QP transitions stay smooth */
            for w in qps[3..29].windows(2) {
                assert!((w[1] - w[0]).abs() <= 2, "unsmoothed QP jump in low segment: {w:?}");
            }
            for w in qps[33..59].windows(2) {
                assert!((w[1] - w[0]).abs() <= 2, "unsmoothed QP jump in high segment: {w:?}");
            }
        }
    }
}
