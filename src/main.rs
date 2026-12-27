#![forbid(unsafe_code)]

use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::process::ExitCode;
use std::time::Instant;

use avs3_hp_encoder::bitstream::Bitstream;
use avs3_hp_encoder::encoder::Avs3Encoder;
use avs3_hp_encoder::hls::{compute_auto_patch_grid, write_seq_end};
use avs3_hp_encoder::md5::md5_pic;
use avs3_hp_encoder::preset::{
    apply_preset_to_cfg, resolve_threads, Preset, PresetParams, Tune,
};
use avs3_hp_encoder::simd::{active_dsp_tier, cpu_caps, set_simd_enabled};
use avs3_hp_encoder::tables::{
    find_level_by_id, fps_to_frame_rate_code, frame_rate_code_to_fps, select_level_id_with_bbv,
};
use avs3_hp_encoder::types::{
    Avs3Cfg, Avs3Pic, PicType, AVS3_MAX_INTRA_HMVP_CAND, AVS3_MAX_PATCHES, AVS3_PROFILE_HIGH_10,
    AVS3_PROFILE_HIGH_8,
};
use avs3_hp_encoder::yuv_io::{yuv_read_frame, yuv_write_frame};

fn print_help(prog: &str) {
    println!(
        "AVS3 High Profile Clean-Room Encoder (T/AI 109.2-2021, 0x30 / 0x32, Pure Safe Rust)\n\
Usage: {prog} -i <in.yuv> -o <out.avs3> -w <W> -h <H> [options]\n\
\n\
Required:\n\
  -i <path>            Input planar YUV420p file\n\
  -o <path>            Output AVS3 High Profile bitstream\n\
  -w <int>             Frame width (even, pixels)\n\
  -h <int>             Frame height (even, pixels)\n\
\n\
Options:\n\
  -r <path>            Output reconstructed planar YUV420p file\n\
  -d <8|10>            Bit depth (default: 8)\n\
  -f <int>             Max frames to encode (default: 0 = all)\n\
  --profile <0x30|0x32> Profile ID (default: auto from -d)\n\
  --level <hex>        Level ID (default: auto per Appendix B)\n\
  --fps <int>          Frame rate (default: 30)\n\
  --qp <int>           Base QP (default: 32)\n\
  --cb-qp-delta <int>  Cb QP delta [-16..16] (default: 0)\n\
  --cr-qp-delta <int>  Cr QP delta [-16..16] (default: 0)\n\
  --intra-period <int> Intra period (1=AI, >1=Inter, default: 1)\n\
  --gop <int>          GOP size (1=AI/LD-P, 4|8|16=RA-B, default: 1)\n\
  --lcu <32|64|128>    LCU size (default: 128)\n\
  --dbf <0|1>          Deblocking filter enable (default: 1)\n\
  --dbf-type <0|1>     Deblocking filter type: 0=std, 1=improved (default: 1)\n\
  --patch-cols <int>   Uniform patch columns (default: 1)\n\
  --patch-rows <int>   Uniform patch rows (default: 1)\n\
  --cross-patch-lf <0|1> Cross-patch loop filter (default: 0)\n\
  --cudqp <0|1>        CU-level delta QP (default: 0)\n\
  --tscpm <0|1>        Enhanced TSCPM chroma intra prediction (default: 0)\n\
  --ist <0|1>          Implicit selection transform (default: 0)\n\
  --sbt <0|1>          Sub-block transform for inter CUs (default: 0)\n\
  --esao <0|1>         Enhanced Sample Adaptive Offset filter (default: 0)\n\
  --ccsao <0|1>        Cross-Component Sample Adaptive Offset filter (default: 0)\n\
  --alf <0|1>          Adaptive Loop Filter (default: 0)\n\
  --ealf <0|1>         Enhanced Adaptive Loop Filter, implies --alf 1 (default: 0)\n\
  --hmvp <0..8>        HMVP candidate count (default: auto)\n\
  --amvr <0|1>         Adaptive Motion Vector Resolution (default: 0)\n\
  --emvr <0|1>         Extended Motion Vector Resolution via HMVP (default: 0, slow+: 1)\n\
  --umve <0|1>         Ultimate Motion Vector Expression (default: 0)\n\
  --umve-step-set <0|1> UMVE step table: 0=5-step, 1=8-step (default: 0, scc: 1)\n\
  --wq <0|1>           Weighted Quantization Matrix (alias: --weight-quant, default: 0)\n\
  --wq-data-idx <0|1|2> WQM source: 0=default/SQH, 1=parametric, 2=PicHdr custom (default: 0)\n\
  --wq-model <0|1|2>   Parametric WQM model (default: 0)\n\
  --wq-param-idx <0|1|2> Parametric WQM preset: 0=default, 1=delta1, 2=delta2 (default: 0)\n\
  --wq-seq-custom <0|1> Emit custom WQM in SQH when --wq-data-idx 0 (default: 0)\n\
  --smvd <0|1>         Symmetric Motion Vector Difference for B-frames (default: 0)\n\
  --bgc <0|1>          Bi-directional Gradient Correction for Bi-Inter CUs (default: 0)\n\
  --bio <0|1>          Bi-directional Optical Flow for B-frames (default: 0)\n\
  --dmvr <0|1>         Decoder-side Motion Vector Refinement for B-frames (default: 0)\n\
  --obmc <0|1>         Overlapped Block Motion Compensation for B-frames (default: 0)\n\
  --awp <0|1>          Angular Weighted Prediction for Inter Skip/Direct (default: 0)\n\
  --affine <0|1>       4-parameter Affine motion compensation (default: 0)\n\
  --rdoq <0|1>         Rate-Distortion Optimized Quantization (default: 0)\n\
  --ibc <0|1>          Intra Block Copy for screen content (default: 0, scc: 1)\n\
  --isc <0|1>          Intra String Copy (Ordinary String) for screen content (default: 0, scc: 1)\n\
  --isc-evs <0|1>      ISC EVS/UBVS non-ordinary string submode (implies --isc 1 unless --isc 0, default: 0)\n\
  --intra-hmvp <0..12> Intra HMVP candidate count for IBC/ISC (default: 12 when IBC/ISC on)\n\
  --preset <name>      Preset: ultrafast|superfast|veryfast|fast|medium|slow|\n\
                               veryslow|placebo or zl-<name> (default: medium)\n\
  --tune <name>        Tune: default | zerolatency | scc | zl-scc (default: default)\n\
  --threads <0..N>     Patch worker threads: 0=auto, 1=single (default: 0)\n\
  --simd <0|1>         Runtime AVX2 SIMD acceleration (default: 1)\n\
  --bitrate <kbps>     Target CBR bitrate in kbps, 0=CQP/CRF (default: 0)\n\
  --crf <float>        Constant Rate Factor quality mode (mutually exclusive with --bitrate)\n\
  --cutree <0|1>       CU-tree adaptive QP via lookahead (default: 1 with --crf on non-ZL Inter)\n\
  --lookahead <0..40>  Lookahead frame depth (default: preset lookahead when --crf/--cutree)\n\
  --bbv-delay <0|1>    Emit exact 90kHz bbv_delay in picture headers (default: 1 with --bitrate)\n\
  --vbv-maxrate <kbps> Max VBV/BBV bitrate in kbps, 0=bitrate (default: 0)\n\
  --vbv-bufsize <kb>   BBV buffer size in kbits, 0=auto (default: 0)\n\
  --intra-refresh <0|1> Periodic Intra Refresh rolling column wave (default: 0)\n\
  --scenecut <0..100>  Scenecut detection sensitivity (0=off, default: 40 on veryfast..placebo)\n\
  --dynamic-gop <0|1>  Adaptively close RA-B Mini-GOP on scenecut/keyframe (default: scenecut > 0)\n\
  --repeat-headers <0|1> Emit 0xB0 SQH before every intra frame (default: 0, zl: 1)\n\
  --md5 <0|1>          Emit 0xB2 picture MD5 user_data + print digest (default: 0)\n\
  -v, --verbose        Verbose per-frame output\n\
  --help               Show this help"
    );
}

fn parse_int_arg(s: &str) -> Result<i32, String> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        i32::from_str_radix(hex, 16).map_err(|_| format!("invalid hex integer '{s}'"))
    } else {
        trimmed
            .parse::<i32>()
            .map_err(|_| format!("invalid integer '{s}'"))
    }
}

fn parse_f32_arg(s: &str) -> Result<f32, String> {
    let v = s
        .trim()
        .parse::<f32>()
        .map_err(|_| format!("invalid float '{s}'"))?;
    if !v.is_finite() {
        return Err(format!("non-finite float '{s}'"));
    }
    Ok(v)
}

fn write_recon_and_stats(
    fp_rec: &mut Option<BufWriter<File>>,
    rec: &Avs3Pic,
    sample_bd: i32,
    print_md5: bool,
) -> Result<(), String> {
    if let Some(w) = fp_rec.as_mut() {
        yuv_write_frame(w, rec, sample_bd)
            .map_err(|e| format!("failed to write recon frame POI={}: {e}", rec.poi))?;
    }
    if print_md5 {
        let md5 = md5_pic(rec, sample_bd);
        print!("  Recon POI={} MD5=", rec.poi);
        for b in md5 {
            print!("{b:02x}");
        }
        println!();
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let prog = args.first().map(|s| s.as_str()).unwrap_or("avs3enc");

    let mut in_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut rec_path: Option<String> = None;

    let mut cfg = Avs3Cfg::default();
    cfg.width = 0;
    cfg.height = 0;

    let mut req_preset: Option<Preset> = None;
    let mut req_tune: Option<Tune> = None;
    let mut d_explicit = false;
    let mut opt_intra_period: Option<i32> = None;
    let mut opt_gop_size: Option<i32> = None;
    let mut opt_dbf: Option<bool> = None;
    let mut opt_patch_cols: Option<usize> = None;
    let mut opt_patch_rows: Option<usize> = None;
    let mut opt_cross_patch_lf: Option<bool> = None;
    let mut opt_cudqp: Option<bool> = None;
    let mut opt_hmvp: Option<usize> = None;
    let mut opt_tscpm: Option<bool> = None;
    let mut opt_ist: Option<bool> = None;
    let mut opt_sbt: Option<bool> = None;
    let mut opt_md5: Option<bool> = None;
    let mut opt_intra_refresh: Option<bool> = None;
    let mut opt_scenecut: Option<u32> = None;
    let mut opt_dynamic_gop: Option<bool> = None;
    let mut opt_repeat_headers: Option<bool> = None;
    let mut opt_amvr: Option<bool> = None;
    let mut opt_emvr: Option<bool> = None;
    let mut opt_wq: Option<bool> = None;
    let mut opt_wq_data_idx: Option<u8> = None;
    let mut opt_wq_model: Option<u8> = None;
    let mut opt_wq_param_idx: Option<u8> = None;
    let mut opt_wq_seq_custom: Option<bool> = None;
    let mut opt_umve: Option<bool> = None;
    let mut opt_umve_step_set: Option<u8> = None;
    let mut opt_ibc: Option<bool> = None;
    let mut opt_isc: Option<bool> = None;
    let mut opt_isc_evs: Option<bool> = None;
    let mut opt_intra_hmvp: Option<usize> = None;
    let mut opt_crf: Option<f32> = None;
    let mut opt_cutree: Option<bool> = None;
    let mut opt_lookahead: Option<usize> = None;
    let mut opt_bbv_delay: Option<bool> = None;
    let mut opt_rdoq: Option<bool> = None;
    let mut opt_smvd: Option<bool> = None;
    let mut opt_esao: Option<bool> = None;
    let mut opt_alf: Option<bool> = None;
    let mut opt_ealf: Option<bool> = None;
    let mut opt_awp: Option<bool> = None;
    let mut opt_affine: Option<bool> = None;
    let mut opt_ccsao: Option<bool> = None;
    let mut opt_bgc: Option<bool> = None;
    let mut opt_bio: Option<bool> = None;
    let mut opt_dmvr: Option<bool> = None;
    let mut opt_obmc: Option<bool> = None;

    let mut i = 1usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--help" || arg == "-?" {
            print_help(prog);
            return Ok(());
        } else if arg == "-v" || arg == "--verbose" {
            cfg.verbose = true;
            i += 1;
            continue;
        }

        if i + 1 >= args.len() {
            return Err(format!("missing value for option '{arg}'"));
        }
        let val = args[i + 1].as_str();
        i += 2;

        match arg {
            "-i" => in_path = Some(val.to_string()),
            "-o" => out_path = Some(val.to_string()),
            "-r" => rec_path = Some(val.to_string()),
            "-w" => {
                let v = parse_int_arg(val)?;
                if v <= 0 {
                    return Err("width must be positive".to_string());
                }
                cfg.width = v as usize;
            }
            "-h" => {
                let v = parse_int_arg(val)?;
                if v <= 0 {
                    return Err("height must be positive".to_string());
                }
                cfg.height = v as usize;
            }
            "-d" => {
                let v = parse_int_arg(val)?;
                cfg.bit_depth = v;
                cfg.sample_precision = v;
                d_explicit = true;
            }
            "-f" => {
                let v = parse_int_arg(val)?;
                if v < 0 {
                    return Err("frames must be >= 0".to_string());
                }
                cfg.num_frames = v as usize;
            }
            "--profile" => cfg.profile_id = parse_int_arg(val)? as u8,
            "--level" => cfg.level_id = parse_int_arg(val)? as u8,
            "--fps" => {
                cfg.fps = parse_int_arg(val)?;
                cfg.frame_rate_code = fps_to_frame_rate_code(cfg.fps);
            }
            "--qp" => cfg.qp = parse_int_arg(val)?,
            "--cb-qp-delta" => cfg.cb_qp_delta = parse_int_arg(val)?,
            "--cr-qp-delta" => cfg.cr_qp_delta = parse_int_arg(val)?,
            "--intra-period" => opt_intra_period = Some(parse_int_arg(val)?),
            "--gop" => opt_gop_size = Some(parse_int_arg(val)?),
            "--lcu" => cfg.lcu_size = parse_int_arg(val)?.max(0) as usize,
            "--dbf" => opt_dbf = Some(parse_int_arg(val)? != 0),
            "--dbf-type" => cfg.dbf_type = if parse_int_arg(val)? != 0 { 1 } else { 0 },
            "--patch-cols" => opt_patch_cols = Some(parse_int_arg(val)?.max(1) as usize),
            "--patch-rows" => opt_patch_rows = Some(parse_int_arg(val)?.max(1) as usize),
            "--cross-patch-lf" => opt_cross_patch_lf = Some(parse_int_arg(val)? != 0),
            "--cudqp" => opt_cudqp = Some(parse_int_arg(val)? != 0),
            "--hmvp" => opt_hmvp = Some(parse_int_arg(val)?.max(0) as usize),
            "--tscpm" => opt_tscpm = Some(parse_int_arg(val)? != 0),
            "--ist" => opt_ist = Some(parse_int_arg(val)? != 0),
            "--sbt" => opt_sbt = Some(parse_int_arg(val)? != 0),
            "--esao" => opt_esao = Some(parse_int_arg(val)? != 0),
            "--ccsao" => opt_ccsao = Some(parse_int_arg(val)? != 0),
            "--alf" => opt_alf = Some(parse_int_arg(val)? != 0),
            "--ealf" => opt_ealf = Some(parse_int_arg(val)? != 0),
            "--md5" => opt_md5 = Some(parse_int_arg(val)? != 0),
            "--preset" => req_preset = Some(Preset::parse(val)?),
            "--tune" => req_tune = Some(Tune::parse(val)?),
            "--threads" => {
                let v = parse_int_arg(val)?;
                if v < 0 {
                    return Err("--threads must be >= 0".to_string());
                }
                cfg.threads = v as usize;
            }
            "--simd" => cfg.simd_enable = parse_int_arg(val)? != 0,
            "--bitrate" => {
                let v = parse_int_arg(val)?;
                if v < 0 {
                    return Err("--bitrate must be >= 0".to_string());
                }
                cfg.bitrate_kbps = v as u32;
            }
            "--crf" => opt_crf = Some(parse_f32_arg(val)?),
            "--cutree" => opt_cutree = Some(parse_int_arg(val)? != 0),
            "--lookahead" => {
                let v = parse_int_arg(val)?;
                if !(0..=40).contains(&v) {
                    return Err("--lookahead must be in 0..=40".to_string());
                }
                opt_lookahead = Some(v as usize);
            }
            "--bbv-delay" => opt_bbv_delay = Some(parse_int_arg(val)? != 0),
            "--vbv-maxrate" => {
                let v = parse_int_arg(val)?;
                if v < 0 {
                    return Err("--vbv-maxrate must be >= 0".to_string());
                }
                cfg.vbv_maxrate_kbps = v as u32;
            }
            "--vbv-bufsize" => {
                let v = parse_int_arg(val)?;
                if v < 0 {
                    return Err("--vbv-bufsize must be >= 0".to_string());
                }
                cfg.vbv_bufsize_kbits = v as u32;
            }
            "--intra-refresh" => opt_intra_refresh = Some(parse_int_arg(val)? != 0),
            "--scenecut" => {
                let v = parse_int_arg(val)?;
                if !(0..=100).contains(&v) {
                    return Err("--scenecut must be in 0..=100".to_string());
                }
                opt_scenecut = Some(v as u32);
            }
            "--dynamic-gop" => opt_dynamic_gop = Some(parse_int_arg(val)? != 0),
            "--repeat-headers" => opt_repeat_headers = Some(parse_int_arg(val)? != 0),
            "--amvr" => opt_amvr = Some(parse_int_arg(val)? != 0),
            "--emvr" => opt_emvr = Some(parse_int_arg(val)? != 0),
            "--wq" | "--weight-quant" => opt_wq = Some(parse_int_arg(val)? != 0),
            "--wq-data-idx" => {
                let v = parse_int_arg(val)?;
                if !(0..=2).contains(&v) {
                    return Err("--wq-data-idx must be 0, 1, or 2".to_string());
                }
                opt_wq_data_idx = Some(v as u8);
            }
            "--wq-model" => {
                let v = parse_int_arg(val)?;
                if !(0..=2).contains(&v) {
                    return Err("--wq-model must be 0, 1, or 2".to_string());
                }
                opt_wq_model = Some(v as u8);
            }
            "--wq-param-idx" => {
                let v = parse_int_arg(val)?;
                if !(0..=2).contains(&v) {
                    return Err("--wq-param-idx must be 0, 1, or 2".to_string());
                }
                opt_wq_param_idx = Some(v as u8);
            }
            "--wq-seq-custom" => opt_wq_seq_custom = Some(parse_int_arg(val)? != 0),
            "--umve" => opt_umve = Some(parse_int_arg(val)? != 0),
            "--umve-step-set" => {
                let v = parse_int_arg(val)?;
                if v != 0 && v != 1 {
                    return Err("--umve-step-set must be 0 or 1".to_string());
                }
                opt_umve_step_set = Some(v as u8);
            }
            "--ibc" => opt_ibc = Some(parse_int_arg(val)? != 0),
            "--isc" => opt_isc = Some(parse_int_arg(val)? != 0),
            "--isc-evs" => opt_isc_evs = Some(parse_int_arg(val)? != 0),
            "--rdoq" => opt_rdoq = Some(parse_int_arg(val)? != 0),
            "--smvd" => opt_smvd = Some(parse_int_arg(val)? != 0),
            "--bgc" => opt_bgc = Some(parse_int_arg(val)? != 0),
            "--bio" => opt_bio = Some(parse_int_arg(val)? != 0),
            "--dmvr" => opt_dmvr = Some(parse_int_arg(val)? != 0),
            "--obmc" => opt_obmc = Some(parse_int_arg(val)? != 0),
            "--awp" => opt_awp = Some(parse_int_arg(val)? != 0),
            "--affine" => opt_affine = Some(parse_int_arg(val)? != 0),
            "--intra-hmvp" => {
                let v = parse_int_arg(val)?;
                if v < 0 || v > AVS3_MAX_INTRA_HMVP_CAND as i32 {
                    return Err(format!(
                        "--intra-hmvp must be in 0..={AVS3_MAX_INTRA_HMVP_CAND}"
                    ));
                }
                opt_intra_hmvp = Some(v as usize);
            }
            _ => return Err(format!("unknown option '{arg}'")),
        }
    }

    let in_path = in_path.ok_or("-i, -o, -w, and -h are required. Use --help for usage.")?;
    let out_path = out_path.ok_or("-i, -o, -w, and -h are required. Use --help for usage.")?;
    if cfg.width == 0 || cfg.height == 0 {
        return Err("-i, -o, -w, and -h are required. Use --help for usage.".to_string());
    }

    if !d_explicit && cfg.profile_id == AVS3_PROFILE_HIGH_10 {
        cfg.bit_depth = 10;
        cfg.sample_precision = 10;
    }
    if cfg.profile_id == 0 {
        cfg.profile_id = if cfg.bit_depth == 10 {
            AVS3_PROFILE_HIGH_10
        } else {
            AVS3_PROFILE_HIGH_8
        };
    }

    /* Apply preset & tune defaults (only if explicitly selected, preserving M1-M3 defaults) */
    if req_preset.is_some() || req_tune.is_some() {
        let p = req_preset.unwrap_or(Preset::Medium);
        let t = req_tune.unwrap_or(Tune::Default);
        apply_preset_to_cfg(&mut cfg, p, t);
    }

    /* Apply explicit CLI overrides on top of preset/default settings */
    if let Some(v) = opt_intra_period {
        cfg.intra_period = v;
    }
    if let Some(v) = opt_gop_size {
        if !matches!(v, 1 | 4 | 8 | 16) {
            return Err(format!("invalid --gop {v} (expected 1, 4, 8, or 16)"));
        }
        cfg.gop_size = v;
    }
    if let Some(v) = opt_dbf {
        cfg.dbf_enable = v;
    }
    if let Some(v) = opt_patch_cols {
        cfg.patch_cols = v;
    }
    if let Some(v) = opt_patch_rows {
        cfg.patch_rows = v;
    }
    if let Some(v) = opt_cross_patch_lf {
        cfg.cross_patch_lf = v;
    }
    if let Some(v) = opt_cudqp {
        cfg.cudqp_enable = v;
    }
    if let Some(v) = opt_tscpm {
        cfg.tscpm_enable = v;
    }
    if let Some(v) = opt_ist {
        cfg.ist_enable = v;
    }
    if let Some(v) = opt_sbt {
        cfg.sbt_enable = v;
    }
    if let Some(v) = opt_md5 {
        cfg.emit_md5 = v;
    }
    if let Some(v) = opt_intra_refresh {
        cfg.intra_refresh = v;
    }
    if let Some(v) = opt_scenecut {
        cfg.scenecut_thresh = v;
    }
    if cfg.intra_period == 1 || cfg.intra_refresh {
        cfg.scenecut_thresh = 0;
    }
    cfg.dynamic_gop = opt_dynamic_gop.unwrap_or(cfg.scenecut_thresh > 0);
    if let Some(v) = opt_repeat_headers {
        cfg.repeat_headers = v;
    }
    if let Some(v) = opt_amvr {
        cfg.amvr_enable = v;
    }
    if let Some(v) = opt_emvr {
        cfg.emvr_enable = v;
    }
    if let Some(v) = opt_wq {
        cfg.weight_quant_enable = v;
    }
    if let Some(v) = opt_wq_data_idx {
        cfg.weight_quant_data_index = v;
    }
    if let Some(v) = opt_wq_model {
        cfg.weight_quant_model = v;
    }
    if let Some(v) = opt_wq_param_idx {
        cfg.weight_quant_param_index = v;
    }
    if let Some(v) = opt_wq_seq_custom {
        cfg.load_seq_weight_quant_data = v;
    }
    if let Some(v) = opt_umve {
        cfg.umve_enable = v;
    }
    if let Some(v) = opt_umve_step_set {
        cfg.umve_step_set = v;
    }
    if let Some(v) = opt_ibc {
        cfg.ibc_enable = v;
    }
    if let Some(v) = opt_isc {
        cfg.isc_enable = v;
    }
    if let Some(v) = opt_isc_evs {
        cfg.isc_evs_enable = v;
        if v && opt_isc.is_none() {
            cfg.isc_enable = true;
        }
    }
    if let Some(v) = opt_intra_hmvp {
        cfg.num_intra_hmvp_cand = v;
    } else if opt_ibc.is_some() || opt_isc.is_some() || opt_isc_evs.is_some() {
        cfg.num_intra_hmvp_cand = if cfg.ibc_enable || cfg.isc_enable {
            AVS3_MAX_INTRA_HMVP_CAND
        } else {
            0
        };
    }
    if let Some(v) = opt_rdoq {
        cfg.rdoq_enable = v;
    }
    if let Some(v) = opt_smvd {
        cfg.smvd_enable = v;
    }
    if let Some(v) = opt_esao {
        cfg.esao_enable = v;
    }
    if let Some(v) = opt_alf {
        cfg.alf_enable = v;
        if !v && opt_ealf.is_none() {
            cfg.ealf_enable = false;
        }
    }
    if let Some(v) = opt_ealf {
        cfg.ealf_enable = v;
        if v {
            cfg.alf_enable = true;
        }
    }
    if cfg.ealf_enable {
        cfg.alf_enable = true;
    }
    if let Some(v) = opt_awp {
        cfg.awp_enable = v;
    }
    if let Some(v) = opt_affine {
        cfg.affine_enable = v;
    }
    if let Some(v) = opt_ccsao {
        cfg.ccsao_enable = v;
    }
    if let Some(v) = opt_bgc {
        cfg.bgc_enable = v;
    }
    if let Some(v) = opt_bio {
        cfg.bio_enable = v;
    }
    if let Some(v) = opt_dmvr {
        cfg.dmvr_enable = v;
    }
    if let Some(v) = opt_obmc {
        cfg.obmc_enable = v;
    }
    if let Some(crf_val) = opt_crf {
        if cfg.bitrate_kbps > 0 {
            return Err("--crf cannot be combined with --bitrate > 0".to_string());
        }
        let max_crf = if cfg.bit_depth == 10 { 79.0 } else { 63.0 };
        if !(0.0..=max_crf).contains(&crf_val) {
            return Err(format!(
                "--crf {crf_val} out of valid range [0.0..={max_crf}] for {}-bit",
                cfg.bit_depth
            ));
        }
        cfg.crf = Some(crf_val);
    }

    cfg.low_delay = !(cfg.intra_period != 1 && cfg.gop_size > 1);
    if opt_smvd.is_none() && (cfg.low_delay || cfg.intra_period == 1) {
        cfg.smvd_enable = false;
    }
    if opt_bgc.is_none() && (cfg.low_delay || cfg.intra_period == 1) {
        cfg.bgc_enable = false;
    }
    if opt_bio.is_none() && (cfg.low_delay || cfg.intra_period == 1) {
        cfg.bio_enable = false;
    }
    if opt_dmvr.is_none() && (cfg.low_delay || cfg.intra_period == 1) {
        cfg.dmvr_enable = false;
    }
    if opt_obmc.is_none() && (cfg.low_delay || cfg.intra_period == 1) {
        cfg.obmc_enable = false;
    }
    if opt_awp.is_none() && cfg.intra_period == 1 {
        cfg.awp_enable = false;
    }
    if opt_affine.is_none() && cfg.intra_period == 1 {
        cfg.affine_enable = false;
    }
    if let Some(v) = opt_hmvp {
        cfg.num_hmvp_cand = v;
    } else {
        cfg.num_hmvp_cand = if cfg.intra_period == 1 { 0 } else { 8 };
    }

    let is_zl_mode = cfg.preset.is_zerolatency() || cfg.tune.is_zerolatency();
    let is_ai_mode = cfg.intra_period == 1;
    let preset_params = PresetParams::from_preset(cfg.preset, cfg.tune);

    if is_zl_mode || is_ai_mode {
        cfg.cutree = false;
        cfg.lookahead = 0;
    } else {
        let mut want_cutree = opt_cutree.unwrap_or(cfg.crf.is_some());
        if want_cutree {
            if opt_cudqp == Some(false) {
                eprintln!("Warning: --cudqp 0 disables --cutree");
                want_cutree = false;
            } else {
                cfg.cudqp_enable = true;
            }
        }
        cfg.cutree = want_cutree;
        cfg.lookahead = if let Some(la) = opt_lookahead {
            la
        } else if cfg.crf.is_some() || cfg.cutree {
            preset_params.default_lookahead
        } else {
            0
        };
    }

    cfg.bbv_delay_enable = opt_bbv_delay.unwrap_or(cfg.bitrate_kbps > 0);

    /* Auto-configure multi-patch grid when threading > 1 and no explicit patch grid was set */
    let eff_threads = resolve_threads(cfg.threads);
    if preset_params.auto_patch_for_mt
        && eff_threads > 1
        && opt_patch_cols.is_none()
        && opt_patch_rows.is_none()
    {
        let lcu_sz = match cfg.lcu_size {
            32 | 64 | 128 => cfg.lcu_size,
            _ => 128,
        };
        let pic_w_lcu = (cfg.width + lcu_sz - 1) / lcu_sz;
        let pic_h_lcu = (cfg.height + lcu_sz - 1) / lcu_sz;
        let fps = if cfg.fps > 0 { cfg.fps } else { 30 };
        let target_bps = u64::from(cfg.bitrate_kbps.max(cfg.vbv_maxrate_kbps)) * 1000;
        let req_bbv_bits = cfg.vbv_bufsize_kbits.saturating_mul(1000);
        let lvl_id = if cfg.level_id != 0 {
            cfg.level_id
        } else {
            select_level_id_with_bbv(cfg.width, cfg.height, fps, 1, target_bps, req_bbv_bits)
        };
        let max_p = find_level_by_id(lvl_id)
            .map_or(AVS3_MAX_PATCHES, |l| l.max_patches)
            .min(AVS3_MAX_PATCHES);
        let (cols, rows) = compute_auto_patch_grid(pic_w_lcu, pic_h_lcu, eff_threads, max_p);
        cfg.patch_cols = cols;
        cfg.patch_rows = rows;
    }

    set_simd_enabled(cfg.simd_enable);

    let mut fp_in = BufReader::new(
        File::open(&in_path).map_err(|e| format!("cannot open input YUV '{in_path}': {e}"))?,
    );
    let mut fp_out = BufWriter::new(
        File::create(&out_path)
            .map_err(|e| format!("cannot open output bitstream '{out_path}': {e}"))?,
    );
    let mut fp_rec = match rec_path {
        Some(ref p) => Some(BufWriter::new(
            File::create(p).map_err(|e| format!("cannot open recon YUV '{p}': {e}"))?,
        )),
        None => None,
    };

    let mut enc = Avs3Encoder::new(&cfg)?;
    let sqh = enc.sqh().clone();
    let sample_bd = sqh.sample_bit_depth;

    if cfg.verbose {
        let rc_desc = if let Some(c) = cfg.crf {
            if cfg.vbv_maxrate_kbps > 0 || cfg.vbv_bufsize_kbits > 0 {
                format!("CRF={c:.1}(VBV)")
            } else {
                format!("CRF={c:.1}")
            }
        } else if cfg.bitrate_kbps > 0 {
            format!("CBR={}k", cfg.bitrate_kbps)
        } else {
            format!("CQP={}", cfg.qp)
        };
        println!(
            "Config: {}x{} {}-bit profile=0x{:02x} level=0x{:02x} preset={} threads={} patches={}x{} {} cutree={} lookahead={} bbv_delay={} rdoq={}({}) prune={} mtt={} cache={} smvd={} esao={} ccsao={} alf={} ealf={} awp={} affine={} bgc={} bio={} dmvr={} obmc={} ibc={} isc={} isc_evs={} emvr={} wq={}(d={},m={},p={},sc={}) sc={} dgop={}",
            cfg.width,
            cfg.height,
            sqh.bit_depth,
            sqh.profile_id,
            sqh.level_id,
            cfg.preset.name(),
            eff_threads,
            sqh.num_patch_cols,
            sqh.num_patch_rows,
            rc_desc,
            u8::from(cfg.cutree),
            cfg.lookahead,
            u8::from(cfg.bbv_delay_enable),
            u8::from(cfg.rdoq_enable),
            preset_params.resolve_rdoq_mode(cfg.rdoq_enable).as_str(),
            preset_params.tree_prune_level,
            preset_params.mtt_max_depth,
            u8::from(preset_params.cu_cache_enable),
            u8::from(cfg.smvd_enable),
            u8::from(cfg.esao_enable),
            u8::from(cfg.ccsao_enable),
            u8::from(cfg.alf_enable),
            u8::from(cfg.ealf_enable),
            u8::from(cfg.awp_enable),
            u8::from(cfg.affine_enable),
            u8::from(cfg.bgc_enable),
            u8::from(cfg.bio_enable),
            u8::from(cfg.dmvr_enable),
            u8::from(cfg.obmc_enable),
            u8::from(cfg.ibc_enable),
            u8::from(cfg.isc_enable),
            u8::from(cfg.isc_evs_enable),
            u8::from(cfg.emvr_enable),
            u8::from(cfg.weight_quant_enable),
            cfg.weight_quant_data_index,
            cfg.weight_quant_model,
            cfg.weight_quant_param_index,
            u8::from(cfg.load_seq_weight_quant_data),
            cfg.scenecut_thresh,
            u8::from(cfg.dynamic_gop)
        );
        let caps = cpu_caps();
        println!(
            "DSP: tier={} sse42={} popcnt={} bmi1={} bmi2={} avx2={} avxvnni={} avxvnniint8={} avxvnniint16={} gfni={}",
            active_dsp_tier().as_str(),
            u8::from(caps.sse42),
            u8::from(caps.popcnt),
            u8::from(caps.bmi1),
            u8::from(caps.bmi2),
            u8::from(caps.avx2),
            u8::from(caps.avxvnni),
            u8::from(caps.avxvnniint8),
            u8::from(caps.avxvnniint16),
            u8::from(caps.gfni)
        );
    }

    let mut in_pic = Avs3Pic::new(cfg.width, cfg.height, sqh.lcu_size, sqh.bit_depth, false);
    let out_cap = (sqh.pic_width_in_luma * sqh.pic_height_in_luma * 6).max(4 << 20);
    let mut out_buf: Vec<u8> = Vec::with_capacity(out_cap);

    let mut frames_read = 0usize;
    let mut frames_encoded = 0usize;
    let mut recon_written = 0usize;
    let mut total_bytes = 0u64;
    let mut frame_times_ms: Vec<f64> = Vec::new();
    let enc_start = Instant::now();

    loop {
        if cfg.num_frames > 0 && frames_read >= cfg.num_frames {
            break;
        }
        let got = yuv_read_frame(&mut fp_in, &mut in_pic, sample_bd)
            .map_err(|e| format!("failed reading frame {frames_read} from '{in_path}': {e}"))?;
        if !got {
            break;
        }
        in_pic.poi = frames_read as i32;
        frames_read += 1;

        let f_t0 = Instant::now();
        if let Some(stat) = enc.encode(Some(&in_pic), &mut out_buf)? {
            let f_ms = f_t0.elapsed().as_secs_f64() * 1000.0;
            if !out_buf.is_empty() {
                fp_out
                    .write_all(&out_buf)
                    .map_err(|e| format!("failed writing bitstream: {e}"))?;
                if cfg.flush_per_frame {
                    fp_out
                        .flush()
                        .map_err(|e| format!("failed flushing bitstream: {e}"))?;
                }
                total_bytes += out_buf.len() as u64;
                frames_encoded += 1;
                frame_times_ms.push(f_ms);
                if cfg.verbose {
                    let pt = match stat.pic_type {
                        PicType::I => "I",
                        PicType::P => "P",
                        PicType::B => "B",
                    };
                    println!(
                        "Frame DOI={} POI={} Type={} QP={} Bytes={} Time={:.2}ms",
                        stat.doi,
                        stat.poi,
                        pt,
                        stat.qp,
                        out_buf.len(),
                        f_ms
                    );
                }
            }
        }
        while let Some(rec) = enc.pop_recon(false) {
            write_recon_and_stats(&mut fp_rec, rec, sample_bd, cfg.emit_md5)?;
            recon_written += 1;
        }
        if cfg.flush_per_frame {
            if let Some(w) = fp_rec.as_mut() {
                w.flush()
                    .map_err(|e| format!("failed flushing recon YUV: {e}"))?;
            }
        }
    }

    /* Flush buffered reordered frames (RA-B GOPs) */
    loop {
        let f_t0 = Instant::now();
        match enc.encode(None, &mut out_buf)? {
            Some(stat) => {
                let f_ms = f_t0.elapsed().as_secs_f64() * 1000.0;
                if !out_buf.is_empty() {
                    fp_out
                        .write_all(&out_buf)
                        .map_err(|e| format!("failed writing flushed bitstream: {e}"))?;
                    if cfg.flush_per_frame {
                        fp_out
                            .flush()
                            .map_err(|e| format!("failed flushing bitstream: {e}"))?;
                    }
                    total_bytes += out_buf.len() as u64;
                    frames_encoded += 1;
                    frame_times_ms.push(f_ms);
                    if cfg.verbose {
                        let pt = match stat.pic_type {
                            PicType::I => "I",
                            PicType::P => "P",
                            PicType::B => "B",
                        };
                        println!(
                            "Frame DOI={} POI={} Type={} QP={} Bytes={} Time={:.2}ms",
                            stat.doi,
                            stat.poi,
                            pt,
                            stat.qp,
                            out_buf.len(),
                            f_ms
                        );
                    }
                }
                while let Some(rec) = enc.pop_recon(false) {
                    write_recon_and_stats(&mut fp_rec, rec, sample_bd, cfg.emit_md5)?;
                    recon_written += 1;
                }
                if cfg.flush_per_frame {
                    if let Some(w) = fp_rec.as_mut() {
                        w.flush()
                            .map_err(|e| format!("failed flushing recon YUV: {e}"))?;
                    }
                }
            }
            None => break,
        }
    }

    /* Drain any remaining un-output DPB frames in ascending POI order */
    while let Some(rec) = enc.pop_recon(true) {
        write_recon_and_stats(&mut fp_rec, rec, sample_bd, cfg.emit_md5)?;
        recon_written += 1;
    }

    /* Emit Sequence End Code 00 00 01 B1 */
    {
        let mut bs = Bitstream::with_capacity(8);
        write_seq_end(&mut bs);
        fp_out
            .write_all(bs.as_slice())
            .map_err(|e| format!("failed writing sequence end code: {e}"))?;
        total_bytes += bs.byte_count() as u64;
    }

    fp_out
        .flush()
        .map_err(|e| format!("failed flushing bitstream: {e}"))?;
    if let Some(w) = fp_rec.as_mut() {
        w.flush()
            .map_err(|e| format!("failed flushing recon YUV: {e}"))?;
    }

    let elapsed = enc_start.elapsed();
    let elapsed_s = elapsed.as_secs_f64();
    let elapsed_ms = elapsed_s * 1000.0;
    let enc_fps = if elapsed_s > 0.0 && frames_encoded > 0 {
        (frames_encoded as f64) / elapsed_s
    } else {
        0.0
    };
    let avg_ms = if frames_encoded > 0 {
        elapsed_ms / (frames_encoded as f64)
    } else {
        0.0
    };
    let p99_ms = if frame_times_ms.is_empty() {
        0.0
    } else {
        frame_times_ms.sort_by(|a, b| a.total_cmp(b));
        let idx = ((frame_times_ms.len() as f64) * 0.99).ceil() as usize;
        frame_times_ms[idx.saturating_sub(1).min(frame_times_ms.len() - 1)]
    };

    let fps = frame_rate_code_to_fps(sqh.frame_rate_code) as f64;
    let kbps = if frames_encoded > 0 {
        (total_bytes as f64) * 8.0 * fps / (frames_encoded as f64) / 1000.0
    } else {
        0.0
    };
    println!(
        "Encoded {} frames ({}x{}, {}-bit, profile=0x{:02x}, level=0x{:02x}, preset={}, threads={}): {} bytes ({:.2} kbps), recon={} frames, time={:.1} ms ({:.2} fps, avg={:.2} ms/f, p99={:.2} ms/f)",
        frames_encoded,
        cfg.width,
        cfg.height,
        sqh.bit_depth,
        sqh.profile_id,
        sqh.level_id,
        cfg.preset.name(),
        eff_threads,
        total_bytes,
        kbps,
        recon_written,
        elapsed_ms,
        enc_fps,
        avg_ms,
        p99_ms
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("Error: {msg}");
            ExitCode::FAILURE
        }
    }
}
