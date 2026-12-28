#![forbid(unsafe_code)]

use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::process::ExitCode;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};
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
    find_level_by_id, fps_ratio_to_frame_rate_code, fps_to_frame_rate_code,
    frame_rate_code_to_fps, select_level_id_with_bbv,
};
use avs3_hp_encoder::types::{
    clip3, Avs3Cfg, Avs3Pic, Pel, PicType, AVS3_MAX_INTRA_HMVP_CAND, AVS3_MAX_PATCHES,
    AVS3_PROFILE_HIGH_10, AVS3_PROFILE_HIGH_8,
};
use avs3_hp_encoder::yuv_io::{detect_and_open_input, y4m_read_frame, yuv_read_frame, yuv_write_frame};

const ASYNC_PREFETCH_DEPTH: usize = 4;
const ASYNC_WRITE_QUEUE_DEPTH: usize = 8;

#[inline]
fn log_line(to_stderr: bool, msg: &str) {
    if to_stderr {
        eprintln!("{msg}");
    } else {
        println!("{msg}");
    }
}

fn print_help(prog: &str) {
    println!(
        "AVS3 High Profile Clean-Room Encoder (T/AI 109.2-2021, 0x30 / 0x32, Pure Safe Rust)\n\
Usage: {prog} -i <in.yuv> -o <out.avs3> -w <W> -h <H> [options]\n\
\n\
Required:\n\
  -i <path|->          Input planar YUV420p or Y4M file ('-' for stdin)\n\
  -o <path|->          Output AVS3 High Profile bitstream ('-' for stdout; logs go to stderr)\n\
  -w <int>             Frame width (even, pixels; auto-detected for Y4M)\n\
  -h <int>             Frame height (even, pixels; auto-detected for Y4M)\n\
\n\
Options:\n\
  -r <path>            Output reconstructed planar YUV420p file ('-' not allowed)\n\
  -d <8|10>            Bit depth (default: auto from Y4M, else 8)\n\
  --y4m <0|1>          Force YUV4MPEG2 input parser (default: auto from .y4m or magic)\n\
  -f <int>             Max frames to encode (default: 0 = all)\n\
  --profile <0x30|0x32> Profile ID (default: auto from -d)\n\
  --level <hex>        Level ID (default: auto per Appendix B)\n\
  --fps <int>          Frame rate (default: 30)\n\
  --qp <int>           Base QP (default: 32)\n\
  --cb-qp-delta <int>  Cb QP delta [-16..16] (default: 0)\n\
  --cr-qp-delta <int>  Cr QP delta [-16..16] (default: 0)\n\
  --chroma-qp-offset <int> Base Cb/Cr QP offset [-16..16] (overridden by --cb/--cr-qp-delta)\n\
  --chroma-qp-adapt <0|1> Saturation-adaptive per-frame chroma QP (default: 1 on medium+)\n\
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
  --tune <name>        Tune: default | zerolatency | scc | zl-scc | psnr | zl-psnr (default: default)\n\
  --aq-mode <0|1|2|3>  Spatial AQ mode: 0=off, 1=VAQ, 2=Auto-VAQ, 3=Auto-VAQ+Dark (default: preset)\n\
  --aq-strength <float> Spatial AQ strength [0.0..3.0] (default: 1.0)\n\
  --psy-rd <float>     Psy-RD energy preservation strength [0.0..5.0] (default: preset)\n\
  --psy-rdoq <float>   Psy-RDOQ strength [0.0..10.0] (default: preset)\n\
  --pass <0|1|2>       2-pass VBR/ABR: 0=1-pass, 1=write stats, 2=global alloc (default: 0)\n\
  --stats <path>       2-pass stats file path (default: avs3_2pass.log when --pass > 0)\n\
  --qcomp <0.0..1.0>   Quantizer curve compression for CRF/2-pass (default: 0.60)\n\
  --threads <0..N>     Patch worker threads: 0=auto, 1=single (default: 0)\n\
  --row-mt <0|1>       LCU-row wavefront parallelism inside single patch (default: 1 on superfast+, 0 on ultrafast)\n\
  --frame-threads <0|1> Lossless frame-level parallelism for AI & RA-B (default: 1 universal, 0 zerolatency)\n\
  --async-io <0|1>     Async input prefetch & output writer threads (default: 1 universal, 0 zerolatency)\n\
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

fn pack_plane_bytes(
    dst: &mut [u8],
    src: &[Pel],
    origin: usize,
    stride: usize,
    w: usize,
    h: usize,
    pic_bd: i32,
    sample_bd: i32,
) {
    let shift = if pic_bd > sample_bd {
        pic_bd - sample_bd
    } else {
        0
    };
    let round_off = if shift > 0 { 1 << (shift - 1) } else { 0 };
    let max_val = (1i32 << sample_bd) - 1;
    if sample_bd <= 8 {
        for y in 0..h {
            let row = &src[origin + y * stride..origin + y * stride + w];
            let out_row = &mut dst[y * w..(y + 1) * w];
            if shift > 0 {
                for x in 0..w {
                    let v = ((row[x] as i32) + round_off) >> shift;
                    out_row[x] = clip3(0, max_val, v) as u8;
                }
            } else {
                for x in 0..w {
                    out_row[x] = clip3(0, max_val, row[x] as i32) as u8;
                }
            }
        }
    } else {
        let row_bytes = w * 2;
        for y in 0..h {
            let row = &src[origin + y * stride..origin + y * stride + w];
            let out_row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
            for x in 0..w {
                let v = clip3(0, max_val, row[x] as i32) as u16;
                let le = v.to_le_bytes();
                out_row[2 * x] = le[0];
                out_row[2 * x + 1] = le[1];
            }
        }
    }
}

fn pack_pic_yuv_bytes(dst: &mut Vec<u8>, pic: &Avs3Pic, sample_bd: i32) {
    let bpp = if sample_bd <= 8 { 1usize } else { 2usize };
    let cw = pic.width >> 1;
    let ch = pic.height >> 1;
    let y_bytes = pic.width * pic.height * bpp;
    let c_bytes = cw * ch * bpp;
    let total = y_bytes + 2 * c_bytes;
    dst.resize(total, 0);
    let (y_dst, uv_dst) = dst.split_at_mut(y_bytes);
    let (u_dst, v_dst) = uv_dst.split_at_mut(c_bytes);
    pack_plane_bytes(
        y_dst,
        &pic.y_buf,
        pic.y_origin,
        pic.stride_y,
        pic.width,
        pic.height,
        pic.bit_depth,
        sample_bd,
    );
    pack_plane_bytes(
        u_dst,
        &pic.u_buf,
        pic.c_origin,
        pic.stride_c,
        cw,
        ch,
        pic.bit_depth,
        sample_bd,
    );
    pack_plane_bytes(
        v_dst,
        &pic.v_buf,
        pic.c_origin,
        pic.stride_c,
        cw,
        ch,
        pic.bit_depth,
        sample_bd,
    );
}

struct AsyncReader {
    filled_rx: Option<Receiver<Result<Avs3Pic, String>>>,
    empty_tx: Option<SyncSender<Avs3Pic>>,
    handle: Option<JoinHandle<()>>,
}

impl AsyncReader {
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        mut reader: Box<dyn Read + Send>,
        is_y4m: bool,
        in_path: String,
        width: usize,
        height: usize,
        lcu_size: usize,
        bit_depth: i32,
        sample_bd: i32,
        max_frames: usize,
    ) -> Result<Self, String> {
        let (filled_tx, filled_rx) =
            mpsc::sync_channel::<Result<Avs3Pic, String>>(ASYNC_PREFETCH_DEPTH);
        let (empty_tx, empty_rx) = mpsc::sync_channel::<Avs3Pic>(ASYNC_PREFETCH_DEPTH);
        for _ in 0..ASYNC_PREFETCH_DEPTH {
            let pic = Avs3Pic::new(width, height, lcu_size, bit_depth, false);
            empty_tx
                .send(pic)
                .map_err(|_| "failed initializing async input prefetch pool".to_string())?;
        }
        let handle = thread::Builder::new()
            .name("avs3-in-prefetch".to_string())
            .spawn(move || {
                let mut read_idx = 0usize;
                loop {
                    if max_frames > 0 && read_idx >= max_frames {
                        break;
                    }
                    let Ok(mut pic) = empty_rx.recv() else {
                        break;
                    };
                    let read_res = if is_y4m {
                        y4m_read_frame(&mut reader, &mut pic, sample_bd)
                    } else {
                        yuv_read_frame(&mut reader, &mut pic, sample_bd)
                    };
                    match read_res {
                        Ok(true) => {
                            pic.poi = read_idx as i32;
                            read_idx += 1;
                            if filled_tx.send(Ok(pic)).is_err() {
                                break;
                            }
                        }
                        Ok(false) => break,
                        Err(e) => {
                            let _ = filled_tx.send(Err(format!(
                                "failed reading frame {read_idx} from '{in_path}': {e}"
                            )));
                            break;
                        }
                    }
                }
            })
            .map_err(|e| format!("failed spawning async input prefetch thread: {e}"))?;
        Ok(Self {
            filled_rx: Some(filled_rx),
            empty_tx: Some(empty_tx),
            handle: Some(handle),
        })
    }

    fn next_frame(&mut self) -> Result<Option<Avs3Pic>, String> {
        let Some(rx) = self.filled_rx.as_ref() else {
            return Ok(None);
        };
        match rx.recv() {
            Ok(Ok(pic)) => Ok(Some(pic)),
            Ok(Err(e)) => Err(e),
            Err(_) => Ok(None),
        }
    }

    fn recycle(&mut self, pic: Avs3Pic) {
        if let Some(tx) = self.empty_tx.as_ref() {
            let _ = tx.send(pic);
        }
    }

    fn finish(&mut self) -> Result<(), String> {
        drop(self.empty_tx.take());
        drop(self.filled_rx.take());
        if let Some(h) = self.handle.take() {
            h.join()
                .map_err(|_| "async input prefetch thread panicked".to_string())?;
        }
        Ok(())
    }
}

impl Drop for AsyncReader {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

enum WriteCmd {
    Bitstream(Vec<u8>),
    Recon(Vec<u8>, i32),
}

struct AsyncWriter {
    cmd_tx: Option<SyncSender<WriteCmd>>,
    bs_free_rx: Receiver<Vec<u8>>,
    rec_free_rx: Receiver<Vec<u8>>,
    handle: Option<JoinHandle<Result<(), String>>>,
}

impl AsyncWriter {
    fn spawn(
        mut fp_out: BufWriter<Box<dyn Write + Send>>,
        mut fp_rec: Option<BufWriter<File>>,
    ) -> Result<Self, String> {
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<WriteCmd>(ASYNC_WRITE_QUEUE_DEPTH);
        let (bs_free_tx, bs_free_rx) =
            mpsc::sync_channel::<Vec<u8>>(ASYNC_WRITE_QUEUE_DEPTH + 2);
        let (rec_free_tx, rec_free_rx) =
            mpsc::sync_channel::<Vec<u8>>(ASYNC_WRITE_QUEUE_DEPTH + 2);
        let handle = thread::Builder::new()
            .name("avs3-out-writer".to_string())
            .spawn(move || -> Result<(), String> {
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        WriteCmd::Bitstream(mut buf) => {
                            if !buf.is_empty() {
                                fp_out
                                    .write_all(&buf)
                                    .map_err(|e| format!("failed writing bitstream: {e}"))?;
                            }
                            buf.clear();
                            let _ = bs_free_tx.try_send(buf);
                        }
                        WriteCmd::Recon(mut buf, poi) => {
                            if let Some(w) = fp_rec.as_mut() {
                                w.write_all(&buf).map_err(|e| {
                                    format!("failed to write recon frame POI={poi}: {e}")
                                })?;
                            }
                            buf.clear();
                            let _ = rec_free_tx.try_send(buf);
                        }
                    }
                }
                fp_out
                    .flush()
                    .map_err(|e| format!("failed flushing bitstream: {e}"))?;
                if let Some(w) = fp_rec.as_mut() {
                    w.flush()
                        .map_err(|e| format!("failed flushing recon YUV: {e}"))?;
                }
                Ok(())
            })
            .map_err(|e| format!("failed spawning async output writer thread: {e}"))?;
        Ok(Self {
            cmd_tx: Some(cmd_tx),
            bs_free_rx,
            rec_free_rx,
            handle: Some(handle),
        })
    }

    fn take_bs_buf(&self, hint_cap: usize) -> Vec<u8> {
        self.bs_free_rx
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(hint_cap))
    }

    fn take_rec_buf(&self, hint_cap: usize) -> Vec<u8> {
        self.rec_free_rx
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(hint_cap))
    }

    fn send_cmd(&mut self, cmd: WriteCmd) -> Result<(), String> {
        let Some(tx) = self.cmd_tx.as_ref() else {
            return Err("output writer thread already closed".to_string());
        };
        if tx.send(cmd).is_err() {
            self.finish()?;
            return Err("output writer thread exited unexpectedly".to_string());
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), String> {
        drop(self.cmd_tx.take());
        if let Some(h) = self.handle.take() {
            return h
                .join()
                .map_err(|_| "async output writer thread panicked".to_string())?;
        }
        Ok(())
    }
}

impl Drop for AsyncWriter {
    fn drop(&mut self) {
        drop(self.cmd_tx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn write_bitstream_chunk(
    sync_out: &mut Option<BufWriter<Box<dyn Write + Send>>>,
    async_out: &mut Option<AsyncWriter>,
    out_buf: &mut Vec<u8>,
    flush_per_frame: bool,
    err_ctx: &str,
) -> Result<(), String> {
    if let Some(aw) = async_out.as_mut() {
        let hint = out_buf.len().max(256 << 10);
        let next_buf = aw.take_bs_buf(hint);
        let filled = std::mem::replace(out_buf, next_buf);
        aw.send_cmd(WriteCmd::Bitstream(filled))?;
    } else if let Some(w) = sync_out.as_mut() {
        w.write_all(out_buf)
            .map_err(|e| format!("{err_ctx}: {e}"))?;
        if flush_per_frame {
            w.flush()
                .map_err(|e| format!("failed flushing bitstream: {e}"))?;
        }
    }
    Ok(())
}

fn write_recon_and_stats(
    sync_rec: &mut Option<BufWriter<File>>,
    async_out: &mut Option<AsyncWriter>,
    has_rec: bool,
    rec: &Avs3Pic,
    sample_bd: i32,
    print_md5: bool,
    log_to_stderr: bool,
) -> Result<(), String> {
    if has_rec {
        if let Some(aw) = async_out.as_mut() {
            let bpp = if sample_bd <= 8 { 1usize } else { 2usize };
            let frame_bytes = (rec.width * rec.height + 2 * (rec.width >> 1) * (rec.height >> 1)) * bpp;
            let mut buf = aw.take_rec_buf(frame_bytes);
            pack_pic_yuv_bytes(&mut buf, rec, sample_bd);
            aw.send_cmd(WriteCmd::Recon(buf, rec.poi))?;
        } else if let Some(w) = sync_rec.as_mut() {
            yuv_write_frame(w, rec, sample_bd)
                .map_err(|e| format!("failed to write recon frame POI={}: {e}", rec.poi))?;
        }
    }
    if print_md5 {
        let md5 = md5_pic(rec, sample_bd);
        let mut line = format!("  Recon POI={} MD5=", rec.poi);
        for b in md5 {
            line.push_str(&format!("{b:02x}"));
        }
        log_line(log_to_stderr, &line);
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
    let mut w_explicit = false;
    let mut h_explicit = false;
    let mut fps_explicit = false;
    let mut profile_explicit = false;
    let mut opt_y4m: Option<bool> = None;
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
    let mut opt_aq_mode: Option<u8> = None;
    let mut opt_aq_strength: Option<f32> = None;
    let mut opt_psy_rd: Option<f32> = None;
    let mut opt_psy_rdoq: Option<f32> = None;
    let mut opt_pass: Option<u8> = None;
    let mut opt_stats: Option<String> = None;
    let mut opt_qcomp: Option<f32> = None;
    let mut opt_chroma_qp_offset: Option<i32> = None;
    let mut opt_cb_qp_delta: Option<i32> = None;
    let mut opt_cr_qp_delta: Option<i32> = None;
    let mut opt_chroma_qp_adapt: Option<bool> = None;
    let mut opt_row_mt: Option<bool> = None;
    let mut opt_frame_threads: Option<bool> = None;
    let mut opt_async_io: Option<bool> = None;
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
                w_explicit = true;
            }
            "-h" => {
                let v = parse_int_arg(val)?;
                if v <= 0 {
                    return Err("height must be positive".to_string());
                }
                cfg.height = v as usize;
                h_explicit = true;
            }
            "-d" => {
                let v = parse_int_arg(val)?;
                cfg.bit_depth = v;
                cfg.sample_precision = v;
                d_explicit = true;
            }
            "--y4m" => opt_y4m = Some(parse_int_arg(val)? != 0),
            "-f" => {
                let v = parse_int_arg(val)?;
                if v < 0 {
                    return Err("frames must be >= 0".to_string());
                }
                cfg.num_frames = v as usize;
            }
            "--profile" => {
                cfg.profile_id = parse_int_arg(val)? as u8;
                profile_explicit = true;
            }
            "--level" => cfg.level_id = parse_int_arg(val)? as u8,
            "--fps" => {
                cfg.fps = parse_int_arg(val)?;
                cfg.frame_rate_code = fps_to_frame_rate_code(cfg.fps);
                fps_explicit = true;
            }
            "--qp" => cfg.qp = parse_int_arg(val)?,
            "--cb-qp-delta" => {
                let v = parse_int_arg(val)?;
                if !(-16..=16).contains(&v) {
                    return Err(format!("--cb-qp-delta {v} out of valid range [-16..=16]"));
                }
                opt_cb_qp_delta = Some(v);
            }
            "--cr-qp-delta" => {
                let v = parse_int_arg(val)?;
                if !(-16..=16).contains(&v) {
                    return Err(format!("--cr-qp-delta {v} out of valid range [-16..=16]"));
                }
                opt_cr_qp_delta = Some(v);
            }
            "--chroma-qp-offset" => {
                let v = parse_int_arg(val)?;
                if !(-16..=16).contains(&v) {
                    return Err(format!(
                        "--chroma-qp-offset {v} out of valid range [-16..=16]"
                    ));
                }
                opt_chroma_qp_offset = Some(v);
            }
            "--chroma-qp-adapt" => opt_chroma_qp_adapt = Some(parse_int_arg(val)? != 0),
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
            "--row-mt" => opt_row_mt = Some(parse_int_arg(val)? != 0),
            "--frame-threads" => opt_frame_threads = Some(parse_int_arg(val)? != 0),
            "--async-io" => opt_async_io = Some(parse_int_arg(val)? != 0),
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
            "--aq-mode" => {
                let v = parse_int_arg(val)?;
                if !(0..=3).contains(&v) {
                    return Err("--aq-mode must be in 0..=3".to_string());
                }
                opt_aq_mode = Some(v as u8);
            }
            "--aq-strength" => {
                let v = parse_f32_arg(val)?;
                if !(0.0..=3.0).contains(&v) {
                    return Err(format!("--aq-strength {v} out of valid range [0.0..=3.0]"));
                }
                opt_aq_strength = Some(v);
            }
            "--psy-rd" => {
                let v = parse_f32_arg(val)?;
                if !(0.0..=5.0).contains(&v) {
                    return Err(format!("--psy-rd {v} out of valid range [0.0..=5.0]"));
                }
                opt_psy_rd = Some(v);
            }
            "--psy-rdoq" => {
                let v = parse_f32_arg(val)?;
                if !(0.0..=10.0).contains(&v) {
                    return Err(format!("--psy-rdoq {v} out of valid range [0.0..=10.0]"));
                }
                opt_psy_rdoq = Some(v);
            }
            "--pass" => {
                let v = parse_int_arg(val)?;
                if !(0..=2).contains(&v) {
                    return Err("--pass must be 0, 1, or 2".to_string());
                }
                opt_pass = Some(v as u8);
            }
            "--stats" => opt_stats = Some(val.to_string()),
            "--qcomp" => {
                let v = parse_f32_arg(val)?;
                if !(0.0..=1.0).contains(&v) {
                    return Err(format!("--qcomp {v} out of valid range [0.0..=1.0]"));
                }
                opt_qcomp = Some(v);
            }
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

    let in_path = in_path.ok_or("-i and -o are required. Use --help for usage.")?;
    let out_path = out_path.ok_or("-i and -o are required. Use --help for usage.")?;
    if rec_path.as_deref() == Some("-") {
        return Err("-r - is not supported (reconstructed YUV cannot share stdout)".to_string());
    }
    let in_is_stdin = in_path == "-";
    let out_is_stdout = out_path == "-";

    let raw_in: Box<dyn Read + Send> = if in_is_stdin {
        Box::new(std::io::stdin())
    } else {
        Box::new(File::open(&in_path).map_err(|e| format!("cannot open input '{in_path}': {e}"))?)
    };
    let buf_in = BufReader::new(raw_in);
    let path_hint = if in_is_stdin {
        None
    } else {
        Some(in_path.as_str())
    };
    let (in_reader, y4m_hdr) = detect_and_open_input(buf_in, opt_y4m, path_hint)?;
    let is_y4m = y4m_hdr.is_some();

    if let Some(ref hdr) = y4m_hdr {
        if w_explicit && cfg.width != hdr.width {
            return Err(format!(
                "width mismatch: -w {} conflicts with Y4M header W{}",
                cfg.width, hdr.width
            ));
        }
        if h_explicit && cfg.height != hdr.height {
            return Err(format!(
                "height mismatch: -h {} conflicts with Y4M header H{}",
                cfg.height, hdr.height
            ));
        }
        cfg.width = hdr.width;
        cfg.height = hdr.height;
        if d_explicit {
            if cfg.bit_depth < hdr.bit_depth {
                return Err(format!(
                    "bit depth mismatch: -d {} is smaller than Y4M sample bit depth {}",
                    cfg.bit_depth, hdr.bit_depth
                ));
            }
            cfg.sample_precision = hdr.bit_depth;
        } else if !profile_explicit {
            cfg.bit_depth = hdr.bit_depth;
            cfg.sample_precision = hdr.bit_depth;
        } else {
            let prof_bd = if cfg.profile_id == AVS3_PROFILE_HIGH_10 {
                10
            } else {
                8
            };
            if prof_bd < hdr.bit_depth {
                return Err(format!(
                    "profile 0x{:02x} ({}-bit) is smaller than Y4M sample bit depth {}",
                    cfg.profile_id, prof_bd, hdr.bit_depth
                ));
            }
            cfg.bit_depth = prof_bd;
            cfg.sample_precision = hdr.bit_depth;
        }
        if !fps_explicit && hdr.fps_num > 0 && hdr.fps_den > 0 {
            let (fps_i, frc) = fps_ratio_to_frame_rate_code(hdr.fps_num, hdr.fps_den);
            cfg.fps = fps_i;
            cfg.frame_rate_code = frc;
        }
    } else if cfg.width == 0 || cfg.height == 0 {
        return Err(
            "raw YUV input requires -w and -h (> 0); provide dimensions or use a .y4m stream"
                .to_string(),
        );
    }

    if !is_y4m && !d_explicit && cfg.profile_id == AVS3_PROFILE_HIGH_10 {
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

    if let Some(v) = opt_aq_mode {
        cfg.aq_mode = v;
    }
    if let Some(v) = opt_aq_strength {
        cfg.aq_strength = v;
    }
    if let Some(v) = opt_psy_rd {
        cfg.psy_rd = v;
    }
    if let Some(v) = opt_psy_rdoq {
        cfg.psy_rdoq = v;
    }
    if let Some(v) = opt_chroma_qp_offset {
        cfg.cb_qp_delta = v;
        cfg.cr_qp_delta = v;
    }
    if let Some(v) = opt_cb_qp_delta {
        cfg.cb_qp_delta = v;
    }
    if let Some(v) = opt_cr_qp_delta {
        cfg.cr_qp_delta = v;
    }
    if let Some(v) = opt_chroma_qp_adapt {
        cfg.chroma_qp_adapt = v;
    }
    if let Some(v) = opt_row_mt {
        cfg.row_mt = v;
    }
    if let Some(v) = opt_frame_threads {
        cfg.frame_threads = v;
    }
    if let Some(v) = opt_async_io {
        cfg.async_io = v;
    }
    if cfg.flush_per_frame {
        cfg.frame_threads = false;
        cfg.async_io = false;
    }
    if let Some(v) = opt_qcomp {
        cfg.qcomp = v;
    }
    if let Some(v) = opt_pass {
        cfg.pass = v;
    }
    if let Some(sp) = opt_stats {
        cfg.stats_path = Some(sp);
    }
    if cfg.pass == 2 {
        if cfg.bitrate_kbps == 0 {
            return Err("--pass 2 requires --bitrate <kbps> > 0".to_string());
        }
        if cfg.crf.is_some() {
            return Err("--pass 2 cannot be combined with --crf".to_string());
        }
    }
    if cfg.pass > 0 && cfg.stats_path.is_none() {
        cfg.stats_path = Some("avs3_2pass.log".to_string());
    }
    if opt_cudqp == Some(true)
        && opt_aq_mode.is_none()
        && cfg.aq_mode == 0
        && !cfg.tune.is_psnr()
        && !cfg.tune.is_scc()
    {
        cfg.aq_mode = 1;
    }
    if cfg.aq_strength == 0.0 {
        cfg.aq_mode = 0;
    }
    if cfg.aq_mode > 0 {
        if opt_cudqp == Some(false) {
            eprintln!("Warning: --cudqp 0 disables --aq-mode");
            cfg.aq_mode = 0;
        } else {
            cfg.cudqp_enable = true;
        }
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

    let raw_out: Box<dyn Write + Send> = if out_is_stdout {
        Box::new(std::io::stdout())
    } else {
        Box::new(
            File::create(&out_path)
                .map_err(|e| format!("cannot open output bitstream '{out_path}': {e}"))?,
        )
    };
    let fp_out = BufWriter::new(raw_out);
    let fp_rec = match rec_path {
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
        log_line(
            out_is_stdout,
            &format!(
                "Config: {}x{} {}-bit profile=0x{:02x} level=0x{:02x} preset={} threads={} patches={}x{} {} cutree={} lookahead={} bbv_delay={} rdoq={}({}) prune={} mtt={} cache={} smvd={} esao={} ccsao={} alf={} ealf={} awp={} affine={} bgc={} bio={} dmvr={} obmc={} ibc={} isc={} isc_evs={} emvr={} wq={}(d={},m={},p={},sc={}) sc={} dgop={} aq={}:{:.2} psy={:.2}:{:.2} pass={} qcomp={:.2} cqp=({},{},ad={}) row_mt={} fthreads={} aio={}",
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
                u8::from(cfg.dynamic_gop),
                cfg.aq_mode,
                cfg.aq_strength,
                cfg.psy_rd,
                cfg.psy_rdoq,
                cfg.pass,
                cfg.qcomp,
                cfg.cb_qp_delta,
                cfg.cr_qp_delta,
                u8::from(cfg.chroma_qp_adapt),
                u8::from(cfg.row_mt),
                u8::from(cfg.frame_threads),
                u8::from(cfg.async_io)
            ),
        );
        let caps = cpu_caps();
        log_line(
            out_is_stdout,
            &format!(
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
            ),
        );
    }

    let use_async_io = cfg.async_io && !cfg.flush_per_frame;
    let has_rec = fp_rec.is_some();
    let (mut sync_in, mut async_in) = if use_async_io {
        (
            None,
            Some(AsyncReader::spawn(
                in_reader,
                is_y4m,
                in_path.clone(),
                cfg.width,
                cfg.height,
                sqh.lcu_size,
                sqh.bit_depth,
                sample_bd,
                cfg.num_frames,
            )?),
        )
    } else {
        (
            Some((
                in_reader,
                Avs3Pic::new(cfg.width, cfg.height, sqh.lcu_size, sqh.bit_depth, false),
            )),
            None,
        )
    };
    let (mut sync_out, mut sync_rec, mut async_out) = if use_async_io {
        (None, None, Some(AsyncWriter::spawn(fp_out, fp_rec)?))
    } else {
        (Some(fp_out), fp_rec, None)
    };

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
        let f_t0: Instant;
        let enc_res = if let Some(ar) = async_in.as_mut() {
            let Some(pic) = ar.next_frame()? else {
                break;
            };
            frames_read += 1;
            f_t0 = Instant::now();
            let res = enc.encode(Some(&pic), &mut out_buf);
            ar.recycle(pic);
            res
        } else {
            let (reader, in_pic) = sync_in.as_mut().expect("sync input present");
            let got = if is_y4m {
                y4m_read_frame(reader, in_pic, sample_bd)
            } else {
                yuv_read_frame(reader, in_pic, sample_bd)
            }
            .map_err(|e| format!("failed reading frame {frames_read} from '{in_path}': {e}"))?;
            if !got {
                break;
            }
            in_pic.poi = frames_read as i32;
            frames_read += 1;
            f_t0 = Instant::now();
            enc.encode(Some(in_pic), &mut out_buf)
        };
        if let Some(stat) = enc_res? {
            let f_ms = f_t0.elapsed().as_secs_f64() * 1000.0;
            if !out_buf.is_empty() {
                let pkt_len = out_buf.len();
                write_bitstream_chunk(
                    &mut sync_out,
                    &mut async_out,
                    &mut out_buf,
                    cfg.flush_per_frame,
                    "failed writing bitstream",
                )?;
                total_bytes += pkt_len as u64;
                frames_encoded += 1;
                frame_times_ms.push(f_ms);
                if cfg.verbose {
                    let pt = match stat.pic_type {
                        PicType::I => "I",
                        PicType::P => "P",
                        PicType::B => "B",
                    };
                    log_line(
                        out_is_stdout,
                        &format!(
                            "Frame DOI={} POI={} Type={} QP={} Bytes={} Time={:.2}ms",
                            stat.doi, stat.poi, pt, stat.qp, pkt_len, f_ms
                        ),
                    );
                }
            }
        }
        while let Some(rec) = enc.pop_recon(false) {
            write_recon_and_stats(
                &mut sync_rec,
                &mut async_out,
                has_rec,
                rec,
                sample_bd,
                cfg.emit_md5,
                out_is_stdout,
            )?;
            recon_written += 1;
        }
        if cfg.flush_per_frame {
            if let Some(w) = sync_rec.as_mut() {
                w.flush()
                    .map_err(|e| format!("failed flushing recon YUV: {e}"))?;
            }
        }
    }

    if let Some(mut ar) = async_in.take() {
        ar.finish()?;
    }

    /* Flush buffered reordered frames (RA-B GOPs) */
    loop {
        let f_t0 = Instant::now();
        match enc.encode(None, &mut out_buf)? {
            Some(stat) => {
                let f_ms = f_t0.elapsed().as_secs_f64() * 1000.0;
                if !out_buf.is_empty() {
                    let pkt_len = out_buf.len();
                    write_bitstream_chunk(
                        &mut sync_out,
                        &mut async_out,
                        &mut out_buf,
                        cfg.flush_per_frame,
                        "failed writing flushed bitstream",
                    )?;
                    total_bytes += pkt_len as u64;
                    frames_encoded += 1;
                    frame_times_ms.push(f_ms);
                    if cfg.verbose {
                        let pt = match stat.pic_type {
                            PicType::I => "I",
                            PicType::P => "P",
                            PicType::B => "B",
                        };
                        log_line(
                            out_is_stdout,
                            &format!(
                                "Frame DOI={} POI={} Type={} QP={} Bytes={} Time={:.2}ms",
                                stat.doi, stat.poi, pt, stat.qp, pkt_len, f_ms
                            ),
                        );
                    }
                }
                while let Some(rec) = enc.pop_recon(false) {
                    write_recon_and_stats(
                        &mut sync_rec,
                        &mut async_out,
                        has_rec,
                        rec,
                        sample_bd,
                        cfg.emit_md5,
                        out_is_stdout,
                    )?;
                    recon_written += 1;
                }
                if cfg.flush_per_frame {
                    if let Some(w) = sync_rec.as_mut() {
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
        write_recon_and_stats(
            &mut sync_rec,
            &mut async_out,
            has_rec,
            rec,
            sample_bd,
            cfg.emit_md5,
            out_is_stdout,
        )?;
        recon_written += 1;
    }

    if cfg.pass == 1 {
        enc.write_pass1_stats()?;
        if cfg.verbose {
            if let Some(ref sp) = cfg.stats_path {
                log_line(out_is_stdout, &format!("Wrote 2-pass stats to '{sp}'"));
            }
        }
    }

    /* Emit Sequence End Code 00 00 01 B1 */
    {
        let mut bs = Bitstream::with_capacity(8);
        write_seq_end(&mut bs);
        if let Some(aw) = async_out.as_mut() {
            aw.send_cmd(WriteCmd::Bitstream(bs.as_slice().to_vec()))?;
        } else if let Some(w) = sync_out.as_mut() {
            w.write_all(bs.as_slice())
                .map_err(|e| format!("failed writing sequence end code: {e}"))?;
        }
        total_bytes += bs.byte_count() as u64;
    }

    if let Some(mut aw) = async_out.take() {
        aw.finish()?;
    } else {
        if let Some(w) = sync_out.as_mut() {
            w.flush()
                .map_err(|e| format!("failed flushing bitstream: {e}"))?;
        }
        if let Some(w) = sync_rec.as_mut() {
            w.flush()
                .map_err(|e| format!("failed flushing recon YUV: {e}"))?;
        }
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
    log_line(
        out_is_stdout,
        &format!(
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
        ),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pack_pic_yuv_bytes_matches_yuv_write_frame() {
        for &(pic_bd, sample_bd) in &[(8, 8), (10, 10), (10, 8)] {
            let (w, h) = (66usize, 50usize);
            let mut pic = Avs3Pic::new(w, h, 64, pic_bd, false);
            let max_v = (1usize << pic_bd) - 1;
            for y in 0..h {
                let row = pic.y_row_mut(y as isize);
                for x in 0..w {
                    row[x] = ((x * 37 + y * 91 + 13) & max_v) as Pel;
                }
            }
            for cy in 0..(h / 2) {
                let ru = pic.u_row_mut(cy as isize);
                for cx in 0..(w / 2) {
                    ru[cx] = ((cx * 19 + cy * 53 + 7) & max_v) as Pel;
                }
                let rv = pic.v_row_mut(cy as isize);
                for cx in 0..(w / 2) {
                    rv[cx] = ((cx * 29 + cy * 41 + 23) & max_v) as Pel;
                }
            }
            let mut ref_bytes = Vec::new();
            yuv_write_frame(&mut ref_bytes, &pic, sample_bd).expect("yuv_write_frame");
            let mut packed = Vec::new();
            pack_pic_yuv_bytes(&mut packed, &pic, sample_bd);
            assert_eq!(
                packed, ref_bytes,
                "pack mismatch for pic_bd={pic_bd} sample_bd={sample_bd}"
            );
        }
    }
}
