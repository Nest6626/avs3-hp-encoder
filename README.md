# AVS3 High Profile Clean-Room Video Encoder (Rust + AVX2)

[English](README.md) | [简体中文](README.zh-CN.md)

> **Notice / Disclaimer**: This repository is an **experimental / testing-only** clean-room implementation of an AVS3 High Profile (`0x30` / `0x32`) encoder written for research, conformance testing, and performance evaluation. It is **not** intended for production deployment. External conformance validation tools (such as HPM-15.0-derived validators) are **not** included in this repository.

A clean-room, from-scratch **AVS3 High Profile** (`0x30` 8-bit & `0x32` 10-bit) video encoder written in **Rust 2021** with **zero external crates** (`std`-only), derived exclusively from the normative specification **T/AI 109.2—2021**.

- **Memory-Safety Isolation**: `src/main.rs` enforces `#![forbid(unsafe_code)]` and `src/lib.rs` enforces `#![deny(unsafe_code)]`. `unsafe_code` is strictly isolated to runtime-dispatched x86_64 AVX2 intrinsics in `src/simd.rs` (with scalar fallback and `--simd 0|1` verification toggle).

## Features

- **Profiles & Bit Depths**: AVS3 High 8-bit (`0x30`) and High 10-bit (`0x32`), with Appendix B auto-level selection (`level_id` Tables B.2–B.23) and non-LCU / non-mod-16 picture boundary handling.
- **Coding Structures**: All-Intra (AI), Low-Delay P (LD-P), and hierarchical Random-Access B (RA-B, GOP 4 & 8) with normative DPB/RPL0/RPL1 management.
- **Dual Preset Families & Screen Content Tunes**:
  - **Universal** (`--preset ultrafast|superfast|veryfast|fast|medium|slow|veryslow|placebo`, default `medium`)
  - **Zerolatency** (`--preset zl-ultrafast..zl-placebo` or `--tune zerolatency --preset <name>`)
  - **Screen Content Coding (SCC)** (`--tune scc` or `--tune zl-scc` enabling `IBC` + `ISC/SP` + `Intra-HMVP` + `AMVR` + `8-step UMVE`)
- **Performance & Parallelism**:
  - Runtime-dispatched x86_64 **AVX2 SIMD** kernels (`sad_u8` via 8-bit `y_buf_u8` shadow plane, `sad_u16`, `sse_u16`, `satd_u16`, 2D forward/inverse `DCT-II`/`DST-VII`/`DCT-VIII` transforms, `EIPM` angular/planar intra prediction, residual/recon, 8-tap luma MC, 4-tap chroma MC, bi-pred avg, quant/dequant, `DBF` edge filter batches) **0-LSB bit-exact** to scalar
  - Single-pass top-down LCU commit (`single_pass_commit` on `ultrafast` / `zl-ultrafast`) & 4x-decimated hierarchical coarse ME (`hierarchical_me` on `Fast..Placebo`)
  - Deterministic **Multi-Patch Threading** (`std::thread::scope`, `--threads 0|N`, auto uniform patch grid obeying `patch_width >= min(2, pic_width_in_lcu)`) producing **0-byte identical** output across `--threads 1` and `--threads N`
- **Rate Control, Lookahead CRF/Cutree, & Production Zerolatency Mode**:
  - Lookahead **CRF** (`--crf`, optional VBV cap via `--vbv-maxrate`/`--vbv-bufsize`) and backward temporal propagation **Cutree** adaptive QP (`--cutree`, `--lookahead 0..40`) for LD-P & RA-B
  - Frame + LCU-row CBR & leaky-bucket BBV/VBV rate control (`--bitrate`, `--vbv-maxrate`, `--vbv-bufsize`) with **Appendix C Eq. (C.2) Method 1** 90 kHz `bbv_delay` (`--bbv-delay 1`) and deterministic underflow re-encode guard
  - Periodic Intra Refresh (`--intra-refresh 1`) rolling intra LCU column wave with constrained MV search
  - Repeat Headers (`--repeat-headers 1`) emitting `00 00 01 B0` SQH before every intra frame
  - Zero reorder delay (`low_delay=1`, `output_reorder_delay=0`, `picture_output_delay=0`), lookahead 0, and per-frame stream flush
- **High Profile Mandatory & Optional Tools**:
  - **MAEC** dual-window logarithmic arithmetic coder & 440 Table 60 contexts (`src/maec.rs`)
  - **SRCC** scan-region coefficient coding across `4x4..64x64` TUs (`src/srcc.rs`)
  - **EIPM** 66-mode luma intra prediction & **MIPF** 4-tap intra interpolation (`src/intra_pred.rs`)
  - **SbTMVP** 4-subblock temporal MVP & **HMVP** (`UNIFIED_HMVP_2`) (`src/mvp.rs`)
  - **IBC**, **AMVR**, & **Enhanced UMVE**: Intra Block Copy with `Intra-HMVP` (up to 12 entries), `ABVR` (`1`-pel/`4`-pel), VPDU/LCU-row constraints, and 8-tap-free `{32, 32}` chroma filtering (`src/ibc.rs`); Adaptive Motion Vector Resolution (`amvr_idx 0..4`, `--amvr`); Enhanced Ultimate Motion Vector Expression (`5`-step/`8`-step sets, `--umve`, `--umve-step-set`)
  - **Route A (`M7`) Compression Tools**: SRCC-coupled **RDOQ** (`--rdoq 1`), **SMVD** symmetric MVD for B-pictures (`--smvd 1`), **ESAO** (`--esao 1`) and **ALF`/`EALF** (`--alf 1`, `--ealf 1`) via deterministic two-stage picture packaging (`src/loop_filter.rs`), **AWP** angular weighted prediction for P/B Skip/Direct (`--awp 1`), and 4/6-param **Affine** motion compensation (`--affine 1`, 1/16-pel luma / 1/32-pel chroma + mandatory `MemoryAccess` guard)
  - **Optional High Profile Tools (`M8`)**:
    - **Wave 1 (`CCSAO` + `BGC`)**: Cross-Component SAO (`--ccsao 1`, Mode 0 Band + Mode 1 Edge using post-DBF pre-ESAO luma/chroma classification and post-ESAO chroma offsets in `DBF -> ESAO -> CCSAO -> ALF/EALF` order) and Bi-directional Gradient Correction (`--bgc 1`, luma & chroma refinement on Bi-Inter CUs `w*h >= 256` with full SCU/HMVP/Spatial/UMVE/Affine propagation)
    - **Wave 2 (`BIO` + `DMVR` + `OBMC`)**: Zero-CU-syntax inter refinements — Bi-directional Optical Flow (`--bio 1`, 4x4 optical flow incl. per-subblock `SbTMVP`), Decoder-side MV Refinement (`--dmvr 1`, `<=16x16` Table 110 21-pt SAD + parabolic subpel refinement), and Overlapped Block MC (`--obmc 1`, Sec 9.5.7.11 top/left uni-motion derivation + Tables 118–119 blending with B-PicHdr `picture_obmc_blending_set_index`)
    - **Wave 3 (`ISC / SP`)**: Intra String Copy Ordinary String (`OS`) submode (`--isc 1`, `src/isc.rs`) with `TravScan`, overlap-safe `NoOverlapStrLen`, VPDU/budget legality, shared 12-entry `IntraHmvpTable` & IBC `CBVP` interop, DBF boundary skip (Sec 9.10.2), and single-pass `zl-scc` integration
  - In-loop Deblocking Filter (`--dbf 0|1`, `--dbf-type 0|1`), **CUDQP** (`--cudqp 1`), Enhanced **TSCPM** (`--tscpm 1`), **IST** (`--ist 1`), **SBT** (`--sbt 1`), and `00 00 01 B2` (`0x10`) picture MD5 user-data (`--md5 1`)

## Architecture

| Module | Role |
|---|---|
| `src/types.rs` | Normative constants, `PredMode` (`Intra`/`Ibc`/`Isc`), `Avs3Cfg`, `EsaoPicParam`/`CcsaoPicParam`/`AlfPicParam`, `IscPart`, `Avs3Pic` (`y_buf_u8`, `bv`, `affine_flag`, `bgc_flag`/`bgc_idx`, `isc_cbvp_ok`, `cu_delta_qp_flag`), `CuInfo`, `Dpb` |
| `src/tables.rs` | Appendix B level limits + BBV-aware selector, Table 48 fps, Table 86 chroma QP, Table 124 `AVS3_ESAO_TABLE_UV`, Table 76/112/114 AWP & Affine, Table 110 DMVR search pos, Tables 118–119 OBMC weights |
| `src/preset.rs` | Dual preset families (`Preset`, `Tune`, `PresetParams` incl. M7/M8 tools `rdoq`/`smvd`/`esao`/`ccsao`/`alf`/`ealf`/`awp`/`affine`/`bgc`/`bio`/`dmvr`/`obmc`/`isc`), `resolve_threads`, `apply_preset_to_cfg` |
| `src/bitstream.rs` | Bit-level writer, Exp-Golomb `ue(v)`/`se(v)`, normative Appendix A (`'10'` stuffing) anti-emulation |
| `src/hls.rs` | SQH (`0xB0`), I/Inter-PicHdr (`0xB3`/`0xB6` incl. Table 37 ALF/EALF, Table 38 ESAO, Table 39 CCSAO, OBMC & ISC OS flags), PatchHdr (`0x00..0x7F`), `compute_auto_patch_grid`, PatchEnd/SeqEnd/MD5 |
| `src/simd.rs` | Isolated `#[allow(unsafe_code)]` AVX2 + scalar fallback kernels (`sad_u8`, 2D transforms, `mc_chroma`, intra angular/planar, `dbf`, luma MC, quant/distortion) with `--simd 0|1` |
| `src/maec.rs` | Dual-window MAEC arithmetic coder + 440 Table 60 contexts (incl. `CTX_BGC_*`, `CTX_CCSAO_*`, `CTX_ISC_*`) + read-only RDOQ `est_bin*_cost_q8` + fast state save/restore |
| `src/srcc.rs` | Scan Region-based Coefficient Coding (`SRCC`, Table 36) across all square & rectangular TU shapes + RDOQ cost helpers |
| `src/cabac_syntax.rs` | QT/BT/EQT tree (`Table 34`), implicit splits, `CHROMA_NOT_SPLIT`, Intra/Inter/IBC/ISC-OS CU syntax (`Tables 35 & 40`), AMVR, UMVE, SMVD, BGC, AWP, Affine, LCU ESAO/CCSAO/ALF flags |
| `src/intra_pred.rs` | 66-mode `EIPM`, `MIPF` 4-tap interpolation (Tables 101–102), MPM derivation, Chroma DM/DC/Hor/Ver/Bi/TSCPM (AVX2-dispatched) |
| `src/transform.rs` | Bit-exact forward & inverse integer DCT-II (`4..64`), DST-VII (`4..32`), and DCT-VIII (`4..16`) (AVX2-dispatched) |
| `src/quant.rs` | Normative Table 100 dequantization (`>=32` zero-out), dead-zone quantization, SRCC-coupled `quant_block_rdoq`, SIMD distortion & recon |
| `src/dpb.rs` | Reference Picture List (`RPL0`/`RPL1`) & Decoded Picture Buffer management |
| `src/mvp.rs` | Spatial MVP, TMVP, `SbTMVP`, `HMVP`, `AMVR`, Enhanced `UMVE`, `AWP` (Table 99), `Affine` MVP/merge + `MemoryAccess` guard, `BGC` state propagation, and `OBMC` Sec 9.5.7.11 neighbor uni-motion derivation |
| `src/ibc.rs` | Normative `IBC` (shared 12-entry `IntraHmvpTable`, 7-class `derive_cbvp_all` with ISC neighbor interop, LCU-128 VPDU constraints, `{32, 32}` chroma filter, `sad_u8` `ibc_search_cu`) |
| `src/isc.rs` | Safe normative `ISC / SP` Ordinary String (`OS`) engine (`TravScan`, `NoOverlapStrLen`, VPDU/budget legality, `isc_os_predict_cu`, `IntraHmvpTable` & SCU SV map, deterministic hash-accelerated `isc_os_search_cu`) |
| `src/inter_mc.rs` | Zero-alloc `MeScratch` SIMD MC/ME, `SMVD`, `AWP` (`Tables 115–117`), `Affine` 1/16-pel luma & 1/32-pel chroma MC, `BGC` refinement, `BIO` optical flow, `DMVR` 21-pt refinement, and `OBMC` top/left blending |
| `src/deblock.rs` | AVS3 In-Loop Deblocking Filter (Section 9.10, standard & improved High Profile `dbf_type=1`, Intra/IBC guard, `ISC` edge skip per Sec 9.10.2, AVX2 edge batch dispatch) |
| `src/loop_filter.rs` | Normative `ESAO` (`Sec 9.11.2`, Table 124), `CCSAO` (`Sec 9.11.3`, Tables 125–126 Mode 0 Band & Mode 1 Edge), & `ALF`/`EALF` (`Sec 9.12`, 9-tap/16-reg & 15-tap/64-reg Wiener RDO solvers) |
| `src/rc.rs` | CBR + leaky-bucket BBV/VBV (`compute_bbv_delay` Eq. C.2) + Lookahead CRF/VBV rate control (`RateControl`) |
| `src/encoder.rs` | Two-stage `DBF -> ESAO -> CCSAO -> ALF/EALF` packaging, single-pass commit (`ultrafast`/`zl-scc`), `LookaheadQueue` Cutree, M7/M8 RDO (`RDOQ`/`SMVD`/`BGC`/`BIO`/`DMVR`/`OBMC`/`AWP`/`Affine`/`ISC`), `std::thread::scope` MT, PIR |
| `src/md5.rs` | Clean-room RFC 1321 MD5 implementation + coded-plane `u16` picture digest (`0xB2`) |
| `src/yuv_io.rs` | 8-bit (`uint8`) and 10-bit (`uint16` LE) planar YUV420p I/O, border padding (`y_buf_u8` sync), and PSNR |
| `src/main.rs` | Pure safe (`#![forbid(unsafe_code)]`) CLI executable (`avs3enc`) with timing/FPS/P99 telemetry |

Normative clause indexes, verified formulas/tables, cross-tool dependencies, and the planned platform-specific **Arrow Lake SIMD/ASM optimization roadmap** (<=256-bit `DspTable`, `AVX-VNNI`, `vpshufb` LUTs for ESAO/CCSAO/ALF/AWP, profiling-driven `global_asm!`) are documented in `docs/spec/` (`SPEC_INDEX.md`, `SPEC_KNOWLEDGE.md`, `DEPENDENCIES.md`, `TODO.md`).

## Dual Preset Families

### Family A — Universal Presets (`--preset <name>`, default `medium`)

| Preset | Max RDO Depth | QT/BT/EQT (Max EQT) | Min CU (RDO) | RMD Modes -> Top K | Fast RMD Bits | Refs (L0/L1) | Search Range / Subpel | Bi-Refine | IST Top-K / SBT | Default Tools (DBF / TSCPM / IST / SBT / CUDQP) | Auto MT Patch |
|---|---:|---|---:|---:|---|---:|---|---:|---|---|:---:|
| `ultrafast` | 2 | QT only | 16 | 5 -> 1 | Yes | 1 / 1 | 16 / `None` | 0 | 0 / No | `-` / `-` / `-` / `-` / `-` | Yes |
| `superfast` | 3 | QT+BT | 16 | 9 -> 2 | Yes | 1 / 1 | 16 / `Half4` | 0 | 0 / No | `DBF` | Yes |
| `veryfast` | 3 | QT+BT | 8 | 13 -> 2 | Yes | 1 / 1 | 24 / `Qpel4` | 1 | 1 / No | `DBF`, `TSCPM` | Yes |
| `fast` | 4 | QT+BT | 8 | 17 -> 3 | Yes | 2 / 1 | 24 / `Qpel4` | 1 | 1 / Yes | `DBF`, `TSCPM` | Yes |
| `medium` | 5 | QT+BT+EQT (32) | 8 | 33 -> 4 | Yes | 2 / 2 | 32 / `Qpel4` | 1 | 2 / Yes | `DBF`, `TSCPM` | Yes |
| `slow` | 6 | QT+BT+EQT (64) | 4 | 33 -> 5 | No | 3 / 2 | 48 / `Qpel8` | 2 | 3 / Yes | `DBF`, `TSCPM`, `IST`, `SBT` | Yes |
| `veryslow` | 6 | QT+BT+EQT (64) | 4 | 65 -> 6 | No | 4 / 2 | 56 / `Qpel8` | 3 | 4 / Yes | `DBF`, `TSCPM`, `IST`, `SBT`, `CUDQP` | Yes |
| `placebo` | 6 | QT+BT+EQT (64) | 4 | 65 -> 8 | No | 4 / 2 | 64 / `Qpel8` | 4 | 8 / Yes | `DBF`, `TSCPM`, `IST`, `SBT`, `CUDQP` | No |

### Family B — Zerolatency Presets (`--preset zl-<name>` or `--tune zerolatency --preset <name>`)

All `zl-*` presets enforce 0-frame-delay invariants on top of the corresponding speed level:
- `low_delay = true`, `gop_size = 1`, `output_reorder_delay = 0`, `picture_output_delay = 0`, `max_dpb_size = 2` (`3` on `zl-slow`..`zl-placebo`)
- Lookahead disabled, P-only reference structure (`max_refs_l1 = 0`, `bi_refine_iters = 0`, `max_refs_l0 = 1` on `zl-ultrafast`..`zl-medium` and `2` on `zl-slow`..`zl-placebo`)
- `repeat_headers = true` (`0xB0` SQH emitted before every intra frame), `flush_per_frame = true`, `emit_md5 = false` (unless `--md5 1`), `cross_patch_lf = false`, `auto_patch_for_mt = true`
- When `--intra-period` is omitted, Zerolatency defaults to open IPPP (`intra_period = 0`)

Explicit CLI flags (`--dbf`, `--tscpm`, `--ist`, `--sbt`, `--cudqp`, `--patch-cols`, `--patch-rows`, `--gop`, `--intra-period`, `--md5`, `--repeat-headers`, `--intra-refresh`, `--hmvp`, `--amvr`, `--umve`, `--umve-step-set`, `--ibc`, `--isc`, `--intra-hmvp`, `--crf`, `--cutree`, `--lookahead`, `--bbv-delay`, `--rdoq`, `--smvd`, `--bgc`, `--bio`, `--dmvr`, `--obmc`, `--esao`, `--ccsao`, `--alf`, `--ealf`, `--awp`, `--affine`) always override preset defaults.

### Route A (`M7`) & Optional High Profile (`M8`) Preset Defaults

- **`fast`**: enables `--smvd 1` (on RA-B).
- **`medium`**: enables `--rdoq 1 --smvd 1 --esao 1 --alf 1` (`smvd` auto-off on AI/LD-P unless explicit `--smvd 1`).
- **`slow`**: enables `--rdoq 1 --smvd 1 --esao 1 --ccsao 1 --ealf 1 --awp 1 --affine 1 --bgc 1 --bio 1 --dmvr 1 --obmc 1` (plus `ist`, `sbt`; B-frame tools `smvd`/`bgc`/`bio`/`dmvr`/`obmc` auto-off on AI/LD-P, and `awp`/`affine` auto-off on AI unless explicitly enabled).
- **`veryslow` & `placebo`**: same as `slow` plus `--cudqp 1`.
- **`zl-medium..zl-placebo`**: retain `--rdoq 1` while disabling B-frame/two-stage loop-filter tools (`smvd`, `esao`, `ccsao`, `alf`, `ealf`, `awp`, `affine`, `bgc`, `bio`, `dmvr`, `obmc`) for strict 0-delay streaming.

### Screen Content Tunes (`--tune scc` / `--tune zl-scc`)

- `--tune scc`: Enables `IBC` (`ibc_enable = true`), `ISC/SP` Ordinary String (`isc_enable = true`), shared `Intra-HMVP` (`num_intra_hmvp_cand = 12`), `AMVR` (`amvr_enable = true`), and Enhanced 8-step `UMVE` (`umve_enable = true`, `umve_step_set = 1`) on top of any Universal preset (`ultrafast..placebo`).
- `--tune zl-scc`: Combines **Zerolatency** 0-delay streaming defaults with **SCC** (`IBC` + `ISC/SP` + `AMVR` + `8-step UMVE`), e.g. `--preset fast --tune zl-scc` or `--preset zl-veryfast --tune zl-scc`.
- Preset M5/M8 SCC defaults: `AMVR` & `UMVE` default on for `veryfast..placebo` (`amvr_max_modes`: `2` on `ultrafast/superfast`, `3` on `veryfast/fast`, `5` on `medium..placebo`; `umve_max_steps`: `2, 3, 4, 4, 5, 8, 8, 8`); `IBC` and `ISC` default off unless `--ibc 1`/`--isc 1` or `--tune scc`/`zl-scc` (`ibc_search_range`: `32, 48, 64, 96, 128..128`; `ibc_rdo_top_k`: `1` on `ultrafast..fast`, `2` on `medium..placebo`).

## Production Zerolatency Mode Guide

```powershell
# Ultra-low-latency 1080p CBR streaming with Periodic Intra Refresh (PIR) & Repeat Headers
target\release\avs3enc.exe -i in_1080p.yuv -o stream.avs3 -r recon.yuv -w 1920 -h 1080 -d 8 --fps 30 --preset zl-ultrafast --threads 0 --bitrate 2000 --vbv-maxrate 2000 --vbv-bufsize 400 --intra-refresh 1 --repeat-headers 1

# Low-latency 720p Screen Content / desktop sharing with IBC + ISC/SP + AMVR + 8-step UMVE
target\release\avs3enc.exe -i scc_720p.yuv -o scc_zl.avs3 -r recon.yuv -w 1280 -h 720 -d 8 --fps 30 --preset fast --tune zl-scc --threads 0

# Same using --tune zerolatency + explicit override
target\release\avs3enc.exe -i in_720p.yuv -o stream720.avs3 -w 1280 -h 720 --tune zerolatency --preset veryfast --bitrate 2500 --vbv-bufsize 500 --intra-period 60

# Lookahead CRF + Cutree AQ (with optional VBV cap) on RA-B / LD-P
target\release\avs3enc.exe -i in_720p.yuv -o crf720.avs3 -r recon.yuv -w 1280 -h 720 --preset fast --intra-period 32 --gop 4 --crf 26 --cutree 1 --lookahead 8 --vbv-maxrate 2500 --vbv-bufsize 1000
```

Key streaming, rate-control & SCC options:
- `--preset <name>` / `--tune <default|zerolatency|scc|zl-scc>`: Select Universal, Zerolatency, Screen Content, or Zerolatency-SCC preset profile.
- `--crf <float>`, `--cutree <0|1>`, `--lookahead <0..40>`: Constant Rate Factor quality mode (mutually exclusive with `--bitrate > 0`), Cutree temporal propagation AQ (default on with `--crf` on non-ZL Inter, forces `cudqp` on unless `--cudqp 0`), and lookahead window depth.
- `--bbv-delay <0|1>`: Emit exact Appendix C Eq. (C.2) Method 1 90 kHz `bbv_delay` in picture headers (default `1` when `--bitrate > 0`, `0` otherwise).
- `--ibc <0|1>`, `--isc <0|1>`, `--intra-hmvp <0..12>`: Enable Intra Block Copy, Intra String Copy (Ordinary String submode), and configure shared Intra-HMVP table capacity (`12` default whenever IBC or ISC is active).
- `--amvr <0|1>`, `--umve <0|1>`, `--umve-step-set <0|1>`: Enable Adaptive MV Resolution (`1/4..4`-pel) and Ultimate MV Expression (`0`=5-step `1/4..4`-pel, `1`=8-step `1/4..32`-pel).
- `--rdoq <0|1>`, `--smvd <0|1>`, `--bgc <0|1>`: Enable SRCC-coupled Rate-Distortion Optimized Quantization, B-frame Symmetric MVD, and Bi-directional Gradient Correction (Bi-Inter CUs `w*h >= 256`).
- `--bio <0|1>`, `--dmvr <0|1>`, `--obmc <0|1>`: Enable B-frame Bi-directional Optical Flow, Decoder-side MV Refinement, and Overlapped Block Motion Compensation (zero CU CABAC syntax overhead).
- `--esao <0|1>`, `--ccsao <0|1>`, `--alf <0|1>`, `--ealf <0|1>`: Enable Enhanced SAO, Cross-Component SAO (Mode 0 Band + Mode 1 Edge), and Adaptive Loop Filter / Enhanced 15-tap 64-region ALF (`DBF -> ESAO -> CCSAO -> ALF/EALF` two-stage packaging; `--ealf 1` implies `--alf 1`).
- `--awp <0|1>`, `--affine <0|1>`: Enable Angular Weighted Prediction (P/B Skip/Direct) and 4/6-parameter Affine motion compensation (Skip/Direct + 4-param Inter AMVP).
- `--threads <0..N>`: `0` uses `std::thread::available_parallelism()` and automatically computes a legal uniform multi-patch grid; `1` forces single-threaded encoding.
- `--bitrate <kbps>`, `--vbv-maxrate <kbps>`, `--vbv-bufsize <kbits>`: Enables Appendix C CBR + BBV rate control and sets normative `bit_rate` / `bbv_buffer_size` in SQH.
- `--intra-refresh <0|1>`: Enables Periodic Intra Refresh (rolling vertical intra LCU column wave + constrained left-region MV search) to eliminate I-frame bitrate spikes.
- `--repeat-headers <0|1>`: Emits `00 00 01 B0` SQH ahead of every intra picture for mid-stream join/recovery.
- `--simd <0|1>`: Runtime toggle for AVX2 acceleration (`1` by default, `0` forces scalar fallback).

## Build & Unit Tests

Requires Rust stable (`x86_64-pc-windows-gnu` on Windows with MinGW64 `gcc` on `PATH`, or any standard Rust 2021 toolchain).

```powershell
$env:PATH = "C:\Users\admin\.cargo\bin;C:\Users\admin\AppData\Local\WinLibs\mingw64\bin;" + $env:PATH
$env:RUSTFLAGS = "-D warnings"
cargo build --release
cargo test --release
```

Produces `target/release/avs3enc.exe` (or `target/release/avs3enc` on Unix) with **0 warnings**, **0 external dependencies**, and **97/97** passing unit tests (including 0-LSB AVX2-vs-scalar identity, CABAC AMVR/UMVE/IBC/ISC-OS/SMVD/BGC/AWP/Affine/ESAO/CCSAO/ALF roundtrips, VPDU/LCU-128 IBC & ISC constraints, `TravScan`/`NoOverlapStrLen`, Appendix C `bbv_delay`, ESAO/CCSAO/ALF filter tests, AWP/Affine/BGC/BIO/DMVR/OBMC MC tests, DBF ISC-edge skip, and MT-vs-ST determinism tests).

## End-to-End Conformance Verification

```powershell
python tests/run_e2e.py --build --milestone all
```

Verified **91/91** strict conformance cases (`avs3_hp_validate.py`, `0 errors`, `0 warnings`, valid `00 00 01 B1` end code, byte-exact `recon.yuv == dec.yuv`) + **20/20** determinism checks:
- **Milestone 1 (5/5)**: All-Intra `0x30` (8-bit) & `0x32` (10-bit), flat, textured, and non-LCU (`136x136`, `192x144`)
- **Milestone 2 (5/5)**: LD-P & RA-B GOP-4/8 (`0x30` & `0x32`, including non-LCU `136x136`) with Inter compression
- **Milestone 3 (5/5)**: Improved DBF (`0x30` & `0x32` RA-B), uniform Patch (`512x256`), and `CUDQP` + `TSCPM` + `IST` + `SBT`
- **Milestone 4 (21/21 + 3/3 determinism checks)**:
  - All Universal (`ultrafast..placebo`) and Zerolatency (`zl-ultrafast..zl-placebo`, `--tune zerolatency`) presets on `0x30` & `0x32`
  - **SIMD Bit-Exactness**: `--simd 1` vs `--simd 0` -> **0 differing bytes** (bitstream + recon YUV on 8-bit RA-B & 10-bit LD-P)
  - **MT Determinism**: `--threads 1` vs `--threads 8` Multi-Patch -> **0 differing bytes**
  - **Zerolatency / CBR+BBV / PIR**: Verified `dpb=2`, `--repeat-headers 1` (`sqh=2`), `--intra-refresh 1`, and `--bitrate 400 --vbv-bufsize 400` passing strict `avs3_hp_validate.py --bbv`
- **Milestone 5 (10/10 + 2/2 determinism checks)**:
  - All-Intra & Non-LCU `IBC` (`0x30` LCU 128/64, `0x32`, `136x136`), LD-P & RA-B `AMVR` + `UMVE` (`step_set=0` & `1`), `10-bit` RA-B `--tune scc`, and Zerolatency `--tune zl-scc` (`ultrafast`, `fast` 10-bit, `zl-veryfast` CBR+PIR `--bbv` with `--threads 4`)
  - **Route C Determinism (2/2)**: `simd1_vs_simd0_scc_8b` and `mt1_vs_mt8_zlscc_512x256` -> **0 differing bytes** (bitstream + recon YUV)
- **Milestone 6 (10/10 + 3/3 determinism checks)**:
  - Single-pass `zl-ultrafast` (`0x30` 8-bit & `0x32` 10-bit, plus `--tune zl-scc`), `zl-ultrafast` CBR+PIR `--bbv-delay 1`, RA-B CBR `--bbv-delay 1`, Lookahead `--crf` + `--cutree 1` (8-bit LD-P/RA-B, 10-bit RA-B, VBV-capped CRF), and `--preset medium --dbf 1 --tscpm 1 --ist 1 --sbt 1 --amvr 1 --umve 1`
  - **Appendix C Method 1 `bbv_delay` (`--bbv-delay 1`)**: Verified `bbv_valid_frames == total_frames`, `0` overflow, `0` underflow, and `R(n) <= R_max` (`497.5k <= 500k` on `m6_8bit_zl_ultrafast_cbr_pir_bbv`, `398.0k <= 400k` on `m6_8bit_rab_cbr_bbv_delay`)
  - **Route B Determinism (3/3)**: `simd1_vs_simd0_m6_rab_all_avx2`, `mt1_vs_mt8_m6_single_pass_bbv`, and `mt1_vs_mt8_m6_crf_cutree` -> **0 differing bytes** (bitstream + recon YUV)
- **Milestone 7 / Route A (17/17 + 6/6 determinism checks)**:
  - **Wave 1 (`RDOQ` + `SMVD`, 5/5 + 2/2 det.)**: 8-bit & 10-bit RA-B GOP-4/8 (`256x128`, `320x192`), 2-patch MT4 (`512x256`), and non-LCU 10-bit AI (`192x144`)
  - **Wave 2 (`ESAO` + `ALF`/`EALF`, 6/6 + 2/2 det.)**: 8-bit & 10-bit RA-B (`256x128`, `320x192`), 2-patch `cplf=0` MT4 (`512x256`), and non-LCU 10-bit RA-B (`192x144`)
  - **Wave 3 (`AWP` + `Affine` + Full Route A Stack, 6/6 + 2/2 det.)**: 8-bit LD-P & RA-B (`awp` with/without `umve`, `affine`), full Route A stack (`RDOQ + SMVD + ESAO + EALF + AWP + Affine`, 8-bit `320x192` & 10-bit `256x128`), and non-LCU 10-bit (`192x144`)
  - **Route A Determinism (6/6)**: `--simd 1 vs 0` and `--threads 1 vs 4` across Waves 1, 2, and full Route A stack -> **0 differing bytes** (bitstream + recon YUV)
- **Milestone 8 / Optional High Profile Tools (18/18 + 6/6 determinism checks)**:
  - **Wave 1 (`CCSAO` + `BGC`, 6/6 + 2/2 det.)**: 8-bit non-LCU AI (`192x144`), 10-bit 2x2 multi-patch `cplf=0`, 8/10-bit RA-B `BGC` + `CCSAO`, and 8/10-bit Wave 1 kitchen sink (`ESAO + CCSAO + EALF + BGC + RDOQ + SMVD + AWP + Affine + AMVR + UMVE`)
  - **Wave 2 (`BIO` + `DMVR` + `OBMC`, 6/6 + 2/2 det.)**: 8/10-bit RA-B `BIO + DMVR` (+ `BGC` 3-stage pipeline), 8-bit 2x2 multi-patch `OBMC`, 10-bit non-LCU `OBMC + CUDQP`, and 8/10-bit Wave 1+2 kitchen sink
  - **Wave 3 (`ISC / SP` Ordinary String Submode, 6/6 + 2/2 det.)**: 8-bit `ISC`-only & `--tune scc` (`ISC + IBC`, `Y-PSNR=inf`), 10-bit non-LCU `ISC + IBC` (`192x144`), single-pass `zl-scc` (`512x256`), multi-patch `CUDQP + ESAO + CCSAO + EALF` RA-B, and 10-bit full Wave 1+2+3 kitchen sink
  - **M8 Determinism (6/6)**: `--simd 1 vs 0` and `--threads 1 vs 4/8` across Waves 1, 2, and 3 (incl. `mt1_vs_mt8_zlscc_512x256` & `mt1_vs_mt4_m8_w3_isc_scc`) -> **0 differing bytes** (bitstream + recon YUV)

## Measured Performance Benchmarks (`720p` & `1080p`)

Measured via `python tests/bench_perf.py` on a 20-core x86_64 AVX2 host (`target/release/avs3enc.exe`, QP=28):

### 720p (`1280x720`) Scaling (`medium`, LD-P, 8 frames)

| Configuration | Throughput (fps) | Avg Frame Time (ms/f) | Speedup vs 1T Scalar |
|---|---:|---:|---:|
| 1-Thread Scalar (`--threads 1 --simd 0`) | 0.1 | 11382.1 | 1.00x |
| 1-Thread AVX2 (`--threads 1 --simd 1`) | 0.1 | 10386.3 | 1.10x |
| Multi-Thread AVX2 (`--threads 0 --simd 1`) | 0.5 | 2236.4 | 5.09x |

### 720p (`1280x720`) Preset Throughput (`--threads 0 --simd 1`)

| Mode / Preset | Throughput (fps) | Avg (ms/f) | P99 (ms/f) | Bitrate (kbps) | Y-PSNR (dB) |
|---|---:|---:|---:|---:|---:|
| Universal `ultrafast` (LD-P) | 39.3 | 25.5 | - | 3718.1 | 37.19 |
| Universal `superfast` (LD-P) | 13.7 | 73.2 | - | 2470.1 | 38.41 |
| Universal `veryfast` (LD-P) | 9.7 | 103.0 | - | 2496.8 | 38.41 |
| Universal `fast` (LD-P) | 3.0 | 338.8 | - | 1694.9 | 39.26 |
| Universal `medium` (LD-P) | 0.9 | 1137.6 | - | - | 39.31 |
| Zerolatency `zl-ultrafast` (CQP) | 39.5 | 25.3 | 22.4 | - | - |
| Zerolatency `zl-ultrafast` (`--bitrate 2000 --vbv-bufsize 400 --intra-refresh 1`) | 54.1 | 18.5 | 19.1 | - | - |
| Zerolatency `zl-superfast` | 13.6 | - | - | - | - |
| Zerolatency `zl-veryfast` | 9.6 | - | - | - | - |
| Zerolatency `zl-fast` | 3.1 | - | - | - | - |
| Zerolatency `zl-medium` | 0.9 | - | - | - | - |

### 1080p (`1920x1080`) Throughput

| Mode / Preset | Throughput (fps) | Avg (ms/f) | P99 (ms/f) | Speedup vs 1T Scalar |
|---|---:|---:|---:|---:|
| Universal `ultrafast` 1T Scalar (`--threads 1 --simd 0`) | 2.6 | 387.8 | - | 1.00x |
| Universal `ultrafast` MT+AVX2 (`--threads 0 --simd 1`) | 18.0 | 55.6 | - | 6.97x |
| Zerolatency `zl-ultrafast` MT+AVX2 | 18.0 | 55.4 | - | - |
| Zerolatency `zl-ultrafast` (`--bitrate 2000 --vbv-bufsize 400 --intra-refresh 1`) | 34.6 | 28.9 | 32.5 | 13.41x |
| Zerolatency `zl-superfast` MT+AVX2 | 5.3 | - | - | - |
| Zerolatency `zl-fast` MT+AVX2 | 1.2 | - | - | - |
| Universal `medium` MT+AVX2 | 0.3 | - | - | - |

### Route B (`M6`) 720p & 1080p Real-Time Benchmarks

Measured via `python tests/bench_perf.py --suite quick` on a 20-core x86_64 AVX2 host (`target/release/avs3enc.exe`, QP=28):

| Resolution & Preset / Mode | Throughput (fps) | Avg (ms/f) | P99 (ms/f) | Speedup vs M4 | Notes |
|---|---:|---:|---:|---:|---|
| 720p Universal `ultrafast` (MT+AVX2) | **122.8** | 8.14 | 9.10 | **3.12x** (vs 39.3 fps) | Single-pass + `sad_u8` |
| 720p Zerolatency `zl-ultrafast` (MT+AVX2) | **121.8** | 8.21 | 9.77 | **3.08x** (vs 39.5 fps) | 0-delay streaming |
| 720p `zl-ultrafast` CBR2000+PIR | **106.9** | 9.36 | 16.90 | **1.98x** (vs 54.1 fps) | `2000.4 kbps` |
| 1080p `ultrafast` 1T Scalar (`--threads 1 --simd 0`) | **39.9** | 25.09 | - | **15.3x** (vs 2.6 fps) | Single-pass 1T gain |
| 1080p Universal `ultrafast` (MT+AVX2) | **61.3** | 16.31 | 22.79 | **3.41x** (vs 18.0 fps) | 1080p60+ real-time |
| 1080p Zerolatency `zl-ultrafast` (MT+AVX2) | **61.6** | 16.23 | 19.89 | **3.42x** (vs 18.0 fps) | 1080p60+ real-time |
| 1080p `zl-ultrafast` CBR2000+PIR | **54.7** | 18.28 | 34.57 | **1.58x** (vs 34.6 fps) | `1965.3 kbps` |

#### 720p (`1280x720`) Lookahead CRF + Cutree vs CQP A/B (`--preset fast`, LD-P 16f)

| Mode | Bitrate (kbps) | Y-PSNR (dB) | Throughput (fps) |
|---|---:|---:|---:|
| `--qp 28 --cutree 0` | 2206.8 | 39.27 | 2.4 |
| `--crf 28 --cutree 1 --lookahead 8` | 4166.9 | 41.83 | 2.0 |

### 720p (`1280x720`) Route C Screen Content (`scc`, QP=28) A/B Benchmarks

Measured via `python tests/bench_perf.py --suite scc` (MT+AVX2, `--threads 0 --simd 1`):

| Mode / Comparison | Baseline -> Route C Bitrate (kbps) | Bitrate Delta | Baseline -> Route C Y-PSNR (dB) | Y-PSNR Delta | Throughput (fps) |
|---|---:|---:|---:|---:|---:|
| All-Intra `--preset fast --intra-period 1` (`--ibc 0` -> `--ibc 1`, 4f) | 29505.8 -> 2180.6 | **-92.61%** | 42.33 -> 45.02 | **+2.69 dB** | 3.5 -> 2.3 |
| Zerolatency `zl-ultrafast` (`--tune zerolatency` -> `--tune zl-scc`, 16f) | 20084.2 -> 8848.5 | **-55.94%** | 34.95 -> 35.15 | **+0.19 dB** | 29.8 -> 17.1 |
| Zerolatency `zl-veryfast` (`--tune zerolatency` -> `--tune zl-scc`, 16f) | 6206.9 -> 1311.9 | **-78.86%** | 35.52 -> 37.60 | **+2.08 dB** | 7.0 -> 7.1 |
| Zerolatency `zl-fast` (`--tune zerolatency` -> `--tune zl-scc`, 16f) | 3475.9 -> 601.2 | **-82.70%** | 41.24 -> 44.24 | **+2.99 dB** | 4.0 -> 3.6 |

### Route A (`M7`) Full-Stack Compression Gain (`RDOQ + SMVD + ESAO + EALF + AWP + Affine`)

Measured on `320x192` 8-bit 9-frame `moving` (`--preset medium`, RA-B GOP-4, vs M6 baseline):

| QP | M6 Baseline (Bytes / Y-PSNR / Time) | M7 Route A Full Stack (Bytes / Y-PSNR / Time) | Delta |
|---:|---|---|---|
| 27 | `17090 B` / `39.245 dB` (`8.71s`) | `16184 B` / `39.674 dB` (`28.82s`) | **-5.30% bits / +0.429 dB** |
| 32 | `11863 B` / `37.581 dB` (`8.44s`) | `11466 B` / `38.320 dB` (`27.09s`) | **-3.35% bits / +0.739 dB** |

### Milestone 8 Wave 3 (`ISC / SP`) Screen Content Compression Benchmark

Measured on `256x128` 8-bit 4-frame `scc` All-Intra (`--preset fast`, QP=26):

| Configuration | Bitstream Size | Bitrate Delta vs Base | Y-PSNR (dB) | Encode Time |
|---|---:|---:|---:|---:|
| Baseline (`--ibc 0 --isc 0`) | `30,618 B` | — | `43.562` | `0.43s` |
| `IBC` Only (`--ibc 1 --isc 0`) | `3,719 B` | `-87.85%` | `44.072` | `0.66s` |
| `ISC` Only (`--ibc 0 --isc 1`) | `3,023 B` | `-90.13%` | **`inf` (lossless)** | `0.33s` |
| **`IBC + ISC`** (`--ibc 1 --isc 1`) | **`2,296 B`** | **`-92.50%` (`-38.26%` vs `IBC`)** | **`inf` (lossless)** | `0.41s` |

## AI Development Team (Swarm)

This project was designed, implemented, and verified via multi-agent collaboration orchestrated by **Antigravity** (Google Deepmind):

| Role | Responsibility | Model |
|---|---|---|
| `coordinator` | Overall architecture, T/AI 109.2—2021 spec breakdown, task scheduling, and final acceptance | Antigravity |
| `architect` | Core types, HLS headers, presets, CLI, and documentation | Gemini 4 Hydrogen (High) |
| `entropy` | Dual-window MAEC, SRCC, and normative CABAC syntax | Gemini 4 Neon (XHigh) |
| `intra-tq` | EIPM intra prediction, integer transforms, quantization, and AVX2 SIMD kernels | Gemini 4 Hydrogen (High) |
| `inter-loop` | Inter ME/MC, MVP/HMVP/UMVE, IBC, DBF, rate control, and main encoding pipeline | Gemini 4 Neon (High) |
| `verifier` | Strict conformance E2E suite, SIMD/MT determinism checks, and performance benchmarks | Gemini 4 Hydrogen (Medium) |
| `monitor` | Swarm progress tracking and stall detection | Gemini 4 Hydrogen (Low) |
