# AVS3 High Profile Clean-Room Video Encoder (v0.2.2 — Rust + AVX2/VNNI + ASM)

[English](README.md) | [简体中文](README.zh-CN.md) | [Progress & Roadmap](docs/ROADMAP.md)

> **Notice / Disclaimer**: This repository is an **experimental / testing-only** clean-room implementation of an AVS3 High Profile (`0x30` / `0x32`) encoder written for research, conformance testing, and performance evaluation. It is **not** intended for production deployment. External conformance validation tools (such as HPM-15.0-derived validators) are **not** included in this repository.

A clean-room, from-scratch **AVS3 High Profile** (`0x30` 8-bit & `0x32` 10-bit) video encoder written in **Rust 2021** with **zero external crates** (`std`-only), derived exclusively from the normative specification **T/AI 109.2—2021**.

- **Memory-Safety Isolation**: `src/main.rs` enforces `#![forbid(unsafe_code)]` and `src/lib.rs` enforces `#![deny(unsafe_code)]`. All `unsafe` code (SIMD intrinsics, `AlignedVec<T>`, and Stage C `global_asm!` transform kernels) is strictly isolated inside `src/simd.rs` with scalar fallback and `--simd 0|1` verification toggle.

## Features

- **Profiles & Bit Depths**: AVS3 High 8-bit (`0x30`) and High 10-bit (`0x32`), with Appendix B auto-level selection (`level_id` Tables B.2–B.23) and non-LCU / non-mod-16 picture boundary handling.
- **Coding Structures**: All-Intra (AI), Low-Delay P (LD-P), and hierarchical Random-Access B (RA-B, GOP 4, 8 & 16 B-Pyramid) with normative DPB/RPL0/RPL1 management, deterministic scenecut detection (`--scenecut`), and dynamic Mini-GOP closing (`--dynamic-gop`).
- **Dual Preset Families & Screen Content Tunes**:
  - **Universal** (`--preset ultrafast|superfast|veryfast|fast|medium|slow|veryslow|placebo`, default `medium`)
  - **Zerolatency** (`--preset zl-ultrafast..zl-placebo` or `--tune zerolatency --preset <name>`)
  - **Screen Content Coding (SCC)** (`--tune scc` or `--tune zl-scc` enabling `IBC` + `ISC/SP` + `Intra-HMVP` + `AMVR` + `8-step UMVE`)
- **v0.2 Architecture & Optimization Highlights (Arrow Lake <=256-bit SIMD + ASM + MT)**:
  - **Runtime 3-Tier `DspTable` Dispatch & Aligned Buffers**: Initialize-once `OnceLock<CpuCaps>` + single relaxed `AtomicPtr<DspTable>` selecting `Scalar` / pure `AVX2` / `AVX2+VNNI` (`--simd 0|1` toggle, `--verbose` prints exact `DSP:` ISA probe); 64-byte base-aligned `AlignedVec<T>` (`stride_y` 64-pel / `stride_c` 32-pel); bit-exact Castagnoli SSE4.2 **CRC32C** (`0x82F63B78`) + AVX2 `match_len_u16` for `ISC/SP`.
  - **Tier 2 AVX2 + VEX-Only VNNI Kernels** (`143/143` VEX `vpdpwssd`, **`ZMM=0`**, **`EVEX=0`**, **`vpgather=0`**, **`aadd=0`**): CPUID-gated `AVX-VNNI` / `AVX-VNNI-INT16` / `AVX-VNNI-INT8` with pure AVX2/SSE4.1/Scalar fallbacks covering `ESAO` & `CCSAO` (`vpshufb` in-register LUTs, zero gather), `ALF`/`EALF` (exact `i64` stats accumulation), `AWP` (`vpdpwuud` + `awp_blended_sad`), `BGC`, `OBMC`, `BIO`, `DMVR`, Affine 1/16-pel luma & 1/32-pel chroma MC (`w >= 4` fast paths, fixing the P0-1 scalar fallback), `intra_bilinear`, and `pack_u16_to_u8`.
  - **Stage C Zero-Transpose, Zero-Spill `extern "sysv64"` `global_asm!` Transform Engine** (`src/simd.rs`, `mod stage_c_tr`): **13 hand-tuned assembly kernels** (`DCT-II` `4x4`/`8x8` + general 2D `DCT-II`/`DST-VII`/`DCT-VIII` horizontal/vertical passes in pure AVX2 & AVX2+VNNI, Windows COFF + ELF, `0` YMM spills, `vzeroupper; ret` epilogue), cutting transform runtime share from `~30–33%` to **`<5%`**.
  - **Persistent Thread Pool, Parallel Loop Filters & Lossless RA-B FPP (P2)**: Zero-`unsafe` persistent work-stealing `Avs3ThreadPool` (replacing `std::thread::scope`, reusing `WorkerScratch` across frames/patches); **0B-exact** 2-pass parallel DBF & parallel `ESAO`/`CCSAO`/`ALF` (`Arc`-backed read-only views); lossless hierarchical **RA-B Frame-Parallel Processing (`FPP`)** (`GOP-4`: `{B1,B3}` 2-way; `GOP-8`: `{B2,B6}` 2-way -> `{B1,B3,B5,B7}` 4-way; `GOP-16`: `2 -> 4 -> 8`-way; **0% BD-Rate penalty, 0B ST == MT exact**).
  - **Entropy, Cache & Algorithmic Overhaul (P0–P2)**: Compact 4-byte `MaecCtx(u32)` (`MaecRdoState` **`-33.2%`** to `1,768 B`) + zero-alloc nested RDO undo trail (`rdo_checkpoint`/`rdo_restore`/`rdo_rollback`/`rdo_commit`); `OnceLock` diagonal scan LUT (`srcc::get_scan_order_yx`, ~544 KB) & `MaecEncoder::fill_ctx_pair_costs_q8`; two-stage `RdoqMode` (`Off`/`WinnerOnly`/`Top2`/`Full`); per-LCU 2048-entry generation-reset `LcuSubCuCache`; systematic QT/BT/EQT pruning (`mtt_max_depth`, Alpha-Beta `cost_limit`, redundant BT ban, Skip/`CBF==0` early stop); and P0 zero-loss redundancy elimination (`PrecomputedIntraLuma`, `SbtBaseCache`, `CommittedCuLog` CABAC-only Stage-3 LF replay, `OnceLock<AwpWeightLut>` `2.89 MB`).
- **v0.2.1 Post-M9 Optimization & Coding Highlights (`5.1.1`–`5.1.3` + `5.2.1`)**:
  - **5.1.1 Entropy Coding Frontier (0B Exact, `1.15x–1.26x`)**: Branchless `update_ctx_val` + fused `maec_rdo_bin_step` (compile-time constants, bounds-proofed `LPS_BITS_Q8`), `#[cold] #[inline(never)]` real arithmetic coders, `push_undo_range`, 32-byte `POPCNT5_CAP3` LUT (eliminating portable-x86_64 SWAR `count_ones()` in SRCC & all 12 RDOQ sites), bottom-up OR-fold `find_scan_region_xy`, DC-only `(0,0)` fast path, `const MODE` direct-RDO SRCC kernels, and batched `encode_egk_ep`/`encode_tu_ep`.
  - **5.1.2 ME & Subpel Kernels (0B Exact, E2E `1.19x` vs `5.1.1`)**: 5 new <=256-bit `DspTable` kernels (`sad_x4_u8`, `sad_x4_u16`, fused `bi_pred_sad_u8`, fused `bi_pred_sad_u16`, non-destructive `avg_pel_u16`) + `bi_pred_avg` `w >= 4` SSE4.1 path; lazy DPB-reusable exact 8-tap frame-level Hpel cache (`hpel_y[0..3]` + 8-bit `hpel_u8[0..3]`, `hpel_margin = 56`, skipping AI/leaf B-frames); 4-way batched Coarse4/Diamond/Hpel ME; 12-phase `QPEL_MIDPOINT` fused Qpel ME; zero-copy `mem::swap` bi/SMVD refinement.
  - **5.1.3 Intra RMD Pruning & Quant/RDOQ SIMD (`256_ai_slow` `1.46x`, `320_rab_slow` `1.15x`, Full E2E `<4m` / `1.39x` vs M9)**: 256-bit 4-block AVX2 Hadamard SATD (`hadamard_4x4_quad_avx2`) + SSE4.1 4x4 tail; 4-wide single-YMM `quant_block`/`dequant_block`; AVX2/SSE4.1 `rdoq_find_cand_sr_xy` (safe for `i32::MIN`) + integer fast-skip & OR-fold `recompute_sr`; zero-mutation read-only `IntraLumaModeCostCache` (0B exact); true-angle monotonic 62-mode `EIPM_ANG_ORDER` two-stage coarse-to-fine RMD on `medium`/`slow`/`veryslow` (`ultrafast..fast` and `placebo` remain 0B exact).
  - **5.2.1 Scenecut, Dynamic Mini-GOP & GOP-16 B-Pyramid**: Level-order GOP-16 B-Pyramid (`sqh.output_reorder_delay = 8` when `max_dpb_size >= 11`, tight-DPB `ORD16_SM` fallback `<= 4`) unlocking **`2 -> 4 -> 8`-way lossless FPP** (pure `1x1` single-patch: `1T -> 4T` **`2.35x`**, `1T -> 8T` **`3.04x`**, 0B exact; **`-9.58%`** bytes vs GOP-4); zero-alloc `HalfResAnalyzer` + deterministic `eval_scenecut` + Cutree cross-scene barrier + RA-B/LD-P dynamic Mini-GOP close & Closed-GOP I-frame insertion (multi-scene A/B: RA-B GOP-16 **`-46.4%` bits / `+12.46 dB` / `1.72x` faster**; LD-P **`-47.2%` bits / `+10.54 dB` / `1.37x` faster**).
- **v0.2.2 Feature, Quality, Multi-Core & I/O Highlights (`5.2.2`–`5.4.1`)**:
  - **5.2.2 Spatial Variance AQ + Psy-RD / Psy-RDOQ**: Frame-level deterministic pure-`u64` `16x16` `vaq_qp_map` (`--aq-mode 0..3`, `--aq-strength 0.0..3.0`, AVS3 8-QP/octave calibrated), `orig_ac_prefix` 2D integral image, energy-preserving Psy-RD (`--psy-rd`) & Psy-RDOQ (`--psy-rdoq`, `quant_block_rdoq_[wq_]psy`), `--tune psnr|zl-psnr`, plus 2 new <=256-bit `DspTable` kernels (`ac_energy_u16`, `ac_energy_4x4_map`).
  - **5.2.3 2-Pass VBR / ABR & Adaptive Chroma QP**: Deterministic DOI-order stats export/import (`--pass 1|2`, `--stats`, `--qcomp`), `TwoPassPlan::solve` (log-space bisection + leaky-bucket VBV/BBV clamping & cross-preset closed-loop convergence), saturation-adaptive per-picture chroma QP (`--chroma-qp-offset`, `--chroma-qp-adapt`), and Lagrange-consistent `2^((QP_Y - QP_C)/4)` chroma SSE weighting.
  - **5.2.4 Loop Filter Solver Quality**: `O(K*M^2)` exact contiguous-interval DP `ALF`/`EALF` class merging (`solve_alf_luma_order_dp`), 3-pass coordinate descent + Exp-Golomb polish, FPP-safe per-temporal-layer `AlfHistory` (zero cross-layer eviction, mathematically 0B `1T == NT` across arbitrary GOPs), and unified chroma lambda `2^((qp_c - qp_y)/4)` across `ALF`/`ESAO`/`CCSAO`.
  - **5.3.1 Lossless Single-Patch `Row-MT` & All-Intra `Frame-MT`**: Zero-`unsafe` LCU-row wavefront parallelism inside single patches (`--row-mt`, `AtomicUsize`+`Condvar` IBC-aware dependency span + `CompactLcuExport`) and lossless All-Intra frame-parallel waves (`--frame-threads`, up to `eff_threads.min(8)` frames; RA-B FPP gated on `--frame-threads`).
  - **5.3.2 Parallel Lookahead & Pure-Safe Async I/O**: Reused `Arc<Vec<u8>>` half-res planes + row-parallel 2x2 downsampling/coarse-ME (`simd::sad_x4_u8`) + `LookaheadQueue` `pic_pool` reuse; pure-safe (`#![forbid(unsafe_code)]`) `AsyncReader` (4-frame `Avs3Pic` recycle prefetch) & `AsyncWriter` (8-slot recycled `Vec<u8>` bitstream/recon writer, `--async-io`, forced `0` on zerolatency/`flush_per_frame`).
  - **5.3.3 SCU Hot/Cold SoA Split**: Replaced 17 scattered per-4x4 SCU heap `Vec`s (`35 B/SCU`) with 16-byte aligned `ScuHot` + warm `scu_cu_id` (`4 B/SCU`) + lazy cold `scu_bv` / `scu_affine_pos` (`0 B` when unused -> **`20 B/SCU`, `-42.9%` footprint** on normal video); `O(1)` `ScuHot::cu_h()`/`cu_w()` lookup in `cabac_syntax.rs`; single-pass `scu_hot.fill(...)` commit; Row-MT/Patch-MT per-row SCU copies cut by **`88%`**.
  - **5.4.1 Pipe I/O (`-i -` / `-o -`) & Native `YUV4MPEG2 (.y4m)` Parser**: Pipe-safe 10B prefix auto-detection (`--y4m <0|1>`, handles fragmented 1–2B reads), progressive `Ip` `C420`/`420jpeg`/`420mpeg2`/`420paldv` (8-bit) & `C420p10` (10-bit -> auto `0x32` High 10), auto width/height/bit_depth/Table 48 fractional fps (`24000/1001..300/1`), strict `stdout` cleanliness (all logs/verbose/MD5/summary routed to `stderr` when `-o -`), compatible with `--async-io 1|0` and zerolatency streaming.
- **Rate Control, Lookahead CRF/Cutree, & Zerolatency Streaming**:
  - Lookahead **CRF** (`--crf`, optional VBV cap via `--vbv-maxrate`/`--vbv-bufsize`) and backward temporal propagation **Cutree** adaptive QP (`--cutree`, `--lookahead 0..40`) for LD-P & RA-B
  - Frame + LCU-row CBR & leaky-bucket BBV/VBV rate control (`--bitrate`, `--vbv-maxrate`, `--vbv-bufsize`) with **Appendix C Eq. (C.2) Method 1** 90 kHz `bbv_delay` (`--bbv-delay 1`) and deterministic underflow re-encode guard
  - Periodic Intra Refresh (`--intra-refresh 1`) rolling intra LCU column wave with constrained MV search
  - Repeat Headers (`--repeat-headers 1`) emitting `00 00 01 B0` SQH before every intra frame
  - Zero reorder delay (`low_delay=1`, `output_reorder_delay=0`, `picture_output_delay=0`), lookahead 0, and per-frame stream flush
- **High Profile Mandatory & Optional Tools**:
  - **MAEC** dual-window logarithmic arithmetic coder & 440 Table 60 contexts (`src/maec.rs`)
  - **SRCC** scan-region coefficient coding across `4x4..64x64` TUs (`src/srcc.rs`) with 5-bit rolling bitmasks
  - **EIPM** 66-mode luma intra prediction & **MIPF** 4-tap intra interpolation (`src/intra_pred.rs`)
  - **SbTMVP** 4-subblock temporal MVP & **HMVP** (`UNIFIED_HMVP_2`) (`src/mvp.rs`)
  - **IBC**, **AMVR**, & **Enhanced UMVE**: Intra Block Copy with `Intra-HMVP` (up to 12 entries), `ABVR` (`1`-pel/`4`-pel), VPDU/LCU-row constraints, and 8-tap-free `{32, 32}` chroma filtering (`src/ibc.rs`); Adaptive Motion Vector Resolution (`amvr_idx 0..4`, `--amvr`); Enhanced Ultimate Motion Vector Expression (`5`-step/`8`-step sets, `--umve`, `--umve-step-set`)
  - **Route A (`M7`) Compression Tools**: SRCC-coupled **RDOQ** (`--rdoq 1`), **SMVD** symmetric MVD for B-pictures (`--smvd 1`), **ESAO** (`--esao 1`) and **ALF`/`EALF** (`--alf 1`, `--ealf 1`) via deterministic two-stage picture packaging (`src/loop_filter.rs`), **AWP** angular weighted prediction for P/B Skip/Direct (`--awp 1`), and 4/6-param **Affine** motion compensation (`--affine 1`, 1/16-pel luma / 1/32-pel chroma + mandatory `MemoryAccess` guard)
  - **Optional High Profile Tools (`M8`)**:
    - **Wave 1 (`CCSAO` + `BGC`)**: Cross-Component SAO (`--ccsao 1`, Mode 0 Band + Mode 1 Edge using post-DBF pre-ESAO luma/chroma classification and post-ESAO chroma offsets in `DBF -> ESAO -> CCSAO -> ALF/EALF` order) and Bi-directional Gradient Correction (`--bgc 1`, luma & chroma refinement on Bi-Inter CUs `w*h >= 256` with full SCU/HMVP/Spatial/UMVE/Affine propagation)
    - **Wave 2 (`BIO` + `DMVR` + `OBMC`)**: Zero-CU-syntax inter refinements — Bi-directional Optical Flow (`--bio 1`, 4x4 optical flow incl. per-subblock `SbTMVP`), Decoder-side MV Refinement (`--dmvr 1`, `<=16x16` Table 110 21-pt SAD + parabolic subpel refinement), and Overlapped Block MC (`--obmc 1`, Sec 9.5.7.11 top/left uni-motion derivation + Tables 118–119 blending with B-PicHdr `picture_obmc_blending_set_index`)
    - **Wave 3 (`ISC / SP`)**: Intra String Copy Ordinary String (`OS`) submode (`--isc 1`, `src/isc.rs`) with `TravScan`, overlap-safe `NoOverlapStrLen`, VPDU/budget legality, shared 12-entry `IntraHmvpTable` & IBC `CBVP` interop, DBF boundary skip (Sec 9.10.2), CRC32C/AVX2 hash matching, and single-pass `zl-scc` integration
  - **Milestone 9 Tools (`Weight Quant` + `EMVR` + `ISC EVS/UBVS`)**:
    - **Wave 1 (`Weight Quant` + `EMVR`)**: Frequency-domain Weighted Quantization Matrix (`--wq 1` / `--weight-quant 1`; Appendix D default `4x4`/`8x8`, Sec 9.2.7.2 parametric models `0/1/2` with `delta1`/`delta2`, SQH/PicHdr custom matrices, Sec 9.2.7.3 upsampling, `>=32` zero-out, Sec 9.6.2 dequant & RDOQ integration) and Extended MVR (`--emvr 1`, `extend_mvr_flag` ctx `115`, Sec 9.5.7.6.4 & Table 94 HMVP lookup with cross-list distance scaling; default on for `slow`..`placebo` incl. `zl-slow+`)
    - **Wave 2 (`ISC / SP` EVS/UBVS Submode)**: Equal-Value String & Unmatched Pixel String non-ordinary submode (`--isc-evs 1`, auto-enables `--isc 1` unless `--isc 0`; `picture_isc_evs_ubvs_enable_flag`, `isc_subtype_flag` ctx `418` + Table 60 ctx `419..427`, Tables 41–42, Sec 9.5.6.5/9.7.3.3 patch-local per-LCU-row state reset & `EvsDpb`/VPDU/budget constraints, `TravScan` prediction, Stage-3 0B CABAC-only replay, and `zl-scc` single-pass integration)
  - In-loop Deblocking Filter (`--dbf 0|1`, `--dbf-type 0|1`), **CUDQP** (`--cudqp 1`), Enhanced **TSCPM** (`--tscpm 1`), **IST** (`--ist 1`), **SBT** (`--sbt 1`), and `00 00 01 B2` (`0x10`) picture MD5 user-data (`--md5 1`)

## Architecture

| Module | Role |
|---|---|
| `src/types.rs` | Normative constants, `PredMode`, `Avs3Cfg` (incl. `scenecut_thresh`, `dynamic_gop`, `aq_*`, `psy_*`, `pass`/`qcomp`/`chroma_qp_adapt`, `row_mt`, `frame_threads`, `async_io`), `ScuHot` (16B aligned hot/cold SoA split + lazy `scu_bv`/`scu_affine_pos`), `Avs3Pic` (`AlignedVec<T>`, lazy `hpel_y`/`hpel_u8`), `WeightQuantPicParam`, `Esao`/`Ccsao`/`AlfPicParam`, `IscPart`/`IscEvsCu`, `CuInfo`, `Dpb` |
| `src/tables.rs` | Appendix B level limits + BBV-aware selector, Table 48 fps (`fps_ratio_to_frame_rate_code`), Table 86 chroma QP, Table 124 `AVS3_ESAO_TABLE_UV`, Table 76/112/114 AWP & Affine, Table 110 DMVR search pos, Tables 118–119 OBMC weights, Appendix D & Sec 9.2.7.2 WQM tables |
| `src/preset.rs` | Rebalanced dual preset families (`Preset`, `Tune` incl. `Psnr`/`ZerolatencyPsnr`, `RdoqMode`, `PresetParams` incl. `mtt_max_depth`, `tree_prune_level`, `cu_cache_enable`, `default_aq_*`/`psy_*`/`chroma_qp_adapt`/`row_mt`/`frame_threads`/`async_io`, M7–M9 tools), `resolve_threads`, `apply_preset_to_cfg` |
| `src/bitstream.rs` | Bit-level writer, Exp-Golomb `ue(v)`/`se(v)`, normative Appendix A (`'10'` stuffing) anti-emulation |
| `src/hls.rs` | SQH (`0xB0`, incl. Table 16 WQM & `emvr_enable_flag`), I/Inter-PicHdr (`0xB3`/`0xB6` incl. Table 29/30 WQM, Table 37 ALF/EALF, Table 38 ESAO, Table 39 CCSAO, OBMC, ISC OS & EVS/UBVS flags), PatchHdr (`0x00..0x7F`), `compute_auto_patch_grid`, PatchEnd/SeqEnd/MD5 |
| `src/simd.rs` | Isolated `#[allow(unsafe_code)]` 3-tier `DspTable` (`Scalar`/`AVX2`/`AVX2+VNNI`), `AlignedVec<T>`, SSE4.2 CRC32C, `sad_x4_{u8,u16}`, fused `bi_pred_sad_{u8,u16}`, `avg_pel_u16`, 4-block SATD, `ac_energy_{u16,4x4_map}`, `w>=4` quant/dequant & `rdoq_find_cand_sr_xy`, `vpshufb` ESAO/CCSAO, ALF/EALF, AWP/BGC/OBMC/BIO/DMVR, Affine/inter MC (`w >= 4`), `intra_bilinear`, `pack_u16_to_u8`, and 13 Stage C `global_asm!` transform kernels (`mod stage_c_tr`) |
| `src/maec.rs` | Dual-window MAEC arithmetic coder, compact 4B `MaecCtx(u32)` (440 Table 60 contexts incl. `CTX_EXTEND_MVR = 115` & `CTX_ISC_* 418..427`, `MaecRdoState` `-33.2%`), branchless `maec_rdo_bin_step`, `#[cold]` real coders, zero-alloc nested RDO undo trail (`push_undo_range`), and batch `fill_ctx_pair_costs_q8` |
| `src/srcc.rs` | Scan Region-based Coefficient Coding (`SRCC`, Table 36), `OnceLock` diagonal scan LUT (`get_scan_order_yx`), 32B `POPCNT5_CAP3` LUT, OR-fold `find_scan_region_xy`, DC-only fast path, `const MODE` direct-RDO kernels, 5-bit rolling bitmasks, `SrccRegionThresholds`, and RDOQ cost helpers |
| `src/cabac_syntax.rs` | QT/BT/EQT tree (`Table 34`), implicit splits, `CHROMA_NOT_SPLIT`, Intra/Inter/IBC/ISC-OS/ISC-EVS-UBVS CU syntax (`Tables 35, 40, 41 & 42`), `IntraLumaModeCostCache`, batched `encode_egk_ep`/`encode_tu_ep`, AMVR, EMVR, UMVE, SMVD, BGC, AWP, Affine, LCU ESAO/CCSAO/ALF flags |
| `src/intra_pred.rs` | 66-mode `EIPM`, `MIPF` 4-tap interpolation (Tables 101–102), MPM derivation, Chroma DM/DC/Hor/Ver/Bi/TSCPM (AVX2 `intra_bilinear`) |
| `src/transform.rs` | Bit-exact forward & inverse integer DCT-II (`4..64`), DST-VII (`4..32`), and DCT-VIII (`4..16`), routed to Stage C zero-transpose `global_asm!` |
| `src/quant.rs` | Normative Table 100 & Sec 9.6.2 WQM dequantization (`>=32` zero-out), dead-zone quantization (`quant_block_wq`), SRCC-coupled `quant_block_rdoq[_wq][_psy]` with `fill_ctx_pair_costs_q8` & `set_nz_mask` bit-scan |
| `src/dpb.rs` | Reference Picture List (`RPL0`/`RPL1`) & Decoded Picture Buffer management |
| `src/mvp.rs` | Spatial MVP, TMVP, `SbTMVP`, `HMVP`, `AMVR`, `EMVR` (`derive_emvr_mvp`, Table 94), Enhanced `UMVE`, `AWP` (Table 99), `Affine` MVP/merge + `MemoryAccess` guard, `BGC` state propagation, and `OBMC` Sec 9.5.7.11 neighbor uni-motion derivation |
| `src/ibc.rs` | Normative `IBC` (shared 12-entry `IntraHmvpTable`, 7-class `derive_cbvp_all` with ISC neighbor interop, LCU-128 VPDU constraints, `{32, 32}` chroma filter, `sad_u8` `ibc_search_cu`) |
| `src/isc.rs` | Safe normative `ISC / SP` engine: Ordinary String (`OS`) & `EVS/UBVS` (`isc_evs_on_lcu_start`, `isc_evs_update_row_state`, `isc_evs_validate_cu`, `isc_evs_ubvs_predict_cu`, `isc_evs_ubvs_search_cu`), `TravScan`, `NoOverlapStrLen`, `EvsDpb`/VPDU/budget legality, CRC32C/AVX2 hash matching |
| `src/inter_mc.rs` | Zero-alloc `MeScratch` SIMD MC/ME (`build_pic_hpel_planes`, `sad_x4`, 12-phase `QPEL_MIDPOINT`, zero-copy bi/SMVD), `SMVD`, `OnceLock<AwpWeightLut>` `AWP` (`Tables 115–117`), `Affine` 1/16-pel luma & 1/32-pel chroma MC, `BGC` refinement, `BIO` optical flow, `DMVR` 21-pt refinement, and `OBMC` top/left blending |
| `src/deblock.rs` | AVS3 In-Loop Deblocking Filter (Section 9.10, standard & improved High Profile `dbf_type=1`, Intra/IBC guard, `ISC` edge skip per Sec 9.10.2, 0B-exact 2-pass parallel DBF) |
| `src/loop_filter.rs` | Normative `ESAO` (`Sec 9.11.2`), `CCSAO` (`Sec 9.11.3`), & `ALF`/`EALF` (`Sec 9.12`) with exact contiguous-interval DP class merging, Golomb polish, per-temporal-layer FPP-safe `AlfHistory`, unified chroma $\lambda_c$, and parallel `Arc`-backed `*_encode_picture_par` |
| `src/rc.rs` | CBR + leaky-bucket BBV/VBV (`compute_bbv_delay` Eq. C.2) + Lookahead CRF/VBV + 2-Pass VBR/ABR (`Pass1FrameStat`, `TwoPassPlan::solve`, configurable `qcomp`) |
| `src/encoder.rs` | Zero-`unsafe` persistent `Avs3ThreadPool`, lossless `Row-MT` wavefront (`CompactLcuExport`) + AI `Frame-MT` + RA-B `FPP` (GOP-4/8/16), parallel `HalfResAnalyzer` & `LookaheadQueue` `pic_pool`, VAQ/`orig_ac_prefix`/Psy-RD, saturation-adaptive chroma QP & Lagrange weights, `AlfHistory`, `EIPM_ANG_ORDER`, `LcuSubCuCache`, `CommittedCuLog` CABAC-only Stage-3 replay, two-stage `RdoqMode`, WQM/EMVR/EVS-UBVS RDO, QT/BT/EQT pruning, PIR |
| `src/md5.rs` | Clean-room RFC 1321 MD5 implementation + coded-plane `u16` picture digest (`0xB2`) |
| `src/yuv_io.rs` | 8-bit (`uint8`) & 10-bit (`uint16` LE) planar YUV420p I/O, pipe-safe native `YUV4MPEG2 (.y4m)` parser (`Y4mHeader`, `detect_and_open_input`, `y4m_read_{header,frame}`), border padding (`y_buf_u8` sync), and PSNR |
| `src/main.rs` | Pure safe (`#![forbid(unsafe_code)]`) CLI (`avs3enc`), Pipe I/O (`-i -` / `-o -`, clean `stdout`), `--y4m`, pure-safe `AsyncReader`/`AsyncWriter` prefetch/write pipeline, timing/FPS/P99 telemetry & `--verbose` `Config:`/`DSP:` diagnostics |

Project progress, unpublished local development items, and the post-`5.4` optimization backlog are tracked in [`docs/ROADMAP.md`](docs/ROADMAP.md). Normative clause indexes, verified formulas/tables, cross-tool dependencies, and stage-by-stage verification logs are documented in `docs/spec/` (`SPEC_INDEX.md`, `SPEC_KNOWLEDGE.md`, `DEPENDENCIES.md`, `TODO.md`).

## Rebalanced Dual Preset Families (`src/preset.rs`)

### Family A — Universal Presets (`--preset <name>`, default `medium`)

| Preset | Max RDO Depth | `mtt_max_depth` | QT/BT/EQT (Max EQT) | Min CU (RDO) | RMD -> Top K | Fast RMD Bits | Refs (L0/L1) | Search Range / Subpel | Bi-Refine | IST Top-K / SBT | RDOQ Mode | Default Tools | Auto MT Patch |
|---|---:|---:|---|---:|---:|:---:|---:|---|---:|---:|---|---|:---:|
| `ultrafast` | 3 | 0 | QT only | 16 | 5 -> 1 | Yes | 1 / 1 | 16 / `None` | 0 | 0 / No | `Off` | `DBF` (single-pass) | Yes |
| `superfast` | 3 | 0 | QT only | 16 | 9 -> 1 | Yes | 1 / 1 | 16 / `Half4` | 0 | 0 / No | `Off` | `DBF`, `TSCPM`, `AMVR`, `UMVE` | Yes |
| `veryfast` | 4 | 1 | QT+BT | 8 | 13 -> 2 | Yes | 1 / 1 | 24 / `Qpel4` | 1 | 1 / No | `Off` | `superfast` + `SMVD`, `ESAO` | Yes |
| `fast` | 4 | 1 | QT+BT | 8 | 17 -> 2 | Yes | 2 / 1 | 32 / `Qpel4` | 1 | 1 / No | `Off` | `veryfast` + `CCSAO`, `ALF`, `OBMC` | Yes |
| `medium` | 5 | 2 | QT+BT | 8 | 25 -> 3 | Yes | 2 / 2 | 40 / `Qpel4` | 1 | 1 / No | `WinnerOnly` | `fast` + `IST`, `RDOQ`, `Affine`, `BGC`, `BIO` | Yes |
| `slow` | 5 | 2 | QT+BT+EQT (32) | 4 | 33 -> 4 | No | 3 / 2 | 48 / `Qpel8` | 2 | 2 / Yes | `WinnerOnly` | `medium` + `SBT`, `EALF`, `AWP`, `DMVR`, `EMVR` | Yes |
| `veryslow` | 6 | 3 | QT+BT+EQT (64) | 4 | 49 -> 5 | No | 4 / 2 | 64 / `Qpel8` | 3 | 4 / Yes | `Top2` | `slow` + `CUDQP` | Yes |
| `placebo` | 6 | 6 | QT+BT+EQT (64) | 4 | 65 -> 8 | No | 4 / 4 | 96 / `Qpel8` | 4 | 8 / Yes | `Full` | `veryslow` (`bgc_screen_only=false`, `cu_cache=false`) | No |

Additional internal knobs per preset (`ultrafast..placebo`):
- `tree_prune_level`: `4, 3, 3, 3, 2, 2, 1, 0`; `cu_cache_enable`: `false, true, true, true, true, true, true, false`
- `v0.2.2` defaults (`ultrafast..placebo`): `default_aq_mode`: `0, 0, 1, 1, 2, 2, 2, 2` (`cudqp=true` on `veryfast+`); `default_psy_rd`: `0, 0, 0, 0, 0.8, 1.0, 1.0, 1.0`; `default_psy_rdoq`: `0, 0, 0, 0, 0.5, 0.8, 1.0, 1.0`; `default_chroma_qp_adapt`: `false` (`ultrafast..fast`), `true` (`medium..placebo`); `default_row_mt`: `false` (`ultrafast`), `true` (`superfast..placebo`); `default_frame_threads` / `default_async_io`: `true` (Universal), `false` (`zl-*`). `--tune psnr|zl-psnr` and `--tune scc|zl-scc` reset `aq=0, psy=0, cudqp=false, chroma_qp_adapt=false`.
- `default_lookahead`: `0, 0, 8, 12, 16, 24, 32, 40`; `default_scenecut`: `0, 0, 40, 40, 40, 40, 40, 40` (`0` on all `zl-*`, AI, and PIR); `hierarchical_me`: `false` on `ultrafast..veryfast`, `true` on `fast..placebo`
- `amvr_max_modes`: `2, 2, 3, 3, 5, 5, 5, 5`; `umve_max_steps`: `2, 2, 3, 4, 5, 5, 8, 8`
- `ibc_search_range`: `32, 48, 64, 96, 128, 128, 128, 128`; `ibc_rdo_top_k`: `1, 1, 1, 1, 2, 2, 2, 4`
- `affine_search_level`: `0` (`ultrafast..medium`), `1` (`slow`/`veryslow`), `2` (`placebo`); `sbt_modes_mask`: `1` (`ultrafast..slow`), `3` (`veryslow`/`placebo`)

### Family B — Zerolatency Presets (`--preset zl-<name>` or `--tune zerolatency --preset <name>`)

All `zl-*` presets enforce strict 0-frame-delay invariants on top of the corresponding speed level:
- `low_delay = true`, `gop_size = 1`, `output_reorder_delay = 0`, `picture_output_delay = 0`, `max_dpb_size = 2` (`3` on `zl-slow..zl-placebo`)
- Lookahead disabled (`default_lookahead = 0`, `cutree = false`), P-only reference structure (`max_refs_l1 = 0`, `bi_refine_iters = 0`, `max_refs_l0 = 1` on `zl-ultrafast..zl-medium` and `2` on `zl-slow..zl-placebo`)
- `repeat_headers = true` (`0xB0` SQH before every intra frame), `flush_per_frame = true`, `emit_md5 = false` (unless `--md5 1`), `cross_patch_lf = false`, `auto_patch_for_mt = true`
- When `--intra-period` is omitted, Zerolatency defaults to open IPPP (`intra_period = 0`)
- **`zl-ultrafast` & `zl-superfast`**: remain **single-pass DBF-only** (`esao`/`ccsao`/`alf`/`ealf` off, `single_pass_commit = true`) for maximum real-time throughput
- **`zl-veryfast+`**: unlock P-frame-valid M7/M8/M9 tools (`ESAO`, `CCSAO`, `ALF`/`EALF`, `RDOQ`, `IST`, `SBT`, `Affine`, `AWP`, plus `EMVR` on `zl-slow..zl-placebo`; `OBMC` stays enabled in `PresetParams` and is auto-disabled on `low_delay`/AI by the CLI unless `--obmc 1` is passed), while keeping B-only tools (`SMVD`, `BGC`, `BIO`, `DMVR`) strictly off (`weight_quant` and `isc_evs` default off across all presets)

### Screen Content Tunes (`--tune scc` / `--tune zl-scc`)

- `--tune scc`: Enables `IBC` (`ibc_enable = true`), `ISC/SP` Ordinary String (`isc_enable = true`), shared `Intra-HMVP` (`num_intra_hmvp_cand = 12`), `AMVR` (`amvr_enable = true`), and Enhanced 8-step `UMVE` (`umve_enable = true`, `umve_step_set = 1`) on top of any Universal preset (`ultrafast..placebo`).
- `--tune zl-scc`: Combines **Zerolatency** 0-delay streaming defaults with **SCC** (`IBC` + `ISC/SP` + `AMVR` + `8-step UMVE`), e.g. `--preset fast --tune zl-scc` or `--preset zl-veryfast --tune zl-scc`.
- SCC tuning overrides: `isc_rdo_level = 1` on `ultrafast..medium` and `2` on `slow..placebo`; `awp` and `dmvr` are automatically disabled on `fast`/`medium` SCC to avoid wasted inter search on screen content.

Explicit CLI flags (`--dbf`, `--tscpm`, `--ist`, `--sbt`, `--cudqp`, `--patch-cols`, `--patch-rows`, `--gop`, `--intra-period`, `--scenecut`, `--dynamic-gop`, `--md5`, `--repeat-headers`, `--intra-refresh`, `--hmvp`, `--amvr`, `--emvr`, `--umve`, `--umve-step-set`, `--wq`/`--weight-quant`, `--wq-data-idx`, `--wq-model`, `--wq-param-idx`, `--wq-seq-custom`, `--ibc`, `--isc`, `--isc-evs`, `--intra-hmvp`, `--crf`, `--cutree`, `--lookahead`, `--bbv-delay`, `--rdoq`, `--smvd`, `--bgc`, `--bio`, `--dmvr`, `--obmc`, `--esao`, `--ccsao`, `--alf`, `--ealf`, `--awp`, `--affine`) always override preset defaults.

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

# Native YUV4MPEG2 (.y4m) input (auto-detects W/H/bit-depth/Table 48 fps, C420p10 -> 0x32)
target\release\avs3enc.exe -i clip_10bit.y4m -o out_10bit.avs3 --preset medium --gop 8 --intra-period 32

# Zero-temp-file Pipe I/O (logs/verbose/MD5 automatically routed to stderr when -o -)
ffmpeg -i input.mp4 -f yuv4mpegpipe - | target\release\avs3enc.exe -i - -o - --preset fast --gop 8 --crf 26 > out.avs3

# 2-Pass VBR/ABR with VBV/BBV control
target\release\avs3enc.exe -i in_720p.yuv -o pass1.avs3 -w 1280 -h 720 --preset fast --gop 8 --crf 26 --pass 1 --stats enc.log
target\release\avs3enc.exe -i in_720p.yuv -o pass2.avs3 -w 1280 -h 720 --preset medium --gop 8 --bitrate 1500 --vbv-maxrate 2500 --vbv-bufsize 1000 --pass 2 --stats enc.log
```

Key streaming, rate-control & SCC options:
- `--preset <name>` / `--tune <default|zerolatency|scc|zl-scc>`: Select Universal, Zerolatency, Screen Content, or Zerolatency-SCC preset profile.
- `--crf <float>`, `--cutree <0|1>`, `--lookahead <0..40>`: Constant Rate Factor quality mode (mutually exclusive with `--bitrate > 0`), Cutree temporal propagation AQ (default on with `--crf` on non-ZL Inter, forces `cudqp` on unless `--cudqp 0`), and lookahead window depth.
- `--bbv-delay <0|1>`: Emit exact Appendix C Eq. (C.2) Method 1 90 kHz `bbv_delay` in picture headers (default `1` when `--bitrate > 0`, `0` otherwise).
- `--ibc <0|1>`, `--isc <0|1>`, `--isc-evs <0|1>`, `--intra-hmvp <0..12>`: Enable Intra Block Copy, Intra String Copy (Ordinary String submode), ISC `EVS/UBVS` submode (auto-enables `--isc 1` unless explicit `--isc 0`, default `0`), and configure shared Intra-HMVP table capacity (`12` default whenever IBC or ISC is active).
- `--amvr <0|1>`, `--emvr <0|1>`, `--umve <0|1>`, `--umve-step-set <0|1>`: Enable Adaptive MV Resolution (`1/4..4`-pel), Extended MVR via HMVP (`slow..placebo` incl. `zl-slow+` default `1`), and Ultimate MV Expression (`0`=5-step `1/4..4`-pel, `1`=8-step `1/4..32`-pel).
- `--wq <0|1>` (alias `--weight-quant`), `--wq-data-idx <0|1|2>`, `--wq-model <0|1|2>`, `--wq-param-idx <0|1|2>`, `--wq-seq-custom <0|1>`: Enable Weighted Quantization Matrix (default `0`), select source (`0`=Appendix D/SQH custom, `1`=parametric, `2`=PicHdr custom), parametric model (`0..2`), parametric preset (`0`=default, `1`=delta1, `2`=delta2), and emit custom WQM in SQH when `--wq-data-idx 0`.
- `--rdoq <0|1>`, `--smvd <0|1>`, `--bgc <0|1>`: Enable SRCC-coupled Rate-Distortion Optimized Quantization, B-frame Symmetric MVD, and Bi-directional Gradient Correction (Bi-Inter CUs `w*h >= 256`).
- `--bio <0|1>`, `--dmvr <0|1>`, `--obmc <0|1>`: Enable B-frame Bi-directional Optical Flow, Decoder-side MV Refinement, and Overlapped Block Motion Compensation (zero CU CABAC syntax overhead).
- `--esao <0|1>`, `--ccsao <0|1>`, `--alf <0|1>`, `--ealf <0|1>`: Enable Enhanced SAO, Cross-Component SAO (Mode 0 Band + Mode 1 Edge), and Adaptive Loop Filter / Enhanced 15-tap 64-region ALF (`DBF -> ESAO -> CCSAO -> ALF/EALF` two-stage packaging; `--ealf 1` implies `--alf 1`).
- `--awp <0|1>`, `--affine <0|1>`: Enable Angular Weighted Prediction (P/B Skip/Direct) and 4/6-parameter Affine motion compensation (Skip/Direct + 4-param Inter AMVP).
- `--threads <0..N>`: `0` uses `std::thread::available_parallelism()` and automatically computes a legal uniform multi-patch grid; `1` forces single-threaded encoding.
- `--bitrate <kbps>`, `--vbv-maxrate <kbps>`, `--vbv-bufsize <kbits>`: Enables Appendix C CBR + BBV rate control and sets normative `bit_rate` / `bbv_buffer_size` in SQH.
- `--gop <1|4|8|16>`, `--scenecut <0..100>`, `--dynamic-gop <0|1>`: Select coding structure (`1`=AI/LD-P, `4|8|16`=RA-B B-Pyramid; GOP-16 sets `output_reorder_delay = 8` when `max_dpb_size >= 11` and falls back to `4` otherwise), scenecut detection sensitivity (`0`=off, Universal `veryfast..placebo` default `40`, `ultrafast`/`superfast`/ZL/AI/PIR default `0`; explicit override allowed on ZL), and adaptive RA-B Mini-GOP closing on scenecut/keyframe (default `scenecut > 0`).
- `--intra-refresh <0|1>`: Enables Periodic Intra Refresh (rolling vertical intra LCU column wave + constrained left-region MV search) to eliminate I-frame bitrate spikes.
- `--repeat-headers <0|1>`: Emits `00 00 01 B0` SQH ahead of every intra picture for mid-stream join/recovery.
- `--simd <0|1>`: Runtime toggle for AVX2/VNNI/ASM acceleration (`1` by default, `0` forces scalar fallback).
- `--aq-mode <0..3>`, `--aq-strength <0.0..3.0>`, `--psy-rd <0.0..5.0>`, `--psy-rdoq <0.0..10.0>`: Spatial variance AQ (`0`=off, `1`=VAQ, `2`=Auto-VAQ, `3`=Auto-VAQ+Dark) and energy-preserving Psy-RD/Psy-RDOQ (`--tune psnr|zl-psnr` resets all to `0`).
- `--pass <0|1|2>`, `--stats <path>`, `--qcomp <0.0..1.0>`, `--chroma-qp-offset <-16..16>`, `--chroma-qp-adapt <0|1>`: 2-pass VBR/ABR rate control (stats file default `avs3_2pass.log`) and chroma QP offset / saturation-adaptive per-frame chroma QP (`--cb-qp-delta`/`--cr-qp-delta` override per plane).
- `--row-mt <0|1>`, `--frame-threads <0|1>`, `--async-io <0|1>`: Single-patch LCU-row wavefront parallelism (`1` on `superfast+`), lossless frame-level parallelism for AI & RA-B (`1` Universal, `0` ZL), and async input prefetch + output writer threads (`1` Universal, `0` ZL/`flush_per_frame`).
- `-i <path|->`, `-o <path|->`, `--y4m <0|1>`: Stdin/stdout pipe I/O (`-r -` rejected; `-o -` routes all logs/verbose/MD5/summary to `stderr` for binary-clean `stdout`) and YUV4MPEG2 auto/explicit parser (`W`/`H`/`d`/`fps` auto-detected from Y4M header).
- `-v, --verbose`: Prints per-frame stats plus `Config:` (incl. `rdoq`, `prune`, `mtt`, `cache`, `isc_evs`, `emvr`, `wq`, `sc`, `dgop`, `aq`, `psy`, `pass`, `qcomp`, `cqp`, `row_mt`, `fthreads`, `aio`) and `DSP:` ISA probe line.

## Build & Verification (`v0.2.2`, M1–M9 + `5.1.1`–`5.4.1`)

Requires Rust stable (`x86_64-pc-windows-gnu` on Windows with MinGW64 `gcc` on `PATH`, or any standard Rust 2021 toolchain).

```powershell
# Ensure cargo and MinGW64 gcc (on Windows) are on PATH
$env:RUSTFLAGS = "-D warnings"
cargo build --release
cargo test --release
```

Verified **`v0.2.2`** gate (M1–M9 + post-`v0.2` optimizations `5.1.1`–`5.4.1`):
- **Build & Audit**: `0` warnings, `0` external crates, `0` `unsafe` outside `src/simd.rs` (`#![forbid(unsafe_code)]` on `src/main.rs`); `llvm-objdump` confirms **`ZMM=0`, `EVEX(0x62)=0`, `vpgather=0`, `aadd=0`, `YMM spills=0`**, **`143/143`** VEX `vpdpwssd` across all kernels (incl. all 13 Stage C `global_asm!` symbols).
- **Unit Tests**: **158/158** passing (`157` lib + `1` bin via `cargo test --release`, adding `5.2.2` `ac_energy` SIMD/VAQ/Psy-RD/RDOQ, `5.2.3` 2-pass stats/VBV/chroma-adapt, `5.2.4` `AlfHistory` per-layer no-eviction & DP merge, `5.3.1` `Row-MT`/AI `Frame-MT`, `5.3.2` parallel `HalfResAnalyzer` & `pack_pic_yuv_bytes`, `5.3.3` `ScuHot` layout/lazy cold maps, and `5.4.1` Y4M/fragmented-pipe/`fps_ratio_to_frame_rate_code` tests).
- **End-to-End Strict Conformance (`tests/run_e2e.py --milestone all`)**: **129/129** strict M1–M9 + `5.2.1`–`5.3.2` cases (`0` errors, `0` warnings, valid `00 00 01 B1` end code, **0B `recon.yuv == dec.yuv`**) + **38/38** 0B `--simd 1 vs 0` / `ST == MT` / `aio=1 vs 0` determinism checks + **4/4** `5.4.1` Pipe & Y4M checks (`0` stdout pollution, 0B file-vs-pipe parity; full E2E runtime **`05:41`**).

## Performance Benchmarks

### `v0.2.2` Quality, Scaling, Memory & I/O Benchmarks (`5.2.2`–`5.4.1`)

| Phase | Key Result / Controlled A/B (Arrow Lake-HX) | Determinism / Conformance |
|---|---|---|
| **5.2.2 VAQ & Psy-RD/RDOQ** | Mixed dark/flat + texture (`320x192` 17f RA-B GOP-8 `medium` QP=32): **`-19.7%..-26.9%` bytes** & dark/flat-half **`+1.45..+1.64 dB`** (`SSIM 0.9949 -> 0.9961`); `slow` AC energy retention **`0.9970 -> 0.9990`** | `114/114` E2E, `28/28` 0B det. |
| **5.2.3 2-Pass VBR & Chroma QP** | Target convergence **`+0.06% / -0.05% / -0.07%`** across E2E; cross-preset `vf CRF28->med` **`+1.259 dB`** global / **`+1.388 dB`** hard half (BBV PASS); vivid QP=24 `adapt=1`: **`+1.625 dB` U-PSNR**; grayscale QP=24: **`-2.6%` B** | `119/119` E2E, `30/30` 0B det. |
| **5.2.4 ALF/EALF DP & `AlfHistory`** | Pure 4-pt BD-Rate (`320x192` 17f `slow` vs `ALF OFF`): `EALF 15-tap` **`Y=-0.31%, U=-5.34%, V=-7.75%`**; low-BR QP=42: **`-0.66%` B / `+0.026 Y / +0.493 U / +0.581 V dB`** | `122/122` E2E, `32/32` 0B det. (FPP-safe per-layer) |
| **5.3.1 `Row-MT` & AI `Frame-MT`** | Single-patch `1x1`: AI `640x384` `fast` `8T` **`7.548x` (`16.38 fps`, 94.4% eff.)**; LD-P `720p` `fast` `LCU=64` `8T` **`4.368x`** (`LCU=128` `2.893x`); RA-B GOP-8 `640x384` `fast` `8T` **`3.210x`** | **`0B` ST == 4T == 8T**; `126/126` E2E, `35/35` 0B det. |
| **5.3.2 Parallel Lookahead & Async I/O** | `1080p` 30f `ultrafast 8T` + `-r recon.yuv`: `aio=0` `50.32 fps` -> `aio=1` **`75.45 fps` (`1.499x`)**; `720p` 25f `fast --crf 26 --cutree 1 --lookahead 16 --gop 8` (`1x1`): `1T aio=0` -> `8T aio=1` **`3.012x`** | **`0B` exact**; `129/129` E2E, `38/38` 0B det. |
| **5.3.3 SCU Hot/Cold SoA Split** | `1080p` 30f `ultrafast 8T` + recon: **`1.170x` (`29.80 -> 34.86 fps`), Peak RSS `-44.7 MB (-8.4%)`**; `1080p` 17f `fast 8T`: Peak RSS **`-55.3 MB (-6.4%)`**; `1080p` 9f `medium 8T`: **`1.012x`, `-48.7 MB (-6.2%)`**; `720p` 17f `medium 1T`: **`1.027x`** | **`5/5` A/B `bs_eq=True` & `recon_eq=True` (0B)** |
| **5.4.1 Pipe I/O & Native Y4M** | `opt541_8bit_y4m_auto_file` (`raw_eq=True`), `opt541_10bit_y4m_auto_file` (`auto_0x32=True`), `opt541_pipe_y4m_stdin_stdout` (`aio=1/0`, `--verbose --md5 1`, `clean=True, eq=True`), `opt541_pipe_raw_yuv_zl_stdout` (`file_eq=True`) | **`4/4` PASS (`E=0/W=0`, `0B` exact)** |

### `v0.2.1` Post-M9 Optimization & Coding Gains (`5.1.1`–`5.1.3` + `5.2.1`)

| Phase | Key Result / Controlled A/B (Arrow Lake-HX) | Determinism / Conformance |
|---|---|---|
| **5.1.1 Entropy Frontier** | `320_rab_slow_10b_1T` **`1.260x`**, `m9_ks_10b_1T` **`1.259x`**, `320_rab_fast_1T` **`1.172x`**, `320_rab_slow_1T` **`1.169x`**, `320_rab_medium_1T` **`1.168x`**, `720p_medium_8T` **`1.161x`**, `416_gop8_med_2x2_8T` **`1.145x`** | `100% bs_eq=True` & `recon_eq=True` (0B exact vs M9); M1–M9 E2E `6m9s -> 5m38s` |
| **5.1.2 ME & Hpel Cache** | `320_rab_slow_1T` **`1.116x`**, `m9_ks_10b_1T` **`1.104x`**, `320_rab_fast_1T` **`1.064x`**, `720p_zl_uf_1T` **`1.035x`**; `320_rab_medium_1T` `--simd 1 vs 0` **`2.013x`**, `416_gop8_med_2x2` `1T vs 8T` **`3.260x`** | `100% bs_eq=True` & `recon_eq=True` (0B exact vs `5.1.1`); E2E `05:05 -> 04:16` (**`1.19x`**) |
| **5.1.3 Intra RMD & Quant/RDOQ SIMD** | `256_ai_slow_1T` **`1.463x`** (`+0.004 dB`), `256_ai_veryslow_1T` **`1.339x`** (`-0.006 dB`), `320_rab_slow_1T` **`1.149x`** (`-0.13% B`), `320_rab_slow_10b_1T` **`1.118x`**, `256_ai_placebo_1T` **`1.067x`** (0B exact) | `ultrafast..fast` & `placebo` **0B exact**; 104-case E2E **`03:57`** (**`1.39x`** vs M9) |
| **5.2.1 Scenecut + Dynamic Mini-GOP** | Multi-scene (`320x192` 32f, cuts at `10`/`21`, `medium` QP=28): RA-B `gop=16` **`-46.39%` bits / `+12.464 dB` / `1.72x`** (`14456B -> 7750B`); LD-P **`-47.23%` bits / `+10.544 dB` / `1.37x`** (`17756B -> 9370B`) | `109/109` E2E (`0/0, 0B`), `26/26` 0B det. |
| **5.2.1 GOP-16 B-Pyramid & 8-way FPP** | `320x192` 33f `moving` (`fast` QP=28): `GOP-16` **`-9.58%`** bytes vs `GOP-4` (`43943B -> 39732B`); pure `1x1` FPP scaling `1T 3.688s -> 4T 1.569s` (**`2.350x`**) `-> 8T 1.211s` (**`3.044x`**) | **`0B` ST == 4T == 8T exact** |

### v0.2 (Stages A–C + P0–P2) Benchmarks — Intel Core Ultra 7 255HX (Arrow Lake-HX)

All controlled A/B runs verified **`bs_eq=True` (0-byte exact)** between P2 and Stage C:

| Workload | Result (Stage C) | Speedup / Delta | Notes |
|---|---:|---:|---|
| `720p_zl_uf_1T` (`1280x720`, 30f, 1T) | **`0.350s` / `85.66 fps`** | **`+75.6%`** vs P2; **`+89.5%` FPS** / **`+4.13 dB`** / **`-16.5%` B** vs `v0.1` | Single-pass DBF + Stage C ASM |
| `320_rab_medium_1T` (`320x192`, 9f, 1T) | **`3.86s` (`2.33 fps`)** | **`9.3x`** vs `v0.1` (`36.08s`); **`1.338x`** vs P2 (`5.17s`) | `--simd 1 vs 0` = **`2.571x`** (0B exact) |
| `320_rab_slow_1T` (`320x192`, 9f, 1T) | **`5.00s` (`1.80 fps`)** | **`>36x`** vs pre-P1 `>180s` timeout; **`1.417x`** vs P2 (`7.08s`) | Two-stage RDOQ + Stage C ASM |
| `320_rab_slow_10b_1T` (10-bit, 1T) | **`7.73s`** | **`1.565x` / `+56.5%`** vs P2 (`12.11s`) | Full 10-bit tool stack |
| `320_rab_fast_1T` (`320x192`, 9f, 1T) | **`1.40s` (`6.43 fps`)** | **`1.502x` / `+50.2%`** vs P2 (`2.10s`) | Rebalanced `fast` preset |
| `416_gop8_med_2x2_8T` (`416x240`, 17f, 8T) | **`2.19s` (`7.77 fps`)** | **`1.521x`** vs P2 (`3.33s`); **0B ST == MT** | FPP+Patch scaling (P2): `1x1` 4T `2.00x`, `2x2` 8T `4.26x` |
| `720p_fast_8T` (`1280x720`, 9f RA-B, 8T) | **`2.26s` / `3.98 fps`** | **`1.299x`** vs P2 (`2.94s`) | Persistent pool + FPP |
| `720p_medium_8T` (`1280x720`, 9f RA-B, 8T) | **`6.51s` / `1.38 fps`** | **`1.455x`** vs P2 (`9.47s`) | Persistent pool + FPP |

**Rebalanced Monotonic 1T Quality Ladder** (`320x192`, 9f RA-B, P2):
`ultrafast 32.93 dB` -> `superfast 36.86 dB` -> `veryfast 38.68 dB` -> `fast 38.76 dB` -> `medium 39.23 dB` -> `slow 39.27 dB` -> `veryslow 39.37 dB`

**Stage C Post-Profile**: Transform share dropped from `~30–33%` to **`<5%`** (`transpose_8x8_i32` / unpack / permute vanished from Top 20). The next optimization frontier is pure entropy coding (`srcc` `10.7%` + `maec` `11.5%` = `~22%`).

### Key Compression Benchmarks (M6 / M7 / M8)

- **Route A (`M7`) Full-Stack Compression Gain** (`320x192` 8-bit 9f `moving`, `--preset medium` RA-B GOP-4, vs M6 baseline):

| QP | M6 Baseline (Bytes / Y-PSNR) | M7 Route A Full Stack (Bytes / Y-PSNR) | Delta |
|---:|---|---|---|
| 27 | `17,090 B` / `39.245 dB` | `16,184 B` / `39.674 dB` | **`-5.30% bits / +0.429 dB`** |
| 32 | `11,863 B` / `37.581 dB` | `11,466 B` / `38.320 dB` | **`-3.35% bits / +0.739 dB`** |

- **Milestone 8 Wave 3 (`ISC / SP`) Screen Content Compression** (`256x128` 8-bit 4f `scc` All-Intra, `--preset fast`, QP=26):

| Configuration | Bitstream Size | Bitrate Delta vs Base | Y-PSNR (dB) |
|---|---:|---:|---:|
| Baseline (`--ibc 0 --isc 0`) | `30,618 B` | — | `43.562` |
| `IBC` Only (`--ibc 1 --isc 0`) | `3,719 B` | `-87.85%` | `44.072` |
| `ISC` Only (`--ibc 0 --isc 1`) | `3,023 B` | `-90.13%` | **`inf` (lossless)** |
| **`IBC + ISC`** (`--ibc 1 --isc 1`) | **`2,296 B`** | **`-92.50%` (`-38.26%` vs `IBC`)** | **`inf` (lossless)** |

- **Route C `720p` Screen Content A/B** (`--threads 0 --simd 1`, QP=28):

| Mode / Comparison | Bitrate Delta | Y-PSNR Delta |
|---|---:|---:|
| All-Intra `--preset fast --intra-period 1` (`--ibc 0` -> `1`, 4f) | **`-92.61%`** (`29505.8 -> 2180.6 kbps`) | **`+2.69 dB`** |
| Zerolatency `zl-ultrafast` (`zerolatency` -> `zl-scc`, 16f) | **`-55.94%`** (`20084.2 -> 8848.5 kbps`) | **`+0.19 dB`** |
| Zerolatency `zl-veryfast` (`zerolatency` -> `zl-scc`, 16f) | **`-78.86%`** (`6206.9 -> 1311.9 kbps`) | **`+2.08 dB`** |
| Zerolatency `zl-fast` (`zerolatency` -> `zl-scc`, 16f) | **`-82.70%`** (`3475.9 -> 601.2 kbps`) | **`+2.99 dB`** |

- **Baseline `v0.1` Real-Time Reference (`M6` Quick Suite, MT+AVX2, QP=28)**: 720p `ultrafast` `122.8 fps` / `zl-ultrafast` `121.8 fps` / CBR2000+PIR `106.9 fps`; 1080p `zl-ultrafast` `61.6 fps` (`1080p60+`) / CBR2000+PIR `54.7 fps`.

## AI Development Team (Swarm)

This project was designed, implemented, and verified via multi-agent collaboration orchestrated by **Antigravity** (Google Deepmind):

| Role | Responsibility | Model |
|---|---|---|
| `coordinator` | Overall architecture, T/AI 109.2—2021 spec breakdown, task scheduling, and final acceptance | Antigravity (`Gemini Neon (XHigh)`) |
| `architect` | Core types, HLS headers, presets, CLI, and bilingual release documentation | Gemini Helium (High) *(formerly Hydrogen)* |
| `entropy` | Dual-window MAEC, SRCC, compact `MaecCtx`, RDO undo trail, and normative CABAC syntax | Gemini Neon (High) |
| `intra-tq` | EIPM intra prediction, integer transforms, quantization, AVX2/VNNI SIMD, Stage C `global_asm!` & `ISC` kernels | Gemini Neon (High) *(formerly Hydrogen)* |
| `inter-loop` | Inter ME/MC, MVP/HMVP/UMVE/EMVR, IBC, DBF/ESAO/CCSAO/ALF, persistent pool, RA-B FPP, RC, and main pipeline | Gemini Neon (XHigh) |
| `verifier` | Strict conformance E2E suite, SIMD/MT/FPP determinism checks, objdump audits, and performance benchmarks | Gemini Helium (Medium) |
| `monitor` | Swarm progress tracking and stall detection | Gemini Helium (Low) |
| `git-publisher` | Clean-room git hygiene, release tagging, and repository publishing | Gemini Helium (Low) |

## License

This project is licensed under the standard **MIT License** — see [`LICENSE`](LICENSE) for the full text. Individuals and organizations are free to use, copy, modify, merge, publish, distribute, sublicense, and sell copies of this software, including for commercial purposes, under the terms of the MIT License.

## Project Governance & Stance Notice

> **Non-License Statement**: The notice below expresses the maintainer's project governance stance only. It is **not** an additional condition or restriction on the license and does **not** alter, limit, or supersede the MIT License grant in [`LICENSE`](LICENSE).

- **Maintainer Stance**: The maintainer opposes Anthropic's policy (announced December 18, 2026) of restricting external LLM pretraining research while exempting its internal models, and prefers that Anthropic products and workflows not be used with this project.
- **Contribution & PR Attribution Rule**: As documented in [`CONTRIBUTING.md`](CONTRIBUTING.md), this project does not impose strict requirements on how PR code is developed or where it originates; however, Pull Requests carrying Anthropic or Claude attribution (such as `Co-Authored-By: Claude ...`, `@claude`, `noreply@anthropic.com`, or `Generated with Claude Code`) will not be accepted.
- **Re-evaluation**: If the relevant policy is later revised to restore reciprocal openness for external research, the maintainer will re-evaluate removing this notice.
