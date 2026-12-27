# AVS3 Specification Reading & Verification TODO

Tracks unread `T/AI 109.2—2021` sections, open engineering questions, and conclusions requiring PDF verification before implementation (primarily **Route A / Milestone 7**).

---

## 1. Route A (Milestone 7) Status — `[COMPLETE & VERIFIED]`

All 6 planned Route A tools have been verified against `AVS3-P2-TAI109.2-2021.pdf`, implemented, and passed the final M7 gate (**0 warnings, 75/75 unit tests, 73/73 strict HPM E2E `0 errors/0 warnings/EXACT 0B`, 14/14 0B SIMD/MT determinism**; `320x192` RA-B `medium` QP=27: `-5.30% bits / +0.429 dB`, QP=32: `-3.35% bits / +0.739 dB`):
1. **`RDOQ` (SRCC-Coupled)** — `[VERIFIED]` (`src/maec.rs`, `src/srcc.rs`, `src/quant.rs`, `src/encoder.rs`)
2. **`SMVD` (Symmetric MVD)** — `[VERIFIED]` (`src/cabac_syntax.rs`, `src/inter_mc.rs`, `src/encoder.rs`)
3. **`ESAO` (Enhanced SAO)** — `[VERIFIED]` (`src/hls.rs`, `src/cabac_syntax.rs`, `src/loop_filter.rs`, `src/encoder.rs`)
4. **`ALF` & `EALF` (9-tap/16-reg & 15-tap/64-reg)** — `[VERIFIED]` (`src/hls.rs`, `src/cabac_syntax.rs`, `src/loop_filter.rs`, `src/encoder.rs`)
5. **`AWP` (Angular Weighted Prediction, P & B)** — `[VERIFIED]` (`src/tables.rs`, `src/hls.rs`, `src/cabac_syntax.rs`, `src/inter_mc.rs`, `src/mvp.rs`, `src/encoder.rs`)
6. **`Affine` (4/6-param Skip/Direct + 4-param Inter AMVP + `MemoryAccess` Guard)** — `[VERIFIED]` (`src/tables.rs`, `src/hls.rs`, `src/cabac_syntax.rs`, `src/inter_mc.rs`, `src/mvp.rs`, `src/encoder.rs`)

## 2. Milestone 8 (Optional High Profile Tools) — `[COMPLETE & VERIFIED]`

Final gate PASSED (**0 warnings, 97/97 unit tests, 91/91 strict HPM E2E `0 errors/0 warnings/EXACT 0B`, 20/20 0B SIMD/MT determinism**; SCC `256x128` AI QP=26: `ibc+isc` **`-92.50%` bits vs base, `-38.26%` vs `ibc_only`, `Y-PSNR=inf`**):

- **Wave 1 (`CCSAO` + `BGC`) — `[VERIFIED]`**: `src/hls.rs`, `src/cabac_syntax.rs`, `src/loop_filter.rs`, `src/inter_mc.rs`, `src/mvp.rs`, `src/encoder.rs` (0 warnings, 81/81 tests, 6/6 M8 W1 E2E, 16/16 0B determinism).
- **Wave 2 (`BIO` + `DMVR` + `OBMC`) — `[VERIFIED]`**: `src/tables.rs`, `src/hls.rs`, `src/inter_mc.rs`, `src/mvp.rs`, `src/encoder.rs` (0 warnings, 87/87 tests, 12/12 M8 W1+W2 E2E, 18/18 0B determinism).
- **Wave 3 (`ISC / SP` Ordinary String Submode) — `[VERIFIED]`**: `src/isc.rs`, `src/ibc.rs`, `src/deblock.rs`, `src/cabac_syntax.rs`, `src/hls.rs`, `src/encoder.rs` (0 warnings, 97/97 tests, 16/16 black-box smoke `-91~-92%` bits on SCC, 0B SIMD/MT determinism).
- **Milestone 9 Wave 1 (`Weight Quant` + `EMVR`) — `[COMPLETE & VERIFIED]`**:
  - **Weight Quantization Matrix (`weight_quant_enable_flag`, `--wq 1`)**: Table 14/16/29/30, Sec 9.2.7, Sec 9.6.2, Appendix D (`src/types.rs`, `src/tables.rs`, `src/hls.rs`, `src/quant.rs`, `src/encoder.rs`, `src/main.rs`) — Appendix D default, parametric Models `0/1/2` (`param_index 0/1/2`), SQH/PicHdr custom matrices, RDOQ coupling.
  - **`EMVR` (`emvr_enable_flag`, `--emvr 1`, default on `slow..placebo`)**: Table 14/35/60/62/94, Sec 9.5.7.6.4, Sec 9.5.7.7.2 (`src/hls.rs`, `src/cabac_syntax.rs`, `src/mvp.rs`, `src/encoder.rs`, `src/preset.rs`, `src/main.rs`).
  - **Verified Gate**: `0` warnings, **`122/122`** unit tests, **`7/7`** M9 Wave 1 strict HPM E2E (`E=0/W=0, EXACT 0B`, incl. asymmetric Appendix D & Model 1, SQH/PicHdr custom, LD-P/RA-B EMVR, 10b non-LCU kitchen sink), **`22/22`** 0B SIMD/MT determinism, `m4_8bit_{uni,zl}_slow` regression PASS.
- **Milestone 9 Wave 2 (`ISC EVS/UBVS`) — `[COMPLETE & VERIFIED]`**:
  - **`ISC` EVS/UBVS submode (`picture_isc_evs_ubvs_enable_flag`, `--isc-evs 1`)**: Table 35 p.69, Tables 41–42 pp.89–101, Sec 7.2.11, Table 60 ctx `418..427`, Table 62, Sec 9.5.6.5.3–6 (`PrevPpInfoList`/`EvsDpb`/LCU128 VPDU/budget), Sec 9.5.6.8.2, Sec 9.7.3.3 (`src/types.rs`, `src/hls.rs`, `src/maec.rs`, `src/cabac_syntax.rs`, `src/isc.rs`, `src/encoder.rs`, `src/preset.rs`, `src/main.rs`).
  - **Full M1–M9 Verified Gate**: `0` warnings, **`126/126`** unit tests, **`104/104`** strict M1–M9 HPM E2E (`E=0/W=0, EXACT 0B`, incl. 6 M9 W2 cases: 8b/10b AI/SCC/non-LCU/single-pass `zl-scc`/RA-B LF+CUDQP/full M9 10b kitchen sink), **`24/24`** 0B SIMD/MT determinism (`6m9s` combined `cargo test` + E2E), `0` `unsafe` outside `src/simd.rs`, `0` external crates.
- **Additional Table 14 High Profile Optional Tools (Inventory — `[UNREAD]`)**:
    - Intra: `intra_pf_enable_flag` (IPF), `dt_enable_flag` (DT), `pmc_enable_flag` (PMC), `iip_enable_flag` (IIP), `sawp_enable_flag` (SAWP), `fimc_enable_flag` (FIMC), `ipcm_enable_flag` (IPCM).
    - Transform: `st_enable_flag` (Secondary Transform), `pbt_enable_flag` (PBT), `picture_ts_enable_flag` (ETS).
    - Inter: `asr_enable_flag` (ASR), `etmvp_mvap_enable_flag` (ETMVP/MVAP), `inter_pf_enable_flag` (InterPF), `inter_pc_enable_flag` (IPC).
    - Loop Filter: `sao_enable_flag` (legacy SAO, mutually exclusive with High Profile `ESAO`).

---

## 3. Open Questions / Items to Re-Verify

- **[OPEN] `avs3_bbv_check.exe` in validator folder**: Noted during M6 (`#112`) that `avs3-hp-validator/bin/avs3_bbv_check.exe` is currently `bitstream_downsample.exe` and rejects `--bbv_check 1`; Appendix C Eq. (C.2) is verified directly via `tests/run_e2e.py::verify_appendix_c_bbv` + `avs3_hp_dec_check` `bbv_valid_frames`. Re-verify if a standalone `avs3_bbv_check` binary is ever rebuilt.
- **[OPEN] Route B full `medium` 1T Scalar vs 1T AVX2 scaling**: M6 benchmarked `--suite quick` (720p/1080p `ultrafast`/`zl-ultrafast` + CRF/Cutree); optionally run `--suite scaling` once to record exact M6 1T AVX2 vs 1T Scalar speedup on `medium` after all 5 new AVX2 kernels.

---

## 4. Deferred Performance & Arrow Lake SIMD/ASM Roadmap (Hold Until Coding Tools Land)

> **Execution Order**: Land remaining AVS3 High Profile coding tools (Route A / Milestone 7) with Scalar + baseline AVX2 first; execute these platform-specific SIMD/ASM optimizations afterward (or selectively alongside new kernels). Target host: `Intel Core Ultra 7 255HX` (Arrow Lake-HX, Lion Cove + Skymont, `rustc 1.100.1+`).

### Guardrails & Non-Goals
- **MUST**: Stay ≤ 256-bit (no AVX-512 / `zmm` / `k0..k7`); ban `vpgatherdd`/`vpgatherdq` (use `vpshufb` in-register LUTs); route `w = 4` narrow blocks to 128-bit SSE4.1; strictly gate `AVX-VNNI` / `AVX-VNNI-INT8` / `AVX-VNNI-INT16` behind runtime CPUID with pure `AVX2` and `Scalar` fallbacks; verify all tool parameters against `T/AI 109.2—2021` PDF before coding (never trust external spec magic numbers).
- **REJECTED**: `RAO-INT` (`aadd`) — not reliably exposed on consumer Arrow Lake and negligible gain for LCU-level WPP / frame-end RC counters; keep standard `AtomicI32::fetch_add(..., Relaxed)`.

### Staged Backlog
1. **Stage A — SIMD Dispatch Infrastructure & Tier 1 Pure-Rust Micro-Opts (`[COMPLETE & VERIFIED]`)**
   - `src/simd.rs`: Refactored per-call `is_x86_feature_detected!` into initialize-once `OnceLock<CpuCaps>` + static `SCALAR_DSP` / `OnceLock<DspTable>` `HW_DSP` + single-relaxed-load `AtomicPtr<DspTable>` (`DspTier::{Scalar, Avx2, Avx2Vnni}`, preserving `--simd 0|1`; verified Arrow Lake probe `sse42=1 popcnt=1 bmi1=1 bmi2=1 avx2=1 avxvnni=1 avxvnniint8=1 avxvnniint16=1 gfni=1`).
   - `src/simd.rs` + `src/types.rs` + `src/main.rs`: Added 64-byte base-aligned `AlignedVec<T>` (`SIMD_ALIGN = 64`, sealed safe `Zeroable` trait, isolated inside `src/simd.rs`), migrated `Avs3Pic::{y_buf, y_buf_u8, u_buf, v_buf}` with 64-pel `stride_y` / 32-pel `stride_c` row alignment across `lcu_size = 32/64/128`, replaced `avs3_log2` loop with `leading_zeros()`, and added `--verbose` DSP/ISA summary line.
   - `src/srcc.rs` & `src/quant.rs`: Replaced `[0u8; 5]` shift arrays (`pre5_gt0` / `pre5_gtx`) with 5-bit rolling `u32` bitmasks + `count_ones()`; replaced `encode_eg0_ep` loop with `31 - code.leading_zeros()` + single-call `encode_ep_bins(code, 2 * m + 1)`.
   - `src/simd.rs` & `src/isc.rs`: Added bit-exact Castagnoli CRC32C (`0x82F63B78`, SSE4.2 `_mm_crc32_*` + 256-entry `const` scalar fallback) and AVX2 `match_len_u16` (`vpcmpeqw` + `vpmovmskb` + `trailing_zeros()`) via `DspTable`; wired CRC32C into `IscSearchScratch::{hash_exact, hash_coarse}` (`src/ibc.rs` uses SAD already routed via `DspTable`).
   - **Verified Gate**: `RUSTFLAGS="-D warnings"` 0 warnings, **103/103** unit tests, **91/91** strict M1–M8 E2E (`0 errors / 0 warnings / EXACT 0B`), **20/20** 0B SIMD/MT determinism; A/B vs `v0.1` (`c2e02d7`): `720p zl-ultrafast 1T` **`+41.1%` FPS** (`27.9 → 39.3 fps`, 0B diff), `320×192 RA-B medium 1T` **`+26.6%` FPS** (`37.69s → 29.76s`, 0B diff), `512×256 scc zl-scc 1T` **`+11.1%` FPS** (`57.1 → 63.5 fps`), `512×256 scc fast` **`-1.9%` bytes** (`5483B → 5378B`, `inf dB`, Stage A `--simd 1 vs 0` 0B identical).
2. **Stage B — Tier 2 Intrinsics + Optional VNNI for Route A & M8 Kernels (`[COMPLETE & VERIFIED]`)**
   - **Wave B1 (`src/simd.rs` + `src/loop_filter.rs`)**:
     - Added CPUID-gated 256-bit VEX-only VNNI primitives (`{vex} vpdpwssd` under `avx2,avxvnni`; `vpdpwuud`/`vpdpwusd` under `avx2,avxvnniint16`; `vpdpbssd` under `avx2,avxvnniint8`) with layered `Scalar` → `SSE4.2` → pure `AVX2` → `AVX2+VNNI` `DspTable` dispatch and 3-tier `Scalar == pure AVX2 == AVX2+VNNI` unit verification.
     - `ESAO` & `CCSAO`: AVX2 8-neighbor/band/edge classification + 1-reg/2-reg `vpshufb` offset LUTs (zero gather) for both normative filtering (`esao_luma_filter_unit`, `esao_chroma_filter_unit`, `ccsao_filter_unit`) and encoder LCU SSE evaluation (`esao_*_eval_lcu_sse`, `ccsao_eval_lcu_sse`).
     - `ALF` (9-tap) & `EALF` (15-tap): Branchless interior filtering (`vpmaddwd` pure AVX2 / `vpdpwssd` VNNI + variable `vpsrad` shifts `5/6/7`) + exact clamped edges + exact `i64` integer autocorrelation stats accumulation (`alf_collect_lcu_stats`, zero FP drift).
     - Upgraded hot dot-product kernels (`sse_u16`, `mc_luma_h`, `mc_luma_v`, `mc_luma_2d`) with `vpdpwssd` VNNI slots.
   - **Wave B2 (`src/simd.rs` + `src/inter_mc.rs`)**:
     - `AWP` (`awp_blend_plane`): 16-wide AVX2 + `vpdpwuud` (`avxvnniint16`) + 4/8-wide SSE4.1.
     - `BGC` (`apply_bgc_block_strided`, `bi_pred_avg_bgc`): 16-wide `i16` AVX2 (`vpavgw` + pre-swap subtract + `vpsraw 3`) + 4/8-wide SSE4.1.
     - `OBMC` (`obmc_blend_top`, `obmc_blend_left`): unsigned `u16` AVX2 (overflow-free at `64*1023+32 = 65504`) + `vpdpwuud` (`avxvnniint16`) + 128-bit SSE4.1 (`w == 4` narrow left strip) + trailing `wt == 64` row trim.
     - `BIO` (`bio_grad_2d`, `apply_bio_block`): `w == 4` SSE4.1 + AVX2 `vpmaddwd` / `vpdpwssd` (`avxvnni`), `i64` widened 4×4 correlation sums, branchless `vpsignd(vpsrad(vpaddd(vpabsd(raw_b), 32), 6), raw_b)` symmetric rounding.
     - `DMVR` (`dmvr_sad_21`): 21-point full bi-SAD (`sub_w == 16` AVX2 `vpabsw(vpsubw)`, `sub_w == 4/8` SSE4.1) + wired `mc_luma_from_window`/`mc_chroma_from_window` interior paths to `simd::mc_*`.
   - **Verified Gate**: `RUSTFLAGS="-D warnings"` 0 warnings, **105/105** unit tests (incl. 3-tier `Scalar == pure AVX2/SSE4.1 == AVX2+VNNI / VNNI-INT16` 0-LSB), **0** `unsafe` outside `src/simd.rs`, **0** AVX-512/EVEX/`vpgather`/`aadd`, **91/91** strict M1–M8 E2E (`0 errors / 0 warnings / EXACT 0B`), **20/20** 0B SIMD/MT determinism. Controlled 3-way A/B/C (`v0.1` vs `Stage A` vs `Stage B`): `720p_zl_uf_1T` `29.54 → 30.63 → 53.54 fps` (**`+81.2%` vs `v0.1`**, **`+74.8%` vs `Stage A`**, `0B` diff), `320_rab_medium_1T` `29.31s → 30.04s → 23.13s` (**`+26.7%` vs `v0.1`**, **`+29.9%` vs `Stage A`**, `0B` diff), `m8_kitchen_sink_1T` `61.68s → 60.86s → 56.05s` (**`+10.0%` vs `v0.1`**, warm `--simd 1` `54.10s` vs `--simd 0` `62.00s` = **`+14.6%`**, `0B` diff), `scc_zlscc_1T` (30f 3-run median) `41.2 → 43.6 fps` (**`+5.9%` vs `Stage A`**, `0B` diff).
   - **Stage B+ (Option A — Hotspot-Driven Tier 1/2 Completion) (`[COMPLETE & VERIFIED]`)**:
     - `src/srcc.rs` + `src/maec.rs`: `OnceLock` static packed diagonal scan LUT `get_scan_order_yx` (all `1..=32 × 1..=32`, ~544 KB), TU-level branchless `SrccRegionThresholds`, `MaecEncoder::fill_ctx_pair_costs_q8` batch read-only Q8 cost cache, specialized `encode_ep`/`encode_ep_bins`.
     - `src/quant.rs`: Wired `get_scan_order_yx`, `SrccRegionThresholds`, stack-cached `fill_ctx_pair_costs_q8`, Step 2 live `(new_sr_x, new_sr_y)` tracking, and reverse `set_nz_mask` bit-scan in `rdoq_eval_block_rd`.
     - `src/simd.rs` + `src/inter_mc.rs` + `src/encoder.rs` + `src/intra_pred.rs` + `src/types.rs`:
       - Upgraded `simd::{mc_luma_h, mc_luma_v, mc_luma_2d}` with `w == 4` 128-bit SSE4.1/`vpdpwssd` (`xmm`) fast paths + `i16` 2D Pass 2; wired Affine `mc_luma_16pel` (all 15 phases) & `mc_chroma_32pel` (all 31 phases) interior paths directly to `simd::mc_*`.
       - Added 3-tier `simd::awp_blended_sad` (`vpdpwuud` VNNI-INT16 + AVX2 + SSE4.1), `simd::intra_bilinear` (wired in `pred_bilinear`, 0 YMM spills), `simd::pack_u16_to_u8` (AVX2 32-pel/iter, wired in `Avs3Pic::sync_y_u8`, 0 YMM spills).
       - Split `fwd_trans_2d_avx2` (`11,864B → 792B`, `-93.3%` stack) & `inv_trans_2d_avx2` (`7,864B → 752B`, `-90.4%` stack) with in-register DCT-2 `4×4`/`8×8` fast paths + `#[inline(never)]` `MaybeUninit` general paths (`llvm-objdump`: `zmm=0`, `gather=0`, `vnni=87`).
     - **Verified Gate**: `RUSTFLAGS="-D warnings"` 0 warnings, **108/108** unit tests, **91/91** strict M1–M8 E2E (`0 errors / 0 warnings / EXACT 0B`), **20/20** 0B SIMD/MT determinism. Controlled 4-way (`v0.1` → `Stage A` → `Stage B` → `Stage B+`, all `bs_eq=True` 0B): `720p_zl_uf_1T` (30f) `45.20 → 55.31 → 46.49 → 60.97 fps` (**`+34.9%` vs `v0.1`**, **`+31.1%` vs `Stage B`**), `320_rab_medium_1T` `36.08s → 34.78s → 30.10s → 24.87s` (**`+45.1%` vs `v0.1`**, **`+21.0%` vs `Stage B`**), `m8_ks_8b_1T` `77.64s → 78.29s → 67.98s → 51.54s` (**`+50.7%` vs `v0.1`**, **`+31.9%` vs `Stage B`**; warm `--simd 1` `50.83s` vs `--simd 0` `69.26s` = **`+36.3%`**), `m8_ks_10b_1T` `80.14s → 59.64s` (**`+34.4%` vs `Stage B`**), `scc_zlscc_1T` (30f) `0.806s → 0.782s` (**`+3.2%` vs `Stage B`**).
   - **Pre-Stage-C P0 — Zero-Loss Bug & Redundancy Elimination (`[COMPLETE & VERIFIED]`)**:
     - `src/simd.rs` (P0-1): Fixed `if w >= 8` → `if w >= 4` in all 6 `avx2_dispatch` / `vnni_dispatch` `mc_luma_{h,v,2d}` wrappers, eliminating the `22.86%` `mc_luma_2d_scalar` fallback on 4×4 Affine/OBMC/Inter blocks (confirmed vanished from Top 20 in Post-P0 profile; total `simd` `31.18% → 18.56%`).
     - `src/encoder.rs` & `src/inter_mc.rs` (P0-2..P0-5): Eliminated TSCPM double luma TQ+RDOQ (`PrecomputedIntraLuma`, 0B exact); eliminated SBT/Inter-IST 9× repeat MC & chroma TQ+RDOQ (`SbtBaseCache` + `eval_inter_luma_tq_only`, gated on `!Skip && cbf_y != 0`); eliminated Stage-3 two-stage LF full-picture MC/Intra/TQ/RDOQ recompute (`CommittedCuLog` + `replay_tree_node_cabac_only`, 0B exact); added `OnceLock<AwpWeightLut>` (`2.89 MB`) and Skip (`DMVR/BIO/OBMC`) / BGC (`<= 102%`) SAD pre-screening.
     - **Verified Gate**: `RUSTFLAGS="-D warnings"` 0 warnings, **109/109** unit tests, **91/91** strict M1–M8 E2E (`0 errors / 0 warnings / EXACT 0B`), **20/20** 0B SIMD/MT determinism. A/B vs `Stage B+`: `m8_ks_8b_istsbt_1T` `52.68s → 32.66s` (**`1.613× / +61.3%`**, `-0.002 dB / -0.37% B`), `m8_ks_8b_1T` `42.28s → 27.45s` (**`1.540× / +54.0%`**, `-0.006 dB`), `m8_ks_10b_1T` `50.15s → 37.54s` (**`1.336× / +33.6%`**, `-0.003 dB`), `720p_zl_uf_1T` `0.618s → 0.472s` (**`63.51 fps`, `+30.8%`, `0B` diff**), `320_rab_medium_1T` `22.50s → 20.38s` (**`+10.4%`, `0B` diff**).
   - **Pre-Stage-C P1 — Algorithmic Pruning, Sub-CU Cache, Two-Stage RDOQ & Smooth 8-Tier Preset Redesign (`[COMPLETE & VERIFIED]`)**:
     - `src/preset.rs` + `src/main.rs`: Added `RdoqMode::{Off, WinnerOnly, Top2, Full}`, 11 fine-grained `PresetParams` knobs (`tree_prune_level`, `cu_cache_enable`, `skip_screen_k`, `awp_step`, `awp_rdo_k`, `affine_search_level`, `affine_amvr_modes`, `bgc_screen_only`, `sbt_modes_mask`, `isc_rdo_level`), and redesigned 8-tier Universal / `zl-*` / SCC tool matrices (promoting `ESAO+CCSAO+ALF`/`OBMC`/`BIO`/`DMVR`/`IST`/`SBT`/`AWP`/`Affine` cleanly, unlocking P-frame M7+M8 tools on `zl-veryfast+`, enabling DBF + `d3` on `ultrafast`).
     - `src/encoder.rs`: Implemented two-stage `RdoqMode` (`quant` profile share collapsed `24.95% → 2.00%` on `medium`, `4.42%` on `slow`), 2048-entry generation-reset per-LCU `LcuSubCuCache` (0B ST==MT exact), systematic QT/BT/EQT pruning (Alpha-Beta `cost_limit`, bounded MTT nesting, zero-loss `BtHor->[BtVer,BtVer]`/`BtVer->[BtHor,BtHor]` ban, Skip/`CBF==0` stop, QT margin, gradient/QT-symmetry BT/EQT pruning, neighbor-depth clamp), and wired all 11 knobs + 10-bit `lambda_sse` fix.
     - **Verified Gate**: `RUSTFLAGS="-D warnings"` 0 warnings, **110/110** unit tests, **91/91** strict M1–M8 E2E (`0 errors / 0 warnings / EXACT 0B`, total E2E runtime `25m47s → 18m00s → 9m11s`, `m4_8bit_uni_slow` **`35.4×`**, `m4_8bit_zl_slow` **`38.5×`**), **20/20** 0B SIMD/MT determinism. A/B vs P0: `m8_ks_8b_1T` `41.20s → 9.86s` (**`4.18× / +318%` FPS**, **`-2.62%` bytes**; **`7.88×` cumulative vs `v0.1`**), `320_rab_slow_1T` `>180s TIMEOUT → 13.03s`, `720p_zl_uf_1T` `0.753s → 0.702s` (**`+7.3%` FPS, `-16.5%` bytes, `+4.13 dB`!**).
     - **Post-P1 Profile (`medium` & `slow`)**: Transform + `transpose_8x8_i32` (`simd` + inlined unpack/permute) is now the **#1 hotspot at `~28%–30%`**, followed by `srcc` (`~7.5%`) + `maec` (`~7.0%`). *(Minor polish notes: tune `superfast` `single_pass_commit` gap vs `veryfast`, and `veryslow` `d6/4 + Full RDOQ` timeout.)*
   - **Pre-Stage-C P2 — Rebalanced Preset Curve, Persistent Pool, Parallel DBF/LF, Lossless RA-B FPP & `MaecUndoMark` (`[COMPLETE & VERIFIED]`)**:
     - `src/preset.rs` + `src/main.rs`: Added explicit `mtt_max_depth` knob (`0..6`), rebalanced 8-tier Universal / `zl-*` / SCC ladder (`superfast` QT-only RDO closing 15× gap & `+3.93 dB` over `ultrafast`; lightened `fast`/`medium`; `veryslow` `Top2` + `mtt=3` eliminating `>180s` timeout).
     - `src/maec.rs`: Packed `MaecCtx(u32)` (`4B`, `MaecRdoState` `-33.2%` to `1,768B`) + zero-alloc nested RDO undo trail (`rdo_checkpoint`/`rdo_restore`/`rdo_rollback`/`rdo_commit`) wired across all RDO loops.
     - `src/deblock.rs` + `src/loop_filter.rs` + `src/encoder.rs`: Zero-`unsafe` persistent work-stealing `Avs3ThreadPool` (zero `std::thread::scope`, reused `WorkerScratch` + compact patch-rect results); 0B-exact 2-pass parallel DBF & `'static` `Arc`-backed `esao/ccsao/alf_encode_picture_par`; lossless RA-B GOP-4 (`{B1,B3}` 2-way) & GOP-8 (`{B2,B6}` 2-way → `{B1,B3,B5,B7}` 4-way) Frame-Parallel Processing (`FPP`, 0% BD-Rate penalty, 0B ST == MT exact).
     - **Verified Gate**: `RUSTFLAGS="-D warnings"` 0 warnings, **116/116** unit tests, **91/91** strict M1–M8 E2E (`7m29s`, down from `25m47s` Stage B; `0 errors / 0 warnings / EXACT 0B`), **20/20** 0B determinism + **2/2** RA-B GOP-4/GOP-8 `1×1` FPP black-box checks (`PASS E=0/W=0, EXACT 0B`). Rebalanced 1T ladder (`320×192` 9f RA-B): `uf 0.093s (32.93 dB) → sf 0.525s (36.86 dB) → vf 1.81s (38.68 dB) → fast 2.09s (38.76 dB) → med 7.26s (39.23 dB) → slow 10.50s (39.27 dB) → vs 112.27s (39.37 dB)`. MT scaling (`416×240` 17f RA-B GOP-8 `medium`, all `bs_eq=True`): `1×1` pure FPP `1T 17.96s → 4T 8.98s` (**`2.00×`**); `2×2` Patch+FPP `1T 18.77s → 4T 5.78s` (**`3.25×`**) `→ 8T 4.40s` (**`4.26×`**); `720p` 9f GOP-8 `8T`: `fast 2.58 fps (39.05 dB)`, `medium 0.79 fps (39.38 dB)`.
     - **Post-P2 1T Profile**: Transform + `transpose_8x8_i32` (`simd` + inlined `_mm256_unpack*` + `_mm256_permute2f128`) is now **`~30%–33%`** of single-thread runtime (`quant` `1.6%–2.3%`, `save_rdo`/`load_rdo` eliminated) — **Stage C (`global_asm!` `extern "sysv64"` for transforms/transpose) is fully unlocked!**
3. **Stage C — Profiling-Driven Tier 3 `global_asm!` (`extern "sysv64"`) (`[COMPLETE & VERIFIED]`)**
   - **Delivered (`src/simd.rs` ONLY, `mod stage_c_tr`)**: 13 zero-transpose, zero-YMM-spill `extern "sysv64"` `global_asm!` transform kernels (Windows COFF + ELF `.globl`/`.p2align 4`, Intel syntax, `{vex} vpdpwssd`, `vzeroupper; ret` epilogue): `avs3_fwd_dct2_{4x4,8x8}_avx2`, `avs3_fwd_dct2_8x8_vnni`, `avs3_inv_dct2_{4x4,8x8}_avx2`, `avs3_inv_dct2_8x8_vnni`, `avs3_fwd_hor_{avx2,vnni}`, `avs3_fwd_ver_avx2` (full `i32` + exact `mul181_shr8_i64`), `avs3_inv_ver_{avx2,vnni}`, `avs3_inv_hor_{avx2,vnni}`; wired into 3-tier `DspTable` (`Scalar` == pure `AVX2 global_asm!` == `AVX2+VNNI global_asm!`).
   - **`llvm-objdump` Redline & Spill Audit**: **`ZMM=0`, `EVEX(0x62)=0`, `vpgather=0`, `aadd=0`, `YMM spills=0`** across all 13 `avs3_*` symbols; **48** new VEX `vpdpwssd` (**143/143** VEX in binary); **0** `transpose_8x8_i32` references in transform paths.
   - **Verified Gate**: `RUSTFLAGS="-D warnings"` 0 warnings, **117/117** unit tests (`24.20s`, incl. `test_stage_c_three_tier_global_asm_transforms` across all 25 shapes, `DCT-2/DST-7/DCT-8`, 8b/10b extremes, unaligned strides), **91/91** strict M1–M8 E2E (`5m19s`, down from `25m47s` Stage B = **`4.85×`**; `0 errors / 0 warnings / EXACT 0B`), **20/20** 0B SIMD/MT determinism.
   - **Controlled A/B (`P2` vs `Stage C`, ALL 9/9 `bs_eq=True` 0B Exact)**:
     - `720p_zl_uf_1T` (`1280×720`, 30f): `0.615s (48.79 fps) → 0.350s` (**`85.66 fps`, `1.756× / +75.6%`**)
     - `320_rab_slow_10b_1T` (10b): `12.11s → 7.73s` (**`1.565× / +56.5%`**)
     - `416_gop8_med_2x2_8T` (`416×240`, 17f): `3.33s → 2.19s` (**`7.77 fps`, `1.521× / +52.1%`**)
     - `320_rab_fast_1T`: `2.10s → 1.40s` (**`6.43 fps`, `1.502× / +50.2%`**)
     - `720p_medium_8T` (`1280×720`, 9f RA-B): `9.47s → 6.51s` (**`1.38 fps`, `1.455× / +45.5%`**)
     - `320_rab_slow_1T`: `7.08s → 5.00s` (**`1.80 fps`, `1.417× / +41.7%`**; was `>180s TIMEOUT` pre-P1!)
     - `320_rab_medium_1T`: `5.17s → 3.86s` (**`2.33 fps`, `1.338× / +33.8%`**; `--simd 1` vs `0` = **`2.571×`**, `0B`)
     - `720p_fast_8T` (`1280×720`, 9f RA-B): `2.94s → 2.26s` (**`3.98 fps`, `1.299× / +29.9%`**)
   - **Post-Stage-C Profile**: Transform subsystem dropped from `~30–33%` → **`<5%`** (`transpose_8x8_i32`, `_mm256_unpack*`, `_mm256_permute2f128`, `fwd_1d_8wide` all `0%` / vanished from Top 20). New #1 frontier is pure entropy coding (`srcc` `10.7%` + `maec` `11.5%` = `~22%`).

---

## 5. Post-`v0.2` Optimization Roadmap (Organized Backlog — Hold Until Normative Clauses Land)

> **Execution Order**: Land remaining normative AVS3 High Profile clauses (Milestone 9 Wave 1: `Weight Quant` + `EMVR`; Wave 2: `ISC EVS/UBVS`; plus selected Table 14 HP tools as requested) first, then pursue the post-`v0.2` optimization directions below.

### 5.1 Compute & Kernel Frontier (Post-Stage-C Single-Thread Hotspots)
1. **Entropy Coding Frontier (`srcc` `10.7%` + `maec` `11.5%` ≈ `22%`, New #1 Hotspot) — `[COMPLETE & VERIFIED]`**:
   - `src/maec.rs`: Branchless `update_ctx_val` + fused `maec_rdo_bin_step` (compile-time constants `197/95/23`, single `ctx.0` unpack, bounds-proofed `LPS_BITS_Q8[lg_pmps & 0xFF]`), `#[cold] #[inline(never)]` real arithmetic coders (`encode_bin_real`/`encode_ep_real`/`encode_ep_bins_real`), `encode_bin_rdo`, and `push_undo_range`.
   - `src/srcc.rs` + `src/quant.rs`: 32-byte `POPCNT5_CAP3` LUT (wired across SRCC & all 12 RDOQ sites, eliminating portable-x86_64 SWAR `count_ones()`), bottom-up OR-fold `find_scan_region_xy`, DC-only `(0,0)` fast path, `const MODE` (`InterLuma`/`IntraLuma`/`Chroma`) single-load 4-pass subsets (`srcc_subsets_rdo_direct` with batch `push_undo_range` + disjoint `split_at_mut(CTX_COEFF_GTX)` + register-local `bits_q8` + `O(1)` sign cost; real-mode packed `sign_bits` batch bypass).
   - `src/cabac_syntax.rs`: Leading-zero + combined `encode_ep_bins` `encode_egk_ep` and batched `encode_tu_ep`.
   - **Verified Gate & Controlled 0B A/B** (`d9d8a8c` vs `5.1.1`, **100% `bs_eq=True` & `recon_eq=True`**, `0` warnings, `0` `unsafe` outside `src/simd.rs`, **`129/129`** unit tests, **`104/104`** strict M1–M9 E2E + **`24/24`** 0B determinism in **`5m38s`** vs `6m9s` base):
     - `320_rab_slow_10b_1T`: `10.557s → 8.376s` (**`1.260× / +26.0%`**), `m9_ks_10b_1T`: `0.689s → 0.548s` (**`1.259× / +25.9%`**)
     - `320_rab_fast_1T`: `1.727s → 1.473s` (**`1.172× / +17.2%`**), `320_rab_slow_1T`: `8.020s → 6.862s` (**`1.169× / +16.9%`**)
     - `320_rab_medium_1T`: `5.789s → 4.956s` (**`1.168× / +16.8%`**), `720p_medium_8T`: `8.938s → 7.701s` (**`1.161× / +16.1%`**)
     - `416_gop8_med_2x2_8T`: `3.726s → 3.254s` (**`1.145× / +14.5%`**), `720p_zl_uf_1T`: `0.600s → 0.580s` (**`1.034× / +3.4%`**)
2. **Motion Estimation & Subpel Kernels (`src/inter_mc.rs`, `src/simd.rs`, `src/types.rs`, `src/yuv_io.rs`, `src/encoder.rs`) — `[COMPLETE & VERIFIED]`**:
   - `src/simd.rs`: Added 5 new `DspTable` ≤256-bit SIMD kernels (`sad_x4_u8`, `sad_x4_u16`, fused `bi_pred_sad_u8`, fused `bi_pred_sad_u16`, non-destructive `avg_pel_u16`) + lowered `bi_pred_avg` SSE4.1 threshold from `w >= 8` to `w >= 4`; 0-LSB `Scalar == AVX2/SSE4.1` unit-verified across `w ∈ {4..128}` (`8b`/`10b`); `llvm-objdump`: **`ZMM=0, EVEX(0x62)=0, vpgather=0, aadd=0`**.
   - `src/types.rs`, `src/yuv_io.rs`, `src/inter_mc.rs`, `src/encoder.rs`: Lazy DPB-reusable exact 8-tap frame-level Hpel plane cache (`hpel_y[0..3]` + 8-bit `hpel_u8[0..3]`, `hpel_margin = 56`, deterministic `need_hpel_for_pic` gating skipping AI/`MeSubpel::None`/leaf B-frames); 0-LSB exact Hpel direct copy in `mc_luma_uni_with_tmp`; branchless `estimate_mvd_bits_comp`; 4-way batched `sad_x4` for Coarse4 5×5, Diamond, and Half-Pel ME; 12-phase `QPEL_MIDPOINT` zero-conv `bi_pred_sad_u8`/`u16` Qpel ME; fused `bi_pred_sad_u16` + `avg_pel_u16` + `mem::swap` eliminating `bi_tmp` in `me_refine_bi_fast` & `me_search_smvd_fast`.
   - **Verified Gate & A/B** (`5.1.1` vs `5.1.2`, `0` warnings, `0` `unsafe` outside `src/simd.rs`, **`131/131`** unit tests, **`104/104`** strict M1–M9 E2E + **`24/24`** 0B determinism in **`4m46s`** [`E2E 04:16` vs `5.1.1` `05:05`, **`1.191×`** faster; cumulative vs M9 `6m9s`: **`1.29×` / `-83s`**]):
     - `320_rab_slow_1T`: `4.990s → 4.470s` (**`1.116× / +11.6%`**, `+0.000 dB`, `bs_eq=True`)
     - `m9_ks_10b_1T`: `0.607s → 0.550s` (**`1.104× / +10.4%`**, `bs_eq=True`)
     - `320_rab_fast_1T`: `1.305s → 1.227s` (**`1.064× / +6.4%`**, `+0.000 dB`, `bs_eq=True`)
     - `720p_zl_uf_1T`: `0.522s → 0.504s` (**`1.035× / +3.5%`**, `bs_eq=True`)
     - `320_rab_medium_1T` (`simd1 vs simd0` = **`2.013×`**, `bs_eq=True`) & `416_gop8_med_2x2` (`1T vs 8T` = **`3.260×`**, `bs_eq=True`).
3. **Intra RMD & RDOQ SIMD (`src/simd.rs`, `src/quant.rs`, `src/cabac_syntax.rs`, `src/encoder.rs`) — `[COMPLETE & VERIFIED]`**:
   - `src/simd.rs`: Upgraded `satd_u16_avx2` with 256-bit 4-block-at-a-time `hadamard_4x4_quad_avx2` (`x += 16`) + `hadamard_4x4_single_sse41` (eliminating `w == 4` / `12,20,28` scalar fallback); added 4-wide single-YMM paths & `w_lim >= 4` dispatch to `quant_block_avx2` & `dequant_block_avx2`; added `DspTable` `rdoq_find_cand_sr_xy` (bottom-up 8-wide AVX2 / 4-wide SSE4.1 `cmpgt(vc, vth) | cmpgt(vneg_th, vc)` + `movemask_ps`, safe for `i32::MIN`); `llvm-objdump`: **`ZMM=0, EVEX(0x62)=0, vpgather=0, aadd=0`**.
   - `src/quant.rs`: Wired IEEE-754 verified `thresh_u32` into `rdoq_find_cand_sr_xy` (Step 1) + integer fast-skip in Step 2 (0-LSB exact); upgraded Step 4 `recompute_sr` (`rdoq` & `rdoq_wq`) to bottom-up OR-fold zero-row skipping + early break.
   - `src/cabac_syntax.rs` & `src/encoder.rs`: Added zero-mutation read-only `IntraLumaModeCostCache` (eliminates 33–65 `rdo_restore`/MAEC mutations per CU on `slow..placebo`, 0B exact); implemented true-angle monotonic 62-mode `EIPM_ANG_ORDER` two-stage coarse-to-fine RMD on `medium`/`slow`/`veryslow` (keeping `ultrafast..fast` and `placebo` exact 0B).
   - **Verified Gate & A/B** (`5.1.2` vs `5.1.3`, `0` warnings, `0` `unsafe` outside `src/simd.rs`, **`134/134`** unit tests, **`104/104`** strict M1–M9 E2E + **`24/24`** 0B determinism in **`4m26s`** [`E2E 03:57` vs `5.1.2` `04:16`, `5.1.1` `05:05`; cumulative vs M9 `6m9s`: **`1.39×` / `-103s`**]):
     - `256_ai_slow_1T`: `1.783s → 1.218s` (**`1.463× / +46.3%`**, **`+0.004 dB`**)
     - `256_ai_veryslow_1T`: `8.369s → 6.253s` (**`1.339× / +33.9%`**, `-0.006 dB`)
     - `320_rab_slow_1T`: `4.165s → 3.625s` (**`1.149× / +14.9%`**, `-0.13% B / -0.011 dB`)
     - `320_rab_slow_10b_1T`: `7.518s → 6.724s` (**`1.118× / +11.8%`**, `+0.01% B / -0.021 dB`)
     - `256_ai_placebo_1T`: `59.532s → 55.791s` (**`1.067× / +6.7%`**, **`bs_eq=True` 0B exact!**)
     - `720p_zl_uf_1T` & `320_rab_fast_1T`: `bs_eq=True` (0B exact); `320_rab_medium_1T` `simd1 vs simd0` `bs_eq=True`, `416_gop8_med_2x2` `1T vs 8T` `bs_eq=True`.

### 5.2 Compression Efficiency & Perceptual Quality (Zero Bitstream Syntax Changes)
1. **Scenecut Detection + Dynamic Mini-GOP & GOP-16 B-Pyramid (`src/types.rs`, `src/hls.rs`, `src/preset.rs`, `src/main.rs`, `src/encoder.rs`) — `[COMPLETE & VERIFIED]`**:
   - `src/types.rs`, `src/hls.rs`, `src/preset.rs`, `src/main.rs`: Added `Avs3Cfg::{scenecut_thresh, dynamic_gop}`, `PresetParams::default_scenecut` (`40` on Universal `veryfast..placebo`, `0` on `ultrafast`/`superfast`/ZL/AI/PIR), CLI `--gop 1|4|8|16`, `--scenecut <0..100>`, `--dynamic-gop <0|1>`; set `sqh.output_reorder_delay = 8` for GOP-16 when `max_dpb_size >= 11` (auto-fallback `4` when `< 11`).
   - `src/encoder.rs`: Separated `MAX_READY_Q = 32` from `MAX_GOP_BUF = 16`; parameterized `build_rpl_rab_hierarchical` by `reorder_delay` (`unout_limit = reorder_delay + 1`, `reserve = 10` for `leaf_tid >= 4 && reorder_delay >= 8`) & `need_hpel_for_pic` by `leaf_tid`; added level-order GOP-16 (`ORD16`, `2 -> 4 -> 8`-way lossless FPP) + tight-DPB subtree fallback (`ORD16_SM`, `max(doi - poi) <= 4`) + dyadic hierarchical scheduler for dynamic/trailing `n ∈ {1..15}`; extracted zero-alloc `HalfResAnalyzer` (shared by `LookaheadQueue` & zero-lookahead `sc_analyzer`), deterministic `eval_scenecut`, Cutree cross-scene propagation barrier, and RA-B/LD-P dynamic Mini-GOP close + Closed-GOP I-frame insertion.
   - **Verified Gate & A/B** (`0` warnings, `0` `unsafe` outside `src/simd.rs`, **`136/136`** unit tests, **`109/109`** strict HPM E2E `E=0/W=0, EXACT 0B` + **`26/26`** 0B SIMD/MT determinism):
     - Multi-scene A/B (`320×192` 8b 32f, cuts at `10` & `21`, `medium` QP=28): RA-B `gop=16` `sc=0 → 40`: **`-46.39%` bits, `+12.464 dB`**, `1.72×` faster (`14456B/33.248 dB → 7750B/45.712 dB`); LD-P `gop=1` `sc=0 → 40`: **`-47.23%` bits, `+10.544 dB`**, `1.37×` faster (`17756B/35.147 dB → 9370B/45.691 dB`).
     - GOP-16 B-Pyramid & pure `1×1` 8-way FPP (`320×192` 8b 33f `moving`, `fast` QP=28): `GOP-16` **`-9.58%`** bytes vs `GOP-4` (`43943B → 39732B`); pure `1×1` FPP scaling `1T 3.688s → 4T 1.569s` (**`2.350×`, 0B**) `→ 8T 1.211s` (**`3.044×`, 0B**).
2. **Spatial Variance AQ (VAQ) + Psy-RD / Psy-RDOQ**:
   - Leverage existing `CUDQP` to modulate CU QP by local spatial variance (works on AI, CQP, CBR, and dark/flat gradients where Cutree alone does not apply).
   - Energy-preserving Psy-RD / Psy-RDOQ penalty to prevent detail smearing without affecting conformance.
3. **2-Pass VBR / ABR & Chroma QP Tuning** (`src/rc.rs`, `src/main.rs`):
   - `--pass 1/2` stats file & global bit allocation for target-size offline encodes.
   - Expose `--chroma-qp-offset` + saturation-aware chroma QP adaptation.
4. **Loop Filter Solver Quality** (`src/loop_filter.rs`):
   - Improved ALF/EALF class merge ordering & temporal/historical filter coefficient reuse to reduce PicHdr filter overhead at low bitrates.

### 5.3 Multi-Core Scaling & Memory Microarchitecture
1. **Lossless Frame Threading & LD-P Row-Level Parallelism (Row-MT)**:
   - Reference-row-synchronized frame threading (bounded vertical MV) / LCU-row MT to saturate high-core-count CPUs (20+ cores) without Multi-Patch BD-Rate loss on AI / LD-P / single-patch 1080p/4K.
2. **Parallel Lookahead + Async I/O Prefetch Thread**:
   - Dispatch lookahead downsampling / coarse ME / Cutree onto `Avs3ThreadPool`; decouple YUV read & bitstream/recon write into async I/O threads for 100+ fps `ultrafast`.
3. **SCU Hot/Cold SoA Split** (`src/types.rs`, `src/encoder.rs`):
   - Separate hot per-4×4 SCU fields (`pred_mode`, `mv`, `ref_idx`) from cold fields (`affine_cpmv`, `bgc`, `isc`) to cut L1/L2 cache misses at 1080p/4K.

### 5.4 Usability & Codebase Modularity
1. **Pipe I/O (`-i -` / `-o -`) & Native `YUV4MPEG2 (.y4m)` Parser** (`src/main.rs`, `src/yuv_io.rs`):
   - Direct `ffmpeg ... -f yuv4mpegpipe - | avs3enc -i - -o out.avs3` zero-temp-file workflow with automatic width/height/bit-depth/fps detection.
2. **Large-Module Refactoring**:
   - Split `src/encoder.rs` (~15.6k lines), `src/simd.rs` (~10.7k+ lines), and `src/loop_filter.rs` (~5.8k lines) into cohesive submodules (`src/encoder/*.rs`, `src/simd/*.rs`, `src/loop_filter/*.rs`) for faster incremental builds and smaller context footprints.

---

## 6. Context Compaction & Workflow Protocol

1. **Before reading the PDF for any new task**: Check `SPEC_INDEX.md` → `SPEC_KNOWLEDGE.md` → `DEPENDENCIES.md` → `TODO.md` first; only open `AVS3-P2-TAI109.2-2021.pdf` for `[UNREAD]` or `[PARTIAL]` clauses.
2. **After reading & verifying any clause**: Update `SPEC_INDEX.md` status (`[UNREAD]` → `[PARTIAL]` / `[VERIFIED]`), record exact formulas/constraints + clause/page in `SPEC_KNOWLEDGE.md`, record cross-tool couplings in `DEPENDENCIES.md`, and check off `TODO.md`.
3. **On every `/compact`**: Sync all 4 files first so compacted context prioritizes the knowledge index and dependencies rather than verbose conversation history.
