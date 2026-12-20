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
- **Remaining Deferred Clauses — `[UNREAD]`**:
  - **`ISC` EVS/UBVS submode**: Table 41, Sec 9.7.3.3 (`picture_isc_evs_ubvs_enable_flag = 0`).
  - **`EMVR` (Extended MVR)**: Sec 7.1.2 / 7.1.6 / 9.5.7 (`emvr_enable_flag = 0`).
  - **Weight Quantization Matrix (`weight_quant_enable_flag`)**: Sec 9.2.7 (p.197), Appendix D (p.415).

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
1. **Stage A — SIMD Dispatch Infrastructure & Tier 1 Pure-Rust Micro-Opts (`[DEFERRED]`)**
   - Refactor `src/simd.rs` from per-call `is_x86_feature_detected!` checks into an initialize-once static `DspTable` (`Scalar` / `AVX2` / `AVX2+VNNI` tiers, preserving `--simd 0|1`).
   - Add 64-byte base-aligned frame buffer wrapper (`AlignedVec` isolated in `simd.rs` or minimal unsafe module to keep `#![deny(unsafe_code)]`) alongside existing `AVS3_PIC_MARGIN = 64` and 64B-multiple `stride_y`.
   - `src/srcc.rs`: Replace `[0u8; 5]` shift arrays (`pre5_gt0` / `pre5_gtx`) with 5-bit rolling bitmasks + `count_ones()`; replace `while` loops in `encode_eg0_ep` and `avs3_log2` with `leading_zeros()`.
   - `src/ibc.rs`: Accelerate block hash with SSE4.2 `_mm_crc32_u64`/`_mm_crc32_u32` and string/match scan with `vpcmpeq` + `vpmovmskb` + `trailing_zeros()`.
2. **Stage B — Tier 2 Intrinsics + Optional VNNI for Route A Kernels (`[DEFERRED]`)**
   - `ESAO` / `CCSAO`: `AVX2` classification + `vpshufb` register-resident offset LUTs (dual-table + `vpblendvb` when > 16 entries).
   - `ALF` / `EALF`: Pad filter taps to 16×`i16`, accumulate with `vpdpwssd` (VNNI tier) / `vpmaddwd` (AVX2 fallback) + variable shift `vpsrad`.
   - `AWP` / weighted blending: Pre-interleaved `(w, W - w)` weight tables + `vpdpwuud` (10-bit VNNI-INT16 tier) / `vpdpwssd` / AVX2 fallback.
   - `SBT` / `IST` / `EIPM`: Keep `4×N` narrow blocks on 128-bit SSE4.1; use `vpshufb` + `vpdpwssd` where beneficial.
3. **Stage C — Profiling-Driven Tier 3 `global_asm!` (`extern "sysv64"`) (`[DEFERRED / OPTIONAL]`)**
   - Profile post-Route-A hotspots first; only introduce `core::arch::global_asm!` (`extern "sysv64"`) for kernels with proven 16-YMM register-spill bottlenecks (e.g., `EALF`, `64×64 DCT-2` / `DST-7` / `DCT-8`, `10-bit Affine` fused MC).
   - Maintain full DoD: Scalar reference → SIMD/ASM → 0-LSB `cargo test` across all block sizes (`4×4..128×128` + narrow EQT/SBT), extreme pixel/parameter bounds, and unaligned pointers → HPM black-box 0 error / 0 warning / `EXACT 0B`.

---

## 5. Context Compaction & Workflow Protocol

1. **Before reading the PDF for any new task**: Check `SPEC_INDEX.md` → `SPEC_KNOWLEDGE.md` → `DEPENDENCIES.md` → `TODO.md` first; only open `AVS3-P2-TAI109.2-2021.pdf` for `[UNREAD]` or `[PARTIAL]` clauses.
2. **After reading & verifying any clause**: Update `SPEC_INDEX.md` status (`[UNREAD]` → `[PARTIAL]` / `[VERIFIED]`), record exact formulas/constraints + clause/page in `SPEC_KNOWLEDGE.md`, record cross-tool couplings in `DEPENDENCIES.md`, and check off `TODO.md`.
3. **On every `/compact`**: Sync all 4 files first so compacted context prioritizes the knowledge index and dependencies rather than verbose conversation history.
