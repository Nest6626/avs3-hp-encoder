# AGENTS.md

Engineering guidelines for coding agents working in `avs3-hp-encoder`.

## Project Overview

- **Target**: Clean-room, experimental/testing-only **AVS3 High Profile** (`0x30` 8-bit & `0x32` 10-bit) video encoder derived strictly from **T/AI 109.2—2021**.
- **Crate Layout**: Rust 2021 edition (`Cargo.toml`), library crate `avs3_hp_encoder` (`src/lib.rs`) and CLI binary `avs3enc` (`src/main.rs`).
- **Roadmap & Spec Docs**: Check `docs/ROADMAP.md` for roadmap status and `docs/spec/` (`SPEC_INDEX.md`, `SPEC_KNOWLEDGE.md`, `DEPENDENCIES.md`, `TODO.md`) for verified normative rules and tool dependencies before editing syntax or coding tools.

## Build & Test Commands

Requires Rust stable (`x86_64-pc-windows-gnu` with MinGW64 `gcc` on `PATH` on Windows, or any standard Rust 2021 toolchain):

```powershell
$env:RUSTFLAGS = "-D warnings"
cargo build --release
cargo test --release
```

When a local external conformance validator is configured alongside the repository, run the end-to-end suite:

```powershell
python tests/run_e2e.py --milestone all
```

Acceptance requires `0` compiler warnings, all unit tests passing, `0` conformance errors/warnings, 0-byte `recon.yuv == dec.yuv` parity, and 0-byte determinism across `--simd 1` vs `--simd 0` and `ST == MT`.

## Architecture & Safety Constraints

1. **Zero External Crates**: Keep `[dependencies]` in `Cargo.toml` empty (`std`-only) and keep `Cargo.lock` free of external crates.
2. **Strict `unsafe` Isolation**:
   - `src/main.rs` enforces `#![forbid(unsafe_code)]`.
   - `src/lib.rs` enforces `#![deny(unsafe_code)]`.
   - All `unsafe` code (SIMD intrinsics, `AlignedVec<T>`, and Stage C `global_asm!` kernels) must stay strictly isolated inside `src/simd.rs` with a scalar fallback controllable via `--simd 0|1`.
3. **x86_64 SIMD / ASM Invariants (`src/simd.rs`)**:
   - Use runtime 3-tier `DspTable` dispatch (`OnceLock<CpuCaps>` + `AtomicPtr<DspTable>`): `Scalar` / pure `AVX2` / `AVX2+VNNI`.
   - Stay within `<=256-bit` AVX2 / VEX-only VNNI (`ZMM=0`, `EVEX(0x62)=0`, `vpgather=0`, `aadd=0`, `YMM spills=0`, `extern "sysv64"` + `vzeroupper; ret` on `global_asm!`).
4. **Clean-Room & Determinism**:
   - Never copy external reference implementations or commit external HPM-15.0 validation tools into this repository.
   - Preserve deterministic output across `--simd 0|1` and single-threaded vs multi-threaded execution (`Avs3ThreadPool`, multi-patch, and RA-B FPP).

## Key Module Map

- `src/types.rs`, `src/tables.rs`, `src/preset.rs` — core data types, normative tables, dual preset families & tunes
- `src/bitstream.rs`, `src/hls.rs`, `src/md5.rs`, `src/yuv_io.rs` — bitstream/anti-emulation, SQH/PicHdr/PatchHdr, MD5, YUV I/O
- `src/maec.rs`, `src/srcc.rs`, `src/cabac_syntax.rs` — dual-window MAEC, SRCC, QT/BT/EQT & CU CABAC syntax
- `src/intra_pred.rs`, `src/transform.rs`, `src/quant.rs`, `src/ibc.rs`, `src/isc.rs` — EIPM/MIPF, transforms, quant/RDOQ/WQM, IBC, ISC/SP
- `src/dpb.rs`, `src/mvp.rs`, `src/inter_mc.rs`, `src/deblock.rs`, `src/loop_filter.rs`, `src/rc.rs` — DPB, MVP/HMVP/UMVE/EMVR, ME/MC, DBF/ESAO/CCSAO/ALF, rate control
- `src/simd.rs` — sole `#[allow(unsafe_code)]` SIMD/VNNI/`global_asm!` module
- `src/encoder.rs`, `src/main.rs` — top-level pipeline, thread pool/FPP/lookahead, and pure-safe CLI
