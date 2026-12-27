# Contributing / 贡献指南

Thank you for your interest in contributing to `avs3-hp-encoder`. Please review the licensing terms, attribution rules, and engineering acceptance gates below before opening a Pull Request.

感谢关注并参与 `avs3-hp-encoder`。在提交 Pull Request 前，请先阅读以下授权条款、署名规则与工程验收门槛。

---

## 1. License / 授权条款

- **EN**: All contributions submitted to this repository are licensed by default under the standard **MIT License** in [`LICENSE`](LICENSE).
- **中文**：所有向本仓库提交的代码与文档贡献，默认均按照根目录 [`LICENSE`](LICENSE) 中的标准 **MIT License** 进行授权。

## 2. Pull Request Attribution Policy / PR 署名规则

> **Non-License Governance Rule / 非许可性社区治理规则**：The rule below governs Pull Request acceptance for this repository only. It does **not** add conditions to or alter the MIT License grant in [`LICENSE`](LICENSE) for published code. / 以下规则仅属于维护者的社区治理与 PR 接收政策，**不影响** [`LICENSE`](LICENSE) 对已发布代码的标准 MIT 授权效力。

- **EN**: This project does **not** impose strict requirements on how contributors develop their changes or on the origin of PR code. However, Pull Requests carrying **Anthropic or Claude attribution** are **not accepted** — including, without limitation, commit authors, git trailers, PR descriptions, or inline comments such as `Co-Authored-By: Claude ...`, `@claude`, `noreply@anthropic.com`, or `Generated with Claude Code`. Contributors are expected to review and take responsibility for their own submissions and must not retain such attribution in commit history or PR metadata.
- **中文**：本项目不对贡献者的实际开发方式或 PR 代码来源作严格要求；但**不接受带有 Anthropic 或 Claude 相关署名**的 Pull Request（包括但不限于提交作者、git trailer、PR 描述或代码注释中的 `Co-Authored-By: Claude ...`、`@claude`、`noreply@anthropic.com`、`Generated with Claude Code` 等）。提交者须对所提交代码自行审查并承担责任，请勿在提交记录或 PR 中保留此类署名。

## 3. Engineering Acceptance Gates / 工程验收门槛

All Pull Requests must preserve the clean-room, safety, and determinism invariants documented in [`README.md`](README.md) and [`README.zh-CN.md`](README.zh-CN.md):

所有 Pull Request 须满足 [`README.md`](README.md) 与 [`README.zh-CN.md`](README.zh-CN.md) 中记载的以下工程门槛：

1. **Clean-Room Origin / 洁净室要求**
   - Derive normative AVS3 behavior exclusively from **T/AI 109.2—2021** (do not copy external reference implementations or commit external HPM-15.0-derived validation tools into this repository).
   - 规范行为须严格依据 **T/AI 109.2—2021** 独立实现，不得引入或提交外部 HPM-15.0 相关源码或验证工具。
2. **Zero External Dependencies / 零外部依赖**
   - Keep `[dependencies]` in [`Cargo.toml`](Cargo.toml) empty (`std`-only, Rust 2021 edition) and do not introduce external crates into `Cargo.lock`.
   - 保持 [`Cargo.toml`](Cargo.toml) 的 `[dependencies]` 为空（仅使用 Rust `std`），不得向 `Cargo.lock` 引入外部 crate。
3. **Memory-Safety Isolation / 内存安全隔离**
   - `src/main.rs` enforces `#![forbid(unsafe_code)]` and `src/lib.rs` enforces `#![deny(unsafe_code)]`.
   - All `unsafe` code (SIMD intrinsics, `AlignedVec<T>`, and Stage C `global_asm!` transform kernels) must remain strictly isolated inside `src/simd.rs`, accompanied by a bit-exact scalar fallback toggled via `--simd 0|1`.
   - For x86_64 SIMD / `global_asm!` changes in `src/simd.rs`, maintain the `<=256-bit` AVX2 / VEX-only VNNI invariants (`ZMM=0`, `EVEX(0x62)=0`, `vpgather=0`, `aadd=0`, `YMM spills=0`).
4. **Build, Unit Tests & Determinism / 构建、测试与确定性校验**
   - Verify a zero-warning release build and full unit test pass before submitting:
     ```powershell
     $env:RUSTFLAGS = "-D warnings"
     cargo build --release
     cargo test --release
     ```
   - Preserve 0-byte bitstream & reconstruction determinism across `--simd 1` vs `--simd 0` and single-threaded vs multi-threaded (`ST == MT`) runs.
   - Where a local external conformance harness is available, run `tests/run_e2e.py --milestone all` and verify `0` errors, `0` warnings, and 0-byte `recon.yuv == dec.yuv` parity.
