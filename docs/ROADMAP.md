# Project Progress & Optimization Roadmap / 项目进度与后续优化路线图

> **Status Sync Note / 状态说明**：
> - **Public GitHub Release / 当前公开版本**：[`v0.2.2`](https://github.com/Nest6626/avs3-hp-encoder/releases/tag/v0.2.2)（包含 M1–M9、Arrow Lake Stages A–C / P0–P2、`5.1.1`–`5.4.1`；`158/158` 单测、`129/129` 严格 E2E、`38/38` 0B 确定性、`4/4` `5.4.1` Pipe/Y4M）。
> - **Next Planned Item / 下一步规划**：`5.4.2`（大模块拆分重构：`encoder.rs`、`simd.rs`、`loop_filter.rs`、`cabac_syntax.rs`）及第 2 节 `5.5`–`5.8` 候选方向。
> - **Normative Spec Logs / 规范与验证详录**：见 [`docs/spec/TODO.md`](spec/TODO.md)、[`SPEC_INDEX.md`](spec/SPEC_INDEX.md)、[`SPEC_KNOWLEDGE.md`](spec/SPEC_KNOWLEDGE.md)、[`DEPENDENCIES.md`](spec/DEPENDENCIES.md)。

---

## 1. Current Roadmap Status (`5.1` – `5.4`) / 当前路线进度

| ID | Track / 方向 | Item / 优化项目 | Status / 当前状态 | Release / 所属版本 |
|---|---|---|---|---|
| `5.1.1` | Compute & Kernel | Entropy Coding Frontier (`MAEC` branchless RDO, `POPCNT5_CAP3` LUT, `SRCC` direct-RDO) | Done & Verified | `v0.2.1` (Published) |
| `5.1.2` | Compute & Kernel | ME & Subpel Kernels (`sad_x4`, fused `bi_pred_sad`, lazy 8-tap Hpel cache, 12-phase Qpel) | Done & Verified | `v0.2.1` (Published) |
| `5.1.3` | Compute & Kernel | Intra RMD Pruning (`EIPM_ANG_ORDER`, read-only cost cache) & Quant/RDOQ SIMD | Done & Verified | `v0.2.1` (Published) |
| `5.2.1` | Compression & Quality | Scenecut Detection, Dynamic Mini-GOP & GOP-16 B-Pyramid (`2→4→8`-way FPP) | Done & Verified | `v0.2.1` (Published) |
| `5.2.2` | Compression & Quality | Spatial Variance AQ (`--aq-mode 0..3` via `CUDQP`) + Energy-Preserving Psy-RD / Psy-RDOQ + `--tune psnr\|zl-psnr` | Done & Verified | `v0.2.2` (Published) |
| `5.2.3` | Compression & Quality | 2-Pass VBR / ABR (`--pass 1/2`, `--stats`, `--qcomp`, VBV) & `--chroma-qp-offset` / Saturation-Adaptive Chroma QP | Done & Verified | `v0.2.2` (Published) |
| `5.2.4` | Compression & Quality | Loop Filter Solver Quality (`ALF`/`EALF` global DP merge, Golomb polish, per-layer `AlfHistory`, chroma $\lambda_c$) | Done & Verified | `v0.2.2` (Published) |
| `5.3.1` | Multi-Core & Memory | Lossless Single-Patch `Row-MT` Wavefront (`--row-mt`) & All-Intra `Frame-MT` (`--frame-threads`) | Done & Verified | `v0.2.2` (Published) |
| `5.3.2` | Multi-Core & Memory | Parallel `HalfResAnalyzer` Lookahead (`sad_x4_u8`) & Pure-Safe Async I/O Prefetch/Write (`--async-io`) | Done & Verified | `v0.2.2` (Published) |
| `5.3.3` | Multi-Core & Memory | SCU Hot/Cold SoA Split (16B `ScuHot` + lazy cold `scu_bv`/`scu_affine_pos`, `-42.9%` SCU footprint) | Done & Verified | `v0.2.2` (Published) |
| `5.4.1` | Usability & Modularity | Pipe I/O (`-i -` / `-o -`) & Native `YUV4MPEG2 (.y4m)` Parser (auto `W`/`H`/`bit_depth`/`fps`, clean `stdout`) | Done & Verified | `v0.2.2` (Published) |
| `5.4.2` | Usability & Modularity | Large-Module Refactoring (`encoder.rs`, `simd.rs`, `loop_filter.rs`, `cabac_syntax.rs` → cohesive submodules) | **Planned / 待做** | Post-`v0.2.2` |

---

## 2. Post-`5.4` Optimization Backlog (`5.5` – `5.8`, Pending / 待定规划)

Items below are candidate directions after `5.4` completes. Priority will be adjusted based on BD-Rate gain, throughput bottlenecks, and conformance verification cost.

### `5.5` Remaining Normative AVS3 High Profile Tools (`T/AI 109.2—2021`) / 剩余规范编码工具与扩展
All normative syntax/semantics must be verified against `T/AI 109.2—2021` and recorded in `docs/spec/` before coding.
- **`5.5.1` Transform Tools (`ST`, `PBT`, `ETS`)**：Secondary Transform（二次变换）、Position-Based Transform（位置相关变换）及 Enhanced Transform Skip（`picture_ts_enable_flag`，显著提升 `--tune scc` 文字/锐利边缘无振铃表现）。
- **`5.5.2` Intra Tools (`DT`, `IPF`, `PMC`, `IIP`, `SAWP`, `FIMC`, `IPCM`)**：高收益帧内工具组（Derived Tree 子块划分、边界滤波 `IPF`、色度增强 `PMC`、空域角度加权 `SAWP`），以及无损逃生路径 `IPCM`（抑制极端噪声/高码率尖峰）。
- **`5.5.3` Inter Tools (`ETMVP/MVAP`, `InterPF`, `IPC`, `ASR`)**：增强时域子块 MV 预测与帧间预测滤波/修正工具。
- **`5.5.4` HDR / Colorimetry HLS Extensions**：`sequence_display_extension`（`0xB5`）与 Mastering Display / Content Light Level 元数据，支持 10-bit High Profile（`0x32`）BT.2020 / PQ / HLG 标准色域与 HDR 信号透传。

### `5.6` Advanced Rate Control & Psychovisual Tuning / 高级码控与主观画质进阶
- **`5.6.1` Adaptive B-Pyramid Depth & Fade/Flash-Aware Lookahead**：在 `HalfResAnalyzer` 中区分硬切、淡入淡出与闪光（避免闪光误插 I 帧），并按场景运动复杂度自适应选择 Mini-GOP 长度（`4`/`8`/`16`）。
- **`5.6.2` Temporal-Spatial Hybrid AQ & `--tune ssim`**：将 Cutree 时域权重与空间 VAQ 联动（降低高速运动模糊区码率、保护静止背景细节），补充 `--tune ssim` 失真度量。
- **`5.6.3` Production Offline RC Controls**：支持 `--fast-firstpass`（2-Pass 首遍加速）、`--zones`（区间码率/QP 覆盖）与 `--qpfile`（强制关键帧/章节切点）。

### `5.7` Post-`5.3` Microarchitecture, Search Heuristics & Cross-Platform SIMD / 架构热点与跨平台 SIMD
- **`5.7.1` Post-`5.3` Re-Profiling & Selective Tier 3 `global_asm!`**：在 `5.1`–`5.3` 落地后重新采样热点（如 `mc_luma_2d`、RDOQ 内循环、批量去块与熵编码核心），按实测收益扩展 ≤256-bit `global_asm!` 内核（保持 `ZMM=0 / EVEX=0`）。
- **`5.7.2` Pyramid-Seeded Hierarchical ME & Fast Split Heuristics**：复用 `HalfResAnalyzer` 粗 MV 作为全分辨率 ME 免费初始种子（降低 1080p/4K ME 开销），并针对 1080p `fast`/`medium` 迭代早停剪枝。
- **`5.7.3` Cross-Platform `aarch64` NEON / DotProd Backend**：在既有 `DspTable` 抽象下新增 ARM64 NEON 后端，保证 `Scalar == x86_64 AVX2/VNNI == aarch64 NEON` 0-LSB 比特一致。

### `5.8` Packaging, Ecosystem & Automated Verification / 封装生态与工程化工具链
- **`5.8.1` Lightweight Container Muxing & C-ABI (`libavs3enc`)**：纯安全极简 `MP4 (ISOBMFF)` / `MPEG-TS` 封装输出或可选 C-ABI（`cdylib`/`staticlib`），便于直连标准播放器与多媒体管线。
- **`5.8.2` Automated BD-Rate Suite & Fuzzing CI**：多 QP 自动 Bjøntegaard BD-Rate（PSNR/SSIM）跨档位回归矩阵、HLS/CABAC/DPB 边界模糊测试与 GitHub Actions 自动构建/单测/洁净室卫生门禁。
