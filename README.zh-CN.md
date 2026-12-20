# AVS3 High Profile 洁净室视频编码器 (Rust + AVX2)

[English](README.md) | [简体中文](README.zh-CN.md)

> **声明 / 注意事项**：本仓库是一个**实验与测试用途（Experimental / Testing-Only）**的 AVS3 High Profile（`0x30` / `0x32`）洁净室编码器实现，仅用于技术研究、标准一致性测试与性能评估，**不建议直接用于生产环境**。基于 HPM-15.0 的外部一致性验证工具**未包含**在本仓库中。

本项目完全基于 **T/AI 109.2—2021** 规范从零编写，采用 **Rust 2021** 实现，**零外部 crate 依赖（仅使用 `std`）**。

- **内存安全隔离**：`src/main.rs` 强制启用 `#![forbid(unsafe_code)]`，`src/lib.rs` 强制启用 `#![deny(unsafe_code)]`。所有 `unsafe` 代码均严格隔离在 `src/simd.rs` 的运行时分发 AVX2 内核中（提供标量回退与 `--simd 0|1` 校验开关）。

## 核心特性

- **档次与位深**：支持 AVS3 High 8-bit（`0x30`）与 High 10-bit（`0x32`），支持 Appendix B 自动 Level 选择（表 B.2–B.23）以及非 LCU / 非 16 对齐分辨率边界处理。
- **编码结构**：全帧内（AI）、低延迟 P（LD-P）及层次化随机访问 B（RA-B，GOP 4 / 8），具备完整的 DPB / RPL0 / RPL1 参考帧管理。
- **双预设体系与屏幕内容调优**：
  - **通用预设（Universal）**：`--preset ultrafast|superfast|veryfast|fast|medium|slow|veryslow|placebo`（默认 `medium`）
  - **零延迟预设（Zerolatency）**：`--preset zl-ultrafast..zl-placebo` 或 `--tune zerolatency --preset <name>`
  - **屏幕内容编码（SCC）**：`--tune scc` 或 `--tune zl-scc`，自动启用 `IBC` + `ISC/SP` + `Intra-HMVP` + `AMVR` + `8-step UMVE`
- **性能与并行**：
  - 运行时分发 x86_64 **AVX2 SIMD** 内核（`sad_u8` `vpsadbw`、`sad_u16`、`sse_u16`、`satd_u16`、残差/重建、8-tap 亮度 MC、4-tap 色度 MC、双向平均、2D 正反变换、量化/反量化、EIPM 帧内预测、DBF 批量滤波），与标量路径 **0-LSB 比特精确一致**。
  - 确定性 **Multi-Patch 多线程**（`std::thread::scope`，`--threads 0|N`），`--threads 1` 与 `--threads N` 输出**逐字节完全一致（0 字节差异）**。
  - `ultrafast` / `zl-ultrafast` 采用**单遍 LCU 提交（Single-Pass Commit）**，绕过 RDO 重放以最大化实时吞吐。
- **零延迟流媒体与码控**：
  - 帧级 + LCU 行级确定性 CBR 与漏桶 BBV/VBV 码控（`--bitrate`、`--vbv-maxrate`、`--vbv-bufsize`），支持严格附录 C 方法一精确 90 kHz `bbv_delay`（`--bbv-delay 1`）。
  - Lookahead `CRF`（`--crf`）+ 时域传播 `Cutree` 自适应量化（`--cutree 1`、`--lookahead`）。
  - 周期性帧内刷新（PIR，`--intra-refresh 1`）与重复序列头（`--repeat-headers 1`）。
- **High Profile 必选与可选工具**：
  - **MAEC** 双窗口对数算术编码器与 440 个表 60 上下文（`src/maec.rs`）
  - **SRCC** 扫描区域系数编码（`src/srcc.rs`）
  - **EIPM** 66 种亮度帧内预测模式与 **MIPF** 4-tap 帧内插值（`src/intra_pred.rs`）
  - **SbTMVP** 4 子块时域运动矢量预测与 **HMVP**（`src/mvp.rs`）
  - **IBC**（帧内块拷贝 + 共享 12 项 Intra-HMVP + ABVR + VPDU 约束，`src/ibc.rs`）、**AMVR**（自适应 MV 精度）、**Enhanced UMVE**（5/8 步长表）
  - **Route A（M7）编码工具**：与 SRCC 耦合的 **RDOQ**（`--rdoq 1`）、B 帧对称运动矢量差 **SMVD**（`--smvd 1`）、基于两阶段图像打包的 **ESAO**（`--esao 1`）与 **ALF/EALF** 环内滤波（`--alf 1`、`--ealf 1`，`src/loop_filter.rs`）、P/B 帧角度加权预测 **AWP**（`--awp 1`）以及 4/6 参数 **Affine** 仿射运动补偿（`--affine 1`，1/16 亮度 / 1/32 色度插值与强制 `MemoryAccess` 带宽约束）
  - **Milestone 8 可选 High Profile 工具**：
    - **Wave 1（`CCSAO` + `BGC`）**：跨分量样值偏移补偿 **CCSAO**（`--ccsao 1`，Mode 0 区间 + Mode 1 边缘模式，基于 post-DBF pre-ESAO 亮度/色度分类并叠加至 post-ESAO 色度，严格按 `DBF -> ESAO -> CCSAO -> ALF/EALF` 顺序执行）与双向梯度修正 **BGC**（`--bgc 1`，覆盖亮度与色度并实现完整的 SCU / HMVP / Spatial / UMVE / Affine 状态传播）
    - **Wave 2（`BIO` + `DMVR` + `OBMC`）**：零 CU 级 CABAC 语法开销的帧间预测细化 — 双向光流 **BIO**（`--bio 1`，4×4 光流并支持 `SbTMVP` 逐子块细化）、解码端 MV 改良 **DMVR**（`--dmvr 1`，表 110 21 点 SAD 搜索与亚像素抛物线细化）、重叠块运动补偿 **OBMC**（`--obmc 1`，Sec 9.5.7.11 邻块单向运动推导与表 118–119 混合权重，B 帧图像头 1-bit `picture_obmc_blending_set_index`）
    - **Wave 3（`ISC / SP`）**：串复制帧内预测普通串（`OS`）子模式（`--isc 1`，纯安全模块 `src/isc.rs`），支持 `TravScan` 往返扫描、`NoOverlapStrLen` 防重叠切分、VPDU/预算约束、共享 `IntraHmvpTable` 与 IBC `CBVP` 互操作、DBF 边界跳过（Sec 9.10.2）及 `zl-scc` 单遍集成
  - 环内去块滤波（`--dbf 0|1`、`--dbf-type 0|1`）、**CUDQP**（`--cudqp 1`）、增强 **TSCPM**（`--tscpm 1`）、**IST**（`--ist 1`）、**SBT**（`--sbt 1`）及 `0xB2` 图像 MD5 用户数据（`--md5 1`）。

## 预设默认与关键新增 CLI 标志

- **预设映射（`src/preset.rs` / `src/main.rs`）**：`fast` 默认开启 `--smvd 1`（RA-B）；`medium` 默认开启 `--rdoq 1 --smvd 1 --esao 1 --alf 1`；`slow`..`placebo` 默认开启 `--rdoq 1 --smvd 1 --esao 1 --ccsao 1 --ealf 1 --awp 1 --affine 1 --bgc 1 --bio 1 --dmvr 1 --obmc 1`（`veryslow`/`placebo` 额外开启 `cudqp`；B 帧工具在 AI/LD-P 下自动关闭，`awp`/`affine` 在 AI 下自动关闭，显式 CLI 参数始终优先）；`zl-*` 零延迟预设关闭 B 帧及两阶段环内滤波工具；`--tune scc` / `--tune zl-scc` 开启 `IBC` + `ISC/SP`（`--intra-hmvp 12`）+ `AMVR` + `8-step UMVE`。
- **M8 新增 CLI 标志**：`--ccsao <0|1>`、`--bgc <0|1>`、`--bio <0|1>`、`--dmvr <0|1>`、`--obmc <0|1>`、`--isc <0|1>`。
- **模块架构要点**：新增纯安全模块 `src/isc.rs`（ISC 普通串引擎与哈希匹配）；`src/loop_filter.rs` 覆盖 `ESAO` / `CCSAO` / `ALF` / `EALF`；`src/inter_mc.rs` 覆盖 SIMD ME/MC、`SMVD`、`AWP`、`Affine`、`BGC`、`BIO`、`DMVR`、`OBMC`；`src/mvp.rs` 覆盖 MVP/HMVP/UMVE/AWP/Affine、`BGC` 传播与 `OBMC` 邻块推导。规范索引、交叉依赖与后续 **Arrow Lake SIMD/ASM 优化规划**（≤256-bit `DspTable`、`AVX-VNNI`、`vpshufb` 查找表与 profiling 驱动的 `global_asm!`）维护在 `docs/spec/` 目录中。

## 构建与单元测试

需要 Rust 稳定版工具链（Windows 下使用 `x86_64-pc-windows-gnu` + MinGW64 `gcc`）：

```powershell
$env:RUSTFLAGS = "-D warnings"
cargo build --release
cargo test --release
```

生成 `target/release/avs3enc.exe`（Unix 下为 `target/release/avs3enc`），**0 warnings**、**0 外部依赖**、**97/97 单元测试通过**。

## 一致性与性能摘要

- **端到端严格一致性**：**91/91 PASS**（覆盖 M1–M8 全里程碑：8/10-bit AI / LD-P / RA-B、DBF、Multi-Patch、CUDQP/TSCPM/IST/SBT、全预设、CBR+BBV+PIR、IBC/AMVR/UMVE、`zl-scc`、单遍提交、CRF+Cutree、精确 `bbv_delay`、M7 Route A 全套 `RDOQ` / `SMVD` / `ESAO` / `ALF`/`EALF` / `AWP` / `Affine` 与 M8 全部工具 `CCSAO` / `BGC` / `BIO` / `DMVR` / `OBMC` / `ISC/SP`），**0 errors、0 warnings、`recon.yuv == dec.yuv`（0 字节差异）**。
- **确定性校验**：**20/20 PASS**（`--simd 1 vs 0` 与 `--threads 1 vs 4/8` 码流及重建 YUV 均 **0 字节差异**）。
- **M8 Wave 3（`ISC / SP`）屏幕内容实测**（`256×128` 8-bit 4 帧 `scc` 全帧内，`--preset fast` QP=26）：
  - 基线（`--ibc 0 --isc 0`）：`30,618 B`（`43.562 dB`，`0.43s`）
  - 仅 `IBC`（`--ibc 1 --isc 0`）：`3,719 B`（**-87.85%**，`44.072 dB`，`0.66s`）
  - 仅 `ISC`（`--ibc 0 --isc 1`）：`3,023 B`（**-90.13%**，`Y-PSNR=inf`，`0.33s`）
  - **`IBC + ISC`**（`--ibc 1 --isc 1`）：**`2,296 B`**（**相对基线 -92.50%，相对仅 IBC -38.26%，`Y-PSNR=inf`**，`0.41s`）
- **Route A（M7）全套压缩增益**（`320x192` 8-bit 9 帧 `moving`，`--preset medium` RA-B GOP-4，对比 M6 基线）：
  - **QP=27**：`17090 B / 39.245 dB` → `16184 B / 39.674 dB`（**-5.30% 码率 / +0.429 dB**）
  - **QP=32**：`11863 B / 37.581 dB` → `11466 B / 38.320 dB`（**-3.35% 码率 / +0.739 dB**）
- **实时吞吐量（20 核 x86_64 AVX2，QP=28）**：
  - **720p** `ultrafast`（MT+AVX2）：**122.8 fps**（`8.14 ms/f`，P99 `9.10 ms`）；`zl-ultrafast` CBR2000+PIR+BBV：**106.9 fps**
  - **1080p** `zl-ultrafast`（MT+AVX2）：**61.6 fps**（`16.23 ms/f`，P99 `19.89 ms`，实测 **1080p60+**）；`zl-ultrafast` CBR2000+PIR+BBV：**54.7 fps**

## AI 协作开发团队（Swarm）

本项目由 **Antigravity**（Google Deepmind）作为总控协调，调度多智能体 Swarm 协作完成设计、洁净室实现与全量验证：

| 角色 | 职责分工 | 使用模型 |
|---|---|---|
| `coordinator` | 总体架构统筹、T/AI 109.2—2021 规范拆解、任务调度与终验把关 | Antigravity |
| `architect` | 核心类型、HLS 头语法、预设体系、CLI 接口与项目文档 | Gemini 4 Hydrogen (High) |
| `entropy` | 双窗口 MAEC 算术编码、SRCC 与规范 CABAC 语法 | Gemini 4 Neon (XHigh) |
| `intra-tq` | EIPM 帧内预测、整数变换、量化与 AVX2 SIMD 热内核 | Gemini 4 Hydrogen (High) |
| `inter-loop` | 帧间 ME/MC、MVP/HMVP/UMVE、IBC、DBF、码控与编码主流程 | Gemini 4 Neon (High) |
| `verifier` | 严格一致性端到端测试、SIMD/MT 确定性校验与性能基准测试 | Gemini 4 Hydrogen (Medium) |
| `monitor` | Swarm 进度巡检与卡死监控 | Gemini 4 Hydrogen (Low) |
