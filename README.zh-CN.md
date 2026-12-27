# AVS3 High Profile 洁净室视频编码器 (v0.2 — Rust + AVX2/VNNI + ASM)

[English](README.md) | [简体中文](README.zh-CN.md)

> **声明 / 注意事项**：本仓库是一个**实验与测试用途（Experimental / Testing-Only）**的 AVS3 High Profile（`0x30` / `0x32`）洁净室编码器实现，仅用于技术研究、标准一致性测试与性能评估，**不建议直接用于生产环境**。基于 HPM-15.0 的外部一致性验证工具**未包含**在本仓库中。

> **使用与修改声明**：本项目开放供其他个人和组织使用和修改，但请不要使用 Anthropic 旗下的模型和工具（Claude）使用本项目文件。

本项目完全基于 **T/AI 109.2—2021** 规范从零编写，采用 **Rust 2021** 实现，**零外部 crate 依赖（仅使用 `std`）**。

- **内存安全隔离**：`src/main.rs` 强制启用 `#![forbid(unsafe_code)]`，`src/lib.rs` 强制启用 `#![deny(unsafe_code)]`。所有 `unsafe` 代码（SIMD 内联指令、`AlignedVec<T>` 与 Stage C `global_asm!` 变换内核）均严格隔离在 `src/simd.rs` 中（提供标量回退与 `--simd 0|1` 校验开关）。

## 核心特性

- **档次与位深**：支持 AVS3 High 8-bit（`0x30`）与 High 10-bit（`0x32`），支持 Appendix B 自动 Level 选择（表 B.2–B.23）以及非 LCU / 非 16 对齐分辨率边界处理。
- **编码结构**：全帧内（AI）、低延迟 P（LD-P）及层次化随机访问 B（RA-B，GOP 4 / 8），具备完整的 DPB / RPL0 / RPL1 参考帧管理。
- **双预设体系与屏幕内容调优**：
  - **通用预设（Universal）**：`--preset ultrafast|superfast|veryfast|fast|medium|slow|veryslow|placebo`（默认 `medium`）
  - **零延迟预设（Zerolatency）**：`--preset zl-ultrafast..zl-placebo` 或 `--tune zerolatency --preset <name>`
  - **屏幕内容编码（SCC）**：`--tune scc` 或 `--tune zl-scc`，自动启用 `IBC` + `ISC/SP` + `Intra-HMVP` + `AMVR` + `8-step UMVE`
- **v0.2 架构与性能优化亮点（Arrow Lake ≤256-bit SIMD + ASM + MT）**：
  - **三层运行时 `DspTable` 分发与对齐缓冲区**：初始化一次的 `OnceLock<CpuCaps>` + 单次 relaxed `AtomicPtr<DspTable>`，支持 `Scalar` / 纯 `AVX2` / `AVX2+VNNI` 三层自动调度（`--simd 0|1` 开关，`--verbose` 输出 `DSP:` ISA 探测）；64 字节对齐 `AlignedVec<T>`（`stride_y` 64 像素 / `stride_c` 32 像素对齐）；比特精确 SSE4.2 **CRC32C**（`0x82F63B78`）与 AVX2 `match_len_u16` 加速 `ISC/SP`。
  - **Tier 2 AVX2 + VEX-only VNNI 内核**（`143/143` VEX `vpdpwssd`，**`ZMM=0`**，**`EVEX=0`**，**`vpgather=0`**，**`aadd=0`**）：严格 CPUID 门控的 `AVX-VNNI` / `AVX-VNNI-INT16` / `AVX-VNNI-INT8` 内核（带纯 AVX2/SSE4.1/Scalar 回退），覆盖 `ESAO` / `CCSAO`（`vpshufb` 寄存器内查找表，零 gather）、`ALF`/`EALF`（精确 `i64` 统计累加）、`AWP`（`vpdpwuud` + `awp_blended_sad`）、`BGC`、`OBMC`、`BIO`、`DMVR`、仿射 1/16 亮度与 1/32 色度 MC（修复 `w >= 4` 分发以消除标量回退）、`intra_bilinear` 及 `pack_u16_to_u8`。
  - **Stage C 零转置、零溢出 `extern "sysv64"` `global_asm!` 变换引擎**（`src/simd.rs`，`mod stage_c_tr`）：**13 个手调汇编内核**（`DCT-II` `4×4`/`8×8` 与通用 2D `DCT-II`/`DST-VII`/`DCT-VIII` 水平/垂直通道，覆盖纯 AVX2 与 AVX2+VNNI，兼容 Windows COFF 与 ELF，`0` YMM 溢出，`vzeroupper; ret` 收尾），将变换耗时占比从 `~30–33%` 降至 **`<5%`**。
  - **持久线程池、并行环内滤波与无损 RA-B FPP（P2）**：零 `unsafe` 持久工作窃取 `Avs3ThreadPool`（替代 `std::thread::scope`，复用 `WorkerScratch`）；**0B 精确**两遍并行 DBF 与基于 `Arc` 的并行 `ESAO`/`CCSAO`/`ALF`；无损层次化 **RA-B 帧级并行（`FPP`）**（`GOP-4`：`{B1,B3}` 2 路；`GOP-8`：`{B2,B6}` 2 路 → `{B1,B3,B5,B7}` 4 路；**0% BD-Rate 损失，ST == MT 逐字节一致**）。
  - **熵编码、缓存与算法剪枝重构（P0–P2）**：紧凑 4B `MaecCtx(u32)`（`MaecRdoState` 缩减 **`-33.2%`** 至 `1,768 B`）与零分配嵌套 RDO 撤销栈（`rdo_checkpoint`/`rdo_restore`/`rdo_rollback`/`rdo_commit`）；`OnceLock` 对角扫描查找表（`srcc::get_scan_order_yx`，~544 KB）与 `MaecEncoder::fill_ctx_pair_costs_q8`；两阶段 `RdoqMode`（`Off`/`WinnerOnly`/`Top2`/`Full`）；每 LCU 2048 项代际重置 `LcuSubCuCache`；系统性 QT/BT/EQT 剪枝（`mtt_max_depth`、Alpha-Beta `cost_limit`、冗余 BT 禁分、Skip/`CBF==0` 早停）；以及 P0 零损冗余消除（`PrecomputedIntraLuma`、`SbtBaseCache`、`CommittedCuLog` 纯 CABAC Stage-3 LF 重放、`OnceLock<AwpWeightLut>` `2.89 MB`）。
- **零延迟流媒体与码控**：
  - 帧级 + LCU 行级确定性 CBR 与漏桶 BBV/VBV 码控（`--bitrate`、`--vbv-maxrate`、`--vbv-bufsize`），支持严格附录 C 方法一精确 90 kHz `bbv_delay`（`--bbv-delay 1`）。
  - Lookahead `CRF`（`--crf`）+ 时域传播 `Cutree` 自适应量化（`--cutree 1`、`--lookahead 0..40`）。
  - 周期性帧内刷新（PIR，`--intra-refresh 1`）与重复序列头（`--repeat-headers 1`）。
- **High Profile 必选与可选工具**：
  - **MAEC** 双窗口对数算术编码器与 440 个表 60 上下文（`src/maec.rs`）
  - **SRCC** 扫描区域系数编码（`src/srcc.rs`）与 5-bit 滚动掩码
  - **EIPM** 66 种亮度帧内预测模式与 **MIPF** 4-tap 帧内插值（`src/intra_pred.rs`）
  - **SbTMVP** 4 子块时域运动矢量预测与 **HMVP**（`src/mvp.rs`）
  - **IBC**（帧内块拷贝 + 共享 12 项 Intra-HMVP + ABVR + VPDU 约束，`src/ibc.rs`）、**AMVR**（自适应 MV 精度）、**Enhanced UMVE**（5/8 步长表）
  - **Route A（M7）编码工具**：与 SRCC 耦合的 **RDOQ**（`--rdoq 1`）、B 帧对称运动矢量差 **SMVD**（`--smvd 1`）、基于两阶段图像打包的 **ESAO**（`--esao 1`）与 **ALF/EALF** 环内滤波（`--alf 1`、`--ealf 1`，`src/loop_filter.rs`）、P/B 帧角度加权预测 **AWP**（`--awp 1`）以及 4/6 参数 **Affine** 仿射运动补偿（`--affine 1`，1/16 亮度 / 1/32 色度插值与强制 `MemoryAccess` 带宽约束）
  - **Milestone 8 可选 High Profile 工具**：
    - **Wave 1（`CCSAO` + `BGC`）**：跨分量样值偏移补偿 **CCSAO**（`--ccsao 1`，Mode 0 区间 + Mode 1 边缘模式，严格按 `DBF -> ESAO -> CCSAO -> ALF/EALF` 执行）与双向梯度修正 **BGC**（`--bgc 1`，覆盖亮度与色度并实现完整的 SCU / HMVP / Spatial / UMVE / Affine 状态传播）
    - **Wave 2（`BIO` + `DMVR` + `OBMC`）**：零 CU 级 CABAC 语法开销的帧间预测细化 — 双向光流 **BIO**（`--bio 1`）、解码端 MV 改良 **DMVR**（`--dmvr 1`，表 110 21 点 SAD 搜索）与重叠块运动补偿 **OBMC**（`--obmc 1`，Sec 9.5.7.11 邻块单向运动推导与表 118–119 混合权重）
    - **Wave 3（`ISC / SP`）**：串复制帧内预测普通串（`OS`）子模式（`--isc 1`，纯安全模块 `src/isc.rs`），支持 `TravScan`、`NoOverlapStrLen`、VPDU/预算约束、共享 `IntraHmvpTable` 与 IBC `CBVP` 互操作、DBF 边界跳过、CRC32C/AVX2 哈希匹配及 `zl-scc` 单遍集成
  - **Milestone 9 编码工具（`Weight Quant` + `EMVR` + `ISC EVS/UBVS`）**：
    - **Wave 1（`Weight Quant` + `EMVR`）**：频域加权量化矩阵（`--wq 1` / `--weight-quant 1`，附录 D 默认 `4×4`/`8×8` 矩阵、Sec 9.2.7.2 模型 `0/1/2` 参数化矩阵与 `delta1`/`delta2`、SQH/PicHdr 自定义矩阵、Sec 9.2.7.3 上采样、`>=32` 置零、Sec 9.6.2 反量化与 RDOQ 集成，CLI `--wq-data-idx`/`--wq-model`/`--wq-param-idx`/`--wq-seq-custom`，默认关闭）与扩展运动矢量精度 **EMVR**（`--emvr 1`，`extend_mvr_flag` ctx `115`、Sec 9.5.7.6.4 与表 94 HMVP 查找及跨列表缩放，`slow`/`veryslow`/`placebo` 与 `zl-slow..zl-placebo` 默认开启）
    - **Wave 2（`ISC / SP` EVS/UBVS 子模式）**：等值串 / 未匹配像素串非普通串子模式（`--isc-evs 1`，默认关闭，启用时自动开启 `--isc 1` 除非显式 `--isc 0`；支持 `picture_isc_evs_ubvs_enable_flag`、`isc_subtype_flag` ctx `418` + 表 60 ctx `419..427`、表 41–42、Sec 9.5.6.5/9.7.3.3 每 patch LCU 行状态重置与 `EvsDpb`/VPDU/预算约束、`TravScan` 预测、Stage-3 0B 纯 CABAC 重放及 `zl-scc` 单遍集成）
  - 环内去块滤波（`--dbf 0|1`、`--dbf-type 0|1`）、**CUDQP**（`--cudqp 1`）、增强 **TSCPM**（`--tscpm 1`）、**IST**（`--ist 1`）、**SBT**（`--sbt 1`）及 `0xB2` 图像 MD5 用户数据（`--md5 1`）。

## 重平衡双预设体系（`src/preset.rs`）

### 通用预设（Universal，`--preset <name>`，默认 `medium`）

| 预设 | 最大 RDO 深度 | `mtt_max_depth` | QT/BT/EQT（最大 EQT） | 最小 CU | RMD → Top K | 快速 RMD 位 | 参考帧 (L0/L1) | 搜索范围 / 亚像素 | 双向细化 | IST Top-K / SBT | RDOQ 模式 | 默认开启工具 | 自动 MT Patch |
|---|---:|---:|---|---:|---:|:---:|---:|---|---:|---:|---|---|:---:|
| `ultrafast` | 3 | 0 | 仅 QT | 16 | 5 → 1 | 是 | 1 / 1 | 16 / `None` | 0 | 0 / 否 | `Off` | `DBF`（单遍） | 是 |
| `superfast` | 3 | 0 | 仅 QT | 16 | 9 → 1 | 是 | 1 / 1 | 16 / `Half4` | 0 | 0 / 否 | `Off` | `DBF`, `TSCPM`, `AMVR`, `UMVE` | 是 |
| `veryfast` | 4 | 1 | QT+BT | 8 | 13 → 2 | 是 | 1 / 1 | 24 / `Qpel4` | 1 | 1 / 否 | `Off` | `superfast` + `SMVD`, `ESAO` | 是 |
| `fast` | 4 | 1 | QT+BT | 8 | 17 → 2 | 是 | 2 / 1 | 32 / `Qpel4` | 1 | 1 / 否 | `Off` | `veryfast` + `CCSAO`, `ALF`, `OBMC` | 是 |
| `medium` | 5 | 2 | QT+BT | 8 | 25 → 3 | 是 | 2 / 2 | 40 / `Qpel4` | 1 | 1 / 否 | `WinnerOnly` | `fast` + `IST`, `RDOQ`, `Affine`, `BGC`, `BIO` | 是 |
| `slow` | 5 | 2 | QT+BT+EQT (32) | 4 | 33 → 4 | 否 | 3 / 2 | 48 / `Qpel8` | 2 | 2 / 是 | `WinnerOnly` | `medium` + `SBT`, `EALF`, `AWP`, `DMVR`, `EMVR` | 是 |
| `veryslow` | 6 | 3 | QT+BT+EQT (64) | 4 | 49 → 5 | 否 | 4 / 2 | 64 / `Qpel8` | 3 | 4 / 是 | `Top2` | `slow` + `CUDQP` | 是 |
| `placebo` | 6 | 6 | QT+BT+EQT (64) | 4 | 65 → 8 | 否 | 4 / 4 | 96 / `Qpel8` | 4 | 8 / 是 | `Full` | `veryslow`（`bgc_screen_only=false`, `cu_cache=false`） | 否 |

其他内部参数（`ultrafast..placebo`）：`tree_prune_level` = `4,3,3,3,2,2,1,0`；`cu_cache_enable` = `false,true..true,false`；`default_lookahead` = `0,0,8,12,16,24,32,40`；`amvr_max_modes` = `2,2,3,3,5,5,5,5`；`umve_max_steps` = `2,2,3,4,5,5,8,8`；`ibc_search_range` = `32,48,64,96,128..128`；`ibc_rdo_top_k` = `1,1,1,1,2,2,2,4`。

### 零延迟（`zl-*`）与屏幕内容（`--tune scc` / `--tune zl-scc`）

- **`zl-ultrafast` / `zl-superfast`**：保持**单遍 DBF-only**（关闭 `ESAO`/`CCSAO`/`ALF`/`EALF`，启用 `single_pass_commit`），确保极限实时吞吐。
- **`zl-veryfast+`**：解锁 P 帧合法的 M7/M8/M9 工具（如 `ESAO`、`CCSAO`、`ALF`/`EALF`、`RDOQ`、`IST`、`SBT`、`Affine`、`AWP` 以及 `zl-slow..zl-placebo` 默认开启的 `EMVR`；`OBMC` 在 `PresetParams` 中保留开启，默认 `low_delay`/AI 下由 CLI 自动关闭，除非显式传 `--obmc 1`），同时保持纯 B 帧工具（`SMVD`/`BGC`/`BIO`/`DMVR`）关闭（`weight_quant` 与 `isc_evs` 全预设默认关闭），并严格维持 0 帧重排延迟、`lookahead=0`、`gop_size=1`、`repeat_headers=true`、`flush_per_frame=true`、`max_dpb_size=2`（`zl-slow+` 为 `3`）。
- **`--tune scc` / `--tune zl-scc`**：启用 `IBC` + `ISC/SP`（`--intra-hmvp 12`）+ `AMVR` + `8-step UMVE`；`isc_rdo_level` 在 `ultrafast..medium` 为 `1`、`slow..placebo` 为 `2`；`fast`/`medium` SCC 默认关闭 `awp` 与 `dmvr`。
- **M9 新增 CLI 参数**：`--emvr <0|1>`、`--wq <0|1>`（别名 `--weight-quant`）、`--wq-data-idx <0|1|2>`、`--wq-model <0|1|2>`、`--wq-param-idx <0|1|2>`、`--wq-seq-custom <0|1>`、`--isc-evs <0|1>`。显式 CLI 参数始终覆盖预设默认值。

## 构建与验证（M1–M9）

需要 Rust 稳定版工具链（Windows 下使用 `x86_64-pc-windows-gnu` + MinGW64 `gcc`）：

```powershell
$env:RUSTFLAGS = "-D warnings"
cargo build --release
cargo test --release
```

**M1–M9** 门禁验证结果（`v0.2.0` 基础上的 Milestone 9 Wave 1 & Wave 2）：
- **编译与汇编审计**：**0 warnings**、**0 外部依赖**、`src/simd.rs` 之外 **0 `unsafe`**；`llvm-objdump` 验证 **`ZMM=0 / EVEX=0 / vpgather=0 / aadd=0 / YMM spills=0`**，共 **`143/143`** 条 VEX `vpdpwssd`（含全部 13 个 Stage C `global_asm!` 符号）。
- **单元测试**：**126/126 通过**（`cargo test --release`，覆盖全部 25 种尺寸与 `DCT-2/DST-7/DCT-8` 的三层 `Scalar == 纯 AVX2 == AVX2+VNNI` `global_asm!` 变换一致性校验、WQM & RDOQ-WQM、EMVR 表 94 MVP/CABAC 与 ISC EVS/UBVS 状态机/CABAC/搜索/Stage-3 重放校验）。
- **端到端严格一致性（`tests/run_e2e.py --milestone all`）**：**104/104 PASS**（覆盖 M1–M9 全里程碑，含 7 个 M9 Wave 1 与 6 个 M9 Wave 2 用例；**0 errors、0 warnings、`recon.yuv == dec.yuv` 0 字节差异**）+ **24/24** 0B SIMD/MT 确定性校验 + **2/2** `1×1` RA-B GOP-4/GOP-8 FPP 黑盒检查（单测+全量 E2E 总耗时 **`6m9s`**；Stage C 时期 M1–M8 全量 E2E 耗时从 Stage B `25m47s` 降至 `5m19s`，**`4.85×`** 提速）。

## 性能基准

### v0.2（Stage A–C + P0–P2）实测基准 — Intel Core Ultra 7 255HX (Arrow Lake-HX)

全部 P2 vs Stage C 受控对比均满足 **`bs_eq=True`（逐字节 0 差异）**：

| 测试场景 | Stage C 结果 | 加速比 / 对比变化 | 备注 |
|---|---:|---:|---|
| `720p_zl_uf_1T` (`1280×720`, 30f, 1T) | **`0.350s` / `85.66 fps`** | 相对 P2 **`+75.6%`**；相对 `v0.1` **`+89.5%` FPS / `+4.13 dB` / `-16.5%` B** | 单遍 DBF + Stage C ASM |
| `320_rab_medium_1T` (`320×192`, 9f, 1T) | **`3.86s` (`2.33 fps`)** | 相对 `v0.1` (`36.08s`) **`9.3×`**；相对 P2 (`5.17s`) **`1.338×`** | `--simd 1 vs 0` = **`2.571×`**（0B） |
| `320_rab_slow_1T` (`320×192`, 9f, 1T) | **`5.00s` (`1.80 fps`)** | 相对 P1 前 `>180s` 超时 **`>36×`**；相对 P2 (`7.08s`) **`1.417×`** | 两阶段 RDOQ + Stage C ASM |
| `320_rab_slow_10b_1T` (10-bit, 1T) | **`7.73s`** | 相对 P2 (`12.11s`) **`1.565× / +56.5%`** | 10-bit 全工具栈 |
| `320_rab_fast_1T` (`320×192`, 9f, 1T) | **`1.40s` (`6.43 fps`)** | 相对 P2 (`2.10s`) **`1.502× / +50.2%`** | 重平衡 `fast` 预设 |
| `416_gop8_med_2x2_8T` (`416×240`, 17f, 8T) | **`2.19s` (`7.77 fps`)** | 相对 P2 (`3.33s`) **`1.521×`**；**ST == MT 0B** | FPP+Patch 扩展：`1×1` 4T `2.00×`，`2×2` 8T `4.26×` |
| `720p_fast_8T` (`1280×720`, 9f RA-B, 8T) | **`2.26s` / `3.98 fps`** | 相对 P2 (`2.94s`) **`1.299×`** | 持久线程池 + FPP |
| `720p_medium_8T` (`1280×720`, 9f RA-B, 8T) | **`6.51s` / `1.38 fps`** | 相对 P2 (`9.47s`) **`1.455×`** | 持久线程池 + FPP |

**单线程单调质量阶梯**（`320×192` 9f RA-B，P2 重平衡）：`ultrafast 32.93 dB` → `superfast 36.86 dB` → `veryfast 38.68 dB` → `fast 38.76 dB` → `medium 39.23 dB` → `slow 39.27 dB` → `veryslow 39.37 dB`。

**Stage C 热点分布**：变换模块占比从 `~30–33%` 降至 **`<5%`**（`transpose_8x8_i32` / unpack / permute 退出 Top 20）；下一阶段主要热点为纯熵编码（`srcc` `10.7%` + `maec` `11.5%` = `~22%`）。

### M6 / M7 / M8 代表性压缩与屏幕内容基准

- **M8 Wave 3（`ISC / SP`）**（`256×128` 8-bit 4 帧 `scc` AI，`--preset fast` QP=26）：基线 `30,618 B`（`43.562 dB`）→ 仅 `IBC` `3,719 B`（**-87.85%**）→ 仅 `ISC` `3,023 B`（**-90.13%**，`inf dB`）→ **`IBC + ISC` `2,296 B`**（**相对基线 -92.50%，相对仅 IBC -38.26%，`Y-PSNR=inf`**）。
- **Route A（M7）全套压缩增益**（`320×192` 8-bit 9 帧 `moving`，`--preset medium` RA-B GOP-4，对比 M6 基线）：**QP=27** `-5.30% 码率 / +0.429 dB`（`17,090 B → 16,184 B`）；**QP=32** `-3.35% 码率 / +0.739 dB`（`11,863 B → 11,466 B`）。
- **v0.1（M6）实时基线参考（20 核 x86_64 AVX2，QP=28）**：720p `ultrafast` `122.8 fps` / `zl-ultrafast` `121.8 fps` / CBR2000+PIR `106.9 fps`；1080p `zl-ultrafast` `61.6 fps`（**1080p60+**）/ CBR2000+PIR `54.7 fps`。

## AI 协作开发团队（Swarm）

本项目由 **Antigravity**（Google Deepmind）作为总控协调，调度多智能体 Swarm 协作完成设计、洁净室实现与全量验证：

| 角色 | 职责分工 | 使用模型 |
|---|---|---|
| `coordinator` | 总体架构统筹、T/AI 109.2—2021 规范拆解、任务调度与终验把关 | Antigravity (`Gemini Neon (XHigh)`) |
| `architect` | 核心类型、HLS 头语法、预设体系、CLI 接口与双语发布文档 | Gemini Helium (High) *(原 Hydrogen)* |
| `entropy` | 双窗口 MAEC 算术编码、紧凑 `MaecCtx`、RDO 撤销栈、SRCC 与规范 CABAC 语法 | Gemini Neon (High) |
| `intra-tq` | EIPM 帧内预测、整数变换、量化、AVX2/VNNI SIMD、Stage C `global_asm!` 与 `ISC` 内核 | Gemini Neon (High) *(原 Hydrogen)* |
| `inter-loop` | 帧间 ME/MC、MVP/HMVP/UMVE/EMVR、IBC、DBF/ESAO/CCSAO/ALF、持久线程池、RA-B FPP 与主流程 | Gemini Neon (XHigh) |
| `verifier` | 严格一致性端到端测试、SIMD/MT/FPP 确定性校验、objdump 审计与性能基准测试 | Gemini Helium (Medium) |
| `monitor` | Swarm 进度巡检与卡死监控 | Gemini Helium (Low) |
| `git-publisher` | 洁净室 Git 卫生检查、版本标签与仓库发布 | Gemini Helium (Low) |
