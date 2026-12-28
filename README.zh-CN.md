# AVS3 High Profile 洁净室视频编码器 (v0.2.2 — Rust + AVX2/VNNI + ASM)

[English](README.md) | [简体中文](README.zh-CN.md) | [开发进度与路线图](docs/ROADMAP.md)

> **声明 / 注意事项**：本仓库是一个**实验与测试用途（Experimental / Testing-Only）**的 AVS3 High Profile（`0x30` / `0x32`）洁净室编码器实现，仅用于技术研究、标准一致性测试与性能评估，**不建议直接用于生产环境**。基于 HPM-15.0 的外部一致性验证工具**未包含**在本仓库中。

本项目完全基于 **T/AI 109.2—2021** 规范从零编写，采用 **Rust 2021** 实现，**零外部 crate 依赖（仅使用 `std`）**。

- **内存安全隔离**：`src/main.rs` 强制启用 `#![forbid(unsafe_code)]`，`src/lib.rs` 强制启用 `#![deny(unsafe_code)]`。所有 `unsafe` 代码（SIMD 内联指令、`AlignedVec<T>` 与 Stage C `global_asm!` 变换内核）均严格隔离在 `src/simd.rs` 中（提供标量回退与 `--simd 0|1` 校验开关）。
- **开发进度与后续规划**：项目当前公开版本（`v0.2.2`）状态及 `5.4.2` 之后的待定优化路线见 [`docs/ROADMAP.md`](docs/ROADMAP.md)；详细规范索引与验证记录见 `docs/spec/`。

## 核心特性

- **档次与位深**：支持 AVS3 High 8-bit（`0x30`）与 High 10-bit（`0x32`），支持 Appendix B 自动 Level 选择（表 B.2–B.23）以及非 LCU / 非 16 对齐分辨率边界处理。
- **编码结构**：全帧内（AI）、低延迟 P（LD-P）及层次化随机访问 B（RA-B，GOP 4 / 8 / 16 B-Pyramid），具备完整的 DPB / RPL0 / RPL1 参考帧管理、确定性场景切换检测（`--scenecut`）与动态 Mini-GOP 收口（`--dynamic-gop`）。
- **双预设体系与屏幕内容调优**：
  - **通用预设（Universal）**：`--preset ultrafast|superfast|veryfast|fast|medium|slow|veryslow|placebo`（默认 `medium`）
  - **零延迟预设（Zerolatency）**：`--preset zl-ultrafast..zl-placebo` 或 `--tune zerolatency --preset <name>`
  - **屏幕内容编码（SCC）**：`--tune scc` 或 `--tune zl-scc`，自动启用 `IBC` + `ISC/SP` + `Intra-HMVP` + `AMVR` + `8-step UMVE`
- **v0.2 架构与性能优化亮点（Arrow Lake ≤256-bit SIMD + ASM + MT）**：
  - **三层运行时 `DspTable` 分发与对齐缓冲区**：初始化一次的 `OnceLock<CpuCaps>` + 单次 relaxed `AtomicPtr<DspTable>`，支持 `Scalar` / 纯 `AVX2` / `AVX2+VNNI` 三层自动调度（`--simd 0|1` 开关，`--verbose` 输出 `DSP:` ISA 探测）；64 字节对齐 `AlignedVec<T>`（`stride_y` 64 像素 / `stride_c` 32 像素对齐）；比特精确 SSE4.2 **CRC32C**（`0x82F63B78`）与 AVX2 `match_len_u16` 加速 `ISC/SP`。
  - **Tier 2 AVX2 + VEX-only VNNI 内核**（`143/143` VEX `vpdpwssd`，**`ZMM=0`**，**`EVEX=0`**，**`vpgather=0`**，**`aadd=0`**）：严格 CPUID 门控的 `AVX-VNNI` / `AVX-VNNI-INT16` / `AVX-VNNI-INT8` 内核（带纯 AVX2/SSE4.1/Scalar 回退），覆盖 `ESAO` / `CCSAO`（`vpshufb` 寄存器内查找表，零 gather）、`ALF`/`EALF`（精确 `i64` 统计累加）、`AWP`（`vpdpwuud` + `awp_blended_sad`）、`BGC`、`OBMC`、`BIO`、`DMVR`、仿射 1/16 亮度与 1/32 色度 MC（修复 `w >= 4` 分发以消除标量回退）、`intra_bilinear` 及 `pack_u16_to_u8`。
  - **Stage C 零转置、零溢出 `extern "sysv64"` `global_asm!` 变换引擎**（`src/simd.rs`，`mod stage_c_tr`）：**13 个手调汇编内核**（`DCT-II` `4×4`/`8×8` 与通用 2D `DCT-II`/`DST-VII`/`DCT-VIII` 水平/垂直通道，覆盖纯 AVX2 与 AVX2+VNNI，兼容 Windows COFF 与 ELF，`0` YMM 溢出，`vzeroupper; ret` 收尾），将变换耗时占比从 `~30–33%` 降至 **`<5%`**。
  - **持久线程池、并行环内滤波与无损 RA-B FPP（P2）**：零 `unsafe` 持久工作窃取 `Avs3ThreadPool`（替代 `std::thread::scope`，复用 `WorkerScratch`）；**0B 精确**两遍并行 DBF 与基于 `Arc` 的并行 `ESAO`/`CCSAO`/`ALF`；无损层次化 **RA-B 帧级并行（`FPP`）**（`GOP-4`：`{B1,B3}` 2 路；`GOP-8`：`{B2,B6}` 2 路 → `{B1,B3,B5,B7}` 4 路；`GOP-16`：`2 → 4 → 8` 路；**0% BD-Rate 损失，ST == MT 逐字节一致**）。
  - **熵编码、缓存与算法剪枝重构（P0–P2）**：紧凑 4B `MaecCtx(u32)`（`MaecRdoState` 缩减 **`-33.2%`** 至 `1,768 B`）与零分配嵌套 RDO 撤销栈（`rdo_checkpoint`/`rdo_restore`/`rdo_rollback`/`rdo_commit`）；`OnceLock` 对角扫描查找表（`srcc::get_scan_order_yx`，~544 KB）与 `MaecEncoder::fill_ctx_pair_costs_q8`；两阶段 `RdoqMode`（`Off`/`WinnerOnly`/`Top2`/`Full`）；每 LCU 2048 项代际重置 `LcuSubCuCache`；系统性 QT/BT/EQT 剪枝（`mtt_max_depth`、Alpha-Beta `cost_limit`、冗余 BT 禁分、Skip/`CBF==0` 早停）；以及 P0 零损冗余消除（`PrecomputedIntraLuma`、`SbtBaseCache`、`CommittedCuLog` 纯 CABAC Stage-3 LF 重放、`OnceLock<AwpWeightLut>` `2.89 MB`）。
- **v0.2.1 新增优化与编码特性（`5.1.1`–`5.1.3` + `5.2.1`）**：
  - **5.1.1 熵编码前沿优化（0B 精确，`1.15×–1.26×`）**：无分支 `update_ctx_val` + 融合 `maec_rdo_bin_step`、`#[cold] #[inline(never)]` 真实算术编码器、`push_undo_range` 批量撤销、32B `POPCNT5_CAP3` 查找表（消除 SRCC 与全部 12 处 RDOQ 的可移植 x86_64 SWAR `count_ones()`）、自底向上 OR-fold `find_scan_region_xy`、DC-only `(0,0)` 快路径、`const MODE` 直接 RDO SRCC 内核及批量 `encode_egk_ep`/`encode_tu_ep`。
  - **5.1.2 运动估计与亚像素内核（0B 精确，全量 E2E 较 `5.1.1` 提速 `1.19×`）**：新增 5 个 ≤256-bit `DspTable` 内核（`sad_x4_u8`/`u16`、融合 `bi_pred_sad_u8`/`u16`、非破坏性 `avg_pel_u16`）并补齐 `bi_pred_avg` `w >= 4` SSE4.1 路径；DPB 可复用惰性精确 8-tap 帧级 Hpel 缓存（`hpel_y[0..3]` + 8-bit `hpel_u8[0..3]`，`hpel_margin=56`，跳过 AI/叶 B 帧）；4 路批量 Coarse4/Diamond/Hpel ME；12 相位融合 `QPEL_MIDPOINT` Qpel ME；零拷贝 `mem::swap` 双向/SMVD 精修。
  - **5.1.3 帧内 RMD 裁剪与 Quant/RDOQ SIMD（`256_ai_slow` `1.46×`，`320_rab_slow` `1.15×`，104 用例 E2E 突破 4 分钟 / 较 M9 `1.39×`）**：256-bit 4 块 AVX2 Hadamard SATD + SSE4.1 4×4；单 YMM 4-wide `quant/dequant`；AVX2/SSE4.1 `rdoq_find_cand_sr_xy`（`i32::MIN` 安全）+ 整数快筛与 OR-fold `recompute_sr`；零状态修改只读 `IntraLumaModeCostCache`（0B 精确）；真实几何角度单调排序 62 模式 `EIPM_ANG_ORDER` 两阶段粗到精角度 RMD（`medium`/`slow`/`veryslow`，`ultrafast..fast` 与 `placebo` 保持 0B 精确）。
  - **5.2.1 场景切换（Scenecut）+ 动态 Mini-GOP + GOP-16 B-Pyramid**：层级 GOP-16 B-Pyramid（`max_dpb_size >= 11` 时 `sqh.output_reorder_delay = 8`，紧 DPB 自动回退 `<= 4`），解锁 **`2 → 4 → 8` 路无损 FPP**（纯 `1×1` 单 patch：`1T→4T` **`2.35×`**、`1T→8T` **`3.04×`** 0B 精确；运动序列较 GOP-4 码率 **`-9.58%`**）；零分配 `HalfResAnalyzer` + 确定性 `eval_scenecut` + Cutree 跨场景屏障 + RA-B/LD-P 动态 Mini-GOP 收尾与 Closed-GOP I 帧插入（多场景 A/B：RA-B GOP-16 **`-46.4%` 码率 / `+12.46 dB` / `1.72×`**；LD-P **`-47.2%` 码率 / `+10.54 dB` / `1.37×`**）。
- **v0.2.2 新增特性、画质、多核与 I/O 亮点（`5.2.2`–`5.4.1`）**：
  - **5.2.2 空间方差 AQ 与能量保持 Psy-RD / Psy-RDOQ**：帧级纯 `u64` 确定性 `16×16` `vaq_qp_map`（`--aq-mode 0..3`、`--aq-strength`，按 AVS3 8-QP/octave 标定）、`orig_ac_prefix` 二维积分图、能量保持 Psy-RD（`--psy-rd`）与 Psy-RDOQ（`--psy-rdoq`）、`--tune psnr|zl-psnr` 及 2 个 ≤256-bit `DspTable` 整数内核（`ac_energy_u16`/`ac_energy_4x4_map`）。
  - **5.2.3 2-Pass VBR / ABR 与自适应色度 QP**：确定性 DOI 顺序统计文件读写（`--pass 1|2`、`--stats`、`--qcomp`）、`TwoPassPlan::solve`（对数域二分 + 漏桶 VBV/BBV 裁剪与跨预设闭环收敛）、饱和度自适应每帧色度 QP（`--chroma-qp-offset`、`--chroma-qp-adapt`）及 Lagrange 一致化色度权重 `2^((QP_Y - QP_C)/4)`。
  - **5.2.4 环内滤波求解器质量提升**：`ALF`/`EALF` 精确连续区间 `O(K·M²)` DP 类合并（`solve_alf_luma_order_dp`）、3 遍坐标下降 + Exp-Golomb 精修、按时间层分桶防跨层淘汰 FPP 安全 `AlfHistory`（任意多 GOP 下数学严格 `1T == NT` 0B），以及统一 `ALF`/`ESAO`/`CCSAO` 色度 $\lambda_c$。
  - **5.3.1 无损单 Patch `Row-MT` 与 All-Intra `Frame-MT`**：零 `unsafe` 单 patch LCU 行波前并行（`--row-mt`，`AtomicUsize`+`Condvar` IBC 感知依赖跨度 + `CompactLcuExport`）与无损全帧内帧级并行波次（`--frame-threads`，最高 `eff_threads.min(8)` 帧；RA-B FPP 亦受 `--frame-threads` 门控）。
  - **5.3.2 并行 Lookahead 与纯安全异步 I/O**：复用 `Arc<Vec<u8>>` 半分辨率平面 + 行并行 2×2 下采样/粗 ME（`simd::sad_x4_u8`）+ `LookaheadQueue` `pic_pool` 零分配复用；纯安全（`#![forbid(unsafe_code)]`）`AsyncReader`（4 帧 `Avs3Pic` 回收预取）与 `AsyncWriter`（8 槽回收 `Vec<u8>` 码流/重建帧写出，`--async-io`，零延迟/`flush_per_frame` 下自动置 `0`）。
  - **5.3.3 SCU 热/冷 SoA 拆分**：将 `Avs3Pic` 原 17 个零散堆 `Vec`（`35 B/SCU`）重构为 16B 对齐 `ScuHot` + 温 `scu_cu_id`（`4 B/SCU`）+ 懒分配冷表 `scu_bv`/`scu_affine_pos`（常规视频 **`20 B/SCU`，`-42.9%`**）；`cabac_syntax.rs` 启用 `O(1)` 划分尺寸查询；单遍 `scu_hot.fill(...)` 提交；Row-MT/Patch-MT 每行 SCU 拷贝削减 **`88%`**。
  - **5.4.1 Pipe I/O（`-i -` / `-o -`）与原生 `YUV4MPEG2 (.y4m)` 解析**：管道安全 10B 前缀自动探测（`--y4m <0|1>`，兼容 1–2B 碎片读取），支持逐行 `Ip` `C420`/`420jpeg`/`420mpeg2`/`420paldv`（8-bit）与 `C420p10`（10-bit → 自动 `0x32` High 10）、自动识别宽/高/位深/表 48 小数帧率（`24000/1001..300/1`）、`-o -` 时所有日志/MD5/汇总严格走 `stderr` 保证 `stdout` 零污染，完整兼容 `--async-io 1|0` 与零延迟流式输出。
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

其他内部参数（`ultrafast..placebo`）：`tree_prune_level` = `4,3,3,3,2,2,1,0`；`cu_cache_enable` = `false,true..true,false`；`default_lookahead` = `0,0,8,12,16,24,32,40`；`default_scenecut` = `0,0,40,40,40,40,40,40`（`zl-*` / AI / PIR 强制为 `0`）；`amvr_max_modes` = `2,2,3,3,5,5,5,5`；`umve_max_steps` = `2,2,3,4,5,5,8,8`；`ibc_search_range` = `32,48,64,96,128..128`；`ibc_rdo_top_k` = `1,1,1,1,2,2,2,4`。

### 零延迟（`zl-*`）与屏幕内容（`--tune scc` / `--tune zl-scc`）

- **`zl-ultrafast` / `zl-superfast`**：保持**单遍 DBF-only**（关闭 `ESAO`/`CCSAO`/`ALF`/`EALF`，启用 `single_pass_commit`），确保极限实时吞吐。
- **`zl-veryfast+`**：解锁 P 帧合法的 M7/M8/M9 工具（如 `ESAO`、`CCSAO`、`ALF`/`EALF`、`RDOQ`、`IST`、`SBT`、`Affine`、`AWP` 以及 `zl-slow..zl-placebo` 默认开启的 `EMVR`；`OBMC` 在 `PresetParams` 中保留开启，默认 `low_delay`/AI 下由 CLI 自动关闭，除非显式传 `--obmc 1`），同时保持纯 B 帧工具（`SMVD`/`BGC`/`BIO`/`DMVR`）关闭（`weight_quant` 与 `isc_evs` 全预设默认关闭），并严格维持 0 帧重排延迟、`lookahead=0`、`gop_size=1`、`repeat_headers=true`、`flush_per_frame=true`、`max_dpb_size=2`（`zl-slow+` 为 `3`）。
- **`--tune scc` / `--tune zl-scc`**：启用 `IBC` + `ISC/SP`（`--intra-hmvp 12`）+ `AMVR` + `8-step UMVE`；`isc_rdo_level` 在 `ultrafast..medium` 为 `1`、`slow..placebo` 为 `2`；`fast`/`medium` SCC 默认关闭 `awp` 与 `dmvr`。
- **M9 / `v0.2.1` / `v0.2.2` 新增 CLI 参数与默认行为**：
  - `v0.2.2` 默认值（`ultrafast..placebo`）：`default_aq_mode` = `0,0,1,1,2,2,2,2`（`veryfast+` 开启 `cudqp`）；`default_psy_rd` = `0,0,0,0,0.8,1.0,1.0,1.0`；`default_psy_rdoq` = `0,0,0,0,0.5,0.8,1.0,1.0`；`default_chroma_qp_adapt` 在 `medium..placebo` 开启；`default_row_mt` 在 `superfast+` 开启；`default_frame_threads`/`default_async_io` 在 Universal 全档开启、`zl-*` 全档关闭；`--tune psnr|zl-psnr` 与 `scc|zl-scc` 重置 `aq=0, psy=0, cudqp=false, chroma_qp_adapt=false`。
  - 新增选项：`--tune psnr|zl-psnr`、`--aq-mode <0..3>`、`--aq-strength <0.0..3.0>`、`--psy-rd <0.0..5.0>`、`--psy-rdoq <0.0..10.0>`、`--pass <0|1|2>`、`--stats <path>`、`--qcomp <0.0..1.0>`、`--chroma-qp-offset <-16..16>`、`--chroma-qp-adapt <0|1>`、`--row-mt <0|1>`、`--frame-threads <0|1>`、`--async-io <0|1>`、`-i <path|->`、`-o <path|->`（`-r -` 拒绝；`-o -` 全日志走 `stderr`）、`--y4m <0|1>`，以及既有 `--gop <1|4|8|16>`、`--scenecut <0..100>`、`--dynamic-gop <0|1>`、`--emvr`、`--wq*`、`--isc-evs`；`--verbose` `Config:` 行新增 `aq`/`psy`/`pass`/`qcomp`/`cqp`/`row_mt`/`fthreads`/`aio`。

```powershell
# 原生 YUV4MPEG2 (.y4m) 输入（自动识别 W/H/位深/表 48 帧率，C420p10 自动选 0x32）
target\release\avs3enc.exe -i clip_10bit.y4m -o out_10bit.avs3 --preset medium --gop 8 --intra-period 32

# 零临时文件管道编码（-o - 时全部日志与 MD5 自动输出到 stderr）
ffmpeg -i input.mp4 -f yuv4mpegpipe - | target\release\avs3enc.exe -i - -o - --preset fast --gop 8 --crf 26 > out.avs3

# 2-Pass VBR/ABR 码控（跨预设收敛 + VBV/BBV 约束）
target\release\avs3enc.exe -i in_720p.yuv -o pass1.avs3 -w 1280 -h 720 --preset fast --gop 8 --crf 26 --pass 1 --stats enc.log
target\release\avs3enc.exe -i in_720p.yuv -o pass2.avs3 -w 1280 -h 720 --preset medium --gop 8 --bitrate 1500 --vbv-maxrate 2500 --vbv-bufsize 1000 --pass 2 --stats enc.log
```

## 构建与验证（`v0.2.2`，M1–M9 + `5.1.1`–`5.4.1`）

需要 Rust 稳定版工具链（Windows 下使用 `x86_64-pc-windows-gnu` + MinGW64 `gcc`）：

```powershell
$env:RUSTFLAGS = "-D warnings"
cargo build --release
cargo test --release
```

**`v0.2.2`** 门禁验证结果（M1–M9 + `5.1.1`–`5.4.1`）：
- **编译与汇编审计**：**0 warnings**、**0 外部依赖**、`src/simd.rs` 之外 **0 `unsafe`**（`src/main.rs` 保持 `#![forbid(unsafe_code)]`）；`llvm-objdump` 验证 **`ZMM=0 / EVEX(0x62)=0 / vpgather=0 / aadd=0 / YMM spills=0`**，共 **`143/143`** 条 VEX `vpdpwssd`。
- **单元测试**：**158/158 通过**（`157` lib + `1` bin，新增 `5.2.2` `ac_energy`/VAQ/Psy、`5.2.3` 2-Pass/色度自适应、`5.2.4` `AlfHistory` 分层无淘汰与 DP、`5.3.1` `Row-MT`/AI `Frame-MT`、`5.3.2` 并行 `HalfResAnalyzer` 与 `pack_pic_yuv_bytes`、`5.3.3` `ScuHot` 布局与懒冷表及 `5.4.1` Y4M/碎片管道/表 48 小数帧率单测）。
- **端到端严格一致性（`tests/run_e2e.py --milestone all`）**：**129/129 PASS**（**0 errors、0 warnings、`recon.yuv == dec.yuv` 0 字节差异**）+ **38/38** 0B `--simd 1 vs 0` / `ST == MT` / `aio=1 vs 0` 确定性校验 + **4/4** `5.4.1` Pipe & Y4M 校验（`stdout` 零污染、文件 vs 管道 0B 一致，全量 E2E 耗时 **`05:41`**）。

## 性能基准

### `v0.2.2` 画质、扩展性、内存与 I/O 实测基准（`5.2.2`–`5.4.1`）

| 阶段 | 核心实测结果（Arrow Lake-HX 受控 A/B） | 确定性 / 一致性 |
|---|---|---|
| **5.2.2 VAQ & Psy-RD/RDOQ** | 暗场平坦+高频纹理混合（`320×192` 17f RA-B GOP-8 `medium` QP=32）：**`-19.7%..-26.9%` 码率** 且暗/平坦半区 **`+1.45..+1.64 dB`**（`SSIM 0.9949 → 0.9961`）；`slow` AC 能量保留 **`0.9970 → 0.9990`** | `114/114` E2E，`28/28` 0B 确定性 |
| **5.2.3 2-Pass VBR & 自适应色度 QP** | E2E 目标码率收敛 **`+0.06% / -0.05% / -0.07%`**；跨预设 `vf CRF28→med` 全局 **`+1.259 dB`** / 难区 **`+1.388 dB`**（BBV PASS）；鲜艳 QP=24 `adapt=1`：**`+1.625 dB` U-PSNR**；灰度 QP=24：**`-2.6%` B** | `119/119` E2E，`30/30` 0B 确定性 |
| **5.2.4 ALF/EALF DP 与 `AlfHistory`** | 纯 4 点 BD-Rate（`320×192` 17f `slow` vs `ALF OFF`）：`EALF 15-tap` **`Y=-0.31%, U=-5.34%, V=-7.75%`**；低码率 QP=42：**`-0.66%` B / `+0.026 Y / +0.493 U / +0.581 V dB`** | `122/122` E2E，`32/32` 0B 确定性（分层 FPP 安全） |
| **5.3.1 `Row-MT` 与 AI `Frame-MT`** | 单 patch `1×1`：AI `640×384` `fast` `8T` **`7.548×`（`16.38 fps`，94.4% 效率）**；LD-P `720p` `fast` `LCU=64` `8T` **`4.368×`**（`LCU=128` `2.893×`）；RA-B GOP-8 `640×384` `fast` `8T` **`3.210×`** | **ST == 4T == 8T 0B**；`126/126` E2E，`35/35` 0B |
| **5.3.2 并行 Lookahead 与异步 I/O** | `1080p` 30f `ultrafast 8T` + `-r recon.yuv`：`aio=0` `50.32 fps` → `aio=1` **`75.45 fps`（`1.499×`）**；`720p` 25f `fast --crf 26 --cutree 1 --lookahead 16 --gop 8`（`1×1`）：`1T aio=0` → `8T aio=1` **`3.012×`** | **0B 精确**；`129/129` E2E，`38/38` 0B |
| **5.3.3 SCU 热/冷 SoA 拆分** | `1080p` 30f `ultrafast 8T` + recon：**`1.170×`（`29.80 → 34.86 fps`），Peak RSS `-44.7 MB (-8.4%)`**；`1080p` 17f `fast 8T`：Peak RSS **`-55.3 MB (-6.4%)`**；`1080p` 9f `medium 8T`：**`1.012×`, `-48.7 MB (-6.2%)`**；`720p` 17f `medium 1T`：**`1.027×`** | **5/5 场景 `bs_eq=True` & `recon_eq=True` (0B)** |
| **5.4.1 Pipe I/O 与原生 Y4M** | `opt541_8bit_y4m_auto_file`（`raw_eq=True`）、`opt541_10bit_y4m_auto_file`（`auto_0x32=True`）、`opt541_pipe_y4m_stdin_stdout`（`aio=1/0`、`--verbose --md5 1`、`clean=True, eq=True`）、`opt541_pipe_raw_yuv_zl_stdout`（`file_eq=True`） | **4/4 PASS（`E=0/W=0`, `0B` 一致）** |

### `v0.2.1` 性能优化与编码收益（`5.1.1`–`5.1.3` + `5.2.1`）

| 阶段 | 核心实测结果（Arrow Lake-HX 受控 A/B） | 确定性 / 一致性 |
|---|---|---|
| **5.1.1 熵编码前沿** | `320_rab_slow_10b_1T` **`1.260×`**、`m9_ks_10b_1T` **`1.259×`**、`320_rab_fast_1T` **`1.172×`**、`320_rab_slow_1T` **`1.169×`**、`320_rab_medium_1T` **`1.168×`**、`720p_medium_8T` **`1.161×`**、`416_gop8_med_2x2_8T` **`1.145×`** | 全部 **`bs_eq=True` / `recon_eq=True`**（0B）；M1–M9 E2E `6m9s → 5m38s` |
| **5.1.2 ME 与 Hpel 缓存** | `320_rab_slow_1T` **`1.116×`**、`m9_ks_10b_1T` **`1.104×`**、`320_rab_fast_1T` **`1.064×`**、`720p_zl_uf_1T` **`1.035×`**；`320_rab_medium_1T` `--simd 1 vs 0` **`2.013×`**、`416_gop8_med_2x2` `1T vs 8T` **`3.260×`** | 全部 **`bs_eq=True` / `recon_eq=True`**（0B）；E2E `05:05 → 04:16`（**`1.19×`**） |
| **5.1.3 帧内 RMD 与 Quant/RDOQ SIMD** | `256_ai_slow_1T` **`1.463×`**（`+0.004 dB`）、`256_ai_veryslow_1T` **`1.339×`**（`-0.006 dB`）、`320_rab_slow_1T` **`1.149×`**（`-0.13% B`）、`320_rab_slow_10b_1T` **`1.118×`**、`256_ai_placebo_1T` **`1.067×`**（0B） | `ultrafast..fast` 与 `placebo` **0B 精确**；104 用例 E2E **`03:57`**（较 M9 **`1.39×`**） |
| **5.2.1 场景切换 + 动态 Mini-GOP** | 多场景（`320×192` 32f，帧 `10`/`21` 切换，`medium` QP=28）：RA-B `gop=16` **`-46.39%` 码率 / `+12.464 dB` / `1.72×`**（`14456B → 7750B`）；LD-P **`-47.23%` 码率 / `+10.544 dB` / `1.37×`**（`17756B → 9370B`） | `109/109` E2E（`0/0, 0B`），`26/26` 0B 确定性 |
| **5.2.1 GOP-16 B-Pyramid 与 8 路 FPP** | `320×192` 33f `moving`（`fast` QP=28）：`GOP-16` 较 `GOP-4` 码率 **`-9.58%`**（`43943B → 39732B`）；纯 `1×1` FPP 扩展 `1T 3.688s → 4T 1.569s`（**`2.350×`**）`→ 8T 1.211s`（**`3.044×`**） | **ST == 4T == 8T 逐字节 0B 一致** |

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

## 许可证

本项目采用标准 **MIT License** 开源，完整原文见根目录 [`LICENSE`](LICENSE)。个人与组织均可依据 MIT License 条款自由使用、复制、修改、合并、发布、分发、再许可及用于商业用途。

## 项目立场与治理说明

> **非许可性声明**：以下内容仅代表维护者的项目立场与社区治理偏好，**不构成许可证附加条件，也不改变、限制或覆盖**根目录 [`LICENSE`](LICENSE) 中的标准 MIT License 授权效力。

- **维护者立场**：维护者反对 Anthropic 于 2026 年 12 月 18 日宣布的限制外部 LLM 预训练研究同时豁免其内部模型的政策，并希望避免使用 Anthropic 旗下的产品与工作流处理本项目。
- **贡献与 PR 署名规则**：详见 [`CONTRIBUTING.md`](CONTRIBUTING.md)。本项目不对贡献者的开发方式或 PR 代码来源作严格要求，但不接受带有 Anthropic 或 Claude 相关署名（如 `Co-Authored-By: Claude ...`、`@claude`、`noreply@anthropic.com`、`Generated with Claude Code` 等）的 Pull Request。
- **后续重新评估**：若相关政策后续调整并恢复对等开放，维护者将重新评估是否移除本声明。
