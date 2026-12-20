# AVS3 Specification Index (`T/AI 109.2—2021`)

- **Normative Source PDF**: `AVS3-P2-TAI109.2-2021.pdf` (437 pages, `C:\Users\admin\.gemini\antigravity\brain\a7b5a988-e81e-4c20-9745-4f86f05292d5\.user_uploaded\media_1796278667723_5e36a06b.pdf`)
- **Last Updated**: 2026-12-16 (Post Route A / M7 — RDOQ, SMVD, ESAO, ALF/EALF, AWP, Affine)
- **Status Legend**:
  - `[VERIFIED]` — Read from PDF, implemented in encoder, and validated byte-exact (`0 errors, 0 warnings, recon == dec`) via black-box conformance oracle.
  - `[PARTIAL]` — Core subset read & verified; optional/advanced sub-clauses remain unread (details in `TODO.md`).
  - `[UNREAD]` — Not yet read in detail; MUST read PDF before implementation.

---

## Chapters 1–6: Scope, Conventions & Bitstream Structure

| Clause | Title | PDF Page | Status | Encoder Module(s) |
|---|---|---:|---|---|
| 1–4 | 范围、规范性引用、术语和定义、缩略语 | p.9–18 | `[VERIFIED]` | `src/types.rs` |
| 5.1–5.7 | 算术/逻辑/位运算符、数学函数（含 Eq. 12 `Rounding(x, s)`） | p.19–22 | `[VERIFIED]` | `src/types.rs` |
| 5.8–5.9 | 结构关系符、语法/解析/解码描述方法 | p.22–26 | `[VERIFIED]` | All |
| 6.1–6.4 | 视频序列、图像、片（Patch）、LCU/编码树/CU 结构 | p.27–31 | `[VERIFIED]` | `src/hls.rs`, `src/encoder.rs` |

---

## Chapter 7: Bitstream Syntax & Semantics

| Clause | Title | PDF Page | Status | Encoder Module(s) |
|---|---|---:|---|---|
| 7.1.1 | 起始码 (`0xB0`, `0xB1`, `0xB2`, `0xB3`, `0xB5`, `0xB6`, `0x00..0x8E`, `0x8F`) | p.31 | `[VERIFIED]` | `src/bitstream.rs`, `src/hls.rs` |
| 7.1.2 / 7.2.2 | 视频序列语法与语义（Table 14 SQH、Table 15 RPL、Table 20 `0xB2`） | p.32 / p.101 | `[VERIFIED]` | `src/hls.rs` (core + HP + IBC/AMVR/UMVE/SMVD/ESAO/ALF/EALF/AWP/Affine verified) |
| 7.1.3 / 7.2.3 | 图像头语法与语义（Tables 29–30 I/Inter PicHdr、`bbv_delay` p.125、ESAO/ALF/AWP/Affine） | p.47 / p.125 | `[VERIFIED]` | `src/hls.rs`, `src/rc.rs` (CCSAO pic-hdr optional `[UNREAD]`) |
| 7.1.4 / 7.2.4 | 片头与 LCU 头语法与语义（Table 33 PatchHdr、ESAO/ALF LCU flags） | p.58 / p.134 | `[VERIFIED]` | `src/hls.rs`, `src/cabac_syntax.rs` |
| 7.1.5 / 7.2.5 | 编码树定义（Table 34 QT/BT/EQT、边界隐式划分、`CHROMA_NOT_SPLIT`） | p.60 / p.137 | `[VERIFIED]` | `src/cabac_syntax.rs`, `src/encoder.rs` |
| 7.1.6 / 7.2.6 | 编码单元定义（Table 35 Intra/Inter/Skip/Direct/IBC/AMVR/UMVE/SMVD/AWP/Affine/SBT/CUDQP） | p.65 / p.138 | `[VERIFIED]` | `src/cabac_syntax.rs` (EMVR, ISC/SP optional `[UNREAD]`) |
| 7.1.7 / 7.2.7 | 变换块定义（Table 36 SRCC 系数编码） | p.77 / p.148 | `[VERIFIED]` | `src/srcc.rs` |
| 7.1.8 / 7.2.8 | 自适应修正滤波参数定义（ALF / EALF） | p.83 / p.149 | `[VERIFIED]` | `src/hls.rs`, `src/loop_filter.rs` |
| 7.1.9 / 7.2.9 | 增强样值偏移补偿参数定义（ESAO） | p.85 / p.150 | `[VERIFIED]` | `src/hls.rs`, `src/loop_filter.rs` |
| 7.1.10 / 7.2.10 | 跨分量样值偏移补偿参数定义（CCSAO） | p.86 / p.151 | `[VERIFIED]` | `src/hls.rs`, `src/loop_filter.rs` |
| 7.1.11 / 7.2.11 | 串复制帧内预测定义（ISC / SP 普通串 OS `[VERIFIED]`；EVS/UBVS `[UNREAD]`） | p.87 / p.153 | `[PARTIAL]` | `src/isc.rs`, `src/cabac_syntax.rs` |

---

## Chapter 8: Parsing Process (Entropy Coding)

| Clause | Title | PDF Page | Status | Encoder Module(s) |
|---|---|---:|---|---|
| 8.1–8.2 | `k` 阶指数哥伦布码（含 Table 58 `k=2`）、`ue(v)` / `se(v)` | p.155–157 | `[VERIFIED]` | `src/bitstream.rs`, `src/cabac_syntax.rs` |
| 8.3.1–8.3.2 | `ae(v)` 概述与 440 个上下文初始化（Table 60） | p.158–159 | `[VERIFIED]` | `src/maec.rs` |
| 8.3.3 | 二元符号串解析与上下文模型推导（含 8.3.3.2.10–12/16–17/24–25、SMVD/ESAO/ALF/AWP/Affine） | p.159–174 | `[VERIFIED]` | `src/cabac_syntax.rs`, `src/srcc.rs` |
| 8.3.4 | 反二值化方法（Tables 62, 63, 72, 75–77, 80 等） | p.175–193 | `[VERIFIED]` | `src/cabac_syntax.rs` |

---

## Chapter 9: Decoding Process

| Clause | Title | PDF Page | Status | Encoder Module(s) |
|---|---|---:|---|---|
| 9.1–9.2 | 序列解码、图像头/RPL/DPB 更新与输出 | p.194–198 | `[VERIFIED]` | `src/dpb.rs`, `src/encoder.rs` (9.2.7 加权量化矩阵 `[UNREAD]`) |
| 9.3–9.4 | 片解码、LCU 解码（含 LCU 行起始重置 HMVP & Intra-HMVP） | p.199–200 | `[VERIFIED]` | `src/encoder.rs`, `src/mvp.rs`, `src/ibc.rs` |
| 9.5.1–9.5.5 | CU 解码、QP 推导（Table 86 色度 QP、CUDQP）、CU 类型、邻块、TB 划分（SBT） | p.200–211 | `[VERIFIED]` | `src/tables.rs`, `src/encoder.rs`, `src/cabac_syntax.rs` |
| 9.5.6 | 帧内预测模式（EIPM 66 模式、MPM、Table 92 色度模式、9.5.6.4/7 IBC HBVP/CBVP/VPDU） | p.212–227 | `[VERIFIED]` | `src/intra_pred.rs`, `src/ibc.rs` |
| 9.5.7 | 运动信息（Spatial MVP、AMVR、SMVD、TMVP、SbTMVP、HMVP、UMVE、AWP 9.5.7.8.9、Affine 9.5.7.4/6/7/8.7） | p.228–271 | `[VERIFIED]` | `src/mvp.rs` (EMVR/ETMVP/MVAP optional `[UNREAD]`) |
| 9.6 | 变换块解码：9.6.2 反量化（Table 100、>=32 清零）、9.6.3 反变换（DCT-II/DST-VII/DCT-VIII） | p.272–279 | `[VERIFIED]` | `src/quant.rs`, `src/transform.rs`, `src/simd.rs` |
| 9.7.1 | 普通帧内预测（EIPM、MIPF Tables 101–102、Enhanced TSCPM 9.7.1.5.2 f） | p.280–315 | `[VERIFIED]` | `src/intra_pred.rs`, `src/simd.rs` |
| 9.7.2 | 块复制帧内预测（IBC 亮度/色度 `{32, 32}` Table 109） | p.316–317 | `[VERIFIED]` | `src/ibc.rs` |
| 9.7.3 | 串复制帧内预测（ISC / SP 普通串 OS 9.7.3.2 `[VERIFIED]`；EVS/UBVS 9.7.3.3 `[UNREAD]`） | p.318–321 | `[PARTIAL]` | `src/isc.rs`, `src/encoder.rs` |
| 9.8 | 帧间预测（8-tap/16-pel 亮度、4-tap/32-pel 色度、SbTMVP、AWP、Affine、BIO、DMVR、OBMC、BGC） | p.322–366 | `[VERIFIED]` | `src/inter_mc.rs`, `src/simd.rs`, `src/encoder.rs` |
| 9.9 | 预测补偿与重建（`Clip1`） | p.367–368 | `[VERIFIED]` | `src/quant.rs`, `src/simd.rs` |
| 9.10 | 去块效应滤波（Table 120、Figure 41、标准与增强 `dbf_type=1`） | p.368–374 | `[VERIFIED]` | `src/deblock.rs`, `src/simd.rs` |
| 9.11 | 样值偏移补偿（9.11.2 ESAO `[VERIFIED]`；9.11.3 CCSAO `[VERIFIED]`；9.11.1 SAO `[UNREAD]`） | p.374–384 | `[VERIFIED]` | `src/loop_filter.rs` (ESAO + CCSAO) |
| 9.12 | 自适应修正滤波（9.12.1–9.12.5 ALF / EALF） | p.385–391 | `[VERIFIED]` | `src/loop_filter.rs` |

---

## Normative & Informative Appendices

| Appendix | Title | PDF Page | Status | Encoder Module(s) |
|---|---|---:|---|---|
| 附录 A | 伪起始码方法（`'10'` 防竞争填充，SQH 不填充） | p.392 | `[VERIFIED]` | `src/bitstream.rs` |
| 附录 B | 档次（`0x30`/`0x32` B.2 必选约束）和级别（Tables B.2–B.23、Table B.3 LCU 上限） | p.393–409 | `[VERIFIED]` | `src/tables.rs`, `src/hls.rs`, `src/encoder.rs` |
| 附录 C | 位流参考缓冲区管理（BBV 方法一 Eq. C.2 精确 90 kHz `bbv_delay` 与方法二 `0xFFFFFFFF`） | p.410–414 | `[VERIFIED]` | `src/rc.rs`, `src/hls.rs`, `src/encoder.rs` |
| 附录 D | 加权量化矩阵（4×4 / 8×8 默认矩阵） | p.415 | `[UNREAD]` | *(Not enabled)* |
| 附录 E | 扫描表（4×4..64×64） | p.416–418 | `[VERIFIED]` | `src/srcc.rs` |
| 附录 F | 高级熵编码器解码器参考描述方法（双窗口 MAEC） | p.419–421 | `[VERIFIED]` | `src/maec.rs` |
| 附录 G | 反变换矩阵（DCT-II 4..64、DCT-VIII 4..16、DST-VII 4..32） | p.422–435 | `[VERIFIED]` | `src/transform.rs` |
| 附录 H | 系数编码使用的数组（`prefix_ctx`, `min_in_group`, `group_index`） | p.436–437 | `[VERIFIED]` | `src/srcc.rs` |
