# AVS3 Cross-Dependencies Matrix (`T/AI 109.2—2021`)

Tracks every normative coupling between HLS flags, CABAC syntax/contexts, prediction/transform/loop-filter stages, and Appendix B/C limits. Consult this BEFORE modifying any flag or adding a new Route A tool.

---

## 1. HLS Flag ↔ Syntax / Semantics Dependencies

| SQH / PicHdr Flag | Dependent Syntax / Semantics | Clause / Ref |
|---|---|---|
| `profile_id == 0x30 \| 0x32` | Implicitly enables `EIPM`, `MIPF`, `SbTMVP`, `SRCC`, `MAEC`; `encoding_precision` present only for `0x22`/`0x32` | Table 14 (p.32–46), B.2 |
| `umve_enable_flag == 1` (HP) | **Mandates** `umve_enhancement_enable_flag = 1` in SQH → emits `picture_umve_step_set_index` in Inter PicHdr → switches `umve_step_index` between TU (`0`) and Table 72 (`1`) | Table 14 (p.36), Table 30, Table 72 |
| `ibc_enable_flag == 1` | Emits `num_of_intra_hmvp_cand` in SQH & `picture_ibc_enable_flag` in PicHdr; enables `ibc_cu_flag`, `cbvp_index`, `abvr_index`, `bvd` in Table 35 | Table 14, Table 29/30, Table 35 |
| `picture_ts_enable_flag == 1` | Emits `enhanced_ts_flag` in Table 35 (Transform Skip) — **independent of `ist_enable_flag` / `sbt_enable_flag`** | Table 29/30, Table 35 |
| `temporal_id_enable_flag == 1` | Forces `bbv_delay = 0xFFFFFFFF` on all pictures | Sec 7.2.3.1 (p.125) |
| `low_delay == 1` | Forces `output_reorder_delay = 0`, `picture_output_delay = 0`, `rpl1_same_as_rpl0_flag = 1`, Appendix C.3.2.3 removal rules | Table 14, C.3.2.3 |
| `cu_delta_qp_flag == 1` | Requires `fixed_picture_qp_flag = 0` & `fixed_patch_qp_flag = 0`; emits `cu_qp_delta_abs`/`sign` once per `cu_qp_group_area` with non-zero CBF | Table 29/30/33/35, Sec 9.5.2 |
| `sao_enable_flag` vs `esao_enable_flag` | Mutually exclusive in High Profile (`esao == 1` requires `sao == 0`) | Table 14 |
| `ealf_enable_flag == 1` | Requires `alf_enable_flag == 1` | Table 14 *(Route A: verify exact syntax in 7.1.8)* |

---

## 2. Coding Tool ↔ CABAC / Context / State Dependencies

| Interaction | Exact Normative Behavior | Impact if Violated |
|---|---|---|
| **IBC ↔ `intra_cu_flag` ctx** | `CTX_INTRA_CU_FLAG` neighbor count checks **`PredMode::Intra` ONLY** (NOT `PredMode::Ibc`) | Immediate P/B CABAC desync (Sec 8.3.3.2.10) |
| **IBC ↔ `SRCC` `is_intra`** | `SRCC` `is_intra` is `true` ONLY for `PredMode::Intra` (`false` for `PredMode::Ibc`); in `TreeComp::Chroma`, `PriorCuMode == 1` only | Immediate coeff CABAC desync (Sec 7.2.6 p.140, 8.3.3.2.24–25) |
| **IBC ↔ CBF / IST / SBT** | IBC takes the **Inter CBF branch** (`ctp_zero_flag`), forces `ist_tu_flag = 0` and gates SBT with `!ibc_cu_flag` | Illegal syntax / decoder assert (Table 35 p.74) |
| **IBC ↔ `HbvpEmptyFlag`** | Snapshot `hbvp_not_empty` **before** `cabac_encode_cu`; `cbvp_index` coded even when `CntIntraHmvp == 1` (`bvp == ZERO`) | CABAC desync on 2nd IBC CU in LCU row (Sec 9.5.6.4.2) |
| **IBC ↔ `HMVP` vs `Intra-HMVP`** | `HMVP` updates ONLY on `is_inter_mode && sbtmvp_flag == 0`; `Intra-HMVP` updates ONLY on `PredMode::Ibc`; **both reset at every LCU row start per patch** | Wrong MVP/CBVP after first LCU row (Sec 9.4 Step 1) |
| **IBC ↔ DBF** | `is_bs_zero_by_cu` treats `PredMode::Ibc` as Intra (`is_intra_like == true`) | 1–2 LSB recon vs dec mismatch on IBC boundaries (Sec 9.10.4 b) |
| **IBC ↔ `TreeComp::Chroma`** | When bottom-right luma SCU is `PredMode::Ibc`, chroma CU derives `PriorCuMode = 2` and `dm_luma = INTRA_DC` | Chroma intra mode mismatch |
| **AMVR ↔ `mvd` & `mvp`** | `amvr_index` coded **before** `inter_dir`/`ref_idx`/`mvd`; `mvp` rounded via symmetric `Rounding(x, amvr)` (Eq. 12); `mvd` shifted right by `amvr` | MV mismatch on negative/odd MVPs |
| **UMVE + Direct + zero CBF** | Direct+UMVE with all-zero CBF MUST be promoted to `Skip+UMVE` before writing (or `ctp_zero_flag` rules obeyed) | Illegal Direct zero-residual syntax |
| **Multi-Patch MT ↔ DBF / RC / Cutree** | Each patch uses disjoint `cu_id` space `(patch_id << 20)`, patch-local `rc_lcu_qp_off`, and patch-independent `cutree_qp_map`; `cross_patch_lf` controls boundary DBF | Breaks 0-byte `--threads 1 vs N` determinism |
| **Exact `bbv_delay` ↔ `--repeat-headers` / MD5** | `d*_n` spans from 1st bit after pic `n` start code to 1st bit after pic `n+1` start code, including pic `n`'s `0xB2` MD5 + pic `n+1`'s `0xB0` SQH + 4-byte start code | Violates Appendix C Eq. (C.2) $R(n) \le R_{\max}$ |

---

## 3. Verified Route A Cross-Dependencies (Landed in Milestone 7)

- **`SMVD` ↔ `AMVR` / `Affine` / `InterDir::Bi`**: `smvd_flag` coded after `inter_pred_ref_mode_index` iff `SmvdEnableFlag && SmvdApplyFlag && !AffineFlag && InterPredRefMode == 2 && !ExtendMvrFlag`; omits `ref_idx_l0` and entire L1 ref/MVD block (`mvd_l1 = Clip3(-32768, 32767, -mvd_l0)`). `SmvdApplyFlag` MUST read `ph.rpl[0/1].ref_poi[0]` (not recycled `rec_pic.ref_poi`).
- **`ESAO` ↔ `DBF` ↔ `ALF`/`EALF` ↔ Two-Stage Packaging**: Normative pipeline order is **`DBF` (9.10) → `ESAO` (9.11.2) → `ALF`/`EALF` (9.12) → `0xB2` MD5 → DPB border padding + `sync_y_u8`**. PicHdr holds solved ESAO/ALF params while LCU headers hold `esao_lcu_enable_flag` (`CTX 398`) & `alf_lcu_enable_flag` (`CTX 9`) right before `coding_unit_tree`, requiring Stage 1 LCU plan recording → Stage 2 filter solve → Stage 3 PicHdr + LCU replay.
- **`AWP` ↔ `UMVE` / `HMVP` / P-Pic Weights**: `AllowAwp = AwpEnableFlag && w in 8..=64 && h in 8..=64`; when `UmveEnableFlag == 0`, `awp_flag` is omitted and inferred from `advanced_pred_flag`. P-pic AWP uses `shift = 3` AND `refine = 1` offset row (`sub_base = 3, sub_diag = 1`) matching Table 99. Skips HMVP update; writes per-4×4 `Awp0`/`Awp1` via Table 99.
- **`Affine` ↔ `AffineUmveEnableFlag` / `SMVD` / `HMVP` / Bandwidth**: High Profile Table 14 mandates `AffineUmveEnableFlag = AffineEnableFlag` (so Skip/Direct Affine always codes `affine_umve_flag` ctx `48`). Inter Affine disables `smvd_flag`, enforces mandatory `MemoryAccess <= (w + 7 + w/4) * (h + 7 + h/4)` guard, skips HMVP update, and stores `Rounding(mvE, 2)` + `affine_flag` + `cu_pos_size` per 4×4 SCU.
- **`RDOQ` ↔ `SRCC` / `Quant`**: Non-normative — couples read-only `MaecEncoder::est_bin_pair_cost_q8` & `srcc.rs` contexts with Table 100 dequant distortion, keeping `srcc_is_intra = (pred_mode == PredMode::Intra)` (`false` for IBC/Inter) and 0B SIMD/MT determinism.

---

## 4. Milestone 9 Wave 1 Cross-Dependencies (`Weight Quant` & `EMVR`)

- **`Weight Quant` ↔ `SQH` / `PicHdr` / `Quant` / `RDOQ` / `SIMD`**:
  - `sqh.weight_quant_enable_flag == 1` emits `load_seq_weight_quant_data_flag` (+ optional `weight_quant_matrix()` in SQH) and `picture_weight_quant_enable_flag` (+ optional `data_index`/`model`/`delta`/`weight_quant_matrix()`) in EVERY I/P/B PicHdr right after `chroma_quant_param_disable_flag` and before `EsaoEnableFlag`.
  - Dequantization (`Sec 9.6.2`) applies `((q * wqm[i][j]) >> 2)` BEFORE `* DequantTable(QPX) >> 4`; applies to ALL non-PCM luma & chroma TUs (`4×4` uses `4×4`, any `w >= 8 || h >= 8` uses upsampled `8×8` with `shift = max(log2(w), log2(h)) - 3`; `>= 32` zeroed). Both dead-zone `quant_block` and `quant_block_rdoq` must account for `wqm[i][j]`, and `--simd 1 vs 0` must remain 0B exact.
- **`EMVR` ↔ `AMVR` / `HMVP` / `SMVD` / `Affine` / `BGC` / `Multi-Patch`**:
  - SQH `emvr_enable_flag` is ONLY syntactically present when `num_of_hmvp_cand != 0 && amvr_enable_flag != 0` (Table 14 p.35).
  - In Table 35, `extend_mvr_flag` (`CTX_EXTEND_MVR = 115`) is emitted iff `AmvrEnableFlag && EmvrEnableFlag && !AffineFlag`, immediately BEFORE `amvr_index`.
  - When `ExtendMvrFlag == 1`: (a) `smvd_flag` is omitted/forced 0; (b) `amvr_index` (`0..=4`, same TU `cMax=4` & `CTX_AMVR_IDX 118..121`) simultaneously selects HMVP entry `CntHmvp - amvr_index` (fallback `CntHmvp` newest if `amvr_index >= CntHmvp`, or zero MV if `CntHmvp == 0`) AND sets MVD/MVP shift `amvr_index`; (c) HMVP FIFO resets per LCU row per patch, so EMVR MVP derivation is strictly patch-local and 0B ST == MT deterministic; (d) decoded EMVR CUs update HMVP normally (`!sbtmvp && !awp && !affine`) and work orthogonally with `BGC` on Bi-Inter `w*h >= 256`.

---

## 5. Milestone 9 Wave 2 Cross-Dependencies (`ISC EVS/UBVS`)

- **`ISC EVS/UBVS` ↔ `PicHdr` / `Table 35` / `ISC OS` / `IBC` / `DBF` / `Multi-Patch`**:
  - When BOTH `picture_isc_os_enable_flag == 1` and `picture_isc_evs_ubvs_enable_flag == 1`, Table 35 emits `isc_subtype_flag` (`CTX 418`) on EVERY `IscCuFlag == 1` CU (`0 = OS`, `1 = EVS/UBVS`).
  - `PrevPpInfoList` / `EvsDpb` / `LcuRowBuf` state is strictly **patch-local and reset at every LCU row start** (`Sec 9.4` + `9.5.6.5.3–4`), ensuring 0B `--threads 1 vs N` determinism and clean checkpoint/rollback during RDO tree search!
  - `IscSubtypeFlag == 1` CUs skip CBF/CUDQP/SBT/SRCC (`CuCtp = 0`), skip DBF (`PredMode::Isc`, Sec 9.10.2), map `TreeComp::Chroma` → `PriorCuMode = 2` (`INTRA_DC`), do NOT update `IntraHmvpTable`, and set `isc_cbvp_ok = false` (Sec 9.5.6.8.2).
  - Under two-stage loop filtering (`ESAO`/`CCSAO`/`ALF`), `CommittedCuLog` / `replay_tree_node_cabac_only` must replay `IscEvsCu` payloads + `PrevPpInfoList` updates deterministically with 0B parity.
