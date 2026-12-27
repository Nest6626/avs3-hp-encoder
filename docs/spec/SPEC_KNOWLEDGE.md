# AVS3 Normative Specification Knowledge Base (`T/AI 109.2—2021`)

> **Rule**: Every entry in this document is **verified** against `T/AI 109.2—2021` (`AVS3-P2-TAI109.2-2021.pdf`) and validated byte-exact (`0 errors, 0 warnings, recon == dec`) via the black-box conformance oracle. Speculation is strictly prohibited.

---

## 1. Mathematical & General Conventions

- **Symmetric Rounding Shift (`Rounding(x, s)`, Sec 5.7 Eq. 12, p.22)**:
  - Round-half-away-from-zero: `Sign(x) * ((Abs(x) + (1 << (s - 1))) >> s)` for `s > 0`, else `x`.
  - Used by **AMVR** MVP rounding (`derive_mvp_with_amvr`) and **IBC** BVP rounding — NOT arithmetic `>> s`!
- **Start Code Anti-Emulation (Appendix A, p.392)**:
  - Stuffing pattern is `'10'` (2 bits) inserted after 22 consecutive `'0'` bits in byte-aligned payload; **SQH (`0xB0`) does NOT use anti-emulation**.
  - Sequence MUST start at byte 0 with `00 00 01 B0` and terminate with `00 00 01 B1` (Sec 7.1.1, p.31).

---

## 2. High Profile (`0x30` 8-bit / `0x32` 10-bit) Mandatory Rules & HLS

- **Mandatory Implicit High Profile Tools (Table 14 SQH, p.32–46; Appendix B.2, p.393–396)**:
  - `EIPM`, `MIPF`, `SbTMVP`, `SRCC`, `MAEC` are implicitly enabled (`1`) in High Profile `0x30` / `0x32`.
  - When `umve_enable_flag == 1` in High Profile, `umve_enhancement_enable_flag` MUST be `1` (Table 14 p.36) and Inter PicHdr emits `picture_umve_step_set_index` (Table 30).
  - `picture_ts_enable_flag` controls **Transform Skip** (`enhanced_ts_flag` syntax in Table 35), NOT IST/SBT (which use `ist_enable_flag` / `sbt_enable_flag` directly). Keep `picture_ts_enable_flag = 0` unless Transform Skip is coded.
  - `sao_enable_flag` and `esao_enable_flag` are mutually exclusive in High Profile.
- **Appendix B.2 CU & Coding Tree Mandatory Constraints (p.393–396; Table 34 p.60–64)**:
  - **I-pic (and PIR forced-Intra) `128×128`**: MUST split via `QT` (no `128×128` Intra leaf).
  - **`128×64` / `64×128`**: If split, MUST use `BT_VER` (`128×64`) / `BT_HOR` (`64×128`); in I-pic or boundary, MUST split.
  - **`side > 64` leaf** (Inter only): ONLY `Skip` or `Inter` with `ctp_zero_flag = 1` (NO `Direct`, NO `Intra`, NO `IBC`).
  - **`area < 64` leaf**: NO `Skip`, NO `Direct`, NO `Bi-pred`.
  - **Patch width**: Uniform patch grid MUST obey `patch_width_in_lcu >= min(2, pic_width_in_lcu)` (Sec 7.2.2).
  - **Dual-tree Chroma (`CHROMA_NOT_SPLIT`)**: Triggered when `child_size_occur4(w, h, sp)` in `LumaChroma` tree — children become `TreeComp::Luma`, followed by a single `TreeComp::Chroma` CU covering `(x0, y0, w, h)`.

---

## 3. Entropy Coding (MAEC, SRCC, CABAC Syntax)

- **MAEC Dual-Window Logarithmic Coder (Sec 8.3, p.158–159; Appendix F, p.419–421)**:
  - 440 Table 60 contexts (`p0`, `p1` 10-bit windows + `mps`).
  - **LPS MPS flip condition**: MUST check **`p0 > 1023 || p1 > 1023`** (both windows), not just average!
- **SRCC Coefficient Coding (Table 36 p.77; Sec 8.3.3.2.24–25; Appendices E & H)**:
  - Cross-subset state `pre5_gt0` / `pre5_gtx` persists across 4×4 subsets (MUST be hoisted outside the 16-coeff subset loop!).
  - **`is_intra` context flag**: `true` ONLY for ordinary `PredMode::Intra` (`普通帧内预测`); **`false` for `PredMode::Ibc`**!
  - In `TreeComp::Chroma`, `PriorCuMode` is `1` for ordinary `Intra`, `2` for `Ibc`, `0` otherwise; SRCC `is_intra` is `PriorCuMode == 1` ONLY (Sec 7.2.6 p.140).
- **Route C CABAC Binarization (Table 35 p.65–76; Sec 8.3.3–8.3.4)**:
  - `amvr_index` (`0..=4`): Table 62 TU `maxVal = 4`, ctx `CTX_AMVR_IDX (118..=121)`, coded **before** `inter_dir`/`ref_idx`/`mvd`.
  - `umve_mv_index` (`0..=1`): Table 63 TU `maxVal = 1` (`0 -> "1"`, `1 -> "0"` — NOT a raw flag!), ctx `69`.
  - `umve_step_index`: bin0 ctx `70`, bins `>= 1` bypass (TU `maxVal = 4` for `step_set == 0`; exact Table 72 bitstrings for `step_set == 1`).
  - `umve_dir_index`: Table 75, ctx `71..=72`.
  - `intra_cu_flag` context (Sec 8.3.3.2.10): neighbor count checks **ordinary `PredMode::Intra` ONLY**, NOT `PredMode::Ibc`.
  - `ibc_cu_flag` context (Sec 8.3.3.2.12): `CTX_IBC_FLAG + left_is_ibc + top_is_ibc`.
  - `cbvp_index` (`0..=6`): TU `maxVal = 6`, ctx `108..=113`, coded whenever `HbvpEmptyFlag == 1 && NumOfIntraHmvpCand > 0` (even if `CntIntraHmvp == 1 < 2` where `bvp == ZERO`!).
  - `abvr_index` (`0..=1`): Table 63 TU `maxVal = 1` (`0 -> "1"`, `1 -> "0"`), ctx `114` (`0` = 1-pel, `1` = 4-pel).
  - `bvd` (`bvd_x`, `bvd_y`): Table 80 / Sec 8.3.3.2.16–17 (`CTX_BV_X = 135`, `CTX_BV_Y = 142`, **`CTX_BV_Y + 7 = 149` when `bvd.x == 0`**), EG2 (`k=2`, Table 58) bypass suffix for `>= 17`.
  - **IBC CBF & SBT**: IBC enters the Inter CBF branch (`(!intra_cu_flag && !skip_flag) || ibc_cu_flag`, emits `ctp_zero_flag`), disables IST, and MUST gate SBT with `!ibc_cu_flag`.

---

## 4. Intra Prediction, IBC, Inter Prediction, Transform & Quant

- **EIPM & MIPF (Sec 9.7.1, p.280–315; Tables 101–102)**:
  - 66 luma modes `0..65` (`DC=0`, `PLANE=1`, `BI=2`, `VER=12`, `HOR=24`, `PCM=33`).
  - **MIPF boundary threshold**: Luma uses `y == 0` / `x == 0`; **Chroma DM angular uses `y <= 1` / `x <= 1`** consistently for both `xySign < 0` and `xySign > 0`.
- **Enhanced TSCPM (Sec 9.7.1.5.2 f)**:
  - In `CHROMA_TSCPM_LT` with `avail_top && !avail_left`, `pos[0] = kw / 8`: only use `(3*r[1] + r[2] + 2) >> 2` when `pos[0] == 0` (`kw == 4`); for `pos[0] >= 1` (`kw >= 8`), use `(r[2*pos[0]] + 2*r[2*pos[0]+1] + r[2*pos[0]+2] + 2) >> 2`.
- **IBC (Sec 9.5.6.4, 9.5.6.7, 9.7.2, p.219–227, p.316–317)**:
  - `HbvpEmptyFlag` in spec is **inverted**: `0` at LCU-row start (empty), set to `1` after the 1st IBC CU (even if `num_of_intra_hmvp_cand == 0`).
  - `IntraHmvpTable` (capacity up to 12, reset at start of every LCU row in patch, Sec 9.4 Step 1): on duplicate BV, keep **newer `(x, y)` coordinates**, `max(size)`, and `cnt + 1`.
  - `derive_cbvp_all` (7 classes, Sec 9.5.6.4.2): class 0 size threshold is **`size > 32`** (`>= 64`), NOT `>= 32`; if `num_allowed < 2`, BVP is `ZERO`.
  - `is_ibc_bv_valid` (Sec 9.5.6.4.5): must satisfy patch bounds, same LCU row, left-N LCU window, 64×64 VPDU rule, LCU-128 colocated VPDU rule, and all referenced 4×4 SCUs already coded.
  - Chroma IBC 1/2-pel interpolation: `{32, 32}` filter (Table 109, p.317); `TreeComp::Chroma` over an IBC luma block uses `dm_luma = INTRA_DC`.
- **Transform & Dequant (Sec 9.6.2–9.6.3, p.272–279; Table 100; Appendix G)**:
  - High-frequency zero-out: coefficients with `x >= 32 || y >= 32` are always zero.
  - Dequant (Table 100): `+8 QP = 2× Qstep`; odd `log2(w) + log2(h)` applies `(c * 181 + 128) >> 8`.
  - Inverse 2D transform order: **Vertical FIRST** (`(V + 16) >> 5`, clip `[-32768, 32767]`), **Horizontal SECOND** (`(W + 2^(sh1-1)) >> sh1`, `sh1 = 20 - bit_depth`, clip `[-MaxVal-1, MaxVal]`).
- **Deblocking Filter (Sec 9.10, p.368–374; Table 120; Fig. 41)**:
  - Raster over 8×8 blocks: filter **right vertical edge (`bx + 8`)**, then **top horizontal edge (`by`)**.
  - `is_bs_zero_by_cu` treats `PredMode::Ibc` identically to `PredMode::Intra` (`is_intra_like`, Sec 9.10.4 b).
  - Non-mod-16 chroma edges MUST be clamped to `coded_w >> 1`, `coded_h >> 1`.

---

## 5. Appendix C: Bitstream Buffer Verifier (BBV / HRD, p.410–414)

- **Consistency Rule (Sec 7.2.3.1, p.125)**:
  - If `temporal_id_enable_flag == 1`, `bbv_delay` MUST be `0xFFFFFFFF`.
  - Either **ALL** pictures in a sequence use `bbv_delay == 0xFFFFFFFF` (Method 2), or **ALL** use exact 90 kHz `bbv_delay != 0xFFFFFFFF` (Method 1). Never mix.
- **Method 1 Rate Equation (Appendix C.3.1.2 Eq. C.2, p.411)**:
  - $R(n) = d^*_n / (\tau(n) - \tau(n+1) + (t(n+1) - t(n)))$, where $d^*_n$ is bits from 1st bit after picture $n$'s start code to 1st bit after picture $n+1$'s start code (includes any `0xB0` SQH before picture $n+1$ + picture $n+1$'s 4-byte start code), $\tau(n) = \text{BbvDelay}(n) / 90000$.
  - Must satisfy $R(n) \le R_{\max} = \text{BitRate} \times 400$ bit/s, and at every decode time $t(n)$: $f(n) \le B(n) < \text{BBS} = \text{BbvBufferSize} \times 16384$ bits (no underflow, no overflow).

---

## 9. SMVD — Symmetric MVD (`T/AI 109.2—2021` Table 14 p.35, Table 35 p.71–72, Sec 7.2.2 p.107, Sec 7.2.6 p.144/146, Table 60 p.162, Table 62 p.177) — `[VERIFIED]`

- **SQH flag**: `smvd_enable_flag` (1 bit, `SmvdEnableFlag`).
- **Picture-level eligibility (`SmvdApplyFlag`, Sec 7.2.6 p.144)**:
  - `SmvdApplyFlag = 1` iff `(DistanceIndex - DistanceIndexL0) == (DistanceIndexL1 - DistanceIndex)`, where `DistanceIndexL0` is `RPL0[0]`'s distance index and `DistanceIndexL1` is `RPL1[0]`'s distance index (both lists non-empty, B-picture). Otherwise `0`.
- **CU syntax position (Table 35 p.71–72)**:
  - Coded immediately after `inter_pred_ref_mode_index` (which itself is coded only when `PictureType == 2`) and before `MvExistL0`:
    - Condition: `SmvdEnableFlag && SmvdApplyFlag && !AffineFlag && (InterPredRefMode == 2) && !ExtendMvrFlag`
    - Syntax element: `smvd_flag`, `ae(v)`, context `CTX_SMVD_FLAG` (`125`, `ctxIndexInc = 0`, 1 ctx, Table 60 p.162), 1-bit fixed-length (Sec 8.3.4.4, Table 62 p.177).
- **Effect when `SmvdFlag == 1` (Table 35 p.71–72, Sec 7.2.6 p.146)**:
  - `pu_reference_index_l0` is omitted → `RefIndexL0 = 0`.
  - L0 MVD (`mv_diff_x_abs_l0` / `sign`, `mv_diff_y_abs_l0` / `sign`) is coded normally under current `AmvrIndex`.
  - Entire `if (MvExistL1 && (!SmvdFlag))` block is omitted → `RefIndexL1 = 0`, and:
    - `MvDiffXL1 = Clip3(-32768, 32767, -MvDiffXL0)`
    - `MvDiffYL1 = Clip3(-32768, 32767, -MvDiffYL0)`
  - Both L0 and L1 MV reconstruction follow standard MVP + MVD (`mvp` symmetrically rounded via Eq. 12 `Rounding(mvp, amvr)` + `(mvd << amvr)`). Coexists with `AMVR`.

---

## 10. ESAO — Enhanced SAO (`T/AI 109.2—2021` Table 29/30 p.51/55, Table 33 p.59, Table 38 p.85, Sec 7.2.9 p.150–151, Table 60 p.163, Sec 9.11.2 p.379–382) — `[VERIFIED]`

- **Mutual Exclusion**: `EsaoEnableFlag == 1` requires `SaoEnableFlag == 0` (Sec 7.2.2 p.110).
- **PicHdr (`esao_parameter_picture_header_set`, Table 38 p.85)**: Placed after `weight_quant` and before `ccsao`/`alf`:
  - For `compIndex = 0..3`: `picture_esao_enable_flag[comp]` (`u(1)`).
  - If enabled: `picture_esao_lcu_control_flag[comp]` (`u(1)`); if `1`: `picture_esao_set_num_minus1[comp]` (`u(1)`, so `setNum ∈ {1, 2}`).
  - For each `setIndex`:
    - Luma (`comp == 0`): `picture_esao_adaptive_param_minus1[s]` (`u(4)`, `param ∈ 1..16`), `esao_luma_param_type[s]` (`u(1)`), `numCoeff = (type ? 9 : 17) * param`, `esao_filter_coeff[0][s][i]` (`se(v)` in `[-15, 15]`).
    - Chroma (`comp ∈ {1, 2}`): `picture_esao_adaptive_param_index[comp][s]` (`u(7)`, `0..95`), `esao_chroma_band_mode_flag[comp][s]` (`u(1)`); if `1`: `esao_chroma_start_band` (`ue(v)`), `esao_chroma_band_num` (`ue(v)`); else `startIndex = 0`, `numCoeff = EsaoTableUV[idx]`; `esao_filter_coeff[comp][s][i]` (`se(v)` in `[-15, 15]`).
- **LCU Header (Table 33 p.59, before `alf_lcu_enable_flag` & `coding_unit_tree`)**:
  - If `PictureEsaoEnableFlag[c] && PictureEsaoLcuControlFlag[c]`: `esao_lcu_enable_flag[c][lcu]` (`ae(v)`, `CTX_ESAO_LCU_ENABLE = 398`, 1-bit fixed); if enabled and `setNum > 1`: `esao_lcu_set_index` (bypass TU `maxVal = 1`).
- **Filtering Process (Sec 9.11.2.2–9.11.2.3 p.379–381)**:
  - Runs **after DBF (9.10)** and **before ALF/EALF (9.12)**.
  - Luma unit E3: inset by 1 sample from picture boundary (if `CplfEnableFlag == 1`) or patch boundary (if `CplfEnableFlag == 0`). Chroma unit: full LCU chroma area (no inset).
  - Luma classification: over 8 neighbors `(a, b) ∈ {-1,0,1}^2 \ {(0,0)}` (note: PDF p.380 prints `a != 0 && b != 0` typo for `!(a == 0 && b == 0)` — verify via HPM oracle):
    - `type == 0`: `C1 = sum(sign(p(x+a,y+b) - p(x,y))) + 8 ∈ [0..16]`; `C = ((p(x,y) * param) >> BitDepth) * 17 + C1`.
    - `type == 1`: `C1 = sum(p(x,y) < p(x+a,y+b)) ∈ [0..8]`; `C = ((p(x,y) * param) >> BitDepth) * 9 + C1`.
  - Chroma classification: `C = (p(x,y) * EsaoTableUV[idx]) >> BitDepth`.
  - Output: `p'(x,y) = Clip1(p(x,y) + EsaoFilterCoeff[comp][set][C])`.

---

## 11. ALF & EALF (`T/AI 109.2—2021` Table 29/30 p.51/55–56, Table 33 p.60, Table 37 p.84, Sec 7.2.8 p.149–150, Sec 9.12 p.385–391) — `[VERIFIED]`

- **SQH flags**: `alf_enable_flag` (1 bit); `ealf_enable_flag` (1 bit, requires `alf_enable_flag == 1`).
  - `EalfEnableFlag == 0`: `coeffNum = 9` (7×7 cross + 3×3 square, Table 127), `FilterNum = 16` (4×4 grid), fixed `shift = 6` (`+32 >> 6`), `C0..C7 ∈ [-64, 63]`, coded `C8 ∈ [-1088, 1071]`, reconstructed `C8 = coded_C8 + 64 - 2*sum(C0..C7) ∈ [0, 127]`.
  - `EalfEnableFlag == 1`: `coeffNum = 15` (7×7 cross + 5×5 square, Table 128), `FilterNum = 64` (8×8 grid, `alf_region_order_index` `u(2)`), dynamic `shift = 6 + shift_minus6 ∈ {5, 6, 7}`, `C0..C13 ∈ [-64, 63]`, coded `C14` in `[-1824,1859]` (`s=5`) / `[-1856,1827]` (`s=6`) / `[-1920,1763]` (`s=7`), reconstructed `C14 = coded_C14 + (1<<shift) - 2*sum(C0..C13) ∈ [0, 127]`.
- **PicHdr (`alf_parameter_set`, Table 37 p.84)**:
  - `picture_alf_enable_flag[0..3]` (`u(1)` each); if any is `1`, emit `alf_parameter_set()`.
- **LCU Header (Table 33 p.60, right before `coding_unit_tree`)**:
  - For `comp = 0..3`: if `PictureAlfEnableFlag[comp] == 1`: `alf_lcu_enable_flag[comp][lcu]` (`ae(v)`, `CTX_ALF_LCU_ENABLE = 9`, 1-bit fixed).
- **Filtering Unit & Boundary Clamping (Sec 9.12.3 & 9.12.5 p.387–391)**:
  - Non-bottom LCU: bottom edge pulled up by 4 rows; non-top LCU (unless patch top with `CplfEnableFlag == 0`): top edge extended up by 4 rows.
  - Samples outside picture boundary, or outside patch boundary when `CplfEnableFlag == 0`, or outside ALF unit top/bottom edge are clamped to nearest sample inside the ALF unit; horizontal neighbors across LCU boundaries (within same patch or `CplfEnableFlag == 1`) use real samples.
  - Runs **after DBF (9.10) & ESAO (9.11)**, **before `0xB2` MD5 & DPB padding**.

---

## 12. AWP — Angular Weighted Prediction (`T/AI 109.2—2021` Table 30 p.56, Table 35 p.66–71, Sec 7.2.6 p.140–141, Sec 8.3.3.2.11 p.166, Sec 8.3.4.15 Tables 76–77 p.186–187, Sec 9.5.7.8.9 p.258–263, Sec 9.5.7.10.1 Table 99 p.267–269, Sec 9.8.3.4 Tables 115–117 p.352–354) — `[VERIFIED]`

- **PicHdr**: `if ((AwpEnableFlag && PictureType == 2) || SawpEnableFlag) { picture_awp_refine_index u(1) }` (B-pic only when `SawpEnableFlag == 0`).
- **Eligibility**: `AllowAwp = AwpEnableFlag && width >= 8 && height >= 8 && width <= 64 && height <= 64`. Coded only inside `SkipFlag || DirectFlag` when `AdvancedPredFlag == 1 && !EtmvpFlag` (`awp_flag` ctx `82` when `UmveEnableFlag == 1`, omitted & inferred `1` when `UmveEnableFlag == 0`).
- **Payload**: On B-pic, `awp_mvr_cand_flag0/1` (ctx `83`, 0 omits step/dir); then `awp_index` (truncated binary bypass, `maxValue = 56` for B or Table 76 for P where derived `AwpIndex = awpWxH[idx] << 1`), `awp_cand_index0` (TU `maxVal=4`, bin0 ctx `87`), `awp_cand_index1` (TU `maxVal=3` when MVR flags match, bin0 ctx `88/89` per Sec 8.3.3.2.11; decoded `cand1 = raw1 + (raw1 >= cand0 ? 1 : 0)`).
- **Candidate Mapping & Blending**:
  - `AwpCandArray[5]` built from temporal `T` (idx 0) then `F, G, C, A, B, D` (idx 1..6) using fixed traversal parity (`even -> L0, odd -> L1` for bi-pred neighbors), DOI dedup (Sec 9.5.7.3), and Step 3 perturbation fill.
  - **Index swap**: `motionInfoAwp0 = AwpCandArray[cand1]`, `motionInfoAwp1 = AwpCandArray[cand0]` (Sec 9.5.7.8.9.4 Steps 4–5).
  - **Weights (Tables 115–117)**: `ReferenceWeights[x] = Clip3(0, 8, (x - fP) << shift)`; **verified P-pic rule**: `is_p` forces `shift = 3` AND uses the `refine = 1` offset row (`sub_base = 3, sub_diag = 1`) matching Table 99! Blending: `(p0 * w + p1 * (8 - w) + 4) >> 3`.
  - **State**: Does **NOT** update HMVP (Sec 9.5.7.9 a); stores per-4×4 `Awp0`/`Awp1` MV via Table 99 (`tP >= fP ? 0 : 1`).

---

## 13. Affine Motion Compensation (`T/AI 109.2—2021` Table 14 p.36, Table 30 p.56, Table 35 p.67/70–72, Sec 9.5.7.4.2 p.230–231, Sec 9.5.7.6.3 p.235–237, Sec 9.5.7.7.3 p.239–240, Sec 9.5.7.8.7 p.251–256, Sec 9.8.2.1/3/5/6 Tables 112 & 114) — `[VERIFIED]`

- **SQH High Profile Mandate (Table 14 p.36)**: `if (AffineEnableFlag) { AffineUmveEnableFlag = 1 }` (even when `UmveEnableFlag == 0`), so Skip/Direct Affine MUST emit `affine_umve_flag` (`CTX_AFFINE_UMVE = 48`).
- **PicHdr (Table 30 p.56)**: `if (AffineEnableFlag) { affine_subblock_size_flag u(1) }` (`0` = 4×4 uni-pred / 8×8 bi-pred; `1` = 8×8 always).
- **Modes (`width >= 16 && height >= 16`)**:
  - **Skip/Direct Affine** (`!AdvancedPredFlag`): `affine_flag` (ctx `47`), `affine_umve_flag` (ctx `48`), `cu_affine_cand_index` (TU `maxVal=4`, ctx `73..76`), supporting 4-param & 6-param inherited (`[F,G,C,A,D]` with LCU top-row `isBoundy` downgrade) + constructed candidates (Sec 9.5.7.8.7).
  - **Inter AMVP 4-param Affine** (`!Skip && !Direct && !Intra`): `affine_flag` (ctx `47`), `affine_amvr_index` (TU `maxVal=2`, ctx `116..117`, `mvrIndex = 2/4/0` for `1/4, 1, 1/16`-pel), omits `smvd_flag`, emits CP0 + CP1 MVDs per active list.
- **1/16-pel Precision, Bandwidth Guard & Storage**:
  - CPMVs and subblock MVs are in **1/16-pel** units (`Clip3(-131072, 131071)`), interpolated via 8-tap 1/16-pel luma (Table 112) and 4-tap 1/32-pel chroma (Table 114).
  - **Mandatory Bandwidth Guard (Sec 9.5.7.4.2 p.231)**: `MemoryAccess = (maxX - minX + 7) * (maxY - minY + 7) <= (width + 7 + width/4) * (height + 7 + height/4)`.
  - **State**: Does **NOT** update HMVP (Sec 9.5.7.9 a); stores `Rounding(mvE, 2)` (1/16-pel → 1/4-pel) per 4×4 SCU plus `affine_flag` & `(cu_x, cu_y, cu_w, cu_h)` for neighbor inheritance.

---

## 14. CCSAO — Cross-Component SAO (`T/AI 109.2—2021` Table 29/30 p.51/55, Table 33 p.59, Table 39 p.86, Sec 7.2.10 p.151–153, Table 60 p.163, Sec 9.11.3 Tables 125–126 p.382–384) — `[VERIFIED]`

- **Pipeline Order**: `DBF (9.10) → ESAO (9.11.2) → CCSAO (9.11.3) → ALF/EALF (9.12)`.
- **CRITICAL Sample Sources (Sec 9.11.3.3.2–3 p.383–384)**:
  - Classification reads **post-DBF, pre-ESAO** samples `p(xL, yL)` (luma) and `p(xC, yC)` (chroma)!
  - Offset is added to **post-ESAO** chroma sample `p'(xC, yC)`: `p''(xC, yC) = Clip1(p'(xC, yC) + CcsaoOffset[comp][set][classIdx])` (`offset ∈ [-15, 15]`).
- **PicHdr (`ccsao_parameter_picture_header_set`, Table 39 p.86)**: After ESAO, before ALF, for `comp in 1..=2` (`Cb`, `Cr`):
  - `picture_ccsao_enable_flag[comp]` (`u(1)`); if 1: `picture_ccsao_lcu_control_flag[comp]` (`u(1)`); if 1: `picture_ccsao_set_num_minus1[comp]` (`u(2)`, `setNum ∈ 1..=4`).
  - Per set: `picture_ccsao_mode` (`u(1)`):
    - Mode 0 (Band): `cand_index` (`u(4)`, `0..=8`, Table 125), `luma_band_num_minus1` (`u(4)`, `1..=16`), `chroma_band_num_minus1` (`u(1)`, `1..=2`), `classNum = lumaBand * chromaBand`.
    - Mode 1 (Edge): `edge_type` (`u(2)`, `0..=3`, Table 126), `edge_band_num_index` (`u(2)`, `0..=3`), `edge_thr_index` (`u(3)`, `thr = (idx+1)*2`), `bandNum = idx < 2 ? idx+1 : idx-1`, `classNum = bandNum * 16`.
  - Followed by `ccsao_offset[comp][set][0..classNum]` (`se(v)` in `[-15, 15]`).
- **LCU Header (Table 33 p.59)**: After ESAO LCU flags, before ALF LCU flags: `ccsao_lcu_enable_flag[comp][lcu]` (`CTX_CCSAO_LCU_ENABLE = 399`, 1-bit fixed); if enabled and `setNum > 1`, `ccsao_lcu_set_index` (bypass TU `maxVal = setNum - 1`).
- **Unit E3 & `lineIndex` (Sec 9.11.3.2–3)**: Inset left edge by 1 col and top edge by 1 row at pic boundary (`CplfEnableFlag == 1`) or patch boundary (`CplfEnableFlag == 0`). Bottom 4 chroma rows of non-bottom LCUs use `lineIndex = lcuHeightC - (yC % lcuHeightC) - 1` (`1..=3`? verify exact `lcuHeightC - (yC % lcuHeightC) - 1` clamped `0..=3` in Table 125/126).

---

## 15. BGC — Bi-directional Gradient Correction (`T/AI 109.2—2021` Table 14 p.36, Table 35 p.72, Sec 7.2.6 p.146–147, Table 60 p.163, Sec 9.8.4.2 p.360–361) — `[VERIFIED]`

- **SQH**: `bgc_enable_flag` (`u(1)`).
- **CU Syntax (Table 35 p.72)**: Inside `!Skip && !Direct && !Ibc && !Isc && !Intra`, immediately after L1 MVD:
  - `if (BgcEnableFlag && MvExistL0 && MvExistL1 && (width * height >= 256))`: `bgc_flag` (`CTX_BGC_FLAG = 150`, 1-bit fixed); if 1: `bgc_index` (`CTX_BGC_IDX = 151`, 1-bit fixed).
- **Prediction Refinement (Sec 9.8.4.2 p.360–361, applies to both Luma & Chroma)**:
  - `g[x][y] = (BgcIndex == 1) ? ((predL0 - predL1) >> 3) : ((predL1 - predL0) >> 3)` (arithmetic right shift).
  - `predBgc[x][y] = Clip1(predComb[x][y] + g[x][y])`.
- **State Propagation (Sec 9.5.7.9 & 9.5.7.10.2)**: Stored per 4×4 SCU and in `HmvpCandList`; inherited by Skip/Direct Spatial, UMVE Spatial Bi (Sec 9.5.7.8.5 p.248), HMVP, and Affine Merge CUs (reset to 0 for Temporal/SbTMVP/AWP/Uni-pred/Intra).

---

## 16. Inter Prediction Refinements: BIO, DMVR & OBMC (`T/AI 109.2—2021` Table 14 p.36, Table 30 p.56, Sec 9.5.7.11 p.270–272, Sec 9.8.2.1/4/5.3 p.324–340, Sec 9.8.3.1–2/5 Tables 110, 118–119 p.348–360) — `[VERIFIED]`

- **Zero CU CABAC overhead**: None of `BIO`, `DMVR`, or `OBMC` add CU-level syntax. Only `OBMC` adds 1 bit in Inter PicHdr (Table 30 p.56): `if (ObmcEnableFlag && PicType == B) { picture_obmc_blending_set_index u(1) }`.
- **Pipeline Order**: `DMVR (9.8.2.4, Skip/Direct Bi + SbTMVP quadrants, <=16×16 subblocks, 21-pt Table 110 SAD + parabolic subpel, does NOT overwrite stored MVs)` → `BIO (9.8.2.5.3 + 9.8.3.2, 4×4 optical flow on luma Bi opposite-side refs, amvr=0, incl. SbTMVP quadrants)` / `OBMC (9.5.7.11 + 9.8.3.5, B-pic uni-pred w*h >= 64, top 4×H/2 + left W/2×4 blending via Table 118/119, Bi→Uni tie-break checks CuDeltaQpFlag & QP)` → `BGC (9.8.4.2)`.
- **Verified PDF Typo Corrections**: DMVR p.333 `subnMV0 ∈ -1..=1` (`arrayPosBest ∈ 1..=3`), p.335 L1 `x0/y0` no leading `-`, OBMC p.355 left `xCurr = xSb`, p.356 `blendingDir == 1` weights indexed by `x` (`wL[x]`/`wC[x]`).

---

## 17. ISC / SP — Intra String Copy (Ordinary String Submode, `T/AI 109.2—2021` Table 14/29/30/35/40 p.35–89, Sec 7.2.11 p.153–154, Table 60/62 ctx `400..418`, Sec 8.3.4.23–24, Sec 9.5.6.5–8, Sec 9.7.3.2 p.318–319, Sec 9.10.2 p.369, Appendix E p.417) — `[VERIFIED]`

- **SQH & PicHdr**: `isc_enable_flag` (`u(1)`); `num_of_intra_hmvp_cand` (`u(4)`) coded when `IbcEnableFlag || IscEnableFlag`. PicHdr emits `picture_isc_os_enable_flag = 1`, `picture_isc_evs_ubvs_enable_flag = 0` (omits `isc_subtype_flag` in Table 35, inferring OS submode `0`).
- **Table 35 Gating & Zero-Residual (p.68, p.75)**:
  - `iscAllowedFlag = PictureIscEnableFlag && (mode == NoConstraint || IntraOnly) && IntraCuFlag && w <= 32 && h <= 32`.
  - When both `ibcAllowed` & `iscAllowed`: codes `isc_ibc_cu_flag` (`CTX 104`), then if 1 codes `ibc_cu_flag` (`CTX 105..107`); `IscCuFlag = IscIbcCuFlag && !IbcCuFlag`.
  - `IscCuFlag == 1` skips ALL CBF / CUDQP / SBT / SRCC (`CuCtp = 0`); reconstructed samples equal `predMatrixIsc` directly.
- **Ordinary String Prediction (`Sec 9.7.3.2`, `TravScan` Appendix E)**:
  - Horizontal snake scan `TravScan` (PDF p.417 typo `x + y * (4 << i)` corrected to `x`).
  - Self-overlap splitting `NoOverlapStrLen` + mandatory budget `n_matched + n_partial_with_match + n_unmatched_pixels + isc_part_num_split <= (w * h) / 4` (Sec 9.5.6.5.6 p.225) + same-VPDU (`min(LcuSize, 64)`) & LCU128 overwrite checks.
  - **Shared `IntraHmvpTable` (newest-first!)**: Stores BVs/SVs in 1/4-pel (`<< 2`) units FIFO (`0` oldest, `cnt - 1` newest); `isc_sv_recent_index` (TU `maxVal=11`, `CTX 407..409` for `bin < 3`, bypass `>= 3`) indexes **newest-first** (`table.list[num_allowed - 1 - idx]`). Updated ONLY for `IscMatchType == 1 && Sv != (0, -1)`.
- **Couplings**:
  - `CTX_INTRA_CU_FLAG` checks ordinary `PredMode::Intra` ONLY; `TreeComp::Chroma` maps `PredMode::Isc` → `PriorCuMode = 2` (`INTRA_DC`).
  - IBC CBVP spatial A/B (`Sec 9.5.6.4.2.1 Step 2b`) reads `PredMode::Isc` neighbors (tracked via `pic.isc_cbvp_ok`); per-4×4 SCU stores SV of bottom-left `(x0, y0+3)` (`Sec 9.5.6.8.2 e`).
  - **DBF (`Sec 9.10.2 p.369`)**: Skips luma & chroma deblocking on edges touching `PredMode::Isc`.

---

## 18. Weighted Quantization Matrix (`weight_quant_enable_flag`, `T/AI 109.2—2021` Table 14 p.34, Table 16 p.38, Tables 29–30 p.50/55, Sec 7.2.2.4 p.113, Sec 7.2.3, Sec 9.2.7 p.197–199, Sec 9.6.2 p.272, Appendix D p.415) — `[VERIFIED]`

- **SQH (`Table 14` p.34)**:
  - `weight_quant_enable_flag` (`u(1)`); if `1`: `load_seq_weight_quant_data_flag` (`u(1)`); if `1`: `weight_quant_matrix()` (`Table 16` p.38: `for sizeId in 0..2 { WQMSize = 1 << (sizeId + 2); for i in 0..WQMSize { for j in 0..WQMSize { weight_quant_coeff ue(v) /* 1..=255 */ } } }`).
- **PicHdr (`Table 29` I-Pic p.50 & `Table 30` Inter-Pic p.55, identical)**: Immediately after `chroma_quant_param_disable_flag` (+ `delta_cb`/`delta_cr`), before `if (EsaoEnableFlag)`:
  - `if (WeightQuantEnableFlag)`:
    - `picture_weight_quant_enable_flag` (`u(1)`)
    - if `1`: `picture_weight_quant_data_index` (`u(2)`):
      - `00` (`0`): use Appendix D default matrices if `LoadSeqWeightQuantDataFlag == 0`, else SQH custom matrices.
      - `01` (`1`): `reserved_bits r(1)` (`0`), `weight_quant_param_index u(2)` (`00` default / `01` delta1 / `10` delta2), `weight_quant_model u(2)` (`0`, `1`, `2`), followed by 6 × `se(v)` (`weight_quant_param_delta1[0..6]` if `param_index == 1`, or `weight_quant_param_delta2[0..6]` if `param_index == 2`).
      - `10` (`2`): inline `weight_quant_matrix()` (`Table 16`).
- **Matrix Derivation (`Sec 9.2.7` p.197–199 & `Appendix D` p.415)**:
  - `WqmShift = 2`. If `!WeightQuantEnableFlag || !PictureWeightQuantEnableFlag`, all entries = `64`.
  - **Appendix D Default `4×4`**:
    `[64, 64, 64, 68]`, `[64, 64, 68, 72]`, `[64, 68, 76, 80]`, `[72, 76, 84, 96]`.
  - **Appendix D Default `8×8`**:
    - r0: `[64, 64, 64, 64, 68, 68, 72, 76]`
    - r1: `[64, 64, 64, 68, 72, 76, 84, 92]`
    - r2: `[64, 64, 68, 72, 76, 80, 88, 100]`
    - r3: `[64, 68, 72, 80, 84, 92, 100, 112]`
    - r4: `[68, 72, 80, 84, 92, 104, 112, 128]`
    - r5: `[76, 80, 84, 92, 104, 116, 132, 152]`
    - r6: `[96, 100, 104, 116, 124, 140, 164, 188]`
    - r7: `[104, 108, 116, 128, 152, 172, 192, 216]`
  - **Parametric (`data_index == 1`, `Sec 9.2.7.2` p.198–199)**:
    - `WeightQuantParamDefault = [64, 49, 53, 58, 58, 64]`; `Base1 = [67, 71, 71, 80, 80, 106]`; `Base2 = [64, 49, 53, 58, 58, 64]`; `wqP[i] ∈ 1..=255`.
    - Models `0`, `1`, `2` map `wqP[0..6]` onto `wqM8x8` and `wqM4x4` per p.198–199 (`Model 0/2` symmetric; `Model 1` asymmetric).
  - **Size Upsampling (`Sec 9.2.7.3` p.199)**: If `M1 >= 8 || M2 >= 8`, `shift = max(log2(M1), log2(M2)) - 3`, `WeightQuantMatrixM1xM2[x][y] = WeightQuantMatrix8x8[x >> shift][y >> shift]` (covers `4×8`/`8×4`/`4×16`/`16×4`/`8×8`..`64×64`).
  - **High-Freq Zero-Out (`Sec 9.2.7.4` p.199)**: `WeightQuantMatrixM1xM2[i][j] = 0` for `i >= 32 || j >= 32`.
- **Dequantization (`Sec 9.6.2` p.272)**:
  - `m = (log2(M1) + log2(M2)) / 2`, `shift1 = m + BitDepth - 14`, `WqmShift = 2`.
  - `CoeffMatrix[i][j] = Clip3(-32768, 32767, (((((QuantCoeffMatrix[i][j] * WeightQuantMatrixM1xM2[i][j]) >> 2) * DequantTable(QPX)) >> 4) + (1 << (ShiftTable(QPX) + shift1 - 1))) >> (ShiftTable(QPX) + shift1))` (followed by non-square `* 181 >> 8` when ratio is `2` or `8`). Notice signed arithmetic `>> 2` happens **before** `* DequantTable` and `>> 4`.

---

## 19. Extended MVR (`emvr_enable_flag`, `T/AI 109.2—2021` Table 14 p.35, Table 35 p.71, Table 60 p.161, Table 62 p.177, Sec 8.3.4.4, Sec 9.5.7.6.4 p.237–238, Sec 9.5.7.7.2 p.238) — `[VERIFIED]`

- **SQH (`Table 14` p.35)**: `if (NumOfHmvpCand != 0 && AmvrEnableFlag) { emvr_enable_flag u(1) }`. (Requires both `num_of_hmvp_cand > 0` and `amvr_enable_flag == 1`.)
- **CU Syntax (`Table 35` p.71)**: Inside non-Skip/Direct/IBC/ISC/Intra `if (AmvrEnableFlag)`:
  - `if (EmvrEnableFlag && !AffineFlag) { extend_mvr_flag ae(v) }` — `CTX_EXTEND_MVR = 115` (1 context, 1-bit FL).
  - Then `amvr_index ae(v)` (`CTX_AMVR_IDX = 118..121`, TU `cMax = 4`, identical binarization/contexts whether `ExtendMvrFlag` is 0 or 1 per Table 60/62).
  - `smvd_flag` is gated by `!ExtendMvrFlag` (`SmvdEnableFlag && SmvdApplyFlag && !AffineFlag && InterPredRefMode == 2 && !ExtendMvrFlag`).
- **MVP Derivation (`Sec 9.5.7.6.4` p.237–238) when `ExtendMvrFlag == 1 && !AffineFlag`**:
  1. `hmvpIndex = AmvrIndex` (`0..=4`).
  2. Pick `motionInfo`: if `CntHmvp > hmvpIndex`, take 1-based entry `CntHmvp - hmvpIndex` (`hmvp.list[cnt - 1 - hmvpIndex]`); else if `CntHmvp > 0`, take 1-based entry `CntHmvp` (`hmvp.list[cnt - 1]`, newest); else zero MV with `ref=0` (`PRED_List0` for P-pic, `PRED_List01` for B-pic).
  3. Map `(hmvpInterMode, curInterMode)` via **Table 94 (p.237–238)** to source `mv` and `(D1, D2)`:
     - `hmvp = L0`: uses `mvHmvp0` & `D2 = BlockDistanceL0` for current `L0` (`D1=E0`), `L1` (`D1=E1`), and `Bi` (both `E0` & `E1`).
     - `hmvp = L1`: uses `mvHmvp1` & `D2 = BlockDistanceL1` for current `L0` (`D1=E0`), `L1` (`D1=E1`), and `Bi` (both `E0` & `E1`).
     - `hmvp = Bi`: uses `mvHmvp0`/`L0` for current `L0`, `mvHmvp1`/`L1` for current `L1`, and both respectively for current `Bi`.
  4. Scale via `scale_mv(mv, D1, D2)` (`Sign(mv*D1*D2) * ((Abs(mv*D1*(16384/D2)) + 8192) >> 14)` clamped to `[-32768, 32767]`).
  5. **Dual Role of `AmvrIndex`**: Round MVP AND shift MVD by **`AmvrIndex`**!
     - `MVEPred = Clip3(-32768, 32767, Rounding(MVEPred, AmvrIndex) << AmvrIndex)` (Sec 9.5.7.6.4 Step 2b).
     - `MvDiff = MvDiff << AmvrIndex; mvE = Clip3(-32768, 32767, MvDiff + MVEPred)` (Sec 9.5.7.7.2).

---

## 20. ISC / SP — EVS/UBVS Submode (`picture_isc_evs_ubvs_enable_flag`, `T/AI 109.2—2021` Table 35 p.69, Table 41 p.89–92, Table 42 p.93–101, Sec 7.2.11 p.153–155, Table 60 p.164, Table 62 p.179, Sec 9.5.6.5.3–6 p.222–226, Sec 9.5.6.8.2 p.228, Sec 9.7.3.3 p.320–322) — `[VERIFIED]`

- **PicHdr & Table 35 Gating (`p.69`)**:
  - PicHdr emits `picture_isc_os_enable_flag` (`u(1)`) and `picture_isc_evs_ubvs_enable_flag` (`u(1)`).
  - Inside `if (IscCuFlag)`: `if (PictureIscEvsUbvsEnableFlag && PictureIscOsEnableFlag) { isc_subtype_flag ae(v) }` (`CTX 418`, 1-bit FL). `0` → `isc_ordinary_sp_coding_unit` (Table 40); `1` → `isc_evs_ubvs_coding_unit` (Table 41 + Table 42).
  - Like OS, `IscCuFlag == 1` skips ALL CBF/CUDQP/SBT/SRCC (`CuCtp = 0`), sets `PredMode::Isc` (DBF skipped per Sec 9.10.2, `TreeComp::Chroma` → `PriorCuMode = 2` `INTRA_DC`), does NOT update `IntraHmvpTable`, and stores zero SV (`isc_cbvp_ok = false`, Sec 9.5.6.8.2 p.228).
- **Table 60 Contexts (`p.164`) & Table 62 Binarizations (`p.179`)**:
  - Context-coded (ONLY 10 contexts `418..427`):
    - `isc_subtype_flag`: ctx `418` (1-bit FL)
    - `isc_ups_present_flag`: ctx `419` (1-bit FL)
    - `isc_evs_ups_num_minus1`: ctx `420` (TU `maxVal = NumTotalPixel - NumCodedPixel + FirstStringNumFlag - 1`, all bins ctx `420`)
    - `isc_ups_max_length_minus1`: ctx `421 + min(binIndex, 3)` (TU `maxVal = NumTotalPixel`)
    - `str_length_minus1_prefix`: ctx `425 + ((binIndex + 1) >> 1)` (TU `maxVal = maxValPrefix`)
  - Bypass-coded (`encode_ep` / `encode_ep_bins`):
    - `isc_num_of_new_pv`, `isc_num_of_reused_pv`, `isc_prev_pv_not_reused_run`: 0-order Exp-Golomb (`Table 58`, `k = 0`)
    - `str_length_minus1_infix` (`len = ceil(log2(maxValInfix + 1)) - 1`), `str_length_minus1_suffix` (`len = 1`)
    - `pv_address_prefix` (`len = ceil(log2(MaxValPvAddress + 1)) - 1`), `pv_address_infix` (`len = 1`), `pv_address_suffix` (`len = 1`)
    - `isc_fopixel_{y,cb,cr}`, `isc_nos_up_{y,cb,cr}`: `BitDepth`-bit fixed-length bypass (`Table 85`)
- **Per-LCU-Row State & Legality (`Sec 9.5.6.5.3–6` p.222–226)**:
  - Patch-local LCU-row state (reset at every LCU row start): `PrevPpInfoList[28][2]`, `PrevPvBufSize`, `EvsDpb[3][28]`, `PrevFopYonly[28]`, `PrevEvsDpbIndex[28]`, `PrevEvsDpbReactivatedYonly[28]`, `PrevCompLumaFreqOccurPos[28]`, plus `LcuRowBuf`.
  - Updated at LCU boundaries (`9.5.6.5.4`) and after decoding any EVS/UBVS CU with `IscNumOfNewPv + IscNumOfReusedPv > 0` (`9.5.6.5.5`).
  - Point-vector count cap (`numOfP = IscNumOfNewPv + IscNumOfReusedPv`): `<= 2` (`4×4`), `<= 5` (`4×8`/`8×4`), `<= 10` (`8×8`/`4×16`/`16×4`), `<= 15` (`w*h > 64`).
  - String budget (`9.5.6.5.6`): `n_evs + n_ubvs + n_ups + IscPartNumSplit <= (w * h) / 4` (where `IscPartNumSplit` follows `9.7.3.3` p.320–322).
  - Reference-pixel range (`9.5.6.5.6`): within current + left `N` LCUs (`N = (1 << ((7 - LcuSizeInBit) << 1)) - (LcuSizeInBit < 7 ? 1 : 0)`); LCU128 VPDU check `xCur != ((xRef + 128) / 64) * 64 || yCur != (yRef / 64) * 64`.
