#!/usr/bin/env python3
"""
End-to-end Conformance & Bit-Exact Verification Harness for Clean-Room AVS3 High Profile Encoder.

Runs strict-mode T/AI 109.2-2021 validation via avs3_hp_validate.py (NEVER --allow-hpm-dummy-hdr),
verifies 0 errors, 0 warnings, MD5 pass, byte-exact recon.yuv == dec.yuv, PSNR sanity,
and Inter compression ratios (M2+) / multi-patch & tools checks (M3).
"""

import argparse
import dataclasses
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from gen_yuv import generate_yuv
from yuv_utils import compare_yuv_exact, compute_psnr, inspect_bitstream, verify_appendix_c_bbv

REPO_ROOT = Path(__file__).resolve().parent.parent
VALIDATOR_PY = Path(r"C:\Users\admin\.gemini\antigravity\scratch\avs3-hp-validator\avs3_hp_validate.py")
CARGO_BIN = Path(r"C:\Users\admin\.cargo\bin")
MINGW_BIN = Path(r"C:\Users\admin\AppData\Local\WinLibs\mingw64\bin")


@dataclasses.dataclass
class TestCase:
    name: str
    milestone: str
    profile: str  # "0x30" or "0x32"
    bit_depth: int
    width: int
    height: int
    frames: int
    qp: int
    pattern: str
    gop_mode: str  # "ai", "ldp", "rab"
    intra_period: int
    gop_size: int
    dbf: Optional[int] = 0
    patch_cols: int = 1
    cudqp: int = 0
    enable_m3_tools: bool = False
    check_inter_ratio: bool = False
    max_inter_to_i_ratio: float = 0.75
    min_patches: int = 1
    omit_legacy_defaults: bool = False
    check_bbv: bool = False
    require_bbv_ran: bool = False
    min_sqh_count: int = 1
    extra_args: List[str] = dataclasses.field(default_factory=list)
    pass1_extra_args: Optional[List[str]] = None


ALL_CASES: List[TestCase] = [
    # --- Milestone 1: All-Intra (0x30 8-bit & 0x32 10-bit) ---
    TestCase(
        name="m1_8bit_flat_128x128",
        milestone="m1",
        profile="0x30",
        bit_depth=8,
        width=128,
        height=128,
        frames=1,
        qp=32,
        pattern="flat",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=0,
    ),
    TestCase(
        name="m1_8bit_tex_256x128",
        milestone="m1",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=2,
        qp=27,
        pattern="tex",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=0,
    ),
    TestCase(
        name="m1_8bit_nonlcu_136x136",
        milestone="m1",
        profile="0x30",
        bit_depth=8,
        width=136,
        height=136,
        frames=2,
        qp=30,
        pattern="tex",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=0,
    ),
    TestCase(
        name="m1_10bit_tex_256x128",
        milestone="m1",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=2,
        qp=28,
        pattern="tex",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=0,
    ),
    TestCase(
        name="m1_10bit_nonlcu_192x144",
        milestone="m1",
        profile="0x32",
        bit_depth=10,
        width=192,
        height=144,
        frames=1,
        qp=34,
        pattern="tex",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=0,
    ),
    # --- Milestone 2: Inter LD-P & RA-B + Mandatory SbTMVP ---
    TestCase(
        name="m2_8bit_ldp_256x128",
        milestone="m2",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="panning",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=0,
        check_inter_ratio=True,
    ),
    TestCase(
        name="m2_8bit_rab_256x128",
        milestone="m2",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=9,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=0,
        check_inter_ratio=True,
    ),
    TestCase(
        name="m2_10bit_ldp_192x144",
        milestone="m2",
        profile="0x32",
        bit_depth=10,
        width=192,
        height=144,
        frames=4,
        qp=30,
        pattern="panning",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=0,
        check_inter_ratio=True,
    ),
    TestCase(
        name="m2_10bit_rab_256x128",
        milestone="m2",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=5,
        qp=30,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=0,
        check_inter_ratio=True,
    ),
    TestCase(
        name="m2_8bit_nonlcu_136x136_ldp",
        milestone="m2",
        profile="0x30",
        bit_depth=8,
        width=136,
        height=136,
        frames=4,
        qp=30,
        pattern="panning",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=0,
        check_inter_ratio=True,
    ),
    # --- Milestone 3: DBF, Multi-Patch, CUDQP & High Profile Optional Tools ---
    TestCase(
        name="m3_8bit_dbf_rab",
        milestone="m3",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=30,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=1,
        check_inter_ratio=True,
    ),
    TestCase(
        name="m3_10bit_dbf_rab",
        milestone="m3",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=5,
        qp=30,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=1,
        check_inter_ratio=True,
    ),
    TestCase(
        name="m3_8bit_multipatch_512x256",
        milestone="m3",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=4,
        qp=28,
        pattern="multipatch",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=1,
        patch_cols=2,
        min_patches=2,
        check_inter_ratio=True,
    ),
    TestCase(
        name="m3_8bit_cudqp_tools",
        milestone="m3",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=4,
        qp=28,
        pattern="cudqp",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=1,
        cudqp=1,
        enable_m3_tools=True,
        check_inter_ratio=True,
    ),
    TestCase(
        name="m3_10bit_cudqp_tools",
        milestone="m3",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=4,
        qp=28,
        pattern="cudqp",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=1,
        cudqp=1,
        enable_m3_tools=True,
        check_inter_ratio=True,
    ),
    # --- Milestone 4: Universal & Zerolatency Presets, CBR/BBV, PIR, Repeat Headers ---
    TestCase(
        name="m4_8bit_uni_ultrafast",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "ultrafast", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_uni_superfast",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "superfast", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_uni_veryfast",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "veryfast", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_uni_fast",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_uni_medium",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_uni_slow",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "slow", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_uni_veryslow",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=128,
        height=128,
        frames=3,
        qp=30,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "veryslow", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_uni_placebo",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=128,
        height=128,
        frames=3,
        qp=30,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "placebo", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_10bit_uni_fast",
        milestone="m4",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_zl_ultrafast",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-ultrafast", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_zl_superfast",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-superfast", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_zl_veryfast",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-veryfast", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_zl_fast",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-fast", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_zl_medium",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-medium", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_zl_slow",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=4,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-slow", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_zl_veryslow",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=128,
        height=128,
        frames=3,
        qp=30,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-veryslow", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_zl_placebo",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=128,
        height=128,
        frames=3,
        qp=30,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-placebo", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_10bit_tune_zl_fast",
        milestone="m4",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=4,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--tune", "zerolatency", "--preset", "fast", "--threads", "0", "--simd", "1"],
    ),
    TestCase(
        name="m4_8bit_zl_repeat_headers",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=6,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=3,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        min_sqh_count=2,
        extra_args=["--preset", "zl-fast", "--intra-period", "3", "--repeat-headers", "1"],
    ),
    TestCase(
        name="m4_8bit_zl_pir",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=8,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=4,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-fast", "--intra-period", "4", "--intra-refresh", "1"],
    ),
    TestCase(
        name="m4_8bit_zl_cbr_bbv",
        milestone="m4",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=10,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        check_bbv=True,
        extra_args=["--preset", "zl-fast", "--bitrate", "400", "--vbv-maxrate", "400", "--vbv-bufsize", "400"],
    ),
    # --- Milestone 5: IBC + AMVR + UMVE + zl-scc (10 strict cases) ---
    TestCase(
        name="m5_8bit_scc_ai_ibc",
        milestone="m5",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=2,
        qp=26,
        pattern="scc",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--intra-period", "1", "--ibc", "1", "--lcu", "128", "--dbf", "1"],
    ),
    TestCase(
        name="m5_8bit_scc_ai_ibc_lcu64",
        milestone="m5",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=2,
        qp=26,
        pattern="scc",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--intra-period", "1", "--ibc", "1", "--lcu", "64", "--dbf", "1"],
    ),
    TestCase(
        name="m5_10bit_scc_ai_ibc",
        milestone="m5",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=2,
        qp=26,
        pattern="scc",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--intra-period", "1", "--ibc", "1", "--dbf", "1"],
    ),
    TestCase(
        name="m5_8bit_scc_nonlcu_ibc",
        milestone="m5",
        profile="0x30",
        bit_depth=8,
        width=136,
        height=136,
        frames=2,
        qp=26,
        pattern="scc",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--intra-period", "1", "--ibc", "1", "--dbf", "1"],
    ),
    TestCase(
        name="m5_8bit_ldp_amvr_umve_s0",
        milestone="m5",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="panning",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--intra-period", "32", "--gop", "1", "--amvr", "1", "--umve", "1", "--umve-step-set", "0", "--hmvp", "8", "--dbf", "1"],
    ),
    TestCase(
        name="m5_8bit_rab_amvr_umve_s1",
        milestone="m5",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--intra-period", "32", "--gop", "4", "--amvr", "1", "--umve", "1", "--umve-step-set", "1", "--hmvp", "8", "--dbf", "1"],
    ),
    TestCase(
        name="m5_10bit_rab_scc_full",
        milestone="m5",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="scc",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--tune", "scc", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m5_8bit_zl_scc_pir_cbr",
        milestone="m5",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=6,
        qp=26,
        pattern="scc",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        check_bbv=True,
        extra_args=["--preset", "zl-veryfast", "--tune", "zl-scc", "--intra-refresh", "1", "--bitrate", "500", "--vbv-bufsize", "500", "--threads", "4"],
    ),
    TestCase(
        name="m5_8bit_zl_scc_ultrafast",
        milestone="m5",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=6,
        qp=26,
        pattern="scc",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "ultrafast", "--tune", "zl-scc", "--threads", "4"],
    ),
    TestCase(
        name="m5_10bit_zl_scc_fast",
        milestone="m5",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=4,
        qp=26,
        pattern="scc",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--tune", "zl-scc"],
    ),
    # --- Milestone 6: Route B (Real-Time AVX2, Single-Pass, BBV Delay, CRF+Cutree) ---
    TestCase(
        name="m6_8bit_zl_ultrafast_single_pass",
        milestone="m6",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=8,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-ultrafast", "--threads", "4"],
    ),
    TestCase(
        name="m6_10bit_zl_ultrafast_single_pass",
        milestone="m6",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=6,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-ultrafast"],
    ),
    TestCase(
        name="m6_8bit_zl_ultrafast_cbr_pir_bbv",
        milestone="m6",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=10,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        check_bbv=True,
        require_bbv_ran=True,
        min_sqh_count=1,
        extra_args=["--preset", "zl-ultrafast", "--intra-refresh", "1", "--repeat-headers", "1", "--bitrate", "500", "--vbv-bufsize", "400", "--bbv-delay", "1", "--threads", "4"],
    ),
    TestCase(
        name="m6_8bit_rab_cbr_bbv_delay",
        milestone="m6",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=9,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        check_bbv=True,
        require_bbv_ran=True,
        extra_args=["--preset", "fast", "--intra-period", "32", "--gop", "4", "--bitrate", "400", "--vbv-bufsize", "400", "--bbv-delay", "1"],
    ),
    TestCase(
        name="m6_8bit_ldp_crf_cutree",
        milestone="m6",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=10,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--crf", "26", "--cutree", "1", "--lookahead", "8", "--intra-period", "32", "--gop", "1"],
    ),
    TestCase(
        name="m6_8bit_rab_crf_cutree",
        milestone="m6",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=9,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--crf", "26", "--cutree", "1", "--lookahead", "8", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m6_10bit_rab_crf_cutree",
        milestone="m6",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=9,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--crf", "28", "--cutree", "1", "--lookahead", "8", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m6_8bit_crf_vbv_cap",
        milestone="m6",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=10,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "veryfast", "--crf", "24", "--vbv-maxrate", "600", "--vbv-bufsize", "400", "--cutree", "1", "--lookahead", "8", "--intra-period", "32", "--gop", "1", "--threads", "4"],
    ),
    TestCase(
        name="m6_8bit_zl_scc_ultrafast_single_pass",
        milestone="m6",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=6,
        qp=26,
        pattern="scc",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-ultrafast", "--tune", "zl-scc", "--threads", "4"],
    ),
    TestCase(
        name="m6_8bit_medium_avx2_all_tools",
        milestone="m6",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--intra-period", "32", "--gop", "4", "--dbf", "1", "--tscpm", "1", "--ist", "1", "--sbt", "1", "--amvr", "1", "--umve", "1"],
    ),
    # ---- Milestone 7 (Route A Wave 1: RDOQ + SMVD) ----
    TestCase(
        name="m7_8bit_rdoq_smvd_rab_256x128",
        milestone="m7",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=9,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--rdoq", "1", "--smvd", "1", "--amvr", "1", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m7_10bit_rdoq_smvd_rab_256x128",
        milestone="m7",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=8,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--rdoq", "1", "--smvd", "1", "--amvr", "1", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m7_8bit_rdoq_smvd_gop8_320x192",
        milestone="m7",
        profile="0x30",
        bit_depth=8,
        width=320,
        height=192,
        frames=9,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=8,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--rdoq", "1", "--smvd", "1", "--amvr", "1", "--umve", "1", "--intra-period", "32", "--gop", "8"],
    ),
    TestCase(
        name="m7_8bit_rdoq_smvd_multipatch_mt",
        milestone="m7",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--rdoq", "1", "--smvd", "1", "--amvr", "1", "--patch-cols", "2", "--threads", "4", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m7_10bit_rdoq_ai_192x144",
        milestone="m7",
        profile="0x32",
        bit_depth=10,
        width=192,
        height=144,
        frames=2,
        qp=30,
        pattern="tex",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--rdoq", "1", "--smvd", "0", "--intra-period", "1", "--gop", "1"],
    ),
    # ---- Milestone 7 (Route A Wave 2: ESAO + ALF / EALF) ----
    TestCase(
        name="m7_8bit_esao_rab_256x128",
        milestone="m7",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--esao", "1", "--alf", "0", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m7_8bit_alf_rab_256x128",
        milestone="m7",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--esao", "0", "--alf", "1", "--ealf", "0", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m7_8bit_ealf_esao_rab_320x192",
        milestone="m7",
        profile="0x30",
        bit_depth=8,
        width=320,
        height=192,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ealf", "1", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m7_10bit_ealf_esao_rab_256x128",
        milestone="m7",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ealf", "1", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m7_8bit_esao_ealf_multipatch_cplf0",
        milestone="m7",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--esao", "1", "--ealf", "1", "--patch-cols", "2", "--cross-patch-lf", "0", "--threads", "4", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m7_10bit_esao_alf_nonlcu_192x144",
        milestone="m7",
        profile="0x32",
        bit_depth=10,
        width=192,
        height=144,
        frames=4,
        qp=30,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--esao", "1", "--alf", "1", "--intra-period", "32", "--gop", "4"],
    ),
    # ---- Milestone 7 (Route A Wave 3: AWP + Affine + Full Route A Stack) ----
    TestCase(
        name="m7_8bit_awp_ldp_256x128",
        milestone="m7",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--awp", "1", "--umve", "1", "--intra-period", "32", "--gop", "1"],
    ),
    TestCase(
        name="m7_8bit_awp_rab_noumve_256x128",
        milestone="m7",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--awp", "1", "--umve", "0", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m7_8bit_affine_ldp_256x128",
        milestone="m7",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--affine", "1", "--amvr", "1", "--intra-period", "32", "--gop", "1"],
    ),
    TestCase(
        name="m7_8bit_route_a_full_rab_320x192",
        milestone="m7",
        profile="0x30",
        bit_depth=8,
        width=320,
        height=192,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--amvr", "1", "--umve", "1", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m7_10bit_route_a_full_rab_256x128",
        milestone="m7",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--amvr", "1", "--umve", "1", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m7_10bit_awp_affine_nonlcu_192x144",
        milestone="m7",
        profile="0x32",
        bit_depth=10,
        width=192,
        height=144,
        frames=4,
        qp=30,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--awp", "1", "--affine", "1", "--intra-period", "32", "--gop", "4"],
    ),
    # ---- Milestone 8 (Wave 1: CCSAO + BGC) ----
    TestCase(
        name="m8_8bit_ccsao_ai_nonlcu_192x144",
        milestone="m8",
        profile="0x30",
        bit_depth=8,
        width=192,
        height=144,
        frames=2,
        qp=28,
        pattern="tex",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--ccsao", "1", "--esao", "0", "--alf", "0", "--intra-period", "1", "--gop", "1"],
    ),
    TestCase(
        name="m8_10bit_ccsao_multipatch_cplf0",
        milestone="m8",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=256,
        frames=2,
        qp=28,
        pattern="tex",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--ccsao", "1", "--esao", "0", "--alf", "0", "--patch-cols", "2", "--patch-rows", "2", "--cross-patch-lf", "0", "--threads", "4", "--intra-period", "1", "--gop", "1"],
    ),
    TestCase(
        name="m8_8bit_bgc_rab_256x128",
        milestone="m8",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--bgc", "1", "--esao", "0", "--alf", "0", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m8_10bit_bgc_ccsao_rab_256x128",
        milestone="m8",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--ccsao", "1", "--bgc", "1", "--amvr", "1", "--umve", "1", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m8_8bit_w1_kitchen_sink_rab_512x256",
        milestone="m8",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--bgc", "1", "--amvr", "1", "--umve", "1", "--patch-cols", "2", "--threads", "4", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m8_10bit_w1_kitchen_sink_rab_256x128",
        milestone="m8",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--bgc", "1", "--amvr", "1", "--umve", "1", "--intra-period", "32", "--gop", "4"],
    ),
    # ---- Milestone 8 (Wave 2: BIO + DMVR + OBMC) ----
    TestCase(
        name="m8_8bit_bio_dmvr_rab_256x128",
        milestone="m8",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--bio", "1", "--dmvr", "1", "--esao", "0", "--alf", "0", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m8_10bit_bio_dmvr_bgc_rab_256x128",
        milestone="m8",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--bio", "1", "--dmvr", "1", "--bgc", "1", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m8_8bit_obmc_multipatch_512x256",
        milestone="m8",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--obmc", "1", "--patch-cols", "2", "--patch-rows", "2", "--threads", "4", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m8_10bit_obmc_cudqp_nonlcu_192x144",
        milestone="m8",
        profile="0x32",
        bit_depth=10,
        width=192,
        height=144,
        frames=4,
        qp=30,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--obmc", "1", "--cudqp", "1", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m8_8bit_w2_kitchen_sink_rab_512x256",
        milestone="m8",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--bgc", "1", "--bio", "1", "--dmvr", "1", "--obmc", "1", "--amvr", "1", "--umve", "1", "--patch-cols", "2", "--patch-rows", "2", "--threads", "4", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m8_10bit_w2_kitchen_sink_rab_256x128",
        milestone="m8",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--bgc", "1", "--bio", "1", "--dmvr", "1", "--obmc", "1", "--amvr", "1", "--umve", "1", "--intra-period", "32", "--gop", "4"],
    ),
    # ---- Milestone 8 (Wave 3: ISC / SP Ordinary String) ----
    TestCase(
        name="m8_8bit_isc_only_ai_scc_256x128",
        milestone="m8",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=2,
        qp=26,
        pattern="scc",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--isc", "1", "--ibc", "0", "--dbf", "1", "--intra-period", "1", "--gop", "1"],
    ),
    TestCase(
        name="m8_8bit_isc_ibc_tune_scc_ai_256x128",
        milestone="m8",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=2,
        qp=26,
        pattern="scc",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--tune", "scc", "--intra-period", "1", "--gop", "1"],
    ),
    TestCase(
        name="m8_10bit_isc_ibc_nonlcu_ai_192x144",
        milestone="m8",
        profile="0x32",
        bit_depth=10,
        width=192,
        height=144,
        frames=2,
        qp=26,
        pattern="scc",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--isc", "1", "--ibc", "1", "--intra-period", "1", "--gop", "1"],
    ),
    TestCase(
        name="m8_8bit_isc_zlscc_single_pass_512x256",
        milestone="m8",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=6,
        qp=26,
        pattern="scc",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-ultrafast", "--tune", "zl-scc", "--threads", "4", "--intra-period", "32", "--gop", "1"],
    ),
    TestCase(
        name="m8_8bit_isc_multipatch_cudqp_lf_rab",
        milestone="m8",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=4,
        qp=26,
        pattern="scc",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--isc", "1", "--ibc", "1", "--cudqp", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--patch-cols", "2", "--patch-rows", "2", "--threads", "4", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m8_10bit_w3_kitchen_sink_rab_256x128",
        milestone="m8",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="scc",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--bgc", "1", "--bio", "1", "--dmvr", "1", "--obmc", "1", "--isc", "1", "--ibc", "1", "--amvr", "1", "--umve", "1", "--intra-period", "32", "--gop", "4"],
    ),
    # ---- Milestone 9 (Wave 1: Weight Quant + EMVR) ----
    TestCase(
        name="m9_w1_8bit_wq_default",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--wq", "1", "--wq-data-idx", "0", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m9_w1_10bit_wq_param_m1",
        milestone="m9",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "slow", "--wq", "1", "--wq-data-idx", "1", "--wq-model", "1", "--wq-param-idx", "1", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m9_w1_8bit_wq_seq_custom",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--wq", "1", "--wq-data-idx", "0", "--wq-seq-custom", "1", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m9_w1_8bit_wq_pic_custom",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--wq", "1", "--wq-data-idx", "2", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m9_w1_8bit_emvr_ldp",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="panning",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--emvr", "1", "--amvr", "1", "--intra-period", "32", "--gop", "1"],
    ),
    TestCase(
        name="m9_w1_8bit_emvr_rab",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=320,
        height=192,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--emvr", "1", "--amvr", "1", "--smvd", "1", "--bgc", "1", "--affine", "1", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m9_w1_10bit_wq_emvr_kitchen",
        milestone="m9",
        profile="0x32",
        bit_depth=10,
        width=192,
        height=144,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "slow", "--wq", "1", "--wq-data-idx", "1", "--wq-model", "2", "--wq-param-idx", "2", "--emvr", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--bgc", "1", "--bio", "1", "--dmvr", "1", "--obmc", "1", "--awp", "1", "--affine", "1", "--intra-period", "32", "--gop", "4"],
    ),
    # ---- Milestone 9 (Wave 2: ISC EVS/UBVS) ----
    TestCase(
        name="m9_w2_8bit_isc_evs_ai",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=4,
        qp=26,
        pattern="scc",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--isc", "1", "--isc-evs", "1", "--intra-period", "1", "--gop", "1"],
    ),
    TestCase(
        name="m9_w2_8bit_isc_evs_ibc_scc",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=4,
        qp=26,
        pattern="scc",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--tune", "scc", "--isc-evs", "1", "--intra-period", "1", "--gop", "1"],
    ),
    TestCase(
        name="m9_w2_10bit_isc_evs_nonlcu",
        milestone="m9",
        profile="0x32",
        bit_depth=10,
        width=192,
        height=144,
        frames=4,
        qp=26,
        pattern="scc",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--isc", "1", "--isc-evs", "1", "--ibc", "1", "--intra-period", "1", "--gop", "1"],
    ),
    TestCase(
        name="m9_w2_8bit_isc_evs_zlscc_sp",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=512,
        height=256,
        frames=4,
        qp=26,
        pattern="scc",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-ultrafast", "--tune", "zl-scc", "--isc-evs", "1", "--threads", "4", "--intra-period", "32", "--gop", "1"],
    ),
    TestCase(
        name="m9_w2_8bit_isc_evs_rab_lf",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="scc",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--isc", "1", "--isc-evs", "1", "--esao", "1", "--ccsao", "1", "--alf", "1", "--cudqp", "1", "--intra-period", "32", "--gop", "4"],
    ),
    TestCase(
        name="m9_w2_10bit_m9_kitchen_sink",
        milestone="m9",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=128,
        frames=5,
        qp=28,
        pattern="scc",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "slow", "--wq", "1", "--wq-data-idx", "1", "--wq-model", "1", "--wq-param-idx", "1", "--emvr", "1", "--isc", "1", "--isc-evs", "1", "--ibc", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--bgc", "1", "--bio", "1", "--dmvr", "1", "--obmc", "1", "--awp", "1", "--affine", "1", "--intra-period", "32", "--gop", "4"],
    ),
    # ---- 5.2.1: GOP-16 B-Pyramid + Scenecut + Dynamic Mini-GOP ----
    TestCase(
        name="opt521_8bit_gop16_rab",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=192,
        height=128,
        frames=33,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=64,
        gop_size=16,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--gop", "16", "--intra-period", "64", "--threads", "4"],
    ),
    TestCase(
        name="opt521_10bit_gop16_trailing",
        milestone="m9",
        profile="0x32",
        bit_depth=10,
        width=192,
        height=128,
        frames=25,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=64,
        gop_size=16,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--gop", "16", "--intra-period", "64", "--threads", "4"],
    ),
    TestCase(
        name="opt521_8bit_scenecut_rab_gop16",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=192,
        height=128,
        frames=24,
        qp=28,
        pattern="multiscene",
        gop_mode="rab",
        intra_period=64,
        gop_size=16,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--gop", "16", "--intra-period", "64", "--scenecut", "40", "--dynamic-gop", "1", "--threads", "4"],
    ),
    TestCase(
        name="opt521_8bit_scenecut_ldp_la0",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=192,
        height=128,
        frames=20,
        qp=28,
        pattern="multiscene",
        gop_mode="ldp",
        intra_period=64,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--gop", "1", "--intra-period", "64", "--scenecut", "40", "--lookahead", "0", "--threads", "2"],
    ),
    TestCase(
        name="opt521_8bit_scenecut_crf_cutree",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=192,
        height=128,
        frames=24,
        qp=28,
        pattern="multiscene",
        gop_mode="rab",
        intra_period=64,
        gop_size=8,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--gop", "8", "--intra-period", "64", "--crf", "26", "--cutree", "1", "--lookahead", "12", "--scenecut", "40", "--threads", "4"],
    ),
    # ---- 5.2.2: Spatial Variance AQ + Psy-RD / Psy-RDOQ ----
    TestCase(
        name="opt522_8bit_ai_vaq3_psy_dark",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=192,
        frames=2,
        qp=30,
        pattern="tex",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--aq-mode", "3", "--aq-strength", "1.2", "--psy-rd", "1.2", "--psy-rdoq", "1.0", "--intra-period", "1"],
    ),
    TestCase(
        name="opt522_10bit_rab_vaq2_psy_wqm_lf",
        milestone="m9",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=192,
        frames=9,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=8,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "slow", "--aq-mode", "2", "--psy-rd", "1.0", "--psy-rdoq", "0.8", "--wq", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--intra-period", "32", "--gop", "8"],
    ),
    TestCase(
        name="opt522_8bit_crf_cutree_vaq3_gop16_fpp",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=320,
        height=192,
        frames=17,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=16,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--crf", "26", "--cutree", "1", "--aq-mode", "3", "--psy-rd", "0.8", "--gop", "16", "--intra-period", "32", "--threads", "4"],
    ),
    TestCase(
        name="opt522_8bit_zl_cbr_vaq1_psy",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=192,
        frames=6,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "zl-medium", "--bitrate", "400", "--vbv-bufsize", "400", "--bbv-delay", "1", "--aq-mode", "1", "--psy-rd", "0.8", "--psy-rdoq", "0.5"],
    ),
    TestCase(
        name="opt522_8bit_tune_psnr_rab",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=192,
        frames=5,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "slow", "--tune", "psnr", "--intra-period", "32", "--gop", "4"],
    ),
    # ---- 5.2.3: 2-Pass VBR/ABR + Saturation-Adaptive Chroma QP ----
    TestCase(
        name="opt523_8bit_2pass_vbr_rab_gop8",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=320,
        height=192,
        frames=17,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=8,
        dbf=None,
        omit_legacy_defaults=True,
        check_bbv=True,
        pass1_extra_args=["--preset", "fast", "--bitrate", "350", "--gop", "8", "--intra-period", "32", "--bbv-delay", "1"],
        extra_args=["--preset", "medium", "--bitrate", "350", "--vbv-maxrate", "500", "--vbv-bufsize", "400", "--gop", "8", "--intra-period", "32", "--bbv-delay", "1", "--qcomp", "0.65"],
    ),
    TestCase(
        name="opt523_10bit_2pass_vbr_ldp_bbv",
        milestone="m9",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=192,
        frames=12,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=12,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        check_bbv=True,
        pass1_extra_args=["--preset", "fast", "--bitrate", "400", "--intra-period", "12", "--bbv-delay", "1"],
        extra_args=["--preset", "fast", "--bitrate", "400", "--vbv-maxrate", "450", "--vbv-bufsize", "400", "--intra-period", "12", "--bbv-delay", "1", "--qcomp", "0.60"],
    ),
    TestCase(
        name="opt523_8bit_2pass_crf_to_vbr_gop16",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=320,
        height=192,
        frames=17,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=16,
        dbf=None,
        omit_legacy_defaults=True,
        check_bbv=True,
        pass1_extra_args=["--preset", "fast", "--crf", "28", "--gop", "16", "--intra-period", "32"],
        extra_args=["--preset", "fast", "--bitrate", "300", "--gop", "16", "--intra-period", "32", "--bbv-delay", "1"],
    ),
    TestCase(
        name="opt523_8bit_chroma_qp_offset_adapt",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=192,
        frames=9,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--chroma-qp-offset", "-2", "--chroma-qp-adapt", "1", "--gop", "4", "--intra-period", "32"],
    ),
    TestCase(
        name="opt523_10bit_chroma_adapt_vivid_lf",
        milestone="m9",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=192,
        frames=9,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "slow", "--chroma-qp-offset", "-1", "--cb-qp-delta", "-3", "--chroma-qp-adapt", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--gop", "4", "--intra-period", "32"],
    ),
    # ---- 5.2.4: ALF/EALF DP Class Merge + Golomb Refinement + AlfHistory ----
    TestCase(
        name="opt524_8bit_lowbr_ealf_hist_gop16",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=320,
        height=192,
        frames=17,
        qp=40,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=16,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "slow", "--qp", "40", "--ealf", "1", "--esao", "1", "--ccsao", "1", "--gop", "16", "--intra-period", "32", "--threads", "4"],
    ),
    TestCase(
        name="opt524_10bit_ealf_hist_scenecut_rab",
        milestone="m9",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=192,
        frames=13,
        qp=36,
        pattern="moving",
        gop_mode="rab",
        intra_period=6,
        gop_size=4,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "slow", "--qp", "36", "--ealf", "1", "--esao", "1", "--ccsao", "1", "--chroma-qp-adapt", "1", "--gop", "4", "--intra-period", "6"],
    ),
    TestCase(
        name="opt524_8bit_alf9_lowbr_cbr_bbv",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=320,
        height=192,
        frames=17,
        qp=34,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=8,
        dbf=None,
        omit_legacy_defaults=True,
        check_bbv=True,
        extra_args=["--preset", "fast", "--bitrate", "160", "--vbv-bufsize", "200", "--bbv-delay", "1", "--alf", "1", "--ealf", "0", "--esao", "1", "--ccsao", "1", "--gop", "8", "--intra-period", "32"],
    ),
    # ---- 5.3.1: Lossless Single-Patch Row-MT + All-Intra Frame-MT ----
    TestCase(
        name="opt531_8bit_ldp_rowmt_1x1_lf",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=256,
        frames=9,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "medium", "--lcu", "64", "--row-mt", "1", "--patch-cols", "1", "--patch-rows", "1", "--threads", "4", "--esao", "1", "--ccsao", "1", "--alf", "1", "--intra-period", "32", "--gop", "1"],
    ),
    TestCase(
        name="opt531_10bit_zl_cbr_rowmt_1x1_bbv",
        milestone="m9",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=256,
        frames=9,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        check_bbv=True,
        extra_args=["--preset", "zl-medium", "--lcu", "64", "--row-mt", "1", "--patch-cols", "1", "--patch-rows", "1", "--threads", "4", "--bitrate", "400", "--vbv-bufsize", "400", "--bbv-delay", "1"],
    ),
    TestCase(
        name="opt531_8bit_ai_framemt_1x1_lf",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=192,
        frames=10,
        qp=28,
        pattern="moving",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--frame-threads", "1", "--row-mt", "1", "--patch-cols", "1", "--patch-rows", "1", "--threads", "4", "--esao", "1", "--alf", "1", "--intra-period", "1", "--gop", "1"],
    ),
    TestCase(
        name="opt531_8bit_scc_rowmt_1x1_ibc_isc",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=256,
        height=256,
        frames=5,
        qp=26,
        pattern="scc",
        gop_mode="ai",
        intra_period=1,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--tune", "scc", "--lcu", "64", "--row-mt", "1", "--frame-threads", "0", "--patch-cols", "1", "--patch-rows", "1", "--threads", "4", "--isc-evs", "1", "--intra-period", "1", "--gop", "1"],
    ),
    # ---- 5.3.2: Parallel Lookahead + Async I/O Prefetch/Writer ----
    TestCase(
        name="opt532_8bit_par_lookahead_cutree_aio",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=320,
        height=192,
        frames=17,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=8,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--crf", "26", "--cutree", "1", "--lookahead", "12", "--scenecut", "40", "--async-io", "1", "--gop", "8", "--intra-period", "32", "--threads", "4"],
    ),
    TestCase(
        name="opt532_10bit_par_lookahead_gop16_aio",
        milestone="m9",
        profile="0x32",
        bit_depth=10,
        width=256,
        height=192,
        frames=17,
        qp=28,
        pattern="moving",
        gop_mode="rab",
        intra_period=32,
        gop_size=16,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "fast", "--crf", "28", "--cutree", "1", "--lookahead", "8", "--async-io", "1", "--gop", "16", "--intra-period", "32", "--threads", "4"],
    ),
    TestCase(
        name="opt532_8bit_ultrafast_aio_640x384",
        milestone="m9",
        profile="0x30",
        bit_depth=8,
        width=640,
        height=384,
        frames=16,
        qp=28,
        pattern="moving",
        gop_mode="ldp",
        intra_period=32,
        gop_size=1,
        dbf=None,
        omit_legacy_defaults=True,
        extra_args=["--preset", "ultrafast", "--async-io", "1", "--intra-period", "32", "--gop", "1", "--threads", "4"],
    ),
]


def _toolchain_env(rustflags: Optional[str] = None) -> Dict[str, str]:
    env = os.environ.copy()
    prepend: List[str] = []
    if CARGO_BIN.is_dir():
        prepend.append(str(CARGO_BIN))
    if MINGW_BIN.is_dir():
        prepend.append(str(MINGW_BIN))
    if prepend:
        env["PATH"] = os.pathsep.join(prepend) + os.pathsep + env.get("PATH", "")
    if rustflags is not None:
        env["RUSTFLAGS"] = rustflags
    return env


def _mingw_env() -> Dict[str, str]:
    return _toolchain_env()


def build_project(run_tests: bool = True) -> Dict[str, Any]:
    """
    Build the pure safe Rust encoder with RUSTFLAGS='-D warnings' cargo build --release,
    and optionally execute cargo test --release.
    """
    env = _toolchain_env(rustflags="-D warnings")
    cargo_exe = shutil.which("cargo", path=env.get("PATH", "")) or str(CARGO_BIN / "cargo.exe")
    bcmd = [cargo_exe, "build", "--release"]
    bp = subprocess.run(bcmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    combined_build = (bp.stdout or "") + "\n" + (bp.stderr or "")
    warnings = [ln.strip() for ln in combined_build.splitlines() if "warning:" in ln.lower()]
    if bp.returncode != 0:
        return {
            "ok": False,
            "stage": "cargo build --release",
            "returncode": bp.returncode,
            "stdout": bp.stdout,
            "stderr": bp.stderr,
            "warnings": warnings,
            "test_stdout": "",
            "test_stderr": "",
        }

    test_stdout = ""
    test_stderr = ""
    if run_tests:
        tcmd = [cargo_exe, "test", "--release"]
        tp = subprocess.run(tcmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
        test_stdout = tp.stdout or ""
        test_stderr = tp.stderr or ""
        combined_test = test_stdout + "\n" + test_stderr
        warnings.extend(ln.strip() for ln in combined_test.splitlines() if "warning:" in ln.lower())
        if tp.returncode != 0:
            return {
                "ok": False,
                "stage": "cargo test --release",
                "returncode": tp.returncode,
                "stdout": test_stdout,
                "stderr": test_stderr,
                "warnings": warnings,
                "test_stdout": test_stdout,
                "test_stderr": test_stderr,
            }

    return {
        "ok": True,
        "stage": "cargo",
        "returncode": 0,
        "stdout": bp.stdout,
        "stderr": bp.stderr,
        "warnings": warnings,
        "test_stdout": test_stdout,
        "test_stderr": test_stderr,
    }


def find_encoder_binary(explicit: Optional[str] = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Encoder binary not found: {explicit}")
    candidates = [
        REPO_ROOT / "target" / "release" / "avs3enc.exe",
        REPO_ROOT / "target" / "release" / "avs3enc",
        REPO_ROOT / "target" / "debug" / "avs3enc.exe",
        REPO_ROOT / "target" / "debug" / "avs3enc",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"Rust encoder binary not found at {REPO_ROOT / 'target' / 'release' / 'avs3enc.exe'}. "
        "Run with --build first."
    )


def probe_encoder_help(enc_bin: Path) -> str:
    try:
        proc = subprocess.run([str(enc_bin), "--help"], capture_output=True, text=True, timeout=10, env=_mingw_env())
        return (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return ""


def build_encoder_cmd(
    enc_bin: Path,
    tc: TestCase,
    in_yuv: Path,
    out_bs: Path,
    rec_yuv: Path,
    help_text: str,
    global_extra: List[str],
) -> List[str]:
    """
    Construct encoder CLI command adapting cleanly to app/main.c options.
    """
    cmd = [
        str(enc_bin),
        "-i", str(in_yuv),
        "-o", str(out_bs),
        "-r", str(rec_yuv),
        "-w", str(tc.width),
        "-h", str(tc.height),
        "-d", str(tc.bit_depth),
        "-f", str(tc.frames),
        "--qp", str(tc.qp),
    ]
    if "--profile" in help_text:
        cmd.extend(["--profile", tc.profile])
    if not tc.omit_legacy_defaults:
        if "--intra-period" in help_text:
            cmd.extend(["--intra-period", str(tc.intra_period)])
        if "--gop" in help_text:
            cmd.extend(["--gop", str(tc.gop_size)])
        if tc.dbf is not None and "--dbf" in help_text:
            cmd.extend(["--dbf", str(tc.dbf)])
        if tc.patch_cols > 1 and "--patch-cols" in help_text:
            cmd.extend(["--patch-cols", str(tc.patch_cols)])
        if tc.cudqp and "--cudqp" in help_text:
            cmd.extend(["--cudqp", str(tc.cudqp)])
        if tc.enable_m3_tools:
            # Enable supported M3 optional tool CLI switches if advertised by --help
            for opt in ("--tscpm", "--ist", "--sbt", "--esao", "--ealf"):
                if opt in help_text:
                    cmd.extend([opt, "1"])

    cmd.extend(tc.extra_args)
    cmd.extend(global_extra)
    return cmd


def _generate_case_yuv(out_path: Path, width: int, height: int, frames: int, bit_depth: int, pattern: str) -> None:
    if pattern != "multiscene":
        generate_yuv(out_path, width, height, frames, bit_depth, pattern)
        return
    # Deterministic 3-scene sequence (sharp luminance/texture cuts at frames 7 & 18 for 20-24f sequences)
    cuts = (7, 18)
    cw, ch = width // 2, height // 2
    y_sz, c_sz = width * height, cw * ch
    with open(out_path, "wb") as fp:
        for f in range(frames):
            scene = sum(1 for c in cuts if f >= c) % 3
            y_buf = bytearray(y_sz)
            if scene == 0:
                for y in range(height):
                    row = y * width
                    base = 40 + ((y * 3 + f * 5) % 80)
                    for x in range(width):
                        y_buf[row + x] = (base + ((x + f * 2) % 32)) & 0xFF
                u_val, v_val = 160, 90
            elif scene == 1:
                for y in range(height):
                    row = y * width
                    by = ((y + f * 3) // 16) & 1
                    for x in range(width):
                        bx = ((x + f * 4) // 16) & 1
                        y_buf[row + x] = 220 if (bx ^ by) else 150
                u_val, v_val = 80, 190
            else:
                for y in range(height):
                    row = y * width
                    for x in range(width):
                        y_buf[row + x] = (70 + ((x * 2 - y * 2 + f * 7) % 140)) & 0xFF
                u_val, v_val = 135, 110
            if bit_depth == 8:
                fp.write(y_buf)
                fp.write(bytes([u_val]) * c_sz)
                fp.write(bytes([v_val]) * c_sz)
            else:
                sh = bit_depth - 8
                fp.write(b"".join((v << sh).to_bytes(2, "little") for v in y_buf))
                fp.write((u_val << sh).to_bytes(2, "little") * c_sz)
                fp.write((v_val << sh).to_bytes(2, "little") * c_sz)


def fmt_psnr(val: float) -> str:
    if math.isinf(val):
        return "inf"
    return f"{val:.2f}"


def run_case(
    tc: TestCase,
    enc_bin: Path,
    help_text: str,
    work_root: Path,
    fps: float,
    timeout: int,
    check_bbv: bool,
    global_extra: List[str],
) -> Dict[str, Any]:
    case_dir = work_root / tc.name
    case_dir.mkdir(parents=True, exist_ok=True)
    in_yuv = case_dir / "input.yuv"
    out_bs = case_dir / "stream.avs3"
    rec_yuv = case_dir / "recon.yuv"
    dec_yuv = case_dir / "dec.yuv"
    rep_json = case_dir / "report.json"

    for p in (out_bs, rec_yuv, dec_yuv, rep_json):
        if p.exists():
            p.unlink()

    _generate_case_yuv(in_yuv, tc.width, tc.height, tc.frames, tc.bit_depth, tc.pattern)

    enc_cmd = build_encoder_cmd(enc_bin, tc, in_yuv, out_bs, rec_yuv, help_text, global_extra)
    if tc.pass1_extra_args is not None:
        stats_file = case_dir / "2pass.log"
        if stats_file.exists():
            stats_file.unlink()
        p1_bs = case_dir / "pass1.avs3"
        p1_rec = case_dir / "pass1_recon.yuv"
        p1_cmd = [
            str(enc_bin),
            "-i", str(in_yuv),
            "-o", str(p1_bs),
            "-r", str(p1_rec),
            "-w", str(tc.width),
            "-h", str(tc.height),
            "-d", str(tc.bit_depth),
            "-f", str(tc.frames),
            "--qp", str(tc.qp),
        ]
        if "--profile" in help_text:
            p1_cmd.extend(["--profile", tc.profile])
        p1_cmd.extend(tc.pass1_extra_args)
        p1_cmd.extend(["--pass", "1", "--stats", str(stats_file)])
        p1_cmd.extend(global_extra)
        try:
            p1_proc = subprocess.run(p1_cmd, capture_output=True, text=True, timeout=timeout, env=_mingw_env())
        except subprocess.TimeoutExpired:
            return {
                "case": tc.name,
                "tc": dataclasses.asdict(tc),
                "passed": False,
                "fail_reasons": [f"Pass 1 timed out after {timeout}s"],
                "enc_cmd": p1_cmd,
            }
        if p1_proc.returncode != 0 or not stats_file.is_file() or stats_file.stat().st_size == 0:
            return {
                "case": tc.name,
                "tc": dataclasses.asdict(tc),
                "passed": False,
                "fail_reasons": [f"Pass 1 failed (rc={p1_proc.returncode}, stats_ok={stats_file.is_file() and stats_file.stat().st_size > 0})"],
                "enc_cmd": p1_cmd,
                "enc_stderr": (p1_proc.stderr or "")[-2000:],
            }
        enc_cmd.extend(["--pass", "2", "--stats", str(stats_file)])

    t0 = time.perf_counter()
    try:
        enc_proc = subprocess.run(enc_cmd, capture_output=True, text=True, timeout=timeout, env=_mingw_env())
    except subprocess.TimeoutExpired:
        return {
            "case": tc.name,
            "tc": dataclasses.asdict(tc),
            "passed": False,
            "fail_reasons": [f"Encoder timed out after {timeout}s"],
            "enc_cmd": enc_cmd,
        }
    enc_sec = time.perf_counter() - t0

    result: Dict[str, Any] = {
        "case": tc.name,
        "tc": dataclasses.asdict(tc),
        "enc_cmd": enc_cmd,
        "enc_rc": enc_proc.returncode,
        "enc_sec": round(enc_sec, 3),
        "enc_stdout": (enc_proc.stdout or "")[-2000:],
        "enc_stderr": (enc_proc.stderr or "")[-2000:],
        "passed": False,
        "fail_reasons": [],
    }

    if enc_proc.returncode != 0:
        result["fail_reasons"].append(f"Encoder exited with code {enc_proc.returncode}")
        return result
    if not out_bs.is_file() or out_bs.stat().st_size == 0:
        result["fail_reasons"].append("Encoder did not produce non-empty bitstream")
        return result

    bs_info = inspect_bitstream(out_bs)
    result["bitstream"] = bs_info
    bs_bytes = bs_info["total_bytes"]
    result["bitrate_kbps"] = round((bs_bytes * 8.0 * fps / tc.frames) / 1000.0, 2)

    # STRICT validation ONLY: NEVER pass --allow-hpm-dummy-hdr / --allow-main / --no-md5!
    val_cmd = [
        sys.executable,
        str(VALIDATOR_PY),
        str(out_bs),
        "-o",
        str(dec_yuv),
        "--json",
        str(rep_json),
    ]
    if check_bbv:
        val_cmd.append("--bbv")

    try:
        val_proc = subprocess.run(val_cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        result["fail_reasons"].append(f"Validator timed out after {timeout}s")
        return result

    result["val_rc"] = val_proc.returncode
    result["val_stdout"] = (val_proc.stdout or "")[-3000:]
    result["val_stderr"] = (val_proc.stderr or "")[-1500:]

    report: Dict[str, Any] = {}
    if rep_json.is_file():
        report = json.loads(rep_json.read_text(encoding="utf-8"))
    result["report"] = report

    val_err = report.get("error_count", -1)
    val_warn = report.get("warning_count", -1)
    val_verdict = report.get("verdict", "MISSING")
    dec_frames = report.get("summary", {}).get("frames", 0)
    md5_failed = report.get("summary", {}).get("md5_failed", 0)
    peak_patches = report.get("summary", {}).get("peak_patches", 0)

    if val_proc.returncode != 0 or val_verdict != "PASS":
        result["fail_reasons"].append(f"Validator FAIL (rc={val_proc.returncode}, verdict={val_verdict})")
    if val_err != 0:
        result["fail_reasons"].append(f"Validator errors={val_err} (must be 0)")
    if val_warn != 0:
        result["fail_reasons"].append(f"Validator warnings={val_warn} (strict bar requires 0)")
    if dec_frames != tc.frames:
        result["fail_reasons"].append(f"Decoded frame count {dec_frames} != expected {tc.frames}")
    if md5_failed != 0:
        result["fail_reasons"].append(f"MD5 mismatch on {md5_failed} frame(s)")
    if not report.get("framing", {}).get("has_seq_end", False):
        result["fail_reasons"].append("Missing sequence end code (00 00 01 B1)")

    # Byte-exact YUV check
    if not rec_yuv.is_file():
        result["fail_reasons"].append("Encoder did not output recon.yuv")
        yuv_cmp = {"exact": False, "error": "missing recon.yuv"}
    elif not dec_yuv.is_file():
        result["fail_reasons"].append("Validator did not output dec.yuv")
        yuv_cmp = {"exact": False, "error": "missing dec.yuv"}
    else:
        yuv_cmp = compare_yuv_exact(rec_yuv, dec_yuv, tc.width, tc.height, tc.bit_depth, expected_frames=tc.frames)
        if not yuv_cmp["exact"]:
            fd = yuv_cmp.get("first_diff")
            if fd:
                result["fail_reasons"].append(
                    f"Recon!=Dec ({yuv_cmp['diff_bytes']}B / {yuv_cmp['diff_samples']} samples diff, max={yuv_cmp['max_abs_diff']}); "
                    f"first diff f={fd['frame']} {fd['plane']}({fd['x']},{fd['y']}) [LCU({fd['lcu_col']},{fd['lcu_row']})+{fd['in_lcu_x']},{fd['in_lcu_y']}]: "
                    f"enc={fd['enc_val']} dec={fd['dec_val']}"
                )
            else:
                result["fail_reasons"].append(f"Recon!=Dec ({yuv_cmp.get('size_note') or yuv_cmp.get('error')})")
    result["yuv_cmp"] = yuv_cmp

    # PSNR against original input
    if rec_yuv.is_file():
        try:
            psnr = compute_psnr(in_yuv, rec_yuv, tc.width, tc.height, tc.bit_depth)
            result["psnr"] = psnr
        except Exception as exc:
            result["psnr_error"] = str(exc)

    # Inter compression check (M2+)
    if tc.check_inter_ratio and tc.frames > 1:
        inter_cnt = bs_info["inter_count"]
        avg_i = bs_info["avg_i_bytes"]
        avg_inter = bs_info["avg_inter_bytes"]
        if inter_cnt == 0:
            result["fail_reasons"].append("No Inter (0xB6) frames found in Inter test case")
        elif avg_i > 0:
            ratio = avg_inter / avg_i
            result["inter_to_i_ratio"] = round(ratio, 3)
            if ratio > tc.max_inter_to_i_ratio:
                result["fail_reasons"].append(
                    f"Inter frames not compressing enough: avg_inter={avg_inter:.1f}B vs avg_I={avg_i:.1f}B (ratio={ratio:.2f} > {tc.max_inter_to_i_ratio})"
                )

    # Multi-patch check (M3)
    if tc.min_patches > 1 and peak_patches < tc.min_patches:
        result["fail_reasons"].append(f"peak_patches={peak_patches} < expected {tc.min_patches}")

    # Repeat-headers check (M4)
    if tc.min_sqh_count > 1:
        sqh_cnt = bs_info.get("counts", {}).get("sqh", 0)
        if sqh_cnt < tc.min_sqh_count:
            result["fail_reasons"].append(f"SQH count={sqh_cnt} < expected {tc.min_sqh_count}")

    # BBV check when requested (M4/M6 CBR: direct Appendix C Eq. C.2 + validator bbv_valid_frames)
    if check_bbv or tc.check_bbv:
        bbv_valid = report.get("summary", {}).get("bbv_valid_frames", 0)
        sqh_line = (report.get("sqh") or [""])[0]
        m_br = re.search(r"bitrate=(\d+)", sqh_line)
        m_bbs = re.search(r"bbs=(\d+)", sqh_line)
        r_max_bps = float(m_br.group(1)) if m_br else 2_000_000.0
        bbs_bits = float(m_bbs.group(1)) if m_bbs else 2_015_232.0
        eq_c2 = verify_appendix_c_bbv(out_bs, r_max_bps, bbs_bits, fps)
        result["bbv_eq_c2"] = eq_c2
        if tc.require_bbv_ran:
            if bbv_valid != tc.frames:
                result["fail_reasons"].append(f"bbv_valid_frames={bbv_valid} != {tc.frames}")
            if not eq_c2.get("passed"):
                result["fail_reasons"].append(f"Appendix C Eq.(C.2) BBV failed: {eq_c2.get('reason')}")
        elif not eq_c2.get("passed") and bbv_valid > 0:
            result["fail_reasons"].append(f"Appendix C Eq.(C.2) BBV failed: {eq_c2.get('reason')}")

    result["passed"] = len(result["fail_reasons"]) == 0
    return result


def run_m4_equivalence_checks(enc_bin: Path, work_root: Path, timeout: int) -> List[Dict[str, Any]]:
    """
    Verify M4 determinism invariants:
      1. SIMD bit-exactness: --simd 1 vs --simd 0 -> 0 differing bytes (bitstream + recon YUV)
      2. Multi-Patch MT determinism: --threads 1 vs --threads 8 -> 0 differing bytes (bitstream + recon YUV)
    """
    eq_dir = work_root / "_m4_equiv"
    eq_dir.mkdir(parents=True, exist_ok=True)
    checks: List[Dict[str, Any]] = []

    def _run_pair(name: str, w: int, h: int, f: int, bd: int, pat: str, args_a: List[str], args_b: List[str]) -> Dict[str, Any]:
        in_yuv = eq_dir / f"{name}_in.yuv"
        _generate_case_yuv(in_yuv, w, h, f, bd, pat)
        bs_a, rec_a = eq_dir / f"{name}_a.avs3", eq_dir / f"{name}_a_rec.yuv"
        bs_b, rec_b = eq_dir / f"{name}_b.avs3", eq_dir / f"{name}_b_rec.yuv"
        for p in (bs_a, rec_a, bs_b, rec_b):
            if p.exists():
                p.unlink()
        base = ["-i", str(in_yuv), "-w", str(w), "-h", str(h), "-d", str(bd), "-f", str(f), "--qp", "28"]
        pa = subprocess.run([str(enc_bin)] + base + ["-o", str(bs_a), "-r", str(rec_a)] + args_a,
                            env=_toolchain_env(), capture_output=True, text=True, timeout=timeout)
        pb = subprocess.run([str(enc_bin)] + base + ["-o", str(bs_b), "-r", str(rec_b)] + args_b,
                            env=_toolchain_env(), capture_output=True, text=True, timeout=timeout)
        ok = (pa.returncode == 0 and pb.returncode == 0 and bs_a.is_file() and bs_b.is_file()
              and rec_a.is_file() and rec_b.is_file()
              and bs_a.read_bytes() == bs_b.read_bytes()
              and rec_a.read_bytes() == rec_b.read_bytes())
        detail = "EXACT (0B diff bitstream + recon)" if ok else (
            f"rc=({pa.returncode},{pb.returncode}), bs_eq={bs_a.exists() and bs_b.exists() and bs_a.read_bytes()==bs_b.read_bytes()}, "
            f"rec_eq={rec_a.exists() and rec_b.exists() and rec_a.read_bytes()==rec_b.read_bytes()}"
        )
        return {"name": name, "passed": ok, "detail": detail}

    checks.append(_run_pair(
        "simd1_vs_simd0_8b_rab", 256, 128, 5, 8, "moving",
        ["--preset", "fast", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_10b_ldp", 256, 128, 4, 10, "moving",
        ["--preset", "zl-fast", "--threads", "1", "--simd", "1"],
        ["--preset", "zl-fast", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt8_multipatch_512x256", 512, 256, 4, 8, "multipatch",
        ["--preset", "zl-fast", "--patch-cols", "2", "--threads", "1", "--simd", "1"],
        ["--preset", "zl-fast", "--patch-cols", "2", "--threads", "8", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt8_zlscc_512x256", 512, 256, 4, 8, "scc",
        ["--preset", "zl-veryfast", "--tune", "zl-scc", "--patch-cols", "2", "--threads", "1", "--simd", "1"],
        ["--preset", "zl-veryfast", "--tune", "zl-scc", "--patch-cols", "2", "--threads", "8", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_scc_8b", 256, 128, 4, 8, "scc",
        ["--preset", "fast", "--tune", "scc", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--tune", "scc", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_m6_rab_all_avx2", 256, 128, 5, 8, "moving",
        ["--preset", "fast", "--crf", "26", "--cutree", "1", "--dbf", "1", "--tscpm", "1", "--ist", "1", "--sbt", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--crf", "26", "--cutree", "1", "--dbf", "1", "--tscpm", "1", "--ist", "1", "--sbt", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt8_m6_single_pass_bbv", 512, 256, 6, 8, "moving",
        ["--preset", "zl-ultrafast", "--patch-cols", "2", "--bitrate", "600", "--vbv-bufsize", "400", "--bbv-delay", "1", "--threads", "1", "--simd", "1"],
        ["--preset", "zl-ultrafast", "--patch-cols", "2", "--bitrate", "600", "--vbv-bufsize", "400", "--bbv-delay", "1", "--threads", "8", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt8_m6_crf_cutree", 512, 256, 8, 8, "moving",
        ["--preset", "fast", "--crf", "26", "--cutree", "1", "--lookahead", "8", "--intra-period", "32", "--gop", "4", "--patch-cols", "2", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--crf", "26", "--cutree", "1", "--lookahead", "8", "--intra-period", "32", "--gop", "4", "--patch-cols", "2", "--threads", "8", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_m7_rdoq_smvd", 256, 128, 5, 8, "moving",
        ["--preset", "medium", "--rdoq", "1", "--smvd", "1", "--amvr", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "medium", "--rdoq", "1", "--smvd", "1", "--amvr", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt4_m7_rdoq_smvd", 512, 256, 5, 8, "moving",
        ["--preset", "medium", "--rdoq", "1", "--smvd", "1", "--amvr", "1", "--patch-cols", "2", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "medium", "--rdoq", "1", "--smvd", "1", "--amvr", "1", "--patch-cols", "2", "--intra-period", "32", "--gop", "4", "--threads", "4", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_m7_w2_esao_ealf", 256, 128, 5, 8, "moving",
        ["--preset", "medium", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ealf", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "medium", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ealf", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt4_m7_w2_esao_ealf", 512, 256, 5, 8, "moving",
        ["--preset", "fast", "--esao", "1", "--ealf", "1", "--patch-cols", "2", "--patch-rows", "2", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--esao", "1", "--ealf", "1", "--patch-cols", "2", "--patch-rows", "2", "--intra-period", "32", "--gop", "4", "--threads", "4", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_m7_w3_route_a_full", 256, 128, 5, 8, "moving",
        ["--preset", "fast", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--amvr", "1", "--umve", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--amvr", "1", "--umve", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt4_m7_w3_route_a_full", 512, 256, 5, 8, "moving",
        ["--preset", "fast", "--esao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--patch-cols", "2", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--esao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--patch-cols", "2", "--intra-period", "32", "--gop", "4", "--threads", "4", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_m8_w1_ccsao_bgc", 256, 128, 5, 8, "moving",
        ["--preset", "fast", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--bgc", "1", "--amvr", "1", "--umve", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--bgc", "1", "--amvr", "1", "--umve", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt4_m8_w1_ccsao_bgc", 512, 256, 5, 8, "moving",
        ["--preset", "fast", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--bgc", "1", "--patch-cols", "2", "--patch-rows", "2", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--bgc", "1", "--patch-cols", "2", "--patch-rows", "2", "--intra-period", "32", "--gop", "4", "--threads", "4", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_m8_w2_bio_dmvr_obmc", 256, 128, 5, 8, "moving",
        ["--preset", "fast", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--bgc", "1", "--bio", "1", "--dmvr", "1", "--obmc", "1", "--amvr", "1", "--umve", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--rdoq", "1", "--smvd", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--awp", "1", "--affine", "1", "--bgc", "1", "--bio", "1", "--dmvr", "1", "--obmc", "1", "--amvr", "1", "--umve", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt4_m8_w2_bio_dmvr_obmc", 512, 256, 5, 8, "moving",
        ["--preset", "fast", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--bgc", "1", "--bio", "1", "--dmvr", "1", "--obmc", "1", "--patch-cols", "2", "--patch-rows", "2", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--bgc", "1", "--bio", "1", "--dmvr", "1", "--obmc", "1", "--patch-cols", "2", "--patch-rows", "2", "--intra-period", "32", "--gop", "4", "--threads", "4", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_m8_w3_isc_scc", 256, 128, 4, 8, "scc",
        ["--preset", "fast", "--tune", "scc", "--rdoq", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--tune", "scc", "--rdoq", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt4_m8_w3_isc_scc", 512, 256, 4, 8, "scc",
        ["--preset", "fast", "--tune", "scc", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--patch-cols", "2", "--patch-rows", "2", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--tune", "scc", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--patch-cols", "2", "--patch-rows", "2", "--intra-period", "32", "--gop", "4", "--threads", "4", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_m9_w1_wq_emvr", 256, 128, 5, 8, "moving",
        ["--preset", "medium", "--wq", "1", "--wq-data-idx", "1", "--wq-model", "1", "--wq-param-idx", "1", "--emvr", "1", "--amvr", "1", "--smvd", "1", "--bgc", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "medium", "--wq", "1", "--wq-data-idx", "1", "--wq-model", "1", "--wq-param-idx", "1", "--emvr", "1", "--amvr", "1", "--smvd", "1", "--bgc", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt4_m9_w1_wq_emvr_512x256", 512, 256, 5, 8, "moving",
        ["--preset", "fast", "--wq", "1", "--wq-data-idx", "1", "--wq-model", "2", "--wq-param-idx", "2", "--emvr", "1", "--amvr", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--patch-cols", "2", "--patch-rows", "2", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--wq", "1", "--wq-data-idx", "1", "--wq-model", "2", "--wq-param-idx", "2", "--emvr", "1", "--amvr", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--patch-cols", "2", "--patch-rows", "2", "--intra-period", "32", "--gop", "4", "--threads", "4", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_m9_w2_isc_evs", 256, 128, 4, 8, "scc",
        ["--preset", "fast", "--tune", "scc", "--isc-evs", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--tune", "scc", "--isc-evs", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt4_m9_w2_isc_evs_512x256", 512, 256, 4, 8, "scc",
        ["--preset", "fast", "--tune", "scc", "--isc-evs", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--patch-cols", "2", "--patch-rows", "2", "--intra-period", "32", "--gop", "4", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--tune", "scc", "--isc-evs", "1", "--esao", "1", "--ccsao", "1", "--ealf", "1", "--patch-cols", "2", "--patch-rows", "2", "--intra-period", "32", "--gop", "4", "--threads", "4", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt8_opt521_gop16_fpp", 256, 128, 17, 8, "moving",
        ["--preset", "fast", "--gop", "16", "--patch-cols", "1", "--patch-rows", "1", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--gop", "16", "--patch-cols", "1", "--patch-rows", "1", "--threads", "8", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_opt521_scenecut", 192, 128, 24, 8, "multiscene",
        ["--preset", "fast", "--gop", "16", "--scenecut", "40", "--crf", "26", "--cutree", "1", "--lookahead", "8", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--gop", "16", "--scenecut", "40", "--crf", "26", "--cutree", "1", "--lookahead", "8", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_opt522_vaq3_psy", 256, 128, 9, 8, "moving",
        ["--preset", "slow", "--aq-mode", "3", "--psy-rd", "1.2", "--psy-rdoq", "1.0", "--wq", "1", "--gop", "8", "--intra-period", "32", "--threads", "1", "--simd", "1"],
        ["--preset", "slow", "--aq-mode", "3", "--psy-rd", "1.2", "--psy-rdoq", "1.0", "--wq", "1", "--gop", "8", "--intra-period", "32", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt8_opt522_vaq3_psy_fpp", 256, 128, 9, 8, "moving",
        ["--preset", "medium", "--aq-mode", "3", "--psy-rd", "1.0", "--psy-rdoq", "0.8", "--gop", "8", "--intra-period", "32", "--patch-cols", "1", "--patch-rows", "1", "--threads", "1", "--simd", "1"],
        ["--preset", "medium", "--aq-mode", "3", "--psy-rd", "1.0", "--psy-rdoq", "0.8", "--gop", "8", "--intra-period", "32", "--patch-cols", "1", "--patch-rows", "1", "--threads", "8", "--simd", "1"],
    ))

    def _run_2pass_pair(name: str, w: int, h: int, f: int, bd: int, pat: str, args_a: List[str], args_b: List[str]) -> Dict[str, Any]:
        in_yuv = eq_dir / f"{name}_in.yuv"
        _generate_case_yuv(in_yuv, w, h, f, bd, pat)
        res = []
        for tag, args in (("a", args_a), ("b", args_b)):
            st = eq_dir / f"{name}_{tag}.log"
            bs1, rec1 = eq_dir / f"{name}_{tag}_p1.avs3", eq_dir / f"{name}_{tag}_p1.yuv"
            bs2, rec2 = eq_dir / f"{name}_{tag}_p2.avs3", eq_dir / f"{name}_{tag}_p2.yuv"
            for p in (st, bs1, rec1, bs2, rec2):
                if p.exists():
                    p.unlink()
            base = ["-i", str(in_yuv), "-w", str(w), "-h", str(h), "-d", str(bd), "-f", str(f), "--qp", "28"]
            p1 = subprocess.run([str(enc_bin)] + base + ["-o", str(bs1), "-r", str(rec1)] + args + ["--pass", "1", "--stats", str(st)],
                                env=_toolchain_env(), capture_output=True, text=True, timeout=timeout)
            p2 = subprocess.run([str(enc_bin)] + base + ["-o", str(bs2), "-r", str(rec2)] + args + ["--pass", "2", "--stats", str(st)],
                                env=_toolchain_env(), capture_output=True, text=True, timeout=timeout)
            res.append((p1.returncode, p2.returncode, st, bs2, rec2))
        a, b = res
        ok = (
            a[0] == 0 and a[1] == 0 and b[0] == 0 and b[1] == 0
            and a[2].is_file() and b[2].is_file() and a[2].read_bytes() == b[2].read_bytes()
            and a[3].is_file() and b[3].is_file() and a[3].read_bytes() == b[3].read_bytes()
            and a[4].is_file() and b[4].is_file() and a[4].read_bytes() == b[4].read_bytes()
        )
        detail = "EXACT (0B diff stats + bitstream + recon)" if ok else (
            f"rc=(a:{a[0]}/{a[1]}, b:{b[0]}/{b[1]}), "
            f"stats_eq={a[2].exists() and b[2].exists() and a[2].read_bytes()==b[2].read_bytes()}, "
            f"bs_eq={a[3].exists() and b[3].exists() and a[3].read_bytes()==b[3].read_bytes()}, "
            f"rec_eq={a[4].exists() and b[4].exists() and a[4].read_bytes()==b[4].read_bytes()}"
        )
        return {"name": name, "passed": ok, "detail": detail}

    checks.append(_run_2pass_pair(
        "simd1_vs_simd0_opt523_2pass_chroma", 256, 128, 9, 8, "moving",
        ["--preset", "medium", "--bitrate", "350", "--chroma-qp-adapt", "1", "--gop", "4", "--intra-period", "32", "--threads", "1", "--simd", "1"],
        ["--preset", "medium", "--bitrate", "350", "--chroma-qp-adapt", "1", "--gop", "4", "--intra-period", "32", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_2pass_pair(
        "mt1_vs_mt4_opt523_2pass_chroma", 256, 128, 9, 8, "moving",
        ["--preset", "fast", "--bitrate", "350", "--chroma-qp-adapt", "1", "--gop", "8", "--intra-period", "32", "--patch-cols", "2", "--patch-rows", "1", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--bitrate", "350", "--chroma-qp-adapt", "1", "--gop", "8", "--intra-period", "32", "--patch-cols", "2", "--patch-rows", "1", "--threads", "4", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_opt524_ealf_hist_lowbr", 256, 128, 9, 8, "moving",
        ["--preset", "slow", "--qp", "38", "--ealf", "1", "--esao", "1", "--ccsao", "1", "--chroma-qp-adapt", "1", "--gop", "8", "--intra-period", "32", "--threads", "1", "--simd", "1"],
        ["--preset", "slow", "--qp", "38", "--ealf", "1", "--esao", "1", "--ccsao", "1", "--chroma-qp-adapt", "1", "--gop", "8", "--intra-period", "32", "--threads", "1", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt8_opt524_ealf_hist_fpp", 256, 128, 9, 8, "moving",
        ["--preset", "slow", "--qp", "38", "--ealf", "1", "--esao", "1", "--ccsao", "1", "--chroma-qp-adapt", "1", "--gop", "8", "--intra-period", "32", "--patch-cols", "1", "--patch-rows", "1", "--threads", "1", "--simd", "1"],
        ["--preset", "slow", "--qp", "38", "--ealf", "1", "--esao", "1", "--ccsao", "1", "--chroma-qp-adapt", "1", "--gop", "8", "--intra-period", "32", "--patch-cols", "1", "--patch-rows", "1", "--threads", "8", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt8_opt531_ldp_rowmt_1x1", 256, 256, 8, 8, "moving",
        ["--preset", "medium", "--lcu", "64", "--row-mt", "1", "--patch-cols", "1", "--patch-rows", "1", "--esao", "1", "--ccsao", "1", "--alf", "1", "--intra-period", "32", "--gop", "1", "--threads", "1", "--simd", "1"],
        ["--preset", "medium", "--lcu", "64", "--row-mt", "1", "--patch-cols", "1", "--patch-rows", "1", "--esao", "1", "--ccsao", "1", "--alf", "1", "--intra-period", "32", "--gop", "1", "--threads", "8", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt8_opt531_ai_framemt_1x1", 256, 192, 10, 8, "moving",
        ["--preset", "fast", "--frame-threads", "1", "--row-mt", "1", "--patch-cols", "1", "--patch-rows", "1", "--esao", "1", "--alf", "1", "--intra-period", "1", "--gop", "1", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--frame-threads", "1", "--row-mt", "1", "--patch-cols", "1", "--patch-rows", "1", "--esao", "1", "--alf", "1", "--intra-period", "1", "--gop", "1", "--threads", "8", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_opt531_rowmt_framemt", 256, 256, 8, 8, "moving",
        ["--preset", "medium", "--lcu", "64", "--row-mt", "1", "--frame-threads", "1", "--patch-cols", "1", "--patch-rows", "1", "--gop", "4", "--intra-period", "32", "--threads", "4", "--simd", "1"],
        ["--preset", "medium", "--lcu", "64", "--row-mt", "1", "--frame-threads", "1", "--patch-cols", "1", "--patch-rows", "1", "--gop", "4", "--intra-period", "32", "--threads", "4", "--simd", "0"],
    ))
    checks.append(_run_pair(
        "aio1_vs_aio0_opt532_rab_md5", 320, 192, 17, 8, "moving",
        ["--preset", "fast", "--crf", "26", "--cutree", "1", "--lookahead", "8", "--gop", "8", "--intra-period", "32", "--threads", "4", "--async-io", "1"],
        ["--preset", "fast", "--crf", "26", "--cutree", "1", "--lookahead", "8", "--gop", "8", "--intra-period", "32", "--threads", "4", "--async-io", "0"],
    ))
    checks.append(_run_pair(
        "mt1_vs_mt8_opt532_par_lookahead_cutree", 320, 192, 17, 8, "moving",
        ["--preset", "fast", "--crf", "26", "--cutree", "1", "--lookahead", "12", "--scenecut", "40", "--gop", "8", "--intra-period", "32", "--patch-cols", "1", "--patch-rows", "1", "--threads", "1", "--simd", "1"],
        ["--preset", "fast", "--crf", "26", "--cutree", "1", "--lookahead", "12", "--scenecut", "40", "--gop", "8", "--intra-period", "32", "--patch-cols", "1", "--patch-rows", "1", "--threads", "8", "--simd", "1"],
    ))
    checks.append(_run_pair(
        "simd1_vs_simd0_opt532_par_lookahead_aio", 320, 192, 17, 8, "moving",
        ["--preset", "fast", "--crf", "26", "--cutree", "1", "--lookahead", "8", "--async-io", "1", "--gop", "8", "--intra-period", "32", "--threads", "4", "--simd", "1"],
        ["--preset", "fast", "--crf", "26", "--cutree", "1", "--lookahead", "8", "--async-io", "1", "--gop", "8", "--intra-period", "32", "--threads", "4", "--simd", "0"],
    ))
    return checks


def _write_y4m_from_yuv(yuv_path: Path, y4m_path: Path, w: int, h: int, frames: int, bd: int, fps_tag: str = "30:1") -> None:
    cs = "420p10" if bd == 10 else "420"
    bps = 2 if bd > 8 else 1
    frame_sz = (w * h + (w // 2) * (h // 2) * 2) * bps
    raw = yuv_path.read_bytes()
    with open(y4m_path, "wb") as fp:
        fp.write(f"YUV4MPEG2 W{w} H{h} F{fps_tag} Ip A1:1 C{cs} XTEST=1\n".encode("ascii"))
        for i in range(frames):
            fp.write(b"FRAME XMETA=1\n")
            fp.write(raw[i * frame_sz : (i + 1) * frame_sz])


def run_opt541_checks(enc_bin: Path, work_root: Path, timeout: int) -> List[Dict[str, Any]]:
    """
    Verify 5.4.1 Pipe I/O (-i - / -o -) & native YUV4MPEG2 (.y4m) strict conformance + 0B determinism:
      1. opt541_8bit_y4m_auto_file: no -w/-h/-d/--fps, HPM 0/0, 0B recon==dec, 0B == raw .yuv encode
      2. opt541_10bit_y4m_auto_file: C420p10 no -w/-h/-d/--fps/--profile, auto 0x32, HPM 0/0, 0B recon==dec
      3. opt541_pipe_y4m_stdin_stdout: -i - -o - with --verbose --md5 1 (--async-io 1 & 0), 0B == file mode
      4. opt541_pipe_raw_yuv_zl_stdout: raw YUV stdin -> stdout with zl-ultrafast, HPM 0/0, 0B == file mode
    """
    d = work_root / "_opt541"
    d.mkdir(parents=True, exist_ok=True)
    checks: List[Dict[str, Any]] = []

    def _validate_strict(bs_path: Path, dec_yuv: Path, rep_json: Path, rec_yuv: Optional[Path], w: int, h: int, bd: int, f: int) -> tuple[bool, str]:
        for p in (dec_yuv, rep_json):
            if p.exists():
                p.unlink()
        vp = subprocess.run(
            [sys.executable, str(VALIDATOR_PY), str(bs_path), "-o", str(dec_yuv), "--json", str(rep_json)],
            capture_output=True, text=True, timeout=timeout,
        )
        rep = json.loads(rep_json.read_text(encoding="utf-8")) if rep_json.is_file() else {}
        ew = (rep.get("error_count", -1), rep.get("warning_count", -1))
        ok = (vp.returncode == 0 and rep.get("verdict") == "PASS" and ew == (0, 0))
        if ok and rec_yuv is not None:
            cmp = compare_yuv_exact(rec_yuv, dec_yuv, w, h, bd, expected_frames=f)
            ok = bool(cmp.get("exact"))
            if not ok:
                return False, f"recon!=dec ({cmp.get('diff_bytes', '?')}B)"
        return ok, f"E={ew[0]}/W={ew[1]}, {bs_path.stat().st_size}B"

    # 1. 8-bit .y4m auto file vs raw .yuv
    w, h, f = 256, 128, 5
    raw8 = d / "in8.yuv"
    y4m8 = d / "in8.y4m"
    generate_yuv(raw8, w, h, f, 8, "moving")
    _write_y4m_from_yuv(raw8, y4m8, w, h, f, 8, "30:1")
    bs_raw8, rec_raw8 = d / "raw8.avs3", d / "raw8.yuv"
    bs_y4m8, rec_y4m8 = d / "y4m8.avs3", d / "y4m8.yuv"
    p_raw8 = subprocess.run(
        [str(enc_bin), "-i", str(raw8), "-o", str(bs_raw8), "-r", str(rec_raw8), "-w", str(w), "-h", str(h), "-d", "8", "-f", str(f), "--fps", "30", "--qp", "28", "--preset", "fast", "--gop", "4", "--threads", "2"],
        env=_toolchain_env(), capture_output=True, text=True, timeout=timeout,
    )
    p_y4m8 = subprocess.run(
        [str(enc_bin), "-i", str(y4m8), "-o", str(bs_y4m8), "-r", str(rec_y4m8), "--qp", "28", "--preset", "fast", "--gop", "4", "--threads", "2"],
        env=_toolchain_env(), capture_output=True, text=True, timeout=timeout,
    )
    ok_v, msg_v = _validate_strict(bs_y4m8, d / "y4m8_dec.yuv", d / "y4m8_rep.json", rec_y4m8, w, h, 8, f)
    eq8 = (p_raw8.returncode == 0 and p_y4m8.returncode == 0 and bs_raw8.read_bytes() == bs_y4m8.read_bytes() and rec_raw8.read_bytes() == rec_y4m8.read_bytes())
    checks.append({"name": "opt541_8bit_y4m_auto_file", "passed": ok_v and eq8, "detail": f"{msg_v}, raw_eq={eq8}"})

    # 2. 10-bit C420p10 .y4m auto file (auto 0x32 High 10)
    raw10 = d / "in10.yuv"
    y4m10 = d / "in10.y4m"
    generate_yuv(raw10, w, h, f, 10, "moving")
    _write_y4m_from_yuv(raw10, y4m10, w, h, f, 10, "30000:1001")
    bs_y4m10, rec_y4m10 = d / "y4m10.avs3", d / "y4m10.yuv"
    p_y4m10 = subprocess.run(
        [str(enc_bin), "-i", str(y4m10), "-o", str(bs_y4m10), "-r", str(rec_y4m10), "--qp", "28", "--preset", "fast", "--gop", "4", "--threads", "2", "-v"],
        env=_toolchain_env(), capture_output=True, text=True, timeout=timeout,
    )
    ok10_v, msg10_v = _validate_strict(bs_y4m10, d / "y4m10_dec.yuv", d / "y4m10_rep.json", rec_y4m10, w, h, 10, f)
    prof_ok = "profile=0x32" in (p_y4m10.stdout + p_y4m10.stderr)
    checks.append({"name": "opt541_10bit_y4m_auto_file", "passed": p_y4m10.returncode == 0 and ok10_v and prof_ok, "detail": f"{msg10_v}, auto_0x32={prof_ok}"})

    # 3. Pipe Y4M stdin -> stdout (--async-io 1 & 0, --verbose --md5 1)
    y4m8_bytes = y4m8.read_bytes()
    bs_y4m8_md5 = d / "y4m8_md5.avs3"
    subprocess.run(
        [str(enc_bin), "-i", str(y4m8), "-o", str(bs_y4m8_md5), "--qp", "28", "--preset", "fast", "--gop", "4", "--threads", "2", "--md5", "1"],
        env=_toolchain_env(), capture_output=True, text=True, timeout=timeout, check=True,
    )
    y4m8_md5_ref = bs_y4m8_md5.read_bytes()
    pipe_ok = True
    pipe_msgs = []
    for aio in ("1", "0"):
        pp = subprocess.run(
            [str(enc_bin), "-i", "-", "-o", "-", "--qp", "28", "--preset", "fast", "--gop", "4", "--threads", "2", "--async-io", aio, "--verbose", "--md5", "1"],
            input=y4m8_bytes, env=_toolchain_env(), capture_output=True, timeout=timeout,
        )
        pbs = d / f"pipe_y4m_aio{aio}.avs3"
        pbs.write_bytes(pp.stdout)
        # Verify stdout starts with AVS3 start code 00 00 01 B0 (0 text contamination) and matches file mode 0B
        clean_hdr = pp.stdout[:4] == b"\x00\x00\x01\xb0"
        eq_file = (pp.stdout == y4m8_md5_ref)
        ok_pv, msg_pv = _validate_strict(pbs, d / f"pipe_y4m_aio{aio}_dec.yuv", d / f"pipe_y4m_aio{aio}_rep.json", None, w, h, 8, f)
        ok_a = (pp.returncode == 0 and clean_hdr and eq_file and ok_pv)
        pipe_ok = pipe_ok and ok_a
        pipe_msgs.append(f"aio={aio}:clean={clean_hdr},eq={eq_file},{msg_pv}")
    checks.append({"name": "opt541_pipe_y4m_stdin_stdout", "passed": pipe_ok, "detail": "; ".join(pipe_msgs)})

    # 4. Pipe raw YUV stdin -> stdout zerolatency
    raw8_bytes = raw8.read_bytes()
    bs_zl_file = d / "zl_file.avs3"
    pf = subprocess.run(
        [str(enc_bin), "-i", str(raw8), "-o", str(bs_zl_file), "-w", str(w), "-h", str(h), "-d", "8", "-f", str(f), "--qp", "28", "--preset", "zl-ultrafast", "--threads", "2"],
        env=_toolchain_env(), capture_output=True, timeout=timeout,
    )
    pz = subprocess.run(
        [str(enc_bin), "-i", "-", "-o", "-", "-w", str(w), "-h", str(h), "-d", "8", "-f", str(f), "--qp", "28", "--preset", "zl-ultrafast", "--threads", "2", "--verbose"],
        input=raw8_bytes, env=_toolchain_env(), capture_output=True, timeout=timeout,
    )
    pbs_zl = d / "pipe_zl.avs3"
    pbs_zl.write_bytes(pz.stdout)
    ok_zv, msg_zv = _validate_strict(pbs_zl, d / "pipe_zl_dec.yuv", d / "pipe_zl_rep.json", None, w, h, 8, f)
    eq_zl = (pf.returncode == 0 and pz.returncode == 0 and pz.stdout == bs_zl_file.read_bytes())
    checks.append({"name": "opt541_pipe_raw_yuv_zl_stdout", "passed": ok_zv and eq_zl, "detail": f"{msg_zv}, file_eq={eq_zl}"})

    return checks


def print_summary(results: List[Dict[str, Any]]) -> None:
    print()
    print("| Case | Profile | Dim | Frames | Size (B) | Bitrate (kbps) | Y-PSNR (dB) | Val (E/W) | Recon Exact | Status |")
    print("|------|---------|-----|--------|----------|----------------|-------------|-----------|-------------|--------|")
    for r in results:
        tc = r["tc"]
        bs_sz = r.get("bitstream", {}).get("total_bytes", 0)
        kbps = r.get("bitrate_kbps", 0.0)
        psnr_y = fmt_psnr(r["psnr"]["y_psnr"]) if "psnr" in r else "N/A"
        rep = r.get("report", {})
        ew = f"{rep.get('error_count', '?')}/{rep.get('warning_count', '?')}"
        yc = r.get("yuv_cmp", {})
        if yc.get("exact"):
            exact_str = "EXACT (0B)"
        elif "diff_bytes" in yc:
            exact_str = f"DIFF ({yc['diff_bytes']}B)"
        else:
            exact_str = "ERR"
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"| `{r['case']}` | `{tc['profile']}` ({tc['bit_depth']}b) | {tc['width']}x{tc['height']} | "
            f"{tc['frames']} | {bs_sz} | {kbps:.1f} | {psnr_y} | {ew} | {exact_str} | **{status}** |"
        )
    print()

    # Print detailed diagnostics for any failed case
    for r in results:
        if r["passed"]:
            continue
        print(f"=== FAILURE DETAILS: {r['case']} ===")
        print(f"  CMD: {' '.join(r.get('enc_cmd', []))}")
        for reason in r.get("fail_reasons", []):
            print(f"  - {reason}")
        rep = r.get("report", {})
        if rep.get("sqh"):
            print(f"  SQH: {rep['sqh'][0]}")
        if rep.get("errors"):
            print("  Validator Errors:")
            for e in rep["errors"][:15]:
                print(f"    [{e['clause']}] {e['message']}")
        if rep.get("warnings"):
            print("  Validator Warnings:")
            for w in rep["warnings"][:10]:
                print(f"    [{w['clause']}] {w['message']}")
        bs = r.get("bitstream")
        if bs:
            print(f"  Framing counts: {bs['counts']}")
            if bs.get("units_preview"):
                head = ", ".join(f"{u['kind']}({u['code']},{u['bytes']}B)" for u in bs["units_preview"][:8])
                print(f"  Units: {head}")
        if r.get("val_rc", 0) != 0 and not rep.get("errors") and r.get("val_stderr"):
            print(f"  Validator stderr:\n{r['val_stderr']}")
        if r.get("enc_rc", 0) != 0:
            if r.get("enc_stderr"):
                print(f"  Encoder stderr:\n{r['enc_stderr']}")
            if r.get("enc_stdout"):
                print(f"  Encoder stdout:\n{r['enc_stdout']}")
        print()


def main() -> int:
    parser = argparse.ArgumentParser(description="AVS3 High Profile Encoder E2E Verification Harness")
    parser.add_argument("--milestone", choices=["m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "m9", "all"], default="m1")
    parser.add_argument("--case", help="Comma-separated subset of test case names to run")
    parser.add_argument("--build", action="store_true", help="Run RUSTFLAGS='-D warnings' cargo build --release and cargo test --release before E2E")
    parser.add_argument("--skip-unit-tests", action="store_true", help="Skip cargo test --release during --build")
    parser.add_argument("--encoder", help="Explicit path to encoder executable")
    parser.add_argument("--work-dir", default=str(REPO_ROOT / "tests" / "work"))
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--check-bbv", action="store_true")
    parser.add_argument("--extra-args", default="", help="Extra CLI flags passed to encoder")
    parser.add_argument("--json-out", help="Write full run results to JSON file")
    args = parser.parse_args()

    if args.build:
        print(f"[BUILD] Running RUSTFLAGS='-D warnings' cargo build --release{' + cargo test --release' if not args.skip_unit_tests else ''} ...")
        bres = build_project(run_tests=not args.skip_unit_tests)
        if not bres["ok"]:
            print(f"[BUILD FAIL] stage={bres['stage']} rc={bres['returncode']}")
            if bres["stdout"]:
                print(bres["stdout"])
            if bres["stderr"]:
                print(bres["stderr"])
            return 2
        print(f"[BUILD OK] warnings={len(bres['warnings'])}")
        for w in bres["warnings"][:20]:
            print(f"  WARN: {w}")
        if not args.skip_unit_tests and bres.get("test_stdout"):
            for ln in bres["test_stdout"].splitlines():
                if "test result:" in ln or "running " in ln:
                    print(f"[CARGO TEST] {ln.strip()}")

    try:
        enc_bin = find_encoder_binary(args.encoder)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"[BIN] {enc_bin}")

    help_text = probe_encoder_help(enc_bin)
    global_extra = shlex.split(args.extra_args) if args.extra_args else []

    if args.case:
        wanted = {c.strip() for c in args.case.split(",") if c.strip()}
        selected = [tc for tc in ALL_CASES if tc.name in wanted]
        missing = wanted - {tc.name for tc in selected}
        if missing:
            print(f"ERROR: Unknown test case(s): {sorted(missing)}", file=sys.stderr)
            return 2
    elif args.milestone == "all":
        selected = list(ALL_CASES)
    else:
        selected = [tc for tc in ALL_CASES if tc.milestone == args.milestone]

    work_root = Path(args.work_dir)
    results: List[Dict[str, Any]] = []
    for tc in selected:
        print(f"[RUN] {tc.name} ({tc.profile}, {tc.width}x{tc.height}, {tc.bit_depth}b, {tc.frames}f, QP={tc.qp}, {tc.gop_mode}) ...")
        r = run_case(tc, enc_bin, help_text, work_root, args.fps, args.timeout, args.check_bbv, global_extra)
        status = "PASS" if r["passed"] else "FAIL"
        print(f"      -> {status} ({r.get('enc_sec', 0):.2f}s, {r.get('bitstream', {}).get('total_bytes', 0)}B)")
        results.append(r)

    print_summary(results)

    eq_failed = 0
    if args.milestone in ("m4", "m5", "m6", "m7", "m8", "m9", "all") and not args.case:
        eq_checks = run_m4_equivalence_checks(enc_bin, work_root, args.timeout)
        print("=== M4/M5/M6/M7/M8/M9 DETERMINISM & BIT-EXACT EQUIVALENCE CHECKS ===")
        for ec in eq_checks:
            st = "PASS" if ec["passed"] else "FAIL"
            print(f"  [{st}] {ec['name']}: {ec['detail']}")
            if not ec["passed"]:
                eq_failed += 1
        print()

    if args.milestone in ("m9", "all") and not args.case:
        p541_checks = run_opt541_checks(enc_bin, work_root, args.timeout)
        print("=== 5.4.1 PIPE I/O & YUV4MPEG2 (.y4m) CHECKS ===")
        for ec in p541_checks:
            st = "PASS" if ec["passed"] else "FAIL"
            print(f"  [{st}] {ec['name']}: {ec['detail']}")
            if not ec["passed"]:
                eq_failed += 1
        print()

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2), encoding="utf-8")

    passed_cnt = sum(1 for r in results if r["passed"])
    print(f"TOTAL: {passed_cnt}/{len(results)} PASSED" + (f" (equiv_failed={eq_failed})" if eq_failed else ""))
    return 0 if (passed_cnt == len(results) and eq_failed == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
