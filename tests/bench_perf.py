#!/usr/bin/env python3
"""
Performance Benchmark Suite for Clean-Room AVS3 High Profile Rust Encoder (M4).

Generates deterministic 720p (1280x720) and 1080p (1920x1080) moving-texture YUV420p
test sequences and measures:
  - Total encode wall time, FPS, avg ms/frame, P99 ms/frame
  - Bitrate (kbps), Y-PSNR (dB)
  - AVX2 SIMD vs Scalar speedup (--simd 1 vs --simd 0)
  - Multi-Patch Threading speedup (--threads 1 vs --threads 0/8)
  - Universal presets (ultrafast..placebo) & Zerolatency presets (zl-ultrafast..zl-placebo)
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from gen_yuv import generate_yuv
from yuv_utils import compute_psnr, inspect_bitstream

REPO_ROOT = Path(__file__).resolve().parent.parent
CARGO_BIN = Path(r"C:\Users\admin\.cargo\bin")
MINGW_BIN = Path(r"C:\Users\admin\AppData\Local\WinLibs\mingw64\bin")

UNIVERSAL_PRESETS = [
    "ultrafast",
    "superfast",
    "veryfast",
    "fast",
    "medium",
    "slow",
    "veryslow",
    "placebo",
]

ZEROLATENCY_PRESETS = [
    "zl-ultrafast",
    "zl-superfast",
    "zl-veryfast",
    "zl-fast",
    "zl-medium",
    "zl-slow",
    "zl-veryslow",
    "zl-placebo",
]


def _toolchain_env() -> Dict[str, str]:
    env = os.environ.copy()
    prepend: List[str] = []
    if CARGO_BIN.is_dir():
        prepend.append(str(CARGO_BIN))
    if MINGW_BIN.is_dir():
        prepend.append(str(MINGW_BIN))
    if prepend:
        env["PATH"] = os.pathsep.join(prepend) + os.pathsep + env.get("PATH", "")
    return env


def find_encoder_binary(explicit: Optional[str] = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Encoder binary not found: {explicit}")
    for c in (
        REPO_ROOT / "target" / "release" / "avs3enc.exe",
        REPO_ROOT / "target" / "release" / "avs3enc",
    ):
        if c.is_file():
            return c
    raise FileNotFoundError("Release encoder binary not found. Build with cargo build --release first.")


def parse_encoder_timing(stdout: str) -> Dict[str, Optional[float]]:
    """
    Extract encoder-reported FPS, avg_ms, and p99_ms if printed by src/main.rs.
    """
    fps_m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*fps", stdout, re.IGNORECASE)
    avg_m = re.search(r"avg[=:\s]+([0-9]+(?:\.[0-9]+)?)\s*ms", stdout, re.IGNORECASE)
    p99_m = re.search(r"p99[=:\s]+([0-9]+(?:\.[0-9]+)?)\s*ms", stdout, re.IGNORECASE)
    return {
        "reported_fps": float(fps_m.group(1)) if fps_m else None,
        "reported_avg_ms": float(avg_m.group(1)) if avg_m else None,
        "reported_p99_ms": float(p99_m.group(1)) if p99_m else None,
    }


def run_bench_point(
    enc_bin: Path,
    in_yuv: Path,
    work_dir: Path,
    label: str,
    width: int,
    height: int,
    frames: int,
    bit_depth: int,
    qp: int,
    fps: float,
    extra_args: List[str],
    repeats: int = 1,
) -> Dict[str, Any]:
    out_bs = work_dir / f"{label}.avs3"
    rec_yuv = work_dir / f"{label}_rec.yuv"
    if out_bs.exists():
        out_bs.unlink()
    if rec_yuv.exists():
        rec_yuv.unlink()

    cmd = [
        str(enc_bin),
        "-i", str(in_yuv),
        "-o", str(out_bs),
        "-r", str(rec_yuv),
        "-w", str(width),
        "-h", str(height),
        "-d", str(bit_depth),
        "-f", str(frames),
        "--qp", str(qp),
    ] + extra_args

    wall_times: List[float] = []
    last_stdout = ""
    last_stderr = ""
    rc = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=_toolchain_env(), capture_output=True, text=True)
        dt = time.perf_counter() - t0
        wall_times.append(dt)
        last_stdout = proc.stdout or ""
        last_stderr = proc.stderr or ""
        rc = proc.returncode
        if rc != 0:
            break

    if rc != 0:
        return {
            "label": label,
            "ok": False,
            "rc": rc,
            "stderr": last_stderr[-1000:],
            "stdout": last_stdout[-1000:],
        }

    best_sec = min(wall_times)
    med_sec = statistics.median(wall_times)
    enc_fps = frames / med_sec if med_sec > 0 else 0.0
    avg_ms = (med_sec * 1000.0) / frames
    timing = parse_encoder_timing(last_stdout)

    bs_info = inspect_bitstream(out_bs)
    kbps = (bs_info["total_bytes"] * 8.0 * fps / frames) / 1000.0
    psnr = compute_psnr(in_yuv, rec_yuv, width, height, bit_depth)

    return {
        "label": label,
        "ok": True,
        "width": width,
        "height": height,
        "frames": frames,
        "bit_depth": bit_depth,
        "qp": qp,
        "wall_sec_med": round(med_sec, 4),
        "wall_sec_min": round(best_sec, 4),
        "fps": round(enc_fps, 2),
        "avg_ms": round(avg_ms, 2),
        "reported_fps": timing["reported_fps"],
        "reported_avg_ms": timing["reported_avg_ms"],
        "reported_p99_ms": timing["reported_p99_ms"],
        "bytes": bs_info["total_bytes"],
        "bitrate_kbps": round(kbps, 2),
        "y_psnr": round(psnr["y_psnr"], 3),
        "u_psnr": round(psnr["u_psnr"], 3),
        "v_psnr": round(psnr["v_psnr"], 3),
    }


def print_table(title: str, rows: List[Dict[str, Any]], baseline_fps: Optional[float] = None) -> None:
    print(f"\n### {title}")
    print("| Config | Dim | Frames | Wall (s) | FPS | Avg (ms) | P99 (ms) | Speedup | Bitrate (kbps) | Y-PSNR (dB) |")
    print("|--------|-----|--------|----------|-----|----------|----------|---------|----------------|-------------|")
    for r in rows:
        if not r.get("ok"):
            print(f"| `{r['label']}` | - | - | FAIL (rc={r.get('rc')}) | - | - | - | - | - | - |")
            continue
        p99 = f"{r['reported_p99_ms']:.2f}" if r.get("reported_p99_ms") is not None else "-"
        spd = f"{r['fps'] / baseline_fps:.2f}x" if baseline_fps and baseline_fps > 0 else "1.00x"
        print(
            f"| `{r['label']}` | {r['width']}x{r['height']} | {r['frames']} | "
            f"{r['wall_sec_med']:.3f} | **{r['fps']:.1f}** | {r['avg_ms']:.2f} | {p99} | "
            f"{spd} | {r['bitrate_kbps']:.1f} | {r['y_psnr']:.2f} |"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="AVS3 High Profile Rust Encoder Performance Benchmark (720p/1080p)")
    parser.add_argument("--encoder", help="Path to avs3enc.exe")
    parser.add_argument("--work-dir", default=str(REPO_ROOT / "tests" / "work" / "_bench"))
    parser.add_argument("--suite", choices=["quick", "full", "720p", "1080p", "scc"], default="quick")
    parser.add_argument("--frames-720p", type=int, default=30)
    parser.add_argument("--frames-1080p", type=int, default=16)
    parser.add_argument("--qp", type=int, default=28)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--json-out", help="Write benchmark JSON results")
    args = parser.parse_args()

    enc_bin = find_encoder_binary(args.encoder)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    all_results: Dict[str, Any] = {"encoder": str(enc_bin), "suites": {}}

    if args.suite in ("quick", "full", "720p"):
        in_720 = work_dir / "moving_1280x720_8b.yuv"
        if not in_720.is_file():
            print(f"[GEN] Generating 720p ({args.frames_720p}f) input at {in_720} ...")
            generate_yuv(in_720, 1280, 720, args.frames_720p, 8, "moving")

        # 1. Scaling baseline: medium 1T scalar vs 1T AVX2 vs MT AVX2 (LD-P, 8 frames)
        scale_f = min(args.frames_720p, 8)
        scale_rows = []
        r_1t_sc = run_bench_point(
            enc_bin, in_720, work_dir, "720p_medium_1t_scalar",
            1280, 720, scale_f, 8, args.qp, 30.0,
            ["--preset", "medium", "--intra-period", "32", "--gop", "1", "--threads", "1", "--simd", "0"],
            repeats=args.repeats,
        )
        scale_rows.append(r_1t_sc)
        r_1t_avx = run_bench_point(
            enc_bin, in_720, work_dir, "720p_medium_1t_avx2",
            1280, 720, scale_f, 8, args.qp, 30.0,
            ["--preset", "medium", "--intra-period", "32", "--gop", "1", "--threads", "1", "--simd", "1"],
            repeats=args.repeats,
        )
        scale_rows.append(r_1t_avx)
        r_mt_avx = run_bench_point(
            enc_bin, in_720, work_dir, "720p_medium_mt_avx2",
            1280, 720, scale_f, 8, args.qp, 30.0,
            ["--preset", "medium", "--intra-period", "32", "--gop", "1", "--threads", "0", "--simd", "1", "--patch-cols", "4"],
            repeats=args.repeats,
        )
        scale_rows.append(r_mt_avx)
        base_fps = r_1t_sc.get("fps") if r_1t_sc.get("ok") else None
        print_table("720p Scaling (Scalar 1T -> AVX2 1T -> AVX2 Multi-Patch MT, LD-P)", scale_rows, base_fps)
        all_results["suites"]["720p_scaling"] = scale_rows

        # 2. Universal presets (LD-P: --intra-period 32 --gop 1)
        uni_list = UNIVERSAL_PRESETS if args.suite == "full" else ["ultrafast", "superfast", "veryfast", "fast", "medium", "slow"]
        uni_rows = []
        for p in uni_list:
            if p in ("slow", "veryslow", "placebo"):
                f_cnt = min(args.frames_720p, 2)
            elif p == "medium":
                f_cnt = min(args.frames_720p, 8)
            else:
                f_cnt = args.frames_720p
            r = run_bench_point(
                enc_bin, in_720, work_dir, f"720p_{p}",
                1280, 720, f_cnt, 8, args.qp, 30.0,
                ["--preset", p, "--intra-period", "32", "--gop", "1", "--threads", "0", "--simd", "1"],
                repeats=args.repeats,
            )
            uni_rows.append(r)
        print_table("720p Universal Presets (LD-P, MT + AVX2)", uni_rows, base_fps)
        all_results["suites"]["720p_universal"] = uni_rows

        # 3. Zerolatency presets (native IPPP + CBR/PIR)
        zl_list = ZEROLATENCY_PRESETS if args.suite == "full" else ["zl-ultrafast", "zl-superfast", "zl-veryfast", "zl-fast", "zl-medium", "zl-slow"]
        zl_rows = []
        for p in zl_list:
            if p in ("zl-slow", "zl-veryslow", "zl-placebo"):
                f_cnt = min(args.frames_720p, 2)
            elif p == "zl-medium":
                f_cnt = min(args.frames_720p, 8)
            else:
                f_cnt = args.frames_720p
            r = run_bench_point(
                enc_bin, in_720, work_dir, f"720p_{p}",
                1280, 720, f_cnt, 8, args.qp, 30.0,
                ["--preset", p, "--threads", "0", "--simd", "1"],
                repeats=args.repeats,
            )
            zl_rows.append(r)
        zl_rows.append(
            run_bench_point(
                enc_bin, in_720, work_dir, "720p_zl-ultrafast_cbr2000_pir",
                1280, 720, args.frames_720p, 8, args.qp, 30.0,
                ["--preset", "zl-ultrafast", "--bitrate", "2000", "--vbv-bufsize", "400", "--intra-refresh", "1", "--threads", "0", "--simd", "1"],
                repeats=args.repeats,
            )
        )
        print_table("720p Zerolatency Presets (0-frame delay, Auto Multi-Patch MT + AVX2)", zl_rows, base_fps)
        all_results["suites"]["720p_zerolatency"] = zl_rows

        # 4. 720p CRF + Cutree vs CQP A/B check (--preset fast, LD-P 16f)
        crf_f = min(args.frames_720p, 16)
        crf_rows = [
            run_bench_point(
                enc_bin, in_720, work_dir, "720p_fast_cqp28",
                1280, 720, crf_f, 8, args.qp, 30.0,
                ["--preset", "fast", "--intra-period", "32", "--gop", "1", "--cutree", "0", "--threads", "0", "--simd", "1"],
                repeats=args.repeats,
            ),
            run_bench_point(
                enc_bin, in_720, work_dir, "720p_fast_crf28_cutree",
                1280, 720, crf_f, 8, args.qp, 30.0,
                ["--preset", "fast", "--intra-period", "32", "--gop", "1", "--crf", str(args.qp), "--cutree", "1", "--lookahead", "8", "--threads", "0", "--simd", "1"],
                repeats=args.repeats,
            ),
        ]
        print_table("720p CRF+Cutree vs CQP A/B (--preset fast, LD-P)", crf_rows, base_fps)
        all_results["suites"]["720p_crf_cutree_ab"] = crf_rows

    if args.suite in ("quick", "full", "1080p"):
        in_1080 = work_dir / "moving_1920x1080_8b.yuv"
        if not in_1080.is_file():
            print(f"[GEN] Generating 1080p ({args.frames_1080p}f) input at {in_1080} ...")
            generate_yuv(in_1080, 1920, 1080, args.frames_1080p, 8, "moving")

        hd_rows = []
        for label, f_cnt, extra in [
            ("1080p_ultrafast_1t_scalar",     args.frames_1080p, ["--preset", "ultrafast", "--intra-period", "32", "--gop", "1", "--threads", "1", "--simd", "0"]),
            ("1080p_ultrafast_mt_avx2",       args.frames_1080p, ["--preset", "ultrafast", "--intra-period", "32", "--gop", "1", "--threads", "0", "--simd", "1"]),
            ("1080p_zl-ultrafast_mt_avx2",    args.frames_1080p, ["--preset", "zl-ultrafast", "--threads", "0", "--simd", "1"]),
            ("1080p_zl-ultrafast_cbr2000_pir",args.frames_1080p, ["--preset", "zl-ultrafast", "--bitrate", "2000", "--vbv-bufsize", "400", "--intra-refresh", "1", "--threads", "0", "--simd", "1"]),
            ("1080p_zl-superfast_mt_avx2",    args.frames_1080p, ["--preset", "zl-superfast", "--threads", "0", "--simd", "1"]),
            ("1080p_zl-fast_mt_avx2",         args.frames_1080p, ["--preset", "zl-fast", "--threads", "0", "--simd", "1"]),
            ("1080p_medium_mt_avx2",          min(args.frames_1080p, 8), ["--preset", "medium", "--intra-period", "32", "--gop", "1", "--threads", "0", "--simd", "1"]),
        ]:
            hd_rows.append(
                run_bench_point(
                    enc_bin, in_1080, work_dir, label,
                    1920, 1080, f_cnt, 8, args.qp, 30.0, extra,
                    repeats=args.repeats,
                )
            )
        b1080 = hd_rows[0].get("fps") if hd_rows[0].get("ok") else None
        print_table("1080p Throughput (1920x1080)", hd_rows, b1080)
        all_results["suites"]["1080p"] = hd_rows

    if args.suite in ("scc", "full"):
        in_scc = work_dir / "scc_1280x720_8b.yuv"
        scc_frames = min(args.frames_720p, 16)
        if not in_scc.is_file():
            print(f"[GEN] Generating 720p SCC ({scc_frames}f) input at {in_scc} ...")
            generate_yuv(in_scc, 1280, 720, scc_frames, 8, "scc")

        scc_ai_rows = [
            run_bench_point(
                enc_bin, in_scc, work_dir, "720p_scc_ai_fast_ibc0",
                1280, 720, min(scc_frames, 4), 8, args.qp, 30.0,
                ["--preset", "fast", "--intra-period", "1", "--ibc", "0", "--threads", "0", "--simd", "1"],
                repeats=args.repeats,
            ),
            run_bench_point(
                enc_bin, in_scc, work_dir, "720p_scc_ai_fast_ibc1",
                1280, 720, min(scc_frames, 4), 8, args.qp, 30.0,
                ["--preset", "fast", "--intra-period", "1", "--ibc", "1", "--threads", "0", "--simd", "1"],
                repeats=args.repeats,
            ),
        ]
        bai = scc_ai_rows[0].get("fps") if scc_ai_rows[0].get("ok") else None
        print_table("720p SCC All-Intra A/B (--ibc 0 vs --ibc 1)", scc_ai_rows, bai)
        if scc_ai_rows[0].get("ok") and scc_ai_rows[1].get("ok"):
            k0, k1 = scc_ai_rows[0]["bitrate_kbps"], scc_ai_rows[1]["bitrate_kbps"]
            print(f"  AI IBC bitrate delta: {((k1 - k0) / k0 * 100.0):+.2f}% ({k0:.1f} -> {k1:.1f} kbps)")
        all_results["suites"]["720p_scc_ai"] = scc_ai_rows

        scc_zl_rows = []
        for p in ("zl-ultrafast", "zl-veryfast", "zl-fast"):
            r_off = run_bench_point(
                enc_bin, in_scc, work_dir, f"720p_scc_{p}_tune_zl",
                1280, 720, scc_frames, 8, args.qp, 30.0,
                ["--preset", p, "--tune", "zerolatency", "--threads", "0", "--simd", "1"],
                repeats=args.repeats,
            )
            r_on = run_bench_point(
                enc_bin, in_scc, work_dir, f"720p_scc_{p}_tune_zlscc",
                1280, 720, scc_frames, 8, args.qp, 30.0,
                ["--preset", p, "--tune", "zl-scc", "--threads", "0", "--simd", "1"],
                repeats=args.repeats,
            )
            scc_zl_rows.extend([r_off, r_on])
        bscc = scc_zl_rows[0].get("fps") if scc_zl_rows[0].get("ok") else None
        print_table("720p SCC Zerolatency A/B (--tune zerolatency vs --tune zl-scc)", scc_zl_rows, bscc)
        for i in range(0, len(scc_zl_rows), 2):
            r0, r1 = scc_zl_rows[i], scc_zl_rows[i + 1]
            if r0.get("ok") and r1.get("ok"):
                k0, k1 = r0["bitrate_kbps"], r1["bitrate_kbps"]
                print(f"  {r1['label']}: {((k1 - k0) / k0 * 100.0):+.2f}% bitrate ({k0:.1f} -> {k1:.1f} kbps), dY={r1['y_psnr'] - r0['y_psnr']:+.2f} dB")
        all_results["suites"]["720p_scc_zl"] = scc_zl_rows

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
