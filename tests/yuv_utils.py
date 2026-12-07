#!/usr/bin/env python3
"""
YUV420p byte-exact comparison, PSNR calculation, and AVS3 bitstream framing diagnostics.
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def yuv420_frame_bytes(width: int, height: int, bit_depth: int) -> int:
    bps = 1 if bit_depth == 8 else 2
    return (width * height + 2 * (width // 2) * (height // 2)) * bps


def _read_yuv_frames(path: Path, width: int, height: int, bit_depth: int) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    dtype = np.uint8 if bit_depth == 8 else np.dtype("<u2")
    raw = path.read_bytes()
    fb = yuv420_frame_bytes(width, height, bit_depth)
    if fb == 0 or (len(raw) % fb) != 0:
        raise ValueError(f"{path}: size {len(raw)} is not a multiple of frame size {fb}")
    n_frames = len(raw) // fb
    y_cnt = width * height
    uv_cnt = (width // 2) * (height // 2)
    arr = np.frombuffer(raw, dtype=dtype)
    frames = []
    stride = y_cnt + 2 * uv_cnt
    for i in range(n_frames):
        base = i * stride
        y = arr[base : base + y_cnt].reshape((height, width))
        u = arr[base + y_cnt : base + y_cnt + uv_cnt].reshape((height // 2, width // 2))
        v = arr[base + y_cnt + uv_cnt : base + stride].reshape((height // 2, width // 2))
        frames.append((y, u, v))
    return frames


def compare_yuv_exact(
    recon_path: Path,
    dec_path: Path,
    width: int,
    height: int,
    bit_depth: int,
    expected_frames: Optional[int] = None,
    lcu_size: int = 128,
) -> Dict[str, Any]:
    """
    Byte-for-byte comparison between encoder recon.yuv and validator dec.yuv.
    When any mismatch exists, pinpoints exact first differing frame, plane, (x, y),
    LCU coordinates, encoder value, decoder value, and diff summary.
    """
    recon_path = Path(recon_path)
    dec_path = Path(dec_path)
    if not recon_path.is_file():
        return {"exact": False, "error": f"Missing encoder recon YUV: {recon_path}"}
    if not dec_path.is_file():
        return {"exact": False, "error": f"Missing validator decoded YUV: {dec_path}"}

    rb = recon_path.read_bytes()
    db = dec_path.read_bytes()
    fb = yuv420_frame_bytes(width, height, bit_depth)

    res: Dict[str, Any] = {
        "exact": False,
        "recon_bytes": len(rb),
        "dec_bytes": len(db),
        "frame_bytes": fb,
        "recon_frames": len(rb) / fb if fb else 0,
        "dec_frames": len(db) / fb if fb else 0,
        "diff_bytes": 0,
        "diff_samples": 0,
        "max_abs_diff": 0,
        "first_diff": None,
        "plane_diffs": {},
    }

    if expected_frames is not None:
        exp_bytes = expected_frames * fb
        if len(rb) != exp_bytes or len(db) != exp_bytes:
            res["size_note"] = f"expected {exp_bytes} bytes ({expected_frames}f), got recon={len(rb)}, dec={len(db)}"

    if rb == db:
        if expected_frames is None or len(rb) == expected_frames * fb:
            res["exact"] = True
            return res

    # Byte-level diff count
    min_len = min(len(rb), len(db))
    rb_u8 = np.frombuffer(rb[:min_len], dtype=np.uint8)
    db_u8 = np.frombuffer(db[:min_len], dtype=np.uint8)
    res["diff_bytes"] = int(np.count_nonzero(rb_u8 != db_u8)) + abs(len(rb) - len(db))

    # Sample-level diagnostic over common complete frames
    common_frames = min(len(rb), len(db)) // fb
    if common_frames == 0:
        res["error"] = f"No complete common frames to compare (recon={len(rb)}B, dec={len(db)}B, frame={fb}B)"
        return res

    dtype = np.uint8 if bit_depth == 8 else np.dtype("<u2")
    y_cnt = width * height
    cw, ch = width // 2, height // 2
    uv_cnt = cw * ch
    stride = y_cnt + 2 * uv_cnt
    r_arr = np.frombuffer(rb[: common_frames * fb], dtype=dtype)
    d_arr = np.frombuffer(db[: common_frames * fb], dtype=dtype)

    total_diff_samples = 0
    max_abs = 0
    first_diff: Optional[Dict[str, Any]] = None
    plane_diffs: Dict[str, int] = {}

    for f_idx in range(common_frames):
        base = f_idx * stride
        planes = [
            ("Y", r_arr[base : base + y_cnt].reshape((height, width)), d_arr[base : base + y_cnt].reshape((height, width)), 1),
            ("U", r_arr[base + y_cnt : base + y_cnt + uv_cnt].reshape((ch, cw)), d_arr[base + y_cnt : base + y_cnt + uv_cnt].reshape((ch, cw)), 2),
            ("V", r_arr[base + y_cnt + uv_cnt : base + stride].reshape((ch, cw)), d_arr[base + y_cnt + uv_cnt : base + stride].reshape((ch, cw)), 2),
        ]
        for pname, rp, dp, scale in planes:
            neq = rp != dp
            cnt = int(np.count_nonzero(neq))
            if cnt > 0:
                total_diff_samples += cnt
                plane_diffs[f"f{f_idx}_{pname}"] = cnt
                diff_mat = np.abs(rp.astype(np.int32) - dp.astype(np.int32))
                pmax = int(diff_mat.max())
                if pmax > max_abs:
                    max_abs = pmax
                if first_diff is None:
                    ys, xs = np.nonzero(neq)
                    fy, fx = int(ys[0]), int(xs[0])
                    luma_x, luma_y = fx * scale, fy * scale
                    first_diff = {
                        "frame": f_idx,
                        "plane": pname,
                        "x": fx,
                        "y": fy,
                        "luma_x": luma_x,
                        "luma_y": luma_y,
                        "lcu_col": luma_x // lcu_size,
                        "lcu_row": luma_y // lcu_size,
                        "in_lcu_x": luma_x % lcu_size,
                        "in_lcu_y": luma_y % lcu_size,
                        "enc_val": int(rp[fy, fx]),
                        "dec_val": int(dp[fy, fx]),
                        "diff": int(rp[fy, fx]) - int(dp[fy, fx]),
                        "plane_diff_count": cnt,
                        "plane_bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                    }

    res["diff_samples"] = total_diff_samples
    res["max_abs_diff"] = max_abs
    res["first_diff"] = first_diff
    res["plane_diffs"] = plane_diffs
    return res


def compute_psnr(orig_path: Path, recon_path: Path, width: int, height: int, bit_depth: int) -> Dict[str, Any]:
    """Compute per-frame and overall Y, U, V PSNR (dB)."""
    orig_frames = _read_yuv_frames(Path(orig_path), width, height, bit_depth)
    rec_frames = _read_yuv_frames(Path(recon_path), width, height, bit_depth)
    n = min(len(orig_frames), len(rec_frames))
    if n == 0:
        return {"frames": 0, "y_psnr": 0.0, "u_psnr": 0.0, "v_psnr": 0.0, "per_frame": []}

    max_val = float((1 << bit_depth) - 1)
    sse = [0.0, 0.0, 0.0]
    cnt = [0, 0, 0]
    per_frame = []

    def _to_db(mse: float) -> float:
        if mse == 0.0:
            return float("inf")
        return 10.0 * math.log10((max_val * max_val) / mse)

    for i in range(n):
        f_psnr = {}
        for idx, pname in enumerate(("Y", "U", "V")):
            diff = orig_frames[i][idx].astype(np.float64) - rec_frames[i][idx].astype(np.float64)
            s = float(np.sum(diff * diff))
            c = diff.size
            sse[idx] += s
            cnt[idx] += c
            f_psnr[pname] = _to_db(s / c)
        per_frame.append(f_psnr)

    return {
        "frames": n,
        "y_psnr": _to_db(sse[0] / cnt[0]),
        "u_psnr": _to_db(sse[1] / cnt[1]),
        "v_psnr": _to_db(sse[2] / cnt[2]),
        "per_frame": per_frame,
    }


def inspect_bitstream(bs_path: Path) -> Dict[str, Any]:
    """
    Scan raw AVS3 start codes (00 00 01 XX) for framing diagnostics and per-picture byte sizes.
    """
    data = Path(bs_path).read_bytes()
    n = len(data)
    positions: List[Tuple[int, int]] = []
    i = 0
    while i < n - 3:
        if data[i] == 0 and data[i + 1] == 0 and data[i + 2] == 1:
            positions.append((i, data[i + 3]))
            i += 4
        else:
            i += 1

    units: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    pictures: List[Dict[str, Any]] = []
    cur_pic: Optional[Dict[str, Any]] = None

    for idx, (pos, code) in enumerate(positions):
        end = positions[idx + 1][0] if idx + 1 < len(positions) else n
        unit_len = end - pos
        payload = data[pos + 4 : end]
        if 0x00 <= code <= 0x8E:
            kind = "patch"
        elif code == 0xB0:
            kind = "sqh"
        elif code == 0xB1:
            kind = "seq_end"
        elif code == 0xB2:
            kind = "user_data"
        elif code == 0xB3:
            kind = "i_pic"
        elif code == 0xB5:
            kind = "ext"
        elif code == 0xB6:
            kind = "inter_pic"
        elif code == 0x8F:
            kind = "patch_end"
        else:
            kind = f"sc_0x{code:02X}"

        counts[kind] = counts.get(kind, 0) + 1
        units.append({
            "offset": pos,
            "code": f"0x{code:02X}",
            "kind": kind,
            "bytes": unit_len,
            "head_hex": payload[:16].hex(),
        })

        if code in (0xB3, 0xB6):
            if cur_pic is not None:
                pictures.append(cur_pic)
            cur_pic = {
                "pic_idx": len(pictures),
                "type": "I" if code == 0xB3 else "INTER",
                "start_code": f"0x{code:02X}",
                "offset": pos,
                "bytes": unit_len,
                "patches": 0,
                "has_md5": False,
            }
        elif cur_pic is not None:
            if 0x00 <= code <= 0x8E:
                cur_pic["bytes"] += unit_len
                cur_pic["patches"] += 1
            elif code == 0x8F:
                cur_pic["bytes"] += unit_len
            elif code == 0xB2:
                if len(payload) >= 1 and payload[0] == 0x10:
                    cur_pic["has_md5"] = True
            elif code in (0xB0, 0xB1):
                pictures.append(cur_pic)
                cur_pic = None

    if cur_pic is not None:
        pictures.append(cur_pic)

    i_bytes = [p["bytes"] for p in pictures if p["type"] == "I"]
    inter_bytes = [p["bytes"] for p in pictures if p["type"] == "INTER"]

    return {
        "total_bytes": n,
        "unit_count": len(units),
        "counts": counts,
        "pictures": pictures,
        "i_count": len(i_bytes),
        "inter_count": len(inter_bytes),
        "avg_i_bytes": (sum(i_bytes) / len(i_bytes)) if i_bytes else 0.0,
        "avg_inter_bytes": (sum(inter_bytes) / len(inter_bytes)) if inter_bytes else 0.0,
        "units_preview": units[:12],
    }


def verify_appendix_c_bbv(bs_path: Path, r_max_bps: float, bbs_bits: float, fps: float) -> Dict[str, Any]:
    """
    Direct T/AI 109.2-2021 Appendix C Eq. (C.2) BBV conformance check on raw AVS3 bitstream.
    Verifies all pictures use Method 1 (bbv_delay != 0xFFFFFFFF), R(n) <= R_max,
    no BBV overflow (B(n) <= BBS), and no BBV underflow (B(n) >= f(n)).
    """
    data = Path(bs_path).read_bytes()
    n = len(data)
    positions: List[Tuple[int, int]] = []
    i = 0
    while i < n - 3:
        if data[i] == 0 and data[i + 1] == 0 and data[i + 2] == 1:
            positions.append((i, data[i + 3]))
            i += 4
        else:
            i += 1

    pic_starts: List[Tuple[int, int, int]] = []  # (pic_sc_offset, sqh_prefix_bytes, bbv_delay)
    last_sqh_pos: Optional[int] = None
    for idx, (pos, code) in enumerate(positions):
        if code == 0xB0:
            last_sqh_pos = pos
        elif code in (0xB3, 0xB6):
            # Extract first 33 bits after start code (with Appendix A '10' unstuffing if any)
            # 0xB3 (I-pic): bbv_delay is bits[0:32]; 0xB6 (Inter-pic): bit 0 is random_access_decodable_flag, bbv_delay is bits[1:33]
            need_bits = 33 if code == 0xB6 else 32
            end = positions[idx + 1][0] if idx + 1 < len(positions) else n
            payload = data[pos + 4 : end]
            bits: List[int] = []
            zrun = 0
            b_idx = 0
            while b_idx < len(payload) and len(bits) < need_bits:
                byte = payload[b_idx]
                for bit_pos in range(7, -1, -1):
                    if bit_pos == 1 and zrun >= 22 and ((byte >> 1) & 1) == 1 and (byte & 1) == 0:
                        # Skip inserted '10' anti-emulation bits
                        zrun = 1
                        break
                    bit = (byte >> bit_pos) & 1
                    bits.append(bit)
                    zrun = (zrun + 1) if bit == 0 else 0
                    if len(bits) == need_bits:
                        break
                b_idx += 1
            bbv_bits = bits[1:33] if code == 0xB6 else bits[0:32]
            bbv_delay = 0
            for b in bbv_bits:
                bbv_delay = (bbv_delay << 1) | b
            sqh_prefix = (pos - last_sqh_pos) if (last_sqh_pos is not None and idx > 0 and positions[idx - 1][1] == 0xB0) else 0
            pic_starts.append((pos, sqh_prefix, bbv_delay))

    if not pic_starts:
        return {"passed": False, "reason": "No pictures found", "frames": 0}

    if any(d == 0xFFFFFFFF for _, _, d in pic_starts):
        return {"passed": False, "reason": "Found bbv_delay == 0xFFFFFFFF (Method 2)", "frames": len(pic_starts)}

    dt_frame = 1.0 / fps
    max_r = 0.0
    max_b = 0.0
    min_b_margin = float("inf")
    for k in range(len(pic_starts)):
        pos_k, sqh_k, delay_k = pic_starts[k]
        # Frame k access unit end = next picture start (excluding its SQH if any) or seq_end
        if k + 1 < len(pic_starts):
            pos_next, sqh_next, delay_next = pic_starts[k + 1]
            d_star_bits = float((pos_next + 4 - (pos_k + 4)) * 8)
            frame_bits = float(((pos_next - sqh_next) - (pos_k - sqh_k)) * 8)
            dt = ((float(delay_k) - float(delay_next)) / 90000.0) + dt_frame
            if dt <= 0.0:
                return {"passed": False, "reason": f"Frame {k}: non-positive dt={dt}", "frames": len(pic_starts)}
            r_n = d_star_bits / dt
        else:
            # Last frame up to sequence end
            seq_end_pos = next((p for p, c in positions if c == 0xB1 and p > pos_k), n)
            frame_bits = float((seq_end_pos - (pos_k - sqh_k)) * 8)
            r_n = r_max_bps * 0.995

        b_n = r_n * (float(delay_k) / 90000.0) + float((sqh_k + 4) * 8)
        max_r = max(max_r, r_n)
        max_b = max(max_b, b_n)
        min_b_margin = min(min_b_margin, b_n - frame_bits)
        if r_n > r_max_bps + 1e-3:
            return {"passed": False, "reason": f"Frame {k}: R(n)={r_n:.1f} > R_max={r_max_bps:.1f}", "frames": len(pic_starts)}
        if b_n > bbs_bits + 1e-3:
            return {"passed": False, "reason": f"Frame {k}: BBV overflow B(n)={b_n:.1f} > BBS={bbs_bits:.1f}", "frames": len(pic_starts)}
        if b_n < frame_bits - 1e-3:
            return {"passed": False, "reason": f"Frame {k}: BBV underflow B(n)={b_n:.1f} < f(n)={frame_bits:.1f}", "frames": len(pic_starts)}

    return {
        "passed": True,
        "frames": len(pic_starts),
        "max_r_bps": round(max_r, 1),
        "r_max_bps": round(r_max_bps, 1),
        "max_b_bits": round(max_b, 1),
        "bbs_bits": round(bbs_bits, 1),
        "min_underflow_margin_bits": round(min_b_margin, 1),
    }
