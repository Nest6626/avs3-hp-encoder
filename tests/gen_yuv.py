#!/usr/bin/env python3
"""
Deterministic synthetic YUV420p (8-bit uint8 and 10-bit uint16-LE) test sequence generator
for AVS3 High Profile (0x30 / 0x32) encoder verification.
"""

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np


def _scale(val_8bit: np.ndarray, bit_depth: int) -> np.ndarray:
    """Scale float array in [0, 255] to integer samples in [0, (1<<bit_depth)-1]."""
    max_val = (1 << bit_depth) - 1
    if bit_depth == 8:
        return np.clip(np.rint(val_8bit), 0, max_val).astype(np.uint8)
    # 10-bit: preserve fractional precision cleanly across [0, 1023]
    return np.clip(np.rint(val_8bit * (max_val / 255.0)), 0, max_val).astype("<u2")


def _make_flat_frame(w: int, h: int, bit_depth: int, y_val: float = 128.0, u_val: float = 128.0, v_val: float = 128.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cw, ch = w // 2, h // 2
    if bit_depth == 8:
        y = np.full((h, w), int(y_val), dtype=np.uint8)
        u = np.full((ch, cw), int(u_val), dtype=np.uint8)
        v = np.full((ch, cw), int(v_val), dtype=np.uint8)
    else:
        scale = 1 << (bit_depth - 8)
        y = np.full((h, w), int(y_val) * scale, dtype="<u2")
        u = np.full((ch, cw), int(u_val) * scale, dtype="<u2")
        v = np.full((ch, cw), int(v_val) * scale, dtype="<u2")
    return y, u, v


def _textured_plane_f(w: int, h: int, frame_idx: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rich spatial scene exercising EIPM angular modes (horizontal, vertical, +/-45 deg,
    steep/shallow diagonals), MIPF interpolation, BT/EQT rectangular splits, and SRCC
    high-frequency coefficients across Y, U, and V.
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    shift_x = frame_idx * 7.0
    shift_y = frame_idx * 5.0

    # Smooth 2D background gradient
    y = 48.0 + 110.0 * (xx / max(w - 1, 1)) + 55.0 * (yy / max(h - 1, 1))

    # Multi-angle sinusoidal stripes (exercises EIPM angular modes & MIPF)
    ang1 = np.sin(2.0 * np.pi * ((xx + shift_x) * 0.0625 + (yy + shift_y) * 0.03125))
    ang2 = np.cos(2.0 * np.pi * ((xx - shift_x) * 0.03125 - (yy + shift_y) * 0.09375))
    y += 28.0 * ang1 + 22.0 * ang2

    # Sharp geometric blocks / bars (triggers BT/EQT splits & sharp intra edges)
    q1_w, q1_h = max(w // 4, 8), max(h // 4, 8)
    x0 = int((w // 8 + frame_idx * 6) % max(w - q1_w, 1))
    y0 = int((h // 8 + frame_idx * 4) % max(h - q1_h, 1))
    y[y0 : y0 + q1_h, x0 : x0 + q1_w] = 215.0

    # High-frequency checkerboard / diagonal ridge patch in lower-right quadrant
    hx0, hy0 = w // 2, h // 2
    sub_x = xx[hy0:, hx0:]
    sub_y = yy[hy0:, hx0:]
    checker = (((sub_x.astype(np.int32) // 4) + (sub_y.astype(np.int32) // 4) + frame_idx) & 1).astype(np.float64)
    y[hy0:, hx0:] = 70.0 + 115.0 * checker + 20.0 * np.sin((sub_x * 0.35 + sub_y * 0.15))

    # Crisp diagonal edge line across upper-right
    diag_mask = ((xx - (w * 0.55)) * 1.5 + (yy - (h * 0.25)) + frame_idx * 3.0) > 0
    y = np.where((xx >= w // 2) & (yy < h // 2) & diag_mask, np.clip(y + 45.0, 16.0, 240.0), y)

    # Deterministic fine pseudo-random texture (non-zero high-freq SRCC levels)
    rng = np.random.default_rng(seed + frame_idx * 1009)
    y += rng.normal(0.0, 6.0, size=(h, w))

    # Non-trivial chroma planes (gradients + colored patches so chroma DM/DC/Hor/Ver/Bi/TSCPM get exercised)
    cw, ch = w // 2, h // 2
    cyy, cxx = np.mgrid[0:ch, 0:cw].astype(np.float64)
    u = 96.0 + 64.0 * (cxx / max(cw - 1, 1)) + 20.0 * np.sin(2.0 * np.pi * ((cxx + shift_x * 0.5) / 16.0))
    v = 160.0 - 64.0 * (cyy / max(ch - 1, 1)) + 20.0 * np.cos(2.0 * np.pi * ((cyy + shift_y * 0.5) / 16.0))
    u[y0 // 2 : (y0 + q1_h) // 2, x0 // 2 : (x0 + q1_w) // 2] = 72.0
    v[y0 // 2 : (y0 + q1_h) // 2, x0 // 2 : (x0 + q1_w) // 2] = 196.0

    return y, u, v


def _make_panning_canvas(canvas_w: int, canvas_h: int, seed: int = 123) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a large static textured canvas that can be cropped cleanly for panning motion."""
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float64)
    y = (
        118.0
        + 42.0 * np.sin(2.0 * np.pi * xx / 48.0) * np.cos(2.0 * np.pi * yy / 40.0)
        + 28.0 * np.sin(2.0 * np.pi * (xx * 0.7 + yy * 0.4) / 22.0)
        + 18.0 * np.cos(2.0 * np.pi * (xx * 0.3 - yy * 0.9) / 17.0)
    )
    # Add crisp landmarks (rectangles + circles) for sharp MV lock-on
    for gy in range(24, canvas_h - 32, 64):
        for gx in range(24, canvas_w - 32, 64):
            val = 210.0 if ((gx // 64 + gy // 64) % 2 == 0) else 45.0
            y[gy : gy + 24, gx : gx + 28] = val
            y[gy + 6 : gy + 18, gx + 6 : gx + 22] = 255.0 - val

    rng = np.random.default_rng(seed)
    y += rng.normal(0.0, 2.5, size=(canvas_h, canvas_w))

    cw, ch = canvas_w // 2, canvas_h // 2
    cyy, cxx = np.mgrid[0:ch, 0:cw].astype(np.float64)
    u = 128.0 + 36.0 * np.sin(2.0 * np.pi * cxx / 32.0) + 18.0 * np.cos(2.0 * np.pi * cyy / 24.0)
    v = 128.0 + 36.0 * np.cos(2.0 * np.pi * cxx / 28.0) - 18.0 * np.sin(2.0 * np.pi * cyy / 20.0)
    return y, u, v


def _make_panning_sequence(w: int, h: int, frames: int, bit_depth: int, dx: int = 4, dy: int = 2, seed: int = 123):
    margin_x = abs(dx) * (frames + 2) + 16
    margin_y = abs(dy) * (frames + 2) + 16
    # Ensure even canvas offsets for clean 4:2:0 chroma alignment on panning
    canvas_w = w + 2 * margin_x
    canvas_h = h + 2 * margin_y
    cy, cu, cv = _make_panning_canvas(canvas_w, canvas_h, seed=seed)

    out = []
    for t in range(frames):
        ox = margin_x + t * dx
        oy = margin_y + t * dy
        # Even-aligned crop for exact 4:2:0 subsampling correspondence, with optional odd shift on later frames
        y = cy[oy : oy + h, ox : ox + w].copy()
        u = cu[oy // 2 : oy // 2 + h // 2, ox // 2 : ox // 2 + w // 2].copy()
        v = cv[oy // 2 : oy // 2 + h // 2, ox // 2 : ox // 2 + w // 2].copy()
        # Tiny localized change so Inter residuals + Skip/Direct both appear naturally
        bx = (16 + t * 4) % max(w - 16, 1)
        by = (16 + t * 2) % max(h - 16, 1)
        y[by : by + 12, bx : bx + 12] = np.clip(y[by : by + 12, bx : bx + 12] + (t % 3) * 8.0, 16.0, 240.0)
        out.append((_scale(y, bit_depth), _scale(u, bit_depth), _scale(v, bit_depth)))
    return out


def _make_moving_sequence(w: int, h: int, frames: int, bit_depth: int, seed: int = 2026):
    """
    Multi-object moving scene over gently drifting textured background.
    Great for RA-B hierarchical GOPs, bi-prediction, SbTMVP, Skip/Direct, and Inter residuals.
    """
    margin_x = frames * 2 + 16
    margin_y = frames * 2 + 16
    cy, cu, cv = _make_panning_canvas(w + 2 * margin_x, h + 2 * margin_y, seed=seed)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cw, ch = w // 2, h // 2
    cyy, cxx = np.mgrid[0:ch, 0:cw].astype(np.float64)

    out = []
    for t in range(frames):
        # Gentle background drift (+2, 0) per frame (even for chroma)
        ox = margin_x + t * 2
        oy = margin_y
        y = cy[oy : oy + h, ox : ox + w].copy()
        u = cu[oy // 2 : oy // 2 + ch, ox // 2 : ox // 2 + cw].copy()
        v = cv[oy // 2 : oy // 2 + ch, ox // 2 : ox // 2 + cw].copy()

        # Object 1: textured rectangle moving (+5, +2) per frame (triggers fractional/integer MVs & occlusions)
        rw, rh = min(40, w // 4), min(32, h // 4)
        rx = int((12 + t * 5) % max(w - rw, 1))
        ry = int((10 + t * 2) % max(h - rh, 1))
        sub_xx = np.arange(rw, dtype=np.float64)[None, :]
        sub_yy = np.arange(rh, dtype=np.float64)[:, None]
        obj1_y = 185.0 + 35.0 * np.sin(2.0 * np.pi * sub_xx / 10.0) + 15.0 * np.cos(2.0 * np.pi * sub_yy / 8.0)
        y[ry : ry + rh, rx : rx + rw] = obj1_y
        u[ry // 2 : (ry + rh) // 2, rx // 2 : (rx + rw) // 2] = 68.0
        v[ry // 2 : (ry + rh) // 2, rx // 2 : (rx + rw) // 2] = 200.0

        # Object 2: circular disc moving (-4, +3) per frame
        cx = (w * 0.78 - t * 4.0) % w
        cy_pos = (h * 0.25 + t * 3.0) % h
        rad = min(w, h) * 0.14
        dist2 = (xx - cx) ** 2 + (yy - cy_pos) ** 2
        mask = dist2 <= rad * rad
        disc_tex = 55.0 + 30.0 * np.cos(np.sqrt(np.maximum(dist2, 0.0)) * 0.6)
        y = np.where(mask, disc_tex, y)

        cmask = ((cxx - cx / 2.0) ** 2 + (cyy - cy_pos / 2.0) ** 2) <= (rad / 2.0) ** 2
        u = np.where(cmask, 195.0, u)
        v = np.where(cmask, 80.0, v)

        out.append((_scale(y, bit_depth), _scale(u, bit_depth), _scale(v, bit_depth)))
    return out


def _make_scenecut_sequence(w: int, h: int, frames: int, bit_depth: int):
    cut = max(frames // 2, 1)
    first_half = _make_panning_sequence(w, h, cut, bit_depth, dx=4, dy=0, seed=301)
    second_half = _make_moving_sequence(w, h, frames - cut, bit_depth, seed=909)
    return first_half + second_half


def _make_multipatch_sequence(w: int, h: int, frames: int, bit_depth: int):
    """
    Distinct spatial texture across left/right patch columns + cross-patch moving bar.
    Designed for 512x256 (or >= 256 wide) multi-column uniform Patch verification.
    """
    base = _make_moving_sequence(w, h, frames, bit_depth, seed=777)
    out = []
    half_w = w // 2
    for t, (y, u, v) in enumerate(base):
        yf = y.astype(np.float64) * (255.0 / ((1 << bit_depth) - 1))
        uf = u.astype(np.float64) * (255.0 / ((1 << bit_depth) - 1))
        vf = v.astype(np.float64) * (255.0 / ((1 << bit_depth) - 1))
        # Left half slightly brighter warm tone, right half cooler higher-contrast stripes
        yf[:, :half_w] = np.clip(yf[:, :half_w] * 0.9 + 20.0, 16.0, 240.0)
        yy, xx = np.mgrid[0:h, half_w:w].astype(np.float64)
        yf[:, half_w:] = np.clip(
            yf[:, half_w:] * 0.75 + 40.0 + 25.0 * np.sin(2.0 * np.pi * (xx - t * 3.0) / 14.0),
            16.0,
            240.0,
        )
        # Moving bar crossing the vertical patch seam at x = half_w
        bar_x = half_w - 24 + (t * 10) % 48
        bar_y = h // 2 - 20
        yf[bar_y : bar_y + 40, bar_x : bar_x + 32] = 225.0
        uf[:, half_w // 2 :] = np.clip(uf[:, half_w // 2 :] + 18.0, 16.0, 240.0)
        vf[:, : half_w // 2] = np.clip(vf[:, : half_w // 2] + 18.0, 16.0, 240.0)
        out.append((_scale(yf, bit_depth), _scale(uf, bit_depth), _scale(vf, bit_depth)))
    return out


def _make_cudqp_sequence(w: int, h: int, frames: int, bit_depth: int):
    """
    High-variance mixed scene: smooth flat sky on top-left (low variance) + crisp high-frequency
    details & strong luma-chroma correlation on bottom-right (exercises CUDQP, TSCPM, IST/SBT, DBF, ESAO/EALF).
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cw, ch = w // 2, h // 2
    out = []
    for t in range(frames):
        y = np.full((h, w), 130.0, dtype=np.float64)
        # Smooth sky gradient in top half
        y[: h // 2, :] = 155.0 + 25.0 * (xx[: h // 2, :] / max(w - 1, 1)) - 15.0 * (yy[: h // 2, :] / max(h // 2 - 1, 1))
        # High-detail textured zone in bottom half with drifting edge features
        sub_x = xx[h // 2 :, :] + t * 3.0
        sub_y = yy[h // 2 :, :] + t * 1.0
        y[h // 2 :, :] = (
            110.0
            + 55.0 * np.sin(2.0 * np.pi * sub_x / 12.0) * np.cos(2.0 * np.pi * sub_y / 10.0)
            + 30.0 * np.sign(np.sin(2.0 * np.pi * (sub_x * 0.5 + sub_y * 0.8) / 24.0))
        )
        # Strong cross-component correlation for TSCPM testing: U and V linearly related to downsampled Y + offset
        y_ds = 0.25 * (y[0::2, 0::2] + y[0::2, 1::2] + y[1::2, 0::2] + y[1::2, 1::2])
        u = np.clip(64.0 + 0.5 * y_ds, 16.0, 240.0)
        v = np.clip(210.0 - 0.55 * y_ds, 16.0, 240.0)
        out.append((_scale(y, bit_depth), _scale(u, bit_depth), _scale(v, bit_depth)))
    return out


def _make_scc_sequence(w: int, h: int, frames: int, bit_depth: int, seed: int = 555):
    """
    Screen Content Coding (SCC) synthetic sequence:
      - Crisp UI toolbar/tiles with repeated 16x16/32x32 glyph patterns within the same LCU row (IBC + Intra-HMVP)
      - 1-2px crisp borders and synthetic text-like bars
      - Integer-pel scrolling UI pane (exercises AMVR 1-pel/4-pel and UMVE step_set=1)
      - Distinct colored UI badges (exercises IBC chroma 1/2-pel interpolation)
    """
    rng = np.random.default_rng(seed)
    # Build a 32x32 crisp UI icon/glyph tile
    tile_y = np.full((32, 32), 236.0, dtype=np.float64)
    tile_y[0:2, :] = 32.0
    tile_y[-2:, :] = 32.0
    tile_y[:, 0:2] = 32.0
    tile_y[:, -2:] = 32.0
    # Crisp 1-2px pseudo-text lines inside tile
    for r in range(6, 26, 4):
        tile_y[r : r + 2, 5:27] = 24.0
        for c in range(7, 25, 5):
            tile_y[r : r + 2, c : c + 2] = 236.0
    tile_u = np.full((16, 16), 112.0, dtype=np.float64)
    tile_v = np.full((16, 16), 164.0, dtype=np.float64)
    tile_u[3:13, 3:13] = 192.0
    tile_v[3:13, 3:13] = 76.0

    # Build a taller scrolling text/code panel
    panel_h = max(h, 256)
    panel_w = max(w, 256)
    panel_y = np.full((panel_h + 64, panel_w), 245.0, dtype=np.float64)
    panel_u = np.full(((panel_h + 64) // 2, panel_w // 2), 128.0, dtype=np.float64)
    panel_v = np.full(((panel_h + 64) // 2, panel_w // 2), 128.0, dtype=np.float64)
    for row in range(8, panel_h + 48, 12):
        line_len = int(rng.integers(40, max(48, panel_w - 24)))
        panel_y[row : row + 2, 12 : min(12 + line_len, panel_w - 8)] = 28.0
        for gap in range(20, min(12 + line_len, panel_w - 12), 16):
            panel_y[row : row + 2, gap : gap + 3] = 245.0
        if (row // 12) % 3 == 0:
            panel_u[row // 2 : row // 2 + 2, 6 : min(24, panel_w // 4)] = 64.0
            panel_v[row // 2 : row // 2 + 2, 6 : min(24, panel_w // 4)] = 200.0

    out = []
    for t in range(frames):
        y = np.full((h, w), 220.0, dtype=np.float64)
        u = np.full((h // 2, w // 2), 128.0, dtype=np.float64)
        v = np.full((h // 2, w // 2), 128.0, dtype=np.float64)

        # Top toolbar: repeat identical 32x32 UI tile horizontally across the LCU row!
        for tx in range(8, w - 32, 40):
            y[8:40, tx : tx + 32] = tile_y
            u[4:20, tx // 2 : tx // 2 + 16] = tile_u
            v[4:20, tx // 2 : tx // 2 + 16] = tile_v

        # Second repeated row at y=48..80 (offset by odd x to trigger 1/2-pel chroma IBC!)
        if h >= 96:
            for tx in range(13, w - 32, 44):
                y[48:80, tx : tx + 32] = tile_y
                u[24:40, tx // 2 : tx // 2 + 16] = tile_u
                v[24:40, tx // 2 : tx // 2 + 16] = tile_v

        # Bottom half: integer-pel scrolling code/text panel (dy = t * 8 luma pels -> AMVR/UMVE)
        sy = 84
        if sy < h:
            sh = h - sy
            scroll_y = (t * 8) % 48
            y[sy:h, :w] = panel_y[scroll_y : scroll_y + sh, :w]
            ch_s = sy // 2
            ch_len = h // 2 - ch_s
            u[ch_s : h // 2, : w // 2] = panel_u[scroll_y // 2 : scroll_y // 2 + ch_len, : w // 2]
            v[ch_s : h // 2, : w // 2] = panel_v[scroll_y // 2 : scroll_y // 2 + ch_len, : w // 2]

        out.append((_scale(y, bit_depth), _scale(u, bit_depth), _scale(v, bit_depth)))
    return out


def generate_yuv(
    output_path: Path,
    width: int,
    height: int,
    frames: int,
    bit_depth: int,
    pattern: str,
    seed: int = 42,
) -> Path:
    if width <= 0 or height <= 0 or (width & 1) or (height & 1):
        raise ValueError(f"Width and height must be positive even numbers for YUV420p (got {width}x{height})")
    if bit_depth not in (8, 10):
        raise ValueError(f"Unsupported bit_depth={bit_depth}; expected 8 or 10")
    if frames <= 0:
        raise ValueError(f"frames must be >= 1 (got {frames})")

    pat = pattern.lower()
    if pat == "flat":
        seq = [_make_flat_frame(width, height, bit_depth) for _ in range(frames)]
    elif pat in ("tex", "textured"):
        seq = []
        for t in range(frames):
            y, u, v = _textured_plane_f(width, height, t, seed=seed)
            seq.append((_scale(y, bit_depth), _scale(u, bit_depth), _scale(v, bit_depth)))
    elif pat == "panning":
        seq = _make_panning_sequence(width, height, frames, bit_depth, dx=4, dy=2, seed=seed)
    elif pat == "moving":
        seq = _make_moving_sequence(width, height, frames, bit_depth, seed=seed)
    elif pat == "scenecut":
        seq = _make_scenecut_sequence(width, height, frames, bit_depth)
    elif pat == "multipatch":
        seq = _make_multipatch_sequence(width, height, frames, bit_depth)
    elif pat == "cudqp":
        seq = _make_cudqp_sequence(width, height, frames, bit_depth)
    elif pat == "scc":
        seq = _make_scc_sequence(width, height, frames, bit_depth, seed=seed)
    else:
        raise ValueError(f"Unknown pattern '{pattern}'")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        for y, u, v in seq:
            f.write(y.tobytes())
            f.write(u.tobytes())
            f.write(v.tobytes())
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic YUV420p test vectors")
    parser.add_argument(
        "--pattern",
        required=True,
        choices=["flat", "tex", "textured", "panning", "moving", "scenecut", "multipatch", "cudqp", "scc"],
        help="Synthetic video pattern",
    )
    parser.add_argument("-w", "--width", type=int, required=True)
    parser.add_argument("-H", "--height", type=int, required=True)
    parser.add_argument("-f", "--frames", type=int, default=1)
    parser.add_argument("-d", "--bit-depth", type=int, choices=[8, 10], default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()

    out = generate_yuv(
        Path(args.output),
        width=args.width,
        height=args.height,
        frames=args.frames,
        bit_depth=args.bit_depth,
        pattern=args.pattern,
        seed=args.seed,
    )
    bps = 1 if args.bit_depth == 8 else 2
    expected = args.frames * (args.width * args.height * 3 // 2) * bps
    print(f"Generated {out} ({args.width}x{args.height}, {args.bit_depth}-bit, {args.frames}f, {expected} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
