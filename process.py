"""
process.py -- main program: bars (HSV + Hough) -> person mask -> key segment -> dilation / erosion effect.

Two input modes
---------------
single : the bars are already in the video  (python process.py --frames work/frames)
plate  : the video was shot WITHOUT bars, the bars come from a separate clean plate
         (python process.py --frames work/frames --plate plate.png)    <- recommended, see README

Outputs
-------
<out>/frame_XXXXX.png          processed frames (all frames in plate mode, only key frames in single mode)
<debug>/1_bars/                HSV / Hough stages of the bar detection
<debug>/2_person/              background-subtraction stages on the crossing frame
<debug>/3_key_segment/         foot-height curve, overlap curve, radius schedule r(t)
<debug>/4_panels/              per-frame debug panels (original | person | regions | result) -> glue.py can make a video
<debug>/run.json               every parameter + the chosen key segment (for reproducible experiments)
"""
import argparse
import json
import os
import time
from dataclasses import asdict

import cv2
import numpy as np

from bar_mask import add_bar_args, bar_params_from_args, detect_bars, render_bars
from effects import (Compositor, add_effect_args, effect_params_from_args, normal_viz, radius_at,
                     region_viz)
from person_mask import (PersonSegmenter, add_person_args, colorize_labels, foot_y,
                         person_params_from_args)
from utils import ensure_dir, list_frames, load_plate, median_image, overlay, panel, plot_curves, read_meta


def smooth_nan(y, win=5):
    """Interpolate NaNs, then moving-average."""
    y = np.asarray(y, float)
    idx = np.arange(len(y))
    ok = ~np.isnan(y)
    if ok.sum() == 0:
        return y
    y = np.interp(idx, idx[ok], y[ok])
    k = np.ones(win) / win
    pad = np.pad(y, (win // 2, win - 1 - win // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def bar_matte(plate, bg, B, lo=12.0, hi=35.0):
    """Soft alpha of the bars from |plate - background| (Lab), limited to a band around the bar mask."""
    d = np.linalg.norm(cv2.cvtColor(plate, cv2.COLOR_BGR2LAB).astype(np.float32) -
                       cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32), axis=2)
    a = np.clip((d - lo) / (hi - lo), 0, 1)
    band = cv2.dilate(B, np.ones((7, 7), np.uint8)) > 0
    a = a * band
    a[cv2.erode(B, np.ones((3, 3), np.uint8)) > 0] = 1.0   # inside the fitted bar: fully opaque
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), 0.6)


def find_key_segment(foot, overlap, bar_bottom, key_len, n):
    foot_s = smooth_nan(foot)
    t_c, how = None, ""
    above = foot_s >= bar_bottom
    hits = np.where(above[1:] & ~above[:-1])[0]
    if hits.size:
        t_c, how = int(hits[0] + 1), "foot crosses bar bottom"
    elif np.nanmax(overlap) > 0:
        t_c, how = int(np.nanargmax(overlap)), "max person/bar overlap (no foot crossing found)"
    else:
        t_c, how = n // 2, "fallback: middle of clip"
    start = int(np.clip(t_c - key_len // 2, 0, n - 1))
    end = int(np.clip(start + key_len, 0, n - 1))
    return start, end, t_c, how, foot_s


def main():
    ap = argparse.ArgumentParser(description="T-1000 bar pass-through effect (HSV+Hough, dilation/erosion).")
    ap.add_argument("--frames", required=True, help="folder from slicer.py")
    ap.add_argument("--out", default="work/processed")
    ap.add_argument("--debug", default="work/debug")
    ap.add_argument("--plate", default=None, help="clean plate WITH bars (image or short video); omit if the "
                                                  "bars are already in the video")
    ap.add_argument("--bg", default=None, help="background image without person (default: median of first frames)")
    ap.add_argument("--bg-frames", type=int, default=15, help="first N frames (empty scene) used as background")
    g = ap.add_argument_group("key segment")
    g.add_argument("--key-start", type=int, default=None)
    g.add_argument("--key-end", type=int, default=None)
    g.add_argument("--key-len", type=int, default=None, help="auto mode: segment length in frames (default 0.8 s)")
    ap.add_argument("--write-all", action="store_true", help="also write untouched frames (single mode)")
    ap.add_argument("--debug-every", type=int, default=2, help="save a debug panel every N key frames (0 = off)")
    add_bar_args(ap)
    add_person_args(ap)
    add_effect_args(ap)
    a = ap.parse_args()

    t0 = time.time()
    files = list_frames(a.frames)
    n = len(files)
    meta = read_meta(a.frames)
    first = cv2.imread(files[0])
    H, W = first.shape[:2]
    ensure_dir(a.out)
    dbg = ensure_dir(a.debug)

    # ---------------------------------------------------------------- background / plate
    if a.bg:
        bg = load_plate(a.bg, (W, H))
    else:
        bg = median_image([cv2.imread(f) for f in files[:max(1, a.bg_frames)]])
    plate = load_plate(a.plate, (W, H)) if a.plate else None
    mode = "plate" if plate is not None else "single"
    cv2.imwrite(os.path.join(dbg, "background.png"), bg)
    print(f"[process] {n} frames {W}x{H}, mode = {mode}")

    # ---------------------------------------------------------------- 1. bars
    bp = bar_params_from_args(a)
    B, bars = detect_bars(plate if plate is not None else bg, bp, os.path.join(dbg, "1_bars"))
    if not bars:
        raise SystemExit("[process] no bars found -> tune --hsv-lo/--hsv-hi (see hsv_picker.py) and check "
                         f"{dbg}/1_bars/01_hsv_raw.png")
    bar_alpha = None
    if plate is not None:
        bar_alpha = bar_matte(plate, bg, B)
        cv2.imwrite(os.path.join(dbg, "1_bars", "09_bar_matte.png"), (bar_alpha * 255).astype(np.uint8))

    # ---------------------------------------------------------------- 2. person masks (pass 1)
    max_w = max(b.width for b in bars)
    seg = PersonSegmenter(bg, person_params_from_args(a, bridge_w=0 if plate is not None else int(max_w) + 4))
    B_near = cv2.dilate(B, np.ones((15, 15), np.uint8)) > 0
    foot, overlap = np.full(n, np.nan), np.zeros(n)
    for i, f in enumerate(files):
        P = seg(cv2.imread(f)) > 0
        foot[i] = foot_y(P)
        overlap[i] = (P & B_near).sum() / max(P.sum(), 1)

    # ---------------------------------------------------------------- 3. key segment
    fps = meta.get("fps", 30.0)
    vbars = [b for b in bars if b.orient == "v"] or bars
    bar_bottom = float(np.percentile(np.nonzero(render_bars(vbars, B.shape))[0], 99.5))  # where bars meet floor
    key_len = a.key_len or int(round(0.8 * fps))
    start, end, t_c, how, foot_s = find_key_segment(foot, overlap, bar_bottom, key_len, n)
    if a.key_start is not None and a.key_end is not None:
        start, end, t_c, how = a.key_start, a.key_end, (a.key_start + a.key_end) // 2, "manual"
    print(f"[process] key segment: frames {start}..{end} (centre {t_c}, {how})")

    ep = effect_params_from_args(a)
    comp = Compositor(B, ep, plate=plate, bar_alpha=bar_alpha)
    radii = [radius_at((i - start) / max(end - start, 1), ep, comp.r_neg) if start <= i <= end else
             (0 if i < start or ep.schedule == "bulge" else -comp.r_neg) for i in range(n)]

    kdir = ensure_dir(os.path.join(dbg, "3_key_segment"))
    xs = np.arange(n)
    plot_curves(os.path.join(kdir, "foot_curve.png"), xs, [(foot, "foot y (raw)"), (foot_s, "foot y (smoothed)")],
                title="Lowest point of person mask (image y grows downward)", ylabel="y (px)",
                vlines=[(start, "start"), (t_c, "t_c"), (end, "end")], hlines=[(bar_bottom, "bar bottom")])
    plot_curves(os.path.join(kdir, "overlap_curve.png"), xs, [(overlap, "|P ∩ bars| / |P|")],
                title="Person / bar overlap", vlines=[(start, "start"), (end, "end")])
    plot_curves(os.path.join(kdir, "radius_schedule.png"), xs, [(radii, f"r(t), schedule={ep.schedule}")],
                title="Signed structuring-element radius (>0 dilate, <0 erode)", ylabel="px",
                vlines=[(start, "start"), (end, "end")], hlines=[(0, "original mask")])

    # ---------------------------------------------------------------- 4. render (pass 2)
    pdir = ensure_dir(os.path.join(dbg, "4_panels"))
    n_written, k_panel = 0, 0
    for i, f in enumerate(files):
        in_seg = start <= i <= end
        if not (in_seg or a.write_all or mode == "plate"):
            continue
        frame = cv2.imread(f)
        P = seg(frame)
        phase = "before" if i < start else ("after" if i > end else "during")
        out, d = comp.render(frame, P, radii[i], phase)
        cv2.imwrite(os.path.join(a.out, os.path.basename(f)), out)
        n_written += 1

        if i == t_c:  # step-by-step person segmentation on the crossing frame
            sdir = ensure_dir(os.path.join(dbg, "2_person"))
            sd = seg.last_debug
            cv2.imwrite(os.path.join(sdir, "01_frame.png"), frame)
            cv2.imwrite(os.path.join(sdir, "02_fg_raw.png"), sd["raw"])
            cv2.imwrite(os.path.join(sdir, "03_shadow_removed.png"), overlay(frame, sd["shadow"], (255, 0, 255)))
            cv2.imwrite(os.path.join(sdir, "04_morph.png"), sd["morph"])
            cv2.imwrite(os.path.join(sdir, "05_ccl.png"), colorize_labels(sd["labels"]))
            cv2.imwrite(os.path.join(sdir, "06_person.png"), overlay(frame, P > 0, (0, 255, 0)))

        if in_seg and a.debug_every and (k_panel % a.debug_every == 0 or i == t_c):
            tiles = [frame, overlay(frame, P > 0, (0, 255, 0)), region_viz(frame, P, d), out]
            names = [f"frame {i}", "person mask", f"regions r={radii[i]:+.1f} ({phase})", "result"]
            if "normal" in d:
                tiles += [normal_viz(d["normal"]) * d["M"][..., None], d["fill"].astype(np.uint8)]
                names += ["chrome normals", "chrome fill"]
            cv2.imwrite(os.path.join(pdir, f"frame_{i:05d}.png"), panel(tiles, names, cols=2 if len(tiles) == 4 else 3))
        if in_seg:
            k_panel += 1

    run = {"mode": mode, "n_frames": n, "fps": fps, "key": {"start": start, "end": end, "t_c": t_c, "how": how},
           "bar_bottom_y": bar_bottom, "bars": [asdict(b) for b in bars],
           "bar_params": asdict(bp), "person_params": asdict(seg.p), "effect_params": asdict(ep),
           "args": vars(a), "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(dbg, "run.json"), "w") as fjs:
        json.dump(run, fjs, indent=2, default=str)
    print(f"[process] wrote {n_written} frames -> {a.out}; debug -> {dbg}  ({run['seconds']} s)")


if __name__ == "__main__":
    main()
