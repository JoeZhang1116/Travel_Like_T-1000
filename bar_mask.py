"""
bar_mask.py -- Step 1: extract the bars as a clean mask with HSV thresholding + Hough transform.

Pipeline (each stage is saved to the debug folder):
    01 HSV threshold           -> raw colour mask (noisy, may include other objects of the same colour)
    02 morphology open/close   -> cleaned colour mask
    03 Canny on the mask       -> bar edges
    04 Hough lines             -> every detected straight line (each bar gives ~2 edge lines)
    05 Hough accumulator       -> (rho, theta) vote map, bars appear as bright peaks
    06 per-line refinement     -> each line is snapped to the colour mask to get centre / width / extent,
                                  duplicates (left + right edge of the same bar) are merged
    07 parametric bar mask     -> clean straight bars rendered from the fitted parameters

Standalone usage (good for tuning parameters on the bar plate):
    python bar_mask.py plate.png --out debug/bars --hsv-lo 0 0 0 --hsv-hi 180 80 90
"""
import argparse
import json
import os
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from utils import ensure_dir, overlay


@dataclass
class Bar:
    orient: str    # 'v' (vertical) or 'h' (horizontal)
    theta: float   # normal angle in rad; the centre line is x*cos(theta) + y*sin(theta) = rho
    rho: float     # centre line offset (px)
    width: float   # bar width (px)
    t_lo: float    # extent along the line, t = -x*sin(theta) + y*cos(theta)
    t_hi: float
    support: int   # number of mask pixels supporting this bar


@dataclass
class BarParams:
    hsv_lo: tuple = (0, 0, 0)
    hsv_hi: tuple = (180, 80, 90)
    open_k: int = 3            # morphology: remove specks
    close_k: int = 7           # morphology: fill small holes in the bars
    canny_lo: int = 50
    canny_hi: int = 150
    hough_frac: float = 0.25   # Hough vote threshold = hough_frac * min(H, W)
    angle_tol: float = 12.0    # degrees; lines must be this close to vertical / horizontal
    orient: str = "both"       # 'v', 'h' or 'both'
    max_width: int = 60        # largest expected bar width (px)
    min_len_frac: float = 0.15 # discard bars shorter than this fraction of the image size
    min_aspect: float = 4.0    # length / width must be at least this
    mask_mode: str = "parametric"  # 'parametric' | 'hsv' | 'both' | 'lattice'
    lattice_density: float = 0.25  # 'lattice': keep components whose pixels are >= this fraction bar markers
    marker_len: int = 121      # 'lattice': markers = opening with a vertical line this long (only real bars survive)
    color: str = "hsv"         # 'hsv': inRange(hsv_lo, hsv_hi) | 'blackhat': thin dark structures (any background)
    bh_k: int = 31             # black-hat structuring element length (> bar width)
    bh_thresh: int = 40        # black-hat response (V channel) above which a pixel is "bar"
    bh_vmax: int = 110         # ... and the pixel itself must be darker than this


# ------------------------------------------------------------------ stage helpers
def hsv_threshold(img, lo, hi):
    """inRange in HSV. If lo_h > hi_h the hue range wraps around (useful for red)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lo, hi = np.array(lo, np.uint8), np.array(hi, np.uint8)
    if lo[0] <= hi[0]:
        return cv2.inRange(hsv, lo, hi)
    m1 = cv2.inRange(hsv, lo, np.array([180, hi[1], hi[2]], np.uint8))
    m2 = cv2.inRange(hsv, np.array([0, lo[1], lo[2]], np.uint8), hi)
    return cv2.bitwise_or(m1, m2)


def blackhat_response(img, k):
    """Morphological black-hat on V with a horizontal and a vertical line element:
    closing(V) - V is large on dark structures thinner than k (vertical bars / horizontal rails),
    independent of the background brightness (bright brick, dark asphalt)."""
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
    bh_v = cv2.morphologyEx(v, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    bh_h = cv2.morphologyEx(v, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    return np.maximum(bh_v, bh_h), v


def blackhat_threshold(img, p):
    bh, v = blackhat_response(img, p.bh_k)
    return (((bh > p.bh_thresh) & (v < p.bh_vmax)).astype(np.uint8)) * 255


def soft_bar_alpha(img, mask, p, lo_frac=0.4):
    """Soft matte of the bars (anti-aliased edges) from the black-hat response, limited to a band around mask."""
    bh, _ = blackhat_response(img, p.bh_k)
    lo = lo_frac * p.bh_thresh
    a = np.clip((bh.astype(np.float32) - lo) / max(p.bh_thresh * 1.5 - lo, 1), 0, 1)
    band = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0
    a = a * band
    a[cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0] = 1.0
    return a.astype(np.float32)


def clean_mask(mask, open_k, close_k):
    if open_k > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (open_k, open_k)))
    if close_k > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (close_k, close_k)))
    return mask


def hough_lines(edges, threshold):
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold)
    if lines is None:
        return np.zeros((0, 2), np.float32)
    return lines.reshape(-1, 2)  # (rho, theta), theta in [0, pi)


def split_by_orientation(lines, angle_tol_deg, orient):
    """Return {'v': [(rho, theta)], 'h': [...]}; vertical lines re-parametrised to theta in (-pi/2, pi/2]."""
    tol = np.deg2rad(angle_tol_deg)
    out = {"v": [], "h": []}
    for rho, th in lines:
        if orient in ("v", "both"):
            r, t = (rho, th) if th <= np.pi / 2 else (-rho, th - np.pi)  # wrap so vertical ~ 0
            if abs(t) < tol:
                out["v"].append((r, t))
                continue
        if orient in ("h", "both") and abs(th - np.pi / 2) < tol:
            out["h"].append((rho, th))
    # de-duplicate near-identical lines (Hough returns many neighbours of each peak)
    for k in out:
        if out[k]:
            arr = np.array(out[k])
            key = np.round(arr[:, 0] / 2).astype(int) * 1000 + np.round(np.rad2deg(arr[:, 1])).astype(int)
            _, idx = np.unique(key, return_index=True)
            out[k] = arr[np.sort(idx)]
        else:
            out[k] = np.zeros((0, 2))
    return out


def refine_line(rho, theta, ys, xs, max_w):
    """Snap one Hough line to the colour mask: find the contiguous run of mask pixels next to the line
    (along its normal) -> bar centre and width; then the extent along the line."""
    c, s_ = np.cos(theta), np.sin(theta)
    s = xs * c + ys * s_ - rho                       # signed distance to the line
    near = np.abs(s) <= max_w
    if near.sum() < 20:
        return None
    s_near = s[near]
    W = int(max_w)
    hist, _ = np.histogram(s_near, bins=np.arange(-W - 0.5, W + 1.5))
    thr = 0.5 * hist.max()
    cand = np.where(hist >= thr)[0]
    centre_bin = cand[np.argmin(np.abs(cand - W))]
    l = r = centre_bin
    while l - 1 >= 0 and hist[l - 1] >= thr:
        l -= 1
    while r + 1 < len(hist) and hist[r + 1] >= thr:
        r += 1
    if l == 0 or r == len(hist) - 1:
        return None          # run hits the search window -> object wider than max_width, not a bar
    lo, hi = (l - W) - 0.5, (r - W) + 0.5
    in_bar = near.copy()
    in_bar[near] = (s_near >= lo) & (s_near <= hi)
    t = -xs[in_bar] * s_ + ys[in_bar] * c
    if t.size < 20:
        return None
    t_lo, t_hi = longest_run(t, width=hi - lo, gap=max_w)
    return rho + (lo + hi) / 2, hi - lo, float(t_lo), float(t_hi), int(in_bar.sum())


def longest_run(t, width, gap):
    """Extent of the bar along the line = longest stretch where the band is mostly filled,
    allowing gaps up to `gap` px (other bars crossing, small occlusions). Separate objects that only
    happen to lie on the same line (posters, door frames) end up in other runs."""
    t0 = np.floor(t.min())
    counts = np.bincount((t - t0).astype(int))
    filled = counts >= 0.5 * max(width, 1)
    idx = np.where(filled)[0]
    if idx.size == 0:
        return float(t.min()), float(t.max())
    breaks = np.where(np.diff(idx) > gap)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    k = np.argmax(ends - starts)
    return float(t0 + starts[k]), float(t0 + ends[k] + 1)


def merge_duplicates(bars):
    """Left and right edges of the same bar refine to the same run -> keep one per bar."""
    bars = sorted(bars, key=lambda b: (b.orient, b.rho))
    merged = []
    for b in bars:
        if merged:
            m = merged[-1]
            same_orient = m.orient == b.orient and abs(m.theta - b.theta) < np.deg2rad(5)
            overlap = min(m.rho + m.width / 2, b.rho + b.width / 2) - max(m.rho - m.width / 2, b.rho - b.width / 2)
            if same_orient and overlap > 0.5 * min(m.width, b.width):
                if b.support > m.support:
                    merged[-1] = b
                continue
        merged.append(b)
    return merged


def vertical_bars(mask, L=41):
    """Vertical bars only (rails removed): opening with a long vertical line."""
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L)))


def reconstruct_lattice(mask, marker_len=121, min_density=0.25, min_share=0.005):
    """Morphological reconstruction of the fence: markers are long vertical runs (opening with a 1 x marker_len
    line -> only real bars survive, not cracks in the asphalt or texture). A real fence is a connected lattice
    (bars joined by rails), so we keep the connected components of the colour mask that consist mostly of
    markers (density = markers / area; fence ~0.7, asphalt cracks < 0.05) and are not tiny.
    Pixel-accurate (no straight-line model), rails and finials included."""
    marker = vertical_bars(mask, marker_len) > 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1 or not marker.any():
        return mask
    cnt = np.bincount(lab[marker], minlength=n).astype(np.float64)
    density = cnt / np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    share = cnt / marker.sum()
    ok = (density >= min_density) & (share >= min_share)
    ok[0] = False
    return np.isin(lab, np.where(ok)[0]).astype(np.uint8) * 255


def render_bars(bars, shape):
    H, W = shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    mask = np.zeros((H, W), bool)
    for b in bars:
        c, s_ = np.cos(b.theta), np.sin(b.theta)
        s = xx * c + yy * s_ - b.rho
        t = -xx * s_ + yy * c
        mask |= (np.abs(s) <= b.width / 2) & (t >= b.t_lo) & (t <= b.t_hi)
    return mask.astype(np.uint8) * 255


def hough_space_image(edges, max_pts=30000):
    """Visualise the Hough accumulator (theta in [-90, 90) deg, rho) as a heat map."""
    ys, xs = np.nonzero(edges)
    if xs.size == 0:
        return np.zeros((200, 180, 3), np.uint8)
    if xs.size > max_pts:
        sel = np.random.default_rng(0).choice(xs.size, max_pts, replace=False)
        xs, ys = xs[sel], ys[sel]
    thetas = np.deg2rad(np.arange(-90, 90))
    diag = int(np.hypot(*edges.shape)) + 1
    rhos = np.outer(xs, np.cos(thetas)) + np.outer(ys, np.sin(thetas))          # (N, 180)
    acc = np.zeros((2 * diag + 1, len(thetas)), np.float32)
    ti = np.broadcast_to(np.arange(len(thetas)), rhos.shape)
    np.add.at(acc, (np.round(rhos).astype(int) + diag, ti), 1)
    acc = np.log1p(acc)
    acc = (255 * acc / acc.max()).astype(np.uint8)
    img = cv2.applyColorMap(cv2.resize(acc, (360, 400), interpolation=cv2.INTER_AREA), cv2.COLORMAP_INFERNO)
    for deg in (-90, 0, 90):  # axis ticks
        x = int((deg + 90) / 180 * 359)
        cv2.putText(img, f"{deg}", (min(x, 330), 395), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(img, "theta (deg) ->   rho ^", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return img


def draw_lines(img, lines_by_orient, color_v=(0, 0, 255), color_h=(255, 0, 0)):
    out = img.copy()
    L = 3000
    for k, col in (("v", color_v), ("h", color_h)):
        for rho, th in lines_by_orient[k]:
            a, b = np.cos(th), np.sin(th)
            x0, y0 = a * rho, b * rho
            p1 = (int(x0 - L * b), int(y0 + L * a))
            p2 = (int(x0 + L * b), int(y0 - L * a))
            cv2.line(out, p1, p2, col, 1, cv2.LINE_AA)
    return out


def draw_bars(img, bars):
    out = img.copy()
    for i, b in enumerate(bars):
        c, s_ = np.cos(b.theta), np.sin(b.theta)
        # centre line endpoints from (s=0, t=t_lo/t_hi)
        p = lambda t: (int(b.rho * c - t * s_), int(b.rho * s_ + t * c))
        cv2.line(out, p(b.t_lo), p(b.t_hi), (0, 0, 255) if b.orient == "v" else (255, 0, 0), 2, cv2.LINE_AA)
        x, y = p((b.t_lo + b.t_hi) / 2)
        cv2.putText(out, f"{i}:w={b.width:.0f}", (x + 4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return out


# ------------------------------------------------------------------------ main API
def detect_bars(img, p: BarParams, debug_dir=None):
    """Return (bar_mask uint8 0/255, list[Bar])."""
    H, W = img.shape[:2]
    raw = blackhat_threshold(img, p) if p.color == "blackhat" else hsv_threshold(img, p.hsv_lo, p.hsv_hi)
    clean = clean_mask(raw, p.open_k, p.close_k)
    edges = cv2.Canny(clean, p.canny_lo, p.canny_hi)
    thr = max(10, int(p.hough_frac * min(H, W)))
    lines = split_by_orientation(hough_lines(edges, thr), p.angle_tol, p.orient)

    ys, xs = np.nonzero(clean)
    ys, xs = ys.astype(np.float32), xs.astype(np.float32)
    min_len = p.min_len_frac * min(H, W)
    bars = []
    for k in ("v", "h"):
        for rho, th in lines[k]:
            r = refine_line(rho, th, ys, xs, p.max_width)
            if r is None:
                continue
            rho_c, w, t_lo, t_hi, sup = r
            if t_hi - t_lo < min_len or w < 2 or (t_hi - t_lo) < p.min_aspect * w:
                continue     # too short, or not elongated enough to be a bar (posters, doors, ...)
            bars.append(Bar(k, float(th), float(rho_c), float(w), t_lo, t_hi, sup))
    bars = merge_duplicates(bars)

    param_mask = render_bars(bars, img.shape)
    if p.mask_mode == "hsv":
        mask = clean
    elif p.mask_mode == "lattice":  # (see reconstruct_lattice)
        mask = reconstruct_lattice(clean, p.marker_len, p.lattice_density)
    elif p.mask_mode == "both":
        mask = cv2.bitwise_and(param_mask, cv2.dilate(clean, np.ones((5, 5), np.uint8)))
    else:
        mask = param_mask

    if debug_dir:
        ensure_dir(debug_dir)
        cv2.imwrite(os.path.join(debug_dir, "01_hsv_raw.png"), raw)
        cv2.imwrite(os.path.join(debug_dir, "02_hsv_clean.png"), clean)
        cv2.imwrite(os.path.join(debug_dir, "03_edges.png"), edges)
        cv2.imwrite(os.path.join(debug_dir, "04_hough_lines.png"), draw_lines(img, lines))
        cv2.imwrite(os.path.join(debug_dir, "05_hough_space.png"), hough_space_image(edges))
        cv2.imwrite(os.path.join(debug_dir, "06_bars_fitted.png"), draw_bars(img, bars))
        cv2.imwrite(os.path.join(debug_dir, "07_bar_mask.png"), mask)
        cv2.imwrite(os.path.join(debug_dir, "08_bar_mask_overlay.png"), overlay(img, mask > 0, (0, 0, 255)))
        with open(os.path.join(debug_dir, "bars.json"), "w") as f:
            json.dump({"n_hough_lines": {k: int(len(v)) for k, v in lines.items()},
                       "bars": [asdict(b) for b in bars], "params": asdict(p)}, f, indent=2)
    ws = [round(b.width) for b in bars]
    print(f"[bar_mask] Hough lines: v={len(lines['v'])} h={len(lines['h'])} -> {len(bars)} bars "
          f"(widths: {ws if len(ws) <= 20 else f'median {np.median(ws):.0f}'}), mask mode {p.mask_mode}: "
          f"{int((mask > 0).sum())} px")
    return mask, bars


def add_bar_args(ap):
    g = ap.add_argument_group("bar detection (HSV + Hough)")
    d = BarParams()
    g.add_argument("--hsv-lo", type=int, nargs=3, default=list(d.hsv_lo), help="H S V lower bound (H in 0..180)")
    g.add_argument("--hsv-hi", type=int, nargs=3, default=list(d.hsv_hi), help="H S V upper bound")
    g.add_argument("--open-k", type=int, default=d.open_k)
    g.add_argument("--close-k", type=int, default=d.close_k)
    g.add_argument("--hough-frac", type=float, default=d.hough_frac)
    g.add_argument("--angle-tol", type=float, default=d.angle_tol)
    g.add_argument("--orient", choices=["v", "h", "both"], default=d.orient)
    g.add_argument("--max-width", type=int, default=d.max_width)
    g.add_argument("--min-len-frac", type=float, default=d.min_len_frac)
    g.add_argument("--min-aspect", type=float, default=d.min_aspect)
    g.add_argument("--mask-mode", choices=["parametric", "hsv", "both", "lattice"], default=d.mask_mode)
    g.add_argument("--bar-color", choices=["hsv", "blackhat"], default=d.color,
                   help="colour stage: HSV range, or black-hat (thin dark bars on any background)")
    g.add_argument("--bh-k", type=int, default=d.bh_k)
    g.add_argument("--bh-thresh", type=int, default=d.bh_thresh)
    g.add_argument("--bh-vmax", type=int, default=d.bh_vmax)


def bar_params_from_args(a):
    return BarParams(hsv_lo=tuple(a.hsv_lo), hsv_hi=tuple(a.hsv_hi), open_k=a.open_k, close_k=a.close_k,
                     hough_frac=a.hough_frac, angle_tol=a.angle_tol, orient=a.orient, max_width=a.max_width,
                     min_len_frac=a.min_len_frac, min_aspect=a.min_aspect, mask_mode=a.mask_mode,
                     color=a.bar_color, bh_k=a.bh_k, bh_thresh=a.bh_thresh, bh_vmax=a.bh_vmax)


def main():
    ap = argparse.ArgumentParser(description="Detect bars in one image (HSV + Hough).")
    ap.add_argument("image")
    ap.add_argument("--out", default="debug/bars")
    add_bar_args(ap)
    a = ap.parse_args()
    img = cv2.imread(a.image)
    if img is None:
        raise IOError(a.image)
    detect_bars(img, bar_params_from_args(a), a.out)
    print(f"[bar_mask] debug images -> {a.out}")


if __name__ == "__main__":
    main()
