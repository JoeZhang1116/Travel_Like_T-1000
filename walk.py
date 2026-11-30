"""
walk.py -- gait-driven synthesis of the missing "walk through the fence" frames.

The real clips are   before: walk ... (stop behind the fence)        after: (stand in front) ... walk away
The stops are what makes a plain join look fake. Instead we
    1. cut 'before' while the person is still walking and 'after' shortly before they start walking again,
    2. measure the person's image geometry over time (feet y, x-centre, height) -> speed, walking / standing,
    3. find the gait period P in the last walking frames of 'before' (most similar pose P frames apart)
       -> a seamless walk loop made of REAL frames (real leg / arm motion),
    4. plan a smooth trajectory (cubic Hermite) from the walking state at the 'before' cut (position + velocity)
       to the standing state at the 'after' cut (position, velocity 0),
    5. replay the walk loop along that trajectory: every source frame is moved / scaled with a similarity
       transform from its own (smoothed) geometry to the planned one, and the gait slows down with the speed.
The fence effect is timed where the planned feet cross the fence line.
"""
import cv2
import numpy as np


# ------------------------------------------------------------------ geometry / speed
def mask_geometry(mask):
    """(bot, cx, h, top) of a person mask; NaNs if (almost) empty."""
    ys, xs = np.nonzero(mask)
    if ys.size < 200:
        return np.array([np.nan] * 4)
    top, bot = np.percentile(ys, 0.5), np.percentile(ys, 99.5)
    return np.array([bot, xs.mean(), bot - top, top])


def smooth_series(G, win=9):
    """Moving average along time per column, NaNs interpolated (edges held)."""
    G = np.array(G, float)
    out = np.empty_like(G)
    idx = np.arange(len(G))
    k = np.ones(win) / win
    for c in range(G.shape[1]):
        y = G[:, c]
        ok = ~np.isnan(y)
        if ok.sum() == 0:
            out[:, c] = y
            continue
        y = np.interp(idx, idx[ok], y[ok])
        pad = np.pad(y, (win // 2, win - 1 - win // 2), mode="edge")
        out[:, c] = np.convolve(pad, k, mode="valid")
    return out


def speed(Gs, present=None):
    """Image-plane speed of the person (px / frame) from smoothed geometry: feet + centre + height change."""
    d = np.gradient(Gs[:, :3], axis=0)
    sp = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2) + np.abs(d[:, 2])
    if present is not None:
        sp[~present] = np.nan
    return sp


def planar_speed(v):
    """Speed used for the gait rate: feet motion in the image (bot, cx)."""
    return float(np.hypot(v[0], v[1]))


def find_before_cut(sp, frac=0.3, floor=1.2, win=20, keep=0.6):
    """Last frame of SUSTAINED walking: the mean speed over the preceding `win` frames (one gait cycle or so)
    must still be >= keep * the typical walking speed, and the frame itself must be moving. A single noisy
    spike at the end of the clip (mask jitter while standing) does not count."""
    s = np.nan_to_num(sp)
    thr = max(floor, frac * np.nanpercentile(sp, 90))
    level = np.median(s[s > thr]) if (s > thr).any() else thr
    k = np.ones(win) / win
    run = np.convolve(np.pad(s, (win - 1, 0), mode="edge"), k, mode="valid")    # mean of s[i-win+1 .. i]
    ok = np.where((run >= keep * level) & (s >= 0.5 * level))[0]
    return (int(ok[-1]) if ok.size else len(sp) - 1), thr


def find_walk_start(sp, frac=0.25, floor=1.5):
    """First frame of the 'after' clip where the person starts walking."""
    thr = max(floor, frac * np.nanpercentile(sp[~np.isnan(sp)], 90))
    walk = np.where(np.nan_to_num(sp) > thr)[0]
    return (int(walk[0]) if walk.size else 0), thr


def walk_start_before(sp, a_cut, thr, max_gap=12):
    """First frame of the walking stretch that ends at a_cut (speed dips between steps up to max_gap frames
    are tolerated)."""
    i, gap = a_cut, 0
    while i > 0:
        slow = np.isnan(sp[i - 1]) or sp[i - 1] < 0.5 * thr
        gap = gap + 1 if slow else 0
        if gap > max_gap:
            return i + gap - 1
        i -= 1
    return 0


# ------------------------------------------------------------------ gait period
def pose_descriptor(img, mask, size=(32, 80)):
    """Scale-normalised appearance of the person: bbox crop, resized; grey (z-scored inside the mask) + mask."""
    ys, xs = np.nonzero(mask)
    if ys.size < 200:
        return None
    y0, y1 = np.percentile(ys, [0.5, 99.5]).astype(int)
    cx, h = xs.mean(), y1 - y0
    x0, x1 = int(cx - 0.35 * h), int(cx + 0.35 * h)
    H, W = mask.shape
    pad = lambda a: cv2.copyMakeBorder(a, h, h, h, h, cv2.BORDER_CONSTANT, value=0)
    g = pad(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32))
    m = pad(mask.astype(np.float32))
    g = cv2.resize(g[y0 + h:y1 + h, x0 + h:x1 + h], size, interpolation=cv2.INTER_AREA)
    m = cv2.resize(m[y0 + h:y1 + h, x0 + h:x1 + h], size, interpolation=cv2.INTER_AREA)
    sel = m > 0.5
    if sel.sum() > 10:
        g = (g - g[sel].mean()) / (g[sel].std() + 1e-3)
    return np.concatenate([(g * m).ravel(), 2.0 * m.ravel()])


def gait_period(desc, p_min=14, p_max=42, n_cmp=6):
    """desc: descriptors of consecutive frames ending at the cut (desc[-1] = cut frame).
    Returns (P, costs): P minimises the mean distance between frame t and t-P over the last n_cmp frames."""
    n = len(desc)
    costs = {}
    for P in range(p_min, min(p_max, n - n_cmp) + 1):
        d = []
        for i in range(n_cmp):
            a, b = desc[n - 1 - i], desc[n - 1 - i - P]
            if a is not None and b is not None:
                d.append(np.mean(np.abs(a - b)))
        if d:
            costs[P] = float(np.mean(d))
    if not costs:
        return max(p_min, n - n_cmp), costs
    return min(costs, key=costs.get), costs


# ------------------------------------------------------------------ trajectory
def hermite(p0, v0, p1, v1, n):
    """Positions for the n frames strictly between p0 (frame 0) and p1 (frame n+1); v in px / frame.
    Returns (pos (n, d), vel (n, d))."""
    T = n + 1
    tau = np.arange(1, n + 1)[:, None] / T
    h00 = 2 * tau ** 3 - 3 * tau ** 2 + 1
    h10 = tau ** 3 - 2 * tau ** 2 + tau
    h01 = -2 * tau ** 3 + 3 * tau ** 2
    h11 = tau ** 3 - tau ** 2
    pos = h00 * p0 + h10 * T * v0 + h01 * p1 + h11 * T * v1
    d00 = 6 * tau ** 2 - 6 * tau
    d10 = 3 * tau ** 2 - 4 * tau + 1
    d01 = -6 * tau ** 2 + 6 * tau
    d11 = 3 * tau ** 2 - 2 * tau
    vel = (d00 * p0 + d10 * T * v0 + d01 * p1 + d11 * T * v1) / T
    return pos, vel


def auto_length(p0, v0, p1, fps, lo_s=0.9, hi_s=2.0, k=1.5):
    """Frames needed to go from p0 (moving at v0) to p1 (at rest) without overshoot: with a cubic that starts at
    v0 and ends at 0, an average speed of ~v0 / k looks like natural deceleration."""
    d = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    v = max(planar_speed(v0), 0.8)
    return int(np.clip(round(k * d / v), lo_s * fps, hi_s * fps))


def similarity(g_src, g_dst):
    """2x3 matrix mapping a person with geometry g_src = (bot, cx, h, ...) onto g_dst (feet + centre + height)."""
    k = g_dst[2] / g_src[2]
    return np.float32([[k, 0, g_dst[1] - k * g_src[1]], [0, k, g_dst[0] - k * g_src[0]]])
