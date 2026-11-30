"""
person_mask.py -- Step 2: segment the moving person by background subtraction.

    diff to background (Lab distance)  ->  remove cast shadows (HSV test)
    ->  morphology open / close        ->  connected components, keep the person  ->  fill holes

The background is the pixel-wise median of the first frames of the clip (the clip should start empty),
or an image passed with --bg.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PersonParams:
    diff_thresh: float = 20.0    # Lab distance above which a pixel is foreground
    shadow: bool = True          # suppress cast shadows
    shadow_v_lo: float = 0.35    # shadow = darker by this ratio range ...
    shadow_v_hi: float = 0.92
    shadow_ds: int = 40          # ... with small saturation change ...
    shadow_dh: int = 12          # ... and small hue change
    open_k: int = 5
    close_k: int = 15
    bridge_w: int = 0            # >0: close gaps of this width before CCL (bars cut the person apart)
    keep_ratio: float = 0.15     # keep components >= keep_ratio * largest (arms / legs cut off by bars)
    min_area_frac: float = 0.002 # ignore everything if the largest blob is smaller than this * image area


class PersonSegmenter:
    def __init__(self, background, params: PersonParams = PersonParams()):
        self.p = params
        self.bg = background
        self.bg_lab = cv2.cvtColor(background, cv2.COLOR_BGR2LAB).astype(np.float32)
        self.bg_hsv = cv2.cvtColor(background, cv2.COLOR_BGR2HSV).astype(np.float32)
        self.last_debug = {}

    def foreground(self, frame):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        dist = np.linalg.norm(lab - self.bg_lab, axis=2)
        fg = dist > self.p.diff_thresh
        shadow = np.zeros_like(fg)
        if self.p.shadow:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
            ratio = (hsv[..., 2] + 1) / (self.bg_hsv[..., 2] + 1)
            dh = np.abs(hsv[..., 0] - self.bg_hsv[..., 0])
            dh = np.minimum(dh, 180 - dh)
            ds = np.abs(hsv[..., 1] - self.bg_hsv[..., 1])
            shadow = fg & (ratio > self.p.shadow_v_lo) & (ratio < self.p.shadow_v_hi) & \
                     (ds < self.p.shadow_ds) & (dh < self.p.shadow_dh)
            fg = fg & ~shadow
        return fg.astype(np.uint8) * 255, shadow, dist

    def __call__(self, frame):
        """Return person mask (uint8 0/255). Intermediate results are kept in self.last_debug."""
        p = self.p
        raw, shadow, dist = self.foreground(frame)
        m = raw
        if p.open_k > 1:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.open_k,) * 2))
        if p.close_k > 1:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.close_k,) * 2))
        if p.bridge_w > 0:  # bridge across the bars so the person stays one blob
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (p.bridge_w, 1)))

        n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        person = np.zeros_like(m)
        if n > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            big = areas.max()
            if big >= p.min_area_frac * m.size:
                # keep big blobs, plus small blobs whose centre lies inside the (enlarged) box of the main
                # blob -- e.g. the head / hair when the face colour is close to the wall colour
                main = 1 + int(np.argmax(areas))
                x, y, w, h = stats[main, :4]
                cx, cy = cents[1:, 0], cents[1:, 1]
                near = (cx > x - 0.25 * w) & (cx < x + 1.25 * w) & (cy > y - 0.25 * h) & (cy < y + 1.25 * h)
                keep = 1 + np.where((areas >= p.keep_ratio * big) | (near & (areas >= 0.005 * big)))[0]
                person = np.isin(lab, keep).astype(np.uint8) * 255
                person = fill_holes(person)

        self.last_debug = {"raw": raw, "shadow": shadow, "morph": m, "labels": lab, "n_labels": n}
        return person


def fill_holes(mask):
    h, w = mask.shape
    ff = mask.copy()
    pad = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, pad, (0, 0), 255)          # assumes (0,0) is background
    return mask | cv2.bitwise_not(ff)


def colorize_labels(labels):
    """Random colour per connected component (debug figure)."""
    rng = np.random.default_rng(1)
    lut = rng.integers(60, 255, (labels.max() + 1, 3), dtype=np.uint8)
    lut[0] = 0
    return lut[labels]


def foot_y(mask, q=99.0):
    """Lowest point of the person (robust percentile of row indices). NaN if empty."""
    ys = np.nonzero(mask)[0]
    return float(np.percentile(ys, q)) if ys.size else np.nan


def add_person_args(ap):
    g = ap.add_argument_group("person segmentation")
    d = PersonParams()
    g.add_argument("--diff-thresh", type=float, default=d.diff_thresh)
    g.add_argument("--no-shadow", action="store_true", help="disable shadow suppression")
    g.add_argument("--person-open", type=int, default=d.open_k)
    g.add_argument("--person-close", type=int, default=d.close_k)
    g.add_argument("--keep-ratio", type=float, default=d.keep_ratio)


def person_params_from_args(a, bridge_w=0):
    return PersonParams(diff_thresh=a.diff_thresh, shadow=not a.no_shadow, open_k=a.person_open,
                        close_k=a.person_close, keep_ratio=a.keep_ratio, bridge_w=bridge_w)
