"""
effects.py -- Step 3/4: grow the bars into the person with dilation, shrink them back with erosion,
and render the grown region (liquid metal / extruded bar / flat colour).

Notation (all boolean masks, same size as the frame)
    B      bar mask (static, from bar_mask.py)
    P      person mask of the current frame (person_mask.py)
    r(t)   signed radius from the schedule: r > 0 dilation, r < 0 erosion
    Bm     = dilate(B, r) or erode(B, |r|)
    M      = (B & ~P) | (Bm & P)   bars outside the person never change, only the part inside P grows / shrinks
    ring   = M & ~B                grown part (covers person pixels)      -> rendered with the fill mode
    core   = M & B                 visible original bar pixels            -> bar appearance
    eroded = B & ~M                bar pixels removed (person in front)   -> person appearance
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class EffectParams:
    r_max: int = 25               # max dilation radius (px)
    schedule: str = "bulge"       # 'bulge': 0 -> +r_max -> 0 (dilate, then erode back to the original mask)
                                  # 'pass' : 0 -> +r_max -> -r_neg (keep eroding until the bars vanish inside
                                  #          the person, after the segment the person is drawn in front of the bars)
    kernel: str = "ellipse"       # 'ellipse' | 'hline' (grow sideways only) | 'vline'
    erode_kernel: str = "ellipse" # element for the erosion phase (r < 0)
    fill: str = "chrome"          # 'chrome' | 'extrude' | 'flat'
    feather: float = 1.5          # Gaussian sigma for soft ring edges
    chrome_round: int = 10        # width (px) of the rounded metal lip
    chrome_reflect: float = 40.0  # how far (px) the reflection lookup moves with the surface normal
    chrome_contrast: float = 1.8
    tint: tuple = (1.05, 0.97, 1.0)  # BGR multiplier -> slightly purple / blue chrome like the film


# --------------------------------------------------------------------- schedule
def radius_at(u, p: EffectParams, r_neg):
    """u in [0, 1] is the position inside the key segment."""
    u = float(np.clip(u, 0, 1))
    if p.schedule == "bulge":
        return p.r_max * np.sin(np.pi * u)
    if p.schedule == "pass":
        if u <= 0.5:
            return p.r_max * np.sin(np.pi * u)
        v = (u - 0.5) / 0.5
        return p.r_max + (-r_neg - p.r_max) * (1 - np.cos(np.pi * v)) / 2
    raise ValueError(p.schedule)


def kernel(r, kind):
    r = int(round(abs(r)))
    if kind == "hline":
        return cv2.getStructuringElement(cv2.MORPH_RECT, (2 * r + 1, 1))
    if kind == "vline":
        return cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * r + 1))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def morph_bars(B_u8, r, kind, erode_kind=None):
    """Signed morphology: dilate with `kind` for r > 0, erode with `erode_kind` (default: same) for r < 0.
    An isotropic erosion element matters when growing sideways only ('hline'): a horizontal rail eroded with a
    horizontal line would survive much longer than the vertical bars and stay stuck inside the body."""
    if round(r) > 0:
        return cv2.dilate(B_u8, kernel(r, kind)) > 0
    if round(r) < 0:
        return cv2.erode(B_u8, kernel(r, erode_kind or kind)) > 0
    return B_u8 > 0


# ----------------------------------------------------------------------- fills
def chrome_fill(frame, M, p: EffectParams, env=None):
    """Liquid-metal shading for region M.
    height h from the distance transform (rounded lip) -> normals from Sobel gradients ->
    environment reflection lookup + Lambert + specular -> desaturated, tinted chrome."""
    M_u8 = M.astype(np.uint8)
    d = cv2.distanceTransform(M_u8, cv2.DIST_L2, 5)
    x = np.clip(d / max(p.chrome_round, 1), 0, 1)
    h = np.sqrt(1 - (1 - x) ** 2) * p.chrome_round                     # height in px, quarter-circle profile
    h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), 1.0)
    hx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8
    hy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8
    n = np.dstack([-hx, -hy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    nx, ny, nz = n[..., 0], n[..., 1], n[..., 2]

    # environment = blurred, upside-down frame (the room reflected in the metal)
    if env is None:
        env = cv2.GaussianBlur(cv2.flip(frame, 0), (0, 0), 3)
    H, W = M.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rx, ry = 2 * nz * nx, 2 * nz * ny                                  # reflection of view ray (0,0,1)
    refl = cv2.remap(env, xx + p.chrome_reflect * rx, yy + p.chrome_reflect * ry,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    g = cv2.cvtColor(refl, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = g[M].mean() if M.any() else g.mean()
    g = (g - mean) * p.chrome_contrast + 150

    L = np.array([-0.45, -0.6, 0.66], np.float32)
    L /= np.linalg.norm(L)
    ndl = np.clip(n @ L, 0, 1)
    spec = ndl ** 40
    val = g * (0.55 + 0.45 * ndl) * (0.55 + 0.45 * nz) + 230 * spec
    out = np.clip(np.dstack([val * t for t in p.tint]), 0, 255)
    return out.astype(np.float32), {"height": h, "normal": n}


class Compositor:
    def __init__(self, bar_mask, params: EffectParams, plate=None, bar_alpha=None):
        """bar_mask: uint8/bool bar mask.  plate: image with bars (mode 'plate'); None = bars are already
        in the video (mode 'single').  bar_alpha: optional soft matte of the bars (float 0..1)."""
        self.p = params
        self.B = bar_mask > 0
        self.B_u8 = self.B.astype(np.uint8) * 255
        self.plate = plate
        if bar_alpha is None:
            bar_alpha = cv2.GaussianBlur(self.B.astype(np.float32), (0, 0), 0.7)
        self.bar_alpha = bar_alpha.astype(np.float32)
        # bar widths -> how far we must erode to make a bar disappear (schedule 'pass')
        dist_in = cv2.distanceTransform(self.B_u8, cv2.DIST_L2, 5)
        self.r_neg = int(np.ceil(dist_in.max())) + 2
        # nearest bar pixel for every pixel (for the 'extrude' fill)
        self._nearest = None
        if params.fill == "extrude":
            from scipy import ndimage
            # sample colours from the bar interior: the mask edge may contain a few background/person pixels
            inner = cv2.erode(self.B_u8, np.ones((5, 5), np.uint8)) > 0
            src = inner if inner.any() else self.B
            _, idx = ndimage.distance_transform_edt(~src, return_indices=True)
            self._nearest = idx
            self._dist_to_bar = ndimage.distance_transform_edt(~self.B).astype(np.float32)

    # ------------------------------------------------------------------ regions
    def regions(self, P, r, phase):
        B = self.B
        if phase == "before":
            M = B.copy()
        elif phase == "after":
            M = (B & ~P) if self.p.schedule == "pass" else B.copy()
        else:
            Bm = morph_bars(self.B_u8, r, self.p.kernel, self.p.erode_kernel)
            M = (B & ~P) | (Bm & P)
        return {"M": M, "ring": M & ~B, "core": M & B, "eroded": B & ~M}

    # ------------------------------------------------------------------- render
    def render(self, frame, P, r=0.0, phase="during"):
        P = P > 0
        R = self.regions(P, r, phase)
        out = frame.astype(np.float32)
        dbg = dict(R)

        # 1) bars that stay visible
        if self.plate is not None:
            core_soft = cv2.dilate(R["core"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            a = (self.bar_alpha * core_soft)[..., None]
            out = out * (1 - a) + self.plate.astype(np.float32) * a

        # 2) bars removed inside the person (only possible with r < 0)
        if R["eroded"].any() and self.plate is None:
            # single-video mode: the person behind the bar was never filmed -> inpaint (rough)
            m = cv2.dilate(R["eroded"].astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
            out = cv2.inpaint(np.clip(out, 0, 255).astype(np.uint8), m, 5, cv2.INPAINT_TELEA).astype(np.float32)
        # (plate mode: the raw frame has no bars, so the person is already there)

        # 3) grown ring
        if R["ring"].any():
            bar_src = self.plate if self.plate is not None else frame
            if self.p.fill == "chrome":
                fill, cdbg = chrome_fill(np.clip(out, 0, 255).astype(np.uint8), R["M"], self.p)
                dbg.update(cdbg)
            elif self.p.fill == "extrude":
                iy, ix = self._nearest
                fill = bar_src[iy, ix].astype(np.float32)
                shade = 1 - 0.35 * np.clip(self._dist_to_bar / max(self.p.r_max, 1), 0, 1)
                fill *= shade[..., None]
            else:  # flat
                inner = cv2.erode(self.B_u8, np.ones((5, 5), np.uint8)) > 0
                col = bar_src[inner if inner.any() else self.B].reshape(-1, 3).mean(0)
                fill = np.broadcast_to(col, out.shape).astype(np.float32)
            a = cv2.GaussianBlur(R["ring"].astype(np.float32), (0, 0), self.p.feather)[..., None]
            out = out * (1 - a) + fill * a
            dbg["fill"] = fill

        return np.clip(out, 0, 255).astype(np.uint8), dbg


class SplitWarp:
    """Backward map that squeezes the body away from every vertical bar ("the body parts around the bars").

    For a pixel between two bar centres cL < x < cR (gap D = cR - cL, local v = x - cL), the content of the
    whole gap [0, D] is compressed into [q, D - q]:      v_src = (v - q) * D / (D - 2q)
    so nothing of the body is lost under the bar -- it is pushed into the gaps. The strip |v| < q around each
    bar is the "split", which the compositor covers with the bar (core) and the liquid-metal rim (ring).
    q is tied to the dilation radius: q = bar half-width + r (r > 0), 0 when the bar is not inside the body.
    Rows without bars (above / below the fence) are blended out smoothly so the head is not torn off.
    """

    def __init__(self, vbar_mask, y_sigma=12.0, min_h=60, max_w=30):
        Bv = (vbar_mask > 0).astype(np.uint8)
        H, W = Bv.shape
        self.lines = fit_bar_lines(Bv, min_h, max_w)       # [(a, b, y0, y1, half_w)]  x = a*y + b
        self.cL = np.full((H, W), np.nan, np.float32)
        self.cR = np.full((H, W), np.nan, np.float32)
        xs = np.arange(W, dtype=np.float32)
        has = np.zeros(H, np.float32)
        for y in range(H):
            c = np.sort([a * y + b for a, b, y0, y1, _ in self.lines if y0 <= y <= y1]).astype(np.float32)
            if len(c) < 2:
                continue
            i = np.searchsorted(c, xs, side="right")
            ok = (i > 0) & (i < len(c))
            self.cL[y, ok] = c[i[ok] - 1]
            self.cR[y, ok] = c[i[ok]]
            has[y] = 1
        self.half_w = float(np.median([l[4] for l in self.lines])) if self.lines else 3.0
        # per-row weight: ~1 inside the fence, fades to 0 above / below it
        self.cov = cv2.GaussianBlur(has.reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=y_sigma).reshape(-1, 1)
        self.xx, self.yy = np.meshgrid(xs, np.arange(H, dtype=np.float32))

    def draw(self, img):
        out = img.copy()
        for a, b, y0, y1, hw in self.lines:
            cv2.line(out, (int(a * y0 + b), int(y0)), (int(a * y1 + b), int(y1)), (0, 255, 255), 1, cv2.LINE_AA)
        return out

    def maps(self, q):
        """(map_x, map_y) for cv2.remap with split half-width q (px)."""
        if q <= 0:
            return self.xx, self.yy
        D = self.cR - self.cL
        qe = np.minimum(q * self.cov, 0.45 * np.nan_to_num(D, nan=0))
        v = self.xx - self.cL
        vs = (v - qe) * D / np.maximum(D - 2 * qe, 1)
        vs = np.clip(vs, 0, D)                       # inside the split: clamp to the strip edge
        mx = np.where(np.isnan(D), self.xx, self.cL + vs).astype(np.float32)
        return mx, self.yy

    def __call__(self, img, q, interp=cv2.INTER_LINEAR):
        mx, my = self.maps(q)
        return cv2.remap(img, mx, my, interp, borderMode=cv2.BORDER_REPLICATE)


def fit_bar_lines(Bv, min_h=60, max_w=30, merge_px=4.0):
    """One straight centre line per vertical bar: least-squares x = a*y + b on every connected component of the
    vertical-bar mask, collinear pieces merged. Returns [(a, b, y_top, y_bottom, half_width)] sorted by x."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(Bv, connectivity=8)
    pieces = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if h < min_h or area / h > max_w:
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        a, b = np.polyfit(ys + y, xs + x, 1)
        pieces.append([a, b, y, y + h - 1, area / h / 2, area])
    pieces.sort(key=lambda p: p[0] * (p[2] + p[3]) / 2 + p[1])
    lines = []
    for p in pieces:
        if lines:
            q = lines[-1]
            ym = (p[2] + p[3]) / 2
            if abs((q[0] * ym + q[1]) - (p[0] * ym + p[1])) < merge_px:   # same bar, other piece
                wq, wp = q[5], p[5]
                q[0], q[1] = (q[0] * wq + p[0] * wp) / (wq + wp), (q[1] * wq + p[1] * wp) / (wq + wp)
                q[2], q[3] = min(q[2], p[2]), max(q[3], p[3])
                q[4] = (q[4] * wq + p[4] * wp) / (wq + wp)
                q[5] = wq + wp
                continue
        lines.append(p)
    return [(float(a), float(b), int(y0), int(y1), float(hw)) for a, b, y0, y1, hw, _ in lines]


def split_amount(r, r_max, half_w, rising):
    """Split half-width q for the signed radius r: grows with r while the bars enter the body,
    shrinks to 0 as the bars are eroded away (body closes in front of them)."""
    if rising:
        return max(0.0, r / max(r_max, 1e-6)) * (half_w + r_max)
    return max(0.0, half_w + r)


def region_viz(frame, P, R):
    """Colour-coded debug image: person green, visible bar red, grown ring yellow, eroded bar blue."""
    v = (frame * 0.45).astype(np.uint8)
    v[P > 0] = (v[P > 0] * 0.5 + np.array([0, 140, 0]) * 0.5).astype(np.uint8)
    v[R["core"]] = (0, 0, 230)
    v[R["ring"]] = (0, 230, 255)
    v[R["eroded"]] = (255, 120, 0)
    return v


def normal_viz(n):
    return ((n * 0.5 + 0.5)[..., ::-1] * 255).astype(np.uint8)  # n -> RGB, shown as BGR


def add_effect_args(ap):
    g = ap.add_argument_group("effect (dilation / erosion + fill)")
    d = EffectParams()
    g.add_argument("--r-max", type=int, default=d.r_max, help="max dilation radius in px")
    g.add_argument("--schedule", choices=["bulge", "pass"], default=d.schedule)
    g.add_argument("--kernel", choices=["ellipse", "hline", "vline"], default=d.kernel)
    g.add_argument("--fill", choices=["chrome", "extrude", "flat"], default=d.fill)
    g.add_argument("--feather", type=float, default=d.feather)
    g.add_argument("--chrome-round", type=int, default=d.chrome_round)
    g.add_argument("--chrome-reflect", type=float, default=d.chrome_reflect)


def effect_params_from_args(a):
    return EffectParams(r_max=a.r_max, schedule=a.schedule, kernel=a.kernel, fill=a.fill, feather=a.feather,
                        chrome_round=a.chrome_round, chrome_reflect=a.chrome_reflect)
