"""
slides.py -- presentation material: every stage of the pipeline as a titled, numbered figure.

All figures go to <out>/slides/ :
    S00_pipeline_overview.png      one thumbnail per stage, joined by arrows
    S01 .. S11 *.png               one figure per processing step (inputs -> registration -> plate -> HSV ->
                                   black-hat -> fence morphology -> cells -> person mask -> transition ops ...)
    process_grid.mp4               the transition, every frame shown as a 3x3 grid of its intermediate maps
    README.md                      index with a caption for each figure (for building the slides)
Text inside the images is English (OpenCV fonts); the captions in README.md are Chinese.
"""
import os

import cv2
import numpy as np

from utils import ensure_dir, overlay, to_bgr

FONT = cv2.FONT_HERSHEY_SIMPLEX


def heat(x, vmin=None, vmax=None, cmap=cv2.COLORMAP_INFERNO, mask=None):
    """Float map -> colour-mapped BGR (optionally black outside mask)."""
    x = np.asarray(x, np.float32)
    vmin = float(np.nanmin(x)) if vmin is None else vmin
    vmax = float(np.nanmax(x)) if vmax is None else vmax
    u8 = (np.clip((np.nan_to_num(x, nan=vmin) - vmin) / max(vmax - vmin, 1e-6), 0, 1) * 255).astype(np.uint8)
    out = cv2.applyColorMap(u8, cmap)
    if mask is not None:
        out[~mask] = 0
    return out


def tile(img, title, w=300, sub=None, crop=None):
    """Resize to width w and add a title bar (+ optional second, smaller line)."""
    img = to_bgr(img)
    if crop is not None:
        x0, y0, x1, y1 = crop
        img = img[y0:y1, x0:x1]
    h = int(round(img.shape[0] * w / img.shape[1]))
    im = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    s = w / 300.0
    lines = [(title, 0.5 * s, 1)] + ([(sub, 0.4 * s, 1)] if sub else [])
    bar_h = int(sum(22 * s if i == 0 else 18 * s for i in range(len(lines))) + 6 * s)
    bar = np.full((bar_h, w, 3), 30, np.uint8)
    y = 0
    for i, (txt, sc, th) in enumerate(lines):
        y += int(22 * s if i == 0 else 18 * s)
        cv2.putText(bar, txt, (int(6 * s), y - int(5 * s)), FONT, sc, (255, 255, 255) if i == 0 else (180, 220, 255),
                    th, cv2.LINE_AA)
    return np.vstack([bar, im])


def _pad_h(tiles):
    h = max(t.shape[0] for t in tiles)
    return [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            for t in tiles]


def arrow_row(tiles, gap=34):
    """Tiles left to right joined by arrows."""
    tiles = _pad_h(tiles)
    h = tiles[0].shape[0]
    out = [tiles[0]]
    for i, t in enumerate(tiles[1:]):
        g = np.full((h, gap, 3), 255, np.uint8)
        y = h // 2
        cv2.arrowedLine(g, (3, y), (gap - 4, y), (40, 40, 40), 2, cv2.LINE_AA, tipLength=0.35)
        out += [g, t]
    return np.hstack(out)


def grid(tiles, cols, gap=6):
    tiles = [to_bgr(t) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = []
    for i in range(0, len(tiles), cols):
        r = _pad_h(tiles[i:i + cols])
        sep = np.full((r[0].shape[0], gap, 3), 255, np.uint8)
        row = r[0]
        for t in r[1:]:
            row = np.hstack([row, sep, t])
        rows.append(row)
    wmax = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, gap, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
            for r in rows]
    return np.vstack(rows)


def titled(img, title, scale=0.9):
    """Figure title above a composed figure."""
    h = int(44 * scale)
    bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (10, int(31 * scale)), FONT, 0.9 * scale, (0, 0, 0), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def bbox(mask, pad, shape, aspect=None):
    """Padded bounding box of mask (x0, y0, x1, y1), optionally widened to the given w/h aspect."""
    ys, xs = np.nonzero(mask)
    H, W = shape[:2]
    if ys.size == 0:
        return 0, 0, W, H
    x0, x1, y0, y1 = xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad
    if aspect:
        w, h = x1 - x0, y1 - y0
        if w / h < aspect:
            cx, w = (x0 + x1) / 2, h * aspect
            x0, x1 = cx - w / 2, cx + w / 2
    x0, y0 = int(max(0, x0)), int(max(0, y0))
    x1, y1 = int(min(W, x1)), int(min(H, y1))
    return x0, y0, x1, y1


class Slides:
    """Collects the figures of one run and writes the index."""

    def __init__(self, out_dir):
        self.dir = ensure_dir(out_dir)
        for f in os.listdir(self.dir):           # no stale figures from earlier runs
            if f.endswith(".png") or f.endswith(".mp4"):
                os.remove(os.path.join(self.dir, f))
        self.items = []

    def save(self, name, img, caption):
        cv2.imwrite(os.path.join(self.dir, name), img)
        self.items.append((name, caption))
        return img

    def note(self, name, caption):
        self.items.append((name, caption))

    def write_index(self, header=""):
        with open(os.path.join(self.dir, "README.md"), "w") as f:
            f.write("# Slides material -- step-by-step intermediate results\n\n" + header + "\n\n")
            f.write("| file | content |\n|---|---|\n")
            for n, c in sorted(self.items):
                f.write(f"| `{n}` | {c} |\n")


# ============================================================================ stage figures
def fig_inputs(S, pre0, pre_cut, post_cut, post_end, ia, ib, n_pre, n_post):
    t = [tile(pre0, "before clip: frame 0", 260), tile(pre_cut, f"before cut: frame {ia}/{n_pre - 1}", 260),
         tile(post_cut, f"after cut: frame {ib}", 260), tile(post_end, f"after clip: frame {n_post - 1}", 260)]
    row = arrow_row(t[:2]), arrow_row(t[2:])
    gapc = np.full((row[0].shape[0], 60, 3), 255, np.uint8)
    cv2.putText(gapc, "???", (6, row[0].shape[0] // 2), FONT, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    img = np.hstack([row[0], gapc, row[1]])
    S.save("S01_inputs.png", titled(img, "Input: two clips, the pass-through itself was never filmed"),
           "输入：before 段（走到栏杆后停下）与 after 段（已在栏杆前，然后走开）；中间穿栏的过程没有拍，需要生成。")


def fig_registration(S, ref, raw, reg, excl):
    """SIFT matches raw -> ref (person masked out), and |difference| before / after the homography."""
    sift = cv2.SIFT_create(2000)
    g1, g2 = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(g1, (excl == 0).astype(np.uint8) * 255)
    k2, d2 = sift.detectAndCompute(g2, None)
    good = []
    if d1 is not None and d2 is not None:
        knn = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64}).knnMatch(d1, d2, k=2)
        good = [p[0] for p in knn if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    inl = []
    if len(good) >= 8:
        src = np.float32([k1[m.queryIdx].pt for m in good])
        dst = np.float32([k2[m.trainIdx].pt for m in good])
        _, msk = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 2.0)
        inl = [m for m, ok in zip(good, msk.ravel()) if ok]
    rng = np.random.default_rng(0)
    show = [inl[i] for i in rng.permutation(len(inl))[:120]]
    mv = cv2.drawMatches(overlay(raw, excl > 0, (255, 0, 255), 0.35), k1, ref, k2, show, None,
                         matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    bg = excl == 0                                  # exposure differs between the clips -> match the means
    norm = lambda g: np.clip(g.astype(np.float32) * (g2[bg].mean() + 1) / (g[bg].mean() + 1), 0, 255)
    d0 = np.abs(norm(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)) - g2).astype(np.uint8)
    d1_ = np.abs(norm(cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY)) - g2).astype(np.uint8)
    vm = 60
    a = tile(mv, f"SIFT + MAGSAC inliers: {len(inl)}/{len(good)} matches", 600,
             "magenta = person (masked out of feature detection)")
    b = tile(heat(d0, 0, vm), "|after - reference| raw", 300, f"mean {d0.mean():.1f}")
    c = tile(heat(d1_, 0, vm), "|after - reference| registered", 300, f"mean {d1_.mean():.1f} (person remains)")
    img = arrow_row([a, b, c])
    S.save("S02_registration.png", titled(img, "Registration: SIFT features + RANSAC homography to one reference"),
           "配准：SIFT 特征 + FLANN 匹配 + MAGSAC(RANSAC) 单应矩阵，把两段所有帧对齐到同一参考帧（人被 mask 掉不参与匹配）。"
           "右侧为配准前/后与参考帧的绝对差（热度图），配准后栏杆与背景几乎消失，只剩人。")


def fig_plate(S, samples, count, plate):
    t = [tile(overlay(f, e, (255, 0, 255), 0.55), f"frame {i}: person excluded", 220) for i, f, e in samples]
    t.append(tile(heat(count, 0, None, cv2.COLORMAP_VIRIDIS), "# valid samples / pixel", 220))
    t.append(tile(plate, "masked median = clean plate", 220))
    img = arrow_row(t)
    S.save("S03_clean_plate.png", titled(img, "Clean plate: per-pixel median over all frames, person masked out"),
           "背景板（clean plate）：对配准后的每一帧，用膨胀后的人体先验把人挖掉，再逐像素取中值；"
           "count 图显示每个像素有效样本数，两段都没看到的像素由另一段/inpainting 补齐。")


def fig_hsv(S, img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.cvtColor(np.dstack([hsv[..., 0], np.full_like(hsv[..., 0], 255), np.full_like(hsv[..., 0], 255)]),
                     cv2.COLOR_HSV2BGR)
    t = [tile(img, "plate (BGR)", 240), tile(h, "H (hue)", 240), tile(hsv[..., 1], "S (saturation)", 240),
         tile(hsv[..., 2], "V (value)", 240, "fence = dark, thin -> use V")]
    img2 = grid(t, 4)
    S.save("S04_hsv.png", titled(img2, "Colour space: BGR -> HSV; the fence is dark and grey (low V, low S)"),
           "颜色空间：BGR 转 HSV。栏杆是灰黑色、低饱和度，在 H 上没有区分度，在 V（亮度）通道上是细长的暗结构，"
           "所以后续在 V 通道上做形态学处理。")


def fig_blackhat(S, img, k, thr, vmax):
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
    ch = cv2.morphologyEx(v, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    cv_ = cv2.morphologyEx(v, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    bh = np.maximum(ch.astype(np.int16) - v, cv_.astype(np.int16) - v).clip(0, 255).astype(np.uint8)
    m = (bh > thr) & (v < vmax)
    t = [tile(v, "V channel", 220), tile(ch, f"closing(V), SE {k}x1", 220, "dilate -> erode: bars filled"),
         tile(cv_, f"closing(V), SE 1x{k}", 220, "rails filled"),
         tile(heat(bh, 0, 120), "black-hat = closing - V", 220, "max of both directions"),
         tile(m, f"threshold: bh>{thr} & V<{vmax}", 220)]
    img2 = arrow_row(t)
    S.save("S05_blackhat.png", titled(img2, "Morphological black-hat on V: thin dark structures, any background"),
           f"形态学 black-hat：在 V 通道上分别用 {k}x1 与 1x{k} 的线形结构元做闭运算（先膨胀后腐蚀），细于结构元的暗栏杆/横杆被"
           "\"填平\"；闭运算结果减去原图 = black-hat 响应，只在细暗结构上大。再做双阈值得到初始栏杆二值图。")


def fig_fence(S, img, raw, clean, marker, lattice, open_k, close_k, marker_len, dbg_fence):
    n, lab = cv2.connectedComponents((clean > 0).astype(np.uint8), connectivity=8)
    rng = np.random.default_rng(1)
    pal = rng.integers(60, 255, (n, 3)).astype(np.uint8)
    pal[0] = 0
    cc = pal[lab]
    t = [tile(raw, "black-hat threshold", 200),
         tile(clean, f"open {open_k}x{open_k} + close {close_k}x{close_k}", 200, "remove specks, fill gaps"),
         tile(cc, f"connected components: {n - 1}", 200, "8-connectivity"),
         tile(overlay(cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR), marker > 0, (0, 0, 255), 0.9),
              f"markers: opening 1x{marker_len}", 200, "only long vertical runs survive"),
         tile(lattice, "reconstruction: keep CCs", 200, "with marker density >= 0.25"),
         tile(overlay(img, lattice > 0, (0, 0, 255), 0.6), "final fence mask", 200)]
    row1 = arrow_row(t)
    extra = []
    for f, ttl in (("03_edges.png", "Canny edges"), ("04_hough_lines.png", "Hough lines (v / h)"),
                   ("05_hough_space.png", "Hough accumulator (rho, theta)"),
                   ("13_bar_centre_lines.png", "fitted bar centre lines")):
        p = os.path.join(dbg_fence, f)
        if os.path.exists(p):
            extra.append(tile(cv2.imread(p), ttl, 260))
    img2 = titled(row1, "Fence mask: binary morphology + connected components + morphological reconstruction")
    S.save("S06_fence_morphology.png", img2,
           "栏杆掩膜：阈值图先做开运算（去噪点）和闭运算（补缺口）；连通域标记（CCL）；用 1x121 竖直线结构元做开运算得到"
           "\"标记\"（只有真正的长竖杆能保留，地面裂缝、纹理会被去掉）；形态学重建：保留标记密度高的连通域 = 完整栏杆格子"
           "（含横杆）。")
    if extra:
        S.save("S07_fence_hough.png", titled(arrow_row(extra), "Line geometry: Canny + Hough transform -> bar centre lines"),
               "直线几何：Canny 边缘 + Hough 变换（右为 rho-theta 累加器，亮点 = 栏杆），拟合每根竖杆的中心线和宽度，"
               "用于确定栏杆宽度与之后的分格。")


def _person_row(frame, st, full, behind, diff_thresh, crop):
    t = [tile(overlay(frame, st["prior"], (255, 0, 255)), "coarse prior (Mask R-CNN)", 200, crop=crop),
         tile(heat(st["dist"], 0, 3 * diff_thresh), "Lab distance to plate", 200, crop=crop),
         tile(overlay(cv2.cvtColor((st["raw"] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), st["shadow"], (255, 0, 255), 0.8),
              f"threshold > {diff_thresh:.0f}", 200, "magenta: shadow (HSV ratio test)", crop=crop),
         tile(st["open"], "AND roi, opening", 200, "removes noise", crop=crop)]
    if behind:
        t.append(tile(overlay(cv2.cvtColor((st["minus_occl"] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), st["occl"],
                          (0, 0, 255), 0.5), "minus occluders", 200, "red: bars + black-hat", crop=crop))
    t.append(tile(st["close"], f"closing {st['close_k']}x1, 1x{st['close_k']}", 200,
                  "bridges the bar gaps", crop=crop))
    t.append(tile(overlay(frame, full, (0, 255, 0)), "largest CC + fill holes", 200, crop=crop))
    return arrow_row(t)


def fig_overview(S, thumbs):
    t = [tile(im, ttl, 190) for im, ttl in thumbs]
    half = (len(t) + 1) // 2
    r1, r2 = arrow_row(t[:half]), arrow_row(t[half:])
    w = max(r1.shape[1], r2.shape[1])
    pad = lambda r: cv2.copyMakeBorder(r, 0, 10, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    img = titled(np.vstack([pad(r1), pad(r2)]), "Pipeline overview")
    S.save("S00_pipeline_overview.png", img, "总览：每个处理步骤的代表性结果，按处理顺序排列。")


def fig_filmstrip(S, seq, tags, step, crop):
    idx = list(range(0, len(seq), step))
    col = {"before": (200, 200, 200), "generated": (0, 0, 255), "after": (255, 200, 0)}
    t = []
    for i in idx:
        x = tile(seq[i], f"{tags[i]} {i}", 150, crop=crop)
        cv2.rectangle(x, (0, 0), (x.shape[1] - 1, x.shape[0] - 1), col[tags[i]], 3)
        t.append(x)
    img = grid(t, 12)
    S.save("S13_output_filmstrip.png", titled(img, "Output sequence (red frame = generated)"),
           "最终输出序列的胶片条（红框 = 生成帧），可以看出 before → 生成段 → after 的连续过程。")


def fig_person_masks(S, A, B, diff_thresh, crop, title_a, title_b):
    """S08: mask steps of the 'before' person A (behind the bars) and the 'after' person B.
    A, B = (frame, steps dict from fine_person, full silhouette)."""
    rowA = _person_row(A[0], A[1], A[2], True, diff_thresh, crop)
    rowB = _person_row(B[0], B[1], B[2], False, diff_thresh, crop)
    S.save("S08_person_mask.png", titled(grid([titled(rowA, title_a, 0.7), titled(rowB, title_b, 0.7)], 1),
                                         "Person mask: background subtraction + morphology + CCL"),
           "人体掩膜：Mask R-CNN 粗先验限定范围；与 clean plate 在 Lab 空间求距离并阈值化（HSV 亮度比 + 色调/饱和度差判定阴影并去除）；"
           "开运算去噪；（栏杆后的人）减去栏杆和 black-hat 检出的横杆遮挡；用横/竖矩形结构元闭运算桥接被栏杆切开的身体；"
           "取最大连通域并填洞。")


class TransitionRecorder:
    """Intermediate maps of every generated frame: a 3x3 grid per frame -> process_grid.mp4 (10 fps),
    S12_step_XXX.png at the key times, debug panels, and small tiles for the S11 over-time matrix."""
    KEY_T = (0.1, 0.22, 0.34, 0.46, 0.58, 0.7, 0.82, 0.94)

    def __init__(self, S, ts, crop, step_caption, debug_dir=None, debug_every=0, rows=()):
        from video_io import VideoWriter
        self._VW = VideoWriter
        self.S, self.crop, self.caption = S, crop, step_caption
        self.key_j = sorted({int(np.argmin(np.abs(np.asarray(ts) - k))) for k in self.KEY_T})
        self.debug_dir, self.debug_every = debug_dir, debug_every
        self.rows = list(rows)                    # [(key, label)] rows of the S11 matrix
        self.matrix = {k: [] for k, _ in self.rows}
        self.vw = None

    def is_key(self, j):
        return j in self.key_j

    def add(self, j, tiles, t, matrix_tiles=None, w=230):
        """tiles: 9 x (img, title, sub); matrix_tiles: {row key: (img, title)} (only used at key frames)."""
        g = grid([tile(im, ttl, w, sub, crop=self.crop) for im, ttl, sub in tiles], 3)
        g = cv2.copyMakeBorder(g, 0, g.shape[0] % 2, 0, g.shape[1] % 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        if self.vw is None:
            self.vw = self._VW(os.path.join(self.S.dir, "process_grid.mp4"), 10, (g.shape[1], g.shape[0]))
        self.vw.write(g)
        if self.is_key(j):
            self.S.save(f"S12_step_{j:03d}.png", g, self.caption(j, t))
            for k, (im, ttl) in (matrix_tiles or {}).items():
                self.matrix[k].append(tile(im, ttl, 150, crop=self.crop))
        if self.debug_dir and self.debug_every and j % self.debug_every == 0:
            cv2.imwrite(os.path.join(self.debug_dir, f"frame_{j:03d}.png"), g)

    def close(self, matrix_title, matrix_caption):
        if self.vw is not None:
            self.vw.close()
        self.S.note("process_grid.mp4", "过程视频（10 fps）：生成段每一帧的 9 宫格中间结果，与 S12 相同布局，适合放在 slides 中播放。")
        rows = []
        for key, name in self.rows:
            r = arrow_row(self.matrix[key], gap=18)
            lab = np.full((r.shape[0], 190, 3), 255, np.uint8)
            y = r.shape[0] // 2
            for i, part in enumerate(name.split(" ", 1)):
                cv2.putText(lab, part, (4, y + 18 * i), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            rows.append(np.hstack([lab, r]))
        self.S.save("S11_transition_ops_over_time.png", titled(grid(rows, 1), matrix_title), matrix_caption)
