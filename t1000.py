"""
t1000.py -- join a 'before' clip and an 'after' clip with a synthesized T-1000 pass-through segment.

Footage (hand-held phone, kept as still as possible, same spot for both clips):
    before : the person walks up to the fence from the far side and stops right behind the bars
    after  : the person stands right in front of the bars (camera side) and walks away
The middle (actually passing through the bars) was never filmed; this script generates it.

Pipeline
--------
 0. read both clips
 1. coarse person prior per frame        Mask R-CNN (person_dl.py)                      -> cache/
 2. registration                         SIFT + RANSAC homography of EVERY frame of both clips to one
                                         reference frame (person features masked out)   -> fence is pixel-locked
 3. clean plates                         per-pixel masked median over each clip (person excluded with the
                                         dilated prior); pixels never seen in one clip are filled from the other
 4. fence mask                           black-hat morphology + largest connected lattice (bar_mask.py)
 5. person at the cut points             background subtraction against the plate, restricted to the prior,
                                         morphology, CCL, hole filling (person_mask.py). The 'before' person is
                                         behind the bars -> bridge the bar gaps, inpaint the hidden strips.
 6. transition (missing segment)        --mode morph (default, v1): last 'before' frame (A) and first 'after'
                                         frame (B) frozen; A's hidden strips filled, A similarity-aligned to B;
                                         silhouette = SDF interpolation, colour = cross-dissolve along DIS flow,
                                         layer moves from A's place to B's; split warp squeezes the body around
                                         the bars; body partly liquid metal; fence over the body follows the signed
                                         radius schedule of effects.py ('pass'): bars DILATE into the body (chrome
                                         ring), then ERODE until they vanish inside it (person now in front).
                                         Every intermediate map -> slides/ (figures + process_grid.mp4).
                                         (--mode walk: v2 gait loop; --mode slice: v4 cell-by-cell, kept as options)
 7. output                               registered 'before' frames + transition + registered 'after' frames

Usage
-----
    python t1000.py --before videos/person1_walk_before1.mp4 --after videos/person1_walk_after1.mp4 \
                    --out work/p1_1
"""
import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from types import SimpleNamespace

import cv2
import numpy as np

from align import Registrar, valid_mask, warp
from bar_mask import (BarParams, blackhat_response, blackhat_threshold, clean_mask, detect_bars, soft_bar_alpha,
                      vertical_bars)
from effects import Compositor, EffectParams, SplitWarp, chrome_fill, radius_at, region_viz, split_amount
from person_mask import PersonParams, PersonSegmenter, colorize_labels, fill_holes
import slides as sl
from utils import ensure_dir, label, overlay, panel, plot_curves
from video_io import VideoWriter, read_video
from walk import (auto_length, find_before_cut, find_walk_start, gait_period, hermite, mask_geometry,
                  planar_speed, pose_descriptor, similarity, smooth_series, speed, walk_start_before)


# ============================================================================ helpers
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def ell(k):
    k = max(1, int(k))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def largest_cc(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask.astype(bool)
    return lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def cache_key(*parts):
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:10]


# ============================================================================ 1. person prior
def person_priors(frames, path, rw, cache_dir, step=1):
    """Coarse soft person masks (uint8 0..255) for frames[::step] (others: nearest computed one)."""
    st = os.stat(path)
    f = os.path.join(cache_dir, f"dl_{os.path.basename(path)}_{cache_key(path, st.st_size, st.st_mtime, rw, step)}.npz")
    if os.path.exists(f):
        return list(np.load(f)["m"])
    from person_dl import PersonDetector
    if not hasattr(person_priors, "det"):
        person_priors.det = PersonDetector()
    idx = list(range(0, len(frames), step))
    soft = person_priors.det([frames[i] for i in idx])
    m = [None] * len(frames)
    for i in range(len(frames)):
        m[i] = (soft[min(round(i / step), len(idx) - 1)] * 255).astype(np.uint8)
    np.savez_compressed(f, m=np.stack(m))
    return m


# ============================================================================ 3. plates
def masked_median(frames, excl, valid, step=2, chunk=64):
    """Per-pixel median over frames[::step] ignoring pixels in excl (person) or outside valid."""
    idx = list(range(0, len(frames), step))
    H, W = frames[0].shape[:2]
    plate = np.zeros((H, W, 3), np.uint8)
    count = np.zeros((H, W), np.int32)
    for y0 in range(0, H, chunk):
        y1 = min(H, y0 + chunk)
        st = np.stack([frames[i][y0:y1] for i in idx]).astype(np.float32)
        ok = np.stack([valid[i][y0:y1] & ~excl[i][y0:y1] for i in idx])
        st[~ok] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(st, axis=0)
        count[y0:y1] = ok.sum(0)
        plate[y0:y1] = np.nan_to_num(med, nan=0).astype(np.uint8)
    return plate, count


def cross_fill_plates(p_pre, c_pre, p_post, c_post, full=6):
    """Fill pixels a clip never saw (person always there) from the other clip, after a global colour gain
    (auto exposure / white balance can differ between the clips). Low counts are blended."""
    both = (c_pre >= full) & (c_post >= full)
    gain = (p_pre[both].astype(np.float32).mean(0) + 1) / (p_post[both].astype(np.float32).mean(0) + 1)
    pre_f, post_f = p_pre.astype(np.float32), p_post.astype(np.float32)
    w_pre = np.clip(c_pre / full, 0, 1)[..., None]
    w_post = np.clip(c_post / full, 0, 1)[..., None]
    other_for_pre = post_f * gain
    other_for_post = pre_f / gain
    # if the other clip has not seen it either -> leave as is and inpaint below
    out_pre = np.where(w_post > 0, pre_f * w_pre + other_for_pre * (1 - w_pre), pre_f)
    out_post = np.where(w_pre > 0, post_f * w_post + other_for_post * (1 - w_post), post_f)
    hole = ((c_pre == 0) & (c_post == 0)).astype(np.uint8) * 255
    out_pre, out_post = np.clip(out_pre, 0, 255).astype(np.uint8), np.clip(out_post, 0, 255).astype(np.uint8)
    if hole.any():
        out_pre = cv2.inpaint(out_pre, hole, 5, cv2.INPAINT_TELEA)
        out_post = cv2.inpaint(out_post, hole, 5, cv2.INPAINT_TELEA)
    return out_pre, out_post, gain, hole


# ============================================================================ 5. person at the cut
def fine_person(frame, plate, prior, bars, behind, pp, bar_w, dbg=None, tag="", steps=None):
    """Pixel-accurate person mask from background subtraction, guided by the coarse prior.
    Returns (full silhouette, visible pixels) as bool masks. behind=True: fence bars are in front."""
    seg = PersonSegmenter(plate, pp)
    raw, shadow, dist = seg.foreground(frame)
    pri = prior > 127
    roi = cv2.dilate(pri.astype(np.uint8), ell(31)) > 0
    core = cv2.erode(pri.astype(np.uint8), ell(15)) > 0
    m = (raw > 0) & roi
    if steps is not None:
        steps["dist"], steps["shadow"], steps["raw"], steps["prior"] = dist, shadow, raw > 0, pri
        steps["roi"] = m.copy()
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ell(pp.open_k)) > 0
    m |= core
    if steps is not None:
        steps["open"] = m.copy()
    # behind the fence: anything that looks like the clean plate is an occluder (bar, rail -- also ones the fence
    # mask missed) or background, never visible person, even inside the coarse prior
    occl = None
    if behind:
        # + thin dark structures detected in THIS frame near the fence (black-hat, same operator as the fence
        #   mask): catches rail segments the plate's fence mask missed (e.g. the bottom rail behind the feet)
        near_fence = cv2.dilate(bars.astype(np.uint8), ell(31)) > 0
        thin_dark = blackhat_threshold(frame, BarParams(color="blackhat")) > 0
        occl = bars | (dist < 0.5 * pp.diff_thresh) | (thin_dark & near_fence)
    if behind:
        m &= ~occl
        if steps is not None:
            steps["occl"], steps["minus_occl"] = occl, m.copy()
    # bridge the gaps left by the bars / rails (horizontal and vertical closing), keep the person, fill holes
    k = int(np.ceil(bar_w)) + 6           # just wider than one bar: keeps the gap between the legs open
    full = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    full = cv2.morphologyEx(full, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    full = cv2.morphologyEx(full, cv2.MORPH_CLOSE, ell(pp.close_k))
    if steps is not None:
        steps["close"], steps["close_k"] = full > 0, k
    full = fill_holes(largest_cc(full).astype(np.uint8) * 255) > 0
    vis = full & ~occl if behind else full
    if dbg:
        cv2.imwrite(os.path.join(dbg, f"{tag}_01_prior.png"), overlay(frame, pri, (255, 0, 255)))
        cv2.imwrite(os.path.join(dbg, f"{tag}_02_bgsub_raw.png"), raw)
        cv2.imwrite(os.path.join(dbg, f"{tag}_03_shadow.png"), overlay(frame, shadow, (255, 0, 255)))
        cv2.imwrite(os.path.join(dbg, f"{tag}_04_full.png"), overlay(frame, full, (0, 255, 0)))
        cv2.imwrite(os.path.join(dbg, f"{tag}_05_visible.png"), overlay(frame, vis, (0, 255, 0)))
    return full, vis


def person_geometry(mask):
    ys, xs = np.nonzero(mask)
    top, bot = np.percentile(ys, 0.5), np.percentile(ys, 99.5)
    return {"top": float(top), "bot": float(bot), "cx": float(xs.mean()), "h": float(bot - top)}


def similarity_A_to_B(gA, gB):
    """2x3 affine x_B = s * x_A + t that maps the A silhouette (height, top, x-centre) onto B."""
    s = gB["h"] / gA["h"]
    tx = gB["cx"] - s * gA["cx"]
    ty = gB["top"] - s * gA["top"]
    return np.float32([[s, 0, tx], [0, s, ty]]), s


def interp_sim(S, g):
    """Similarity at fraction g between S (g=0) and identity (g=1)."""
    s0, tx, ty = S[0, 0], S[0, 2], S[1, 2]
    s = s0 ** (1 - g)                       # geometric interpolation of scale
    return np.float32([[s, 0, tx * (1 - g)], [0, s, ty * (1 - g)]])


def dis_flow(a, b, mask, sigma=7.0, max_mag=30.0):
    """Dense flow a -> b (b(x + F(x)) ~ a(x)) inside a box around mask. Heavily regularised: the person is
    mostly texture-less cloth, where raw flow is noise -> Gaussian smoothing, magnitude clamp, and a smooth
    fall-off to 0 outside the person."""
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    pad = 40
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad)
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad)
    ga = cv2.cvtColor(a[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f = dis.calc(ga, gb, None)
    f = cv2.GaussianBlur(f, (0, 0), sigma)
    mag = np.linalg.norm(f, axis=2, keepdims=True)
    f = f * np.minimum(1, max_mag / np.maximum(mag, 1e-6))
    F = np.zeros((H, W, 2), np.float32)
    F[y0:y1, x0:x1] = f
    w = cv2.GaussianBlur(cv2.dilate(mask.astype(np.float32), ell(21)), (0, 0), 8)
    return F * w[..., None]


def extend_colors(img, mask):
    """Fill every pixel outside mask with the colour of the nearest mask pixel (so colour blends / warps never
    pull in background or need alpha normalisation)."""
    from scipy import ndimage
    if not mask.any():
        return img
    _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    return img[iy, ix]


def sdf(mask):
    """Signed distance: > 0 inside, < 0 outside (px)."""
    m = mask.astype(np.uint8)
    return cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)


def flow_viz(F, mag_max=20):
    mag, ang = cv2.cartToPolar(F[..., 0], F[..., 1])
    hsv = np.zeros(F.shape[:2] + (3,), np.uint8)
    hsv[..., 0] = ang * 90 / np.pi
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / mag_max * 255, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def metalize(img, alpha, amount, ep):
    """Turn the person layer into liquid metal. The person's own luminance (contrast-stretched, so the face and
    the folds stay readable) is the base -> the body reads as a solid object; the rounded-silhouette chrome
    shading (distance transform -> height -> Sobel normals -> specular) adds the metal rim and highlights."""
    if amount <= 0:
        return img
    M = alpha > 0.5
    if not M.any():
        return img
    chrome, _ = chrome_fill(img, M, EffectParams(chrome_round=14, chrome_reflect=ep.chrome_reflect,
                                                 chrome_contrast=1.2, tint=ep.tint))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lo, hi = np.percentile(g[M], [2, 98])
    lum = np.clip((g - lo) / max(hi - lo, 1), 0, 1)
    lum = 40 + 200 * lum ** 0.8                                   # metal: no true blacks, bright highlights
    metal = 0.35 * chrome + 0.65 * np.dstack([lum * t for t in ep.tint])
    out = img.astype(np.float32) * (1 - amount) + metal * amount
    return np.clip(out, 0, 255).astype(np.uint8)


# ============================================================================ 6. transition
def person_layer(C, i, behind):
    """Pixel-accurate person of frame i of 'before' (behind=True: strips hidden by the bars are inpainted) or
    'after'. Returns (colour-extended image, full silhouette)."""
    frames, plate, pri = (C.pre, C.plate_pre, C.pri_pre) if behind else (C.post, C.plate_post, C.pri_post)
    full, vis = fine_person(frames[i], plate, pri[i], C.Bb, behind, C.pp, C.vbar_w)
    if not behind:
        return extend_colors(frames[i], full), full
    # strips hidden by the bars / bottom rail: fill ONLY from visible person pixels (nearest neighbour, then a
    # light blur inside the strips) -- inpainting from the surroundings would pull in the dark fence
    img = extend_colors(frames[i], vis & full)
    hidden = cv2.dilate((full & ~vis).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    blur = cv2.GaussianBlur(img, (0, 0), 2.0)
    img[hidden] = blur[hidden]
    return img, full


def render_frame(C, col, al, r, q, cb, g):
    """Person layer (col, alpha) -> split warp -> liquid metal -> over the plate -> fence dilate / erode."""
    if q > 0:                                      # body parts around the bars
        col = C.sw(col, q)
        al = C.sw(al, q)
    col = metalize(col, al, cb, C.ep)
    plate_t = np.clip(C.plate_pre.astype(np.float32) * (1 - g) + C.plate_post.astype(np.float32) * g, 0, 255)
    comp_in = (plate_t * (1 - al[..., None]) + col.astype(np.float32) * al[..., None]).astype(np.uint8)
    C.comp.plate = plate_t.astype(np.uint8)
    P = (al > 0.5).astype(np.uint8) * 255
    res, d = C.comp.render(comp_in, P, r, "during")
    return res, comp_in, P, d


def morph_layers(colA, mA, colB, mB, beta, flow=True):
    """Flow-aligned morph between two layers given in the same place: colour cross-dissolve along the flow,
    silhouette by signed-distance interpolation (always solid)."""
    H, W = mA.shape
    if flow and beta > 0 and beta < 1:
        F = dis_flow(colA, colB, mA | mB)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        mapA = (xx - beta * F[..., 0], yy - beta * F[..., 1])
        mapB = (xx + (1 - beta) * F[..., 0], yy + (1 - beta) * F[..., 1])
        colA = cv2.remap(colA, *mapA, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        colB = cv2.remap(colB, *mapB, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mA = cv2.remap(mA.astype(np.uint8) * 255, *mapA, cv2.INTER_LINEAR) > 127
        mB = cv2.remap(mB.astype(np.uint8) * 255, *mapB, cv2.INTER_LINEAR) > 127
    mA = fill_holes(mA.astype(np.uint8) * 255) > 0
    mB = fill_holes(mB.astype(np.uint8) * 255) > 0
    d = (1 - beta) * sdf(mA) + beta * sdf(mB)
    al = np.clip(d / 1.6 + 0.5, 0, 1).astype(np.float32)
    col = np.clip((1 - beta) * colA.astype(np.float32) + beta * colB.astype(np.float32), 0, 255).astype(np.uint8)
    return col, al


def save_debug_panel(C, k, comp_in, P, d, res, title):
    pnl = panel([comp_in, region_viz(comp_in, P, d), res], [title[0], title[1], title[2]], cols=3, width=360)
    cv2.imwrite(os.path.join(C.tdir, f"frame_{k:03d}.png"), pnl)


def transition_walk(C, a):
    """Gait-driven transition (see walk.py): real walk loop from 'before', replayed along a planned trajectory
    through the fence, bars dilate / erode around the crossing, liquid metal reforms into the 'after' person."""
    fps, W, H = C.fps, C.W, C.H
    wdir = ensure_dir(os.path.join(C.dbg, "3_walk"))
    # ---- geometry / speed of the person over both clips (coarse prior is enough here)
    Gp = np.array([mask_geometry(m > 127) for m in C.pri_pre])
    Gq = np.array([mask_geometry(m > 127) for m in C.pri_post])
    Gps, Gqs = smooth_series(Gp), smooth_series(Gq)
    sp_p, sp_q = speed(Gps, ~np.isnan(Gp[:, 0])), speed(Gqs, ~np.isnan(Gq[:, 0]))
    ia, thr_p = find_before_cut(sp_p)
    bw, thr_q = find_walk_start(sp_q)
    if a.before_end is not None:
        ia = a.before_end % len(C.pre)
    ib = max(0, bw - int(round(a.hold_sec * fps)))
    if a.after_start is not None:
        ib = a.after_start % len(C.post)
    w0 = walk_start_before(sp_p, ia, thr_p)
    print(f"[walk] before: walking {w0}..{ia} (thr {thr_p:.1f} px/f), dropping {len(C.pre) - 1 - ia} standing "
          f"frames; after: walk starts at {bw} (thr {thr_q:.1f}), cut at {ib}")

    # ---- real person layers of the last walking frames of 'before'
    lo = max(0, ia - a.gait_max - 8)          # enough real frames for the longest gait period searched
    idx = list(range(lo, ia + 1))
    layers = {i: person_layer(C, i, True) for i in idx}
    Gf = smooth_series([mask_geometry(layers[i][1]) for i in idx], 7)
    Gsrc = {i: Gf[k] for k, i in enumerate(idx)}
    desc = [pose_descriptor(*layers[i]) for i in idx]
    P, costs = gait_period(desc, min(a.gait_min, len(idx) - 7), min(a.gait_max, len(idx) - 7))
    loop = list(range(ia - P + 1, ia + 1))
    vsrc = np.gradient(Gf[:, :3], axis=0)
    v_src = float(np.mean([planar_speed(vsrc[idx.index(i)]) for i in loop])) or 1.0
    n_fit = min(8, len(idx))
    v0 = np.array([np.polyfit(np.arange(n_fit), Gf[-n_fit:, c], 1)[0] for c in range(3)])
    p0 = Gf[-1, :3]
    print(f"[walk] gait period {P} frames ({P / fps:.2f} s); loop = before[{loop[0]}..{loop[-1]}]; "
          f"speed at cut {planar_speed(v0):.2f} px/f, loop {v_src:.2f} px/f")

    # ---- the standing person of 'after' and the trajectory to it
    B_ext, fullB = person_layer(C, ib, False)
    fine_person(C.post[ib], C.plate_post, C.pri_post[ib], C.Bb, False, C.pp, C.vbar_w, C.sdir, "B_after")
    fine_person(C.pre[ia], C.plate_pre, C.pri_pre[ia], C.Bb, True, C.pp, C.vbar_w, C.sdir, "A_before")
    gB = mask_geometry(fullB)
    p1 = gB[:3]
    v1 = np.zeros(3) if ib < bw else np.gradient(Gqs[:, :3], axis=0)[ib]
    n = int(round(a.trans_sec * fps)) if a.trans_sec > 0 else auto_length(p0, v0, p1, fps)
    pos, vel = hermite(p0, v0, p1, v1, n)
    # fence plane: halfway between "standing at the fence from behind" (end of 'before') and B (in front)
    y_back = Gps[-1, 0]
    y_cross = 0.5 * (y_back + gB[0])
    cross = np.where(pos[:, 0] >= y_cross)[0]
    jc = int(cross[0]) if cross.size else n // 2
    w = max(2, int(round(a.effect_sec * fps / 2)))
    jm = max(jc + w // 2, n - int(round(a.reform_sec * fps)))
    js = np.arange(n)
    u = np.clip((js - (jc - w)) / (2 * w), 0, 1)
    r = np.array([radius_at(x, C.ep, C.comp.r_neg) for x in u])
    q = np.array([0.0 if a.no_split else split_amount(rr, a.r_max, C.sw.half_w, x < 0.5) for rr, x in zip(r, u)])
    beta = smoothstep(jm, n - 1, js) if n - 1 > jm else (js >= jm).astype(float)
    chrome = a.body_chrome * smoothstep(jc - w - 0.2 * fps, jc, js) * (1 - smoothstep(jc + w // 2, n - 1, js))
    rho = np.clip([planar_speed(v) / v_src for v in vel], 0, 1.5)
    phase = np.cumsum(rho) - rho[0]               # frame 0 continues right after the cut (loop[0])
    gplate = (js + 1) / (n + 1)
    sched = {"r": r.tolist(), "split": q.tolist(), "reform": beta.tolist(), "chrome": chrome.tolist(),
             "gait_rate": rho.tolist(), "phase": phase.tolist(), "plate": gplate.tolist()}
    print(f"[walk] {n} frames ({n / fps:.2f} s); fence crossing at frame {jc} (feet y {y_cross:.0f}), "
          f"effect {jc - w}..{jc + w}, reform from {jm}")

    # ---- debug plots
    plot_curves(os.path.join(wdir, "speed_before.png"), np.arange(len(sp_p)), [(sp_p, "speed (px/frame)")],
                title="'before': person speed", vlines=[(w0, "walk start"), (ia, "cut")], hlines=[(thr_p, "walking")])
    plot_curves(os.path.join(wdir, "speed_after.png"), np.arange(len(sp_q)), [(sp_q, "speed (px/frame)")],
                title="'after': person speed", vlines=[(ib, "cut"), (bw, "walk start")], hlines=[(thr_q, "walking")])
    if costs:
        ks = sorted(costs)
        plot_curves(os.path.join(wdir, "gait_period_cost.png"), ks, [([costs[k] for k in ks], "pose distance")],
                    title="Gait period: distance between frame t and t-P", xlabel="P (frames)", vlines=[(P, "P")])
    tl_b = np.arange(ia + 1)
    tl_g = ia + 1 + js
    tl_a = ia + 1 + n + np.arange(len(C.post) - ib)
    for c, nm in ((0, "feet y"), (1, "x centre"), (2, "height")):
        xs_ = np.r_[tl_b, tl_g, tl_a]
        plot_curves(os.path.join(wdir, f"trajectory_{c}_{nm.replace(' ', '_')}.png"), xs_,
                    [(np.r_[Gps[:ia + 1, c], np.full(n, np.nan), np.full(len(tl_a), np.nan)], "before (real)"),
                     (np.r_[np.full(ia + 1, np.nan), pos[:, c], np.full(len(tl_a), np.nan)], "generated (planned)"),
                     (np.r_[np.full(ia + 1 + n, np.nan), Gqs[ib:, c]], "after (real)")],
                    title=f"Person {nm} over the output timeline", xlabel="output frame", ylabel="px",
                    vlines=[(ia + 1 + jc, "crossing")], hlines=[(y_cross, "fence plane")] if c == 0 else ())
    cv2.imwrite(os.path.join(wdir, "gait_loop.png"),
                np.hstack([label(cv2.resize(np.where(layers[i][1][..., None], layers[i][0], 0), (W // 4, H // 4)),
                                 f"{i}") for i in loop[::max(1, P // 8)]]))

    # ---- render
    def walk_layer(ph, target):
        f = ph % P
        i0 = int(np.floor(f))
        wt = f - i0
        out = []
        for i in (loop[i0], loop[(i0 + 1) % P]):
            M = similarity(Gsrc[i], target)
            img, m = layers[i]
            out.append((cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                        cv2.warpAffine(m.astype(np.uint8) * 255, M, (W, H)) > 127))
        if wt < 1e-3:
            return out[0][0], out[0][1]
        return morph_layers(out[0][0], out[0][1], out[1][0], out[1][1], wt, flow=False)[0], \
            (wt * sdf(out[1][1]) + (1 - wt) * sdf(out[0][1])) > 0

    trans, tiles = [], []
    for j in range(n):
        target = np.r_[pos[j], 0]
        col, m = walk_layer(phase[j], target)
        if beta[j] > 0:
            MB = similarity(gB, target)
            colB = cv2.warpAffine(B_ext, MB, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mB = cv2.warpAffine(fullB.astype(np.uint8) * 255, MB, (W, H)) > 127
            col, al = morph_layers(col, m, colB, mB, float(beta[j]), flow=not a.no_flow)
        else:
            al = np.clip(sdf(m) / 1.6 + 0.5, 0, 1).astype(np.float32)
        res, comp_in, Pm, d = render_frame(C, col, al, r[j], q[j], chrome[j], gplate[j])
        trans.append(res)
        if a.debug_every and (j % a.debug_every == 0 or j == jc):
            save_debug_panel(C, j, comp_in, Pm, d, res,
                             [f"gen {j}/{n} gait ph={phase[j] % P:.1f}", f"r={r[j]:+.1f} q={q[j]:.1f}",
                              f"chrome={chrome[j]:.2f} reform={beta[j]:.2f}"])
        if j % max(1, n // 8) == 0:
            tiles.append(label(cv2.resize(res, (W // 3, H // 3)), f"{j}"))
    cv2.imwrite(os.path.join(C.dbg, "transition_contact_sheet.png"), np.hstack(tiles))
    plot_curves(os.path.join(C.tdir, "schedules.png"), js,
                [(r / max(a.r_max, 1), "r / r_max"), (q / max(q.max(), 1), "split q / max"), (beta, "reform -> B"),
                 (chrome / max(a.body_chrome, 1e-6), "body chrome / max"), (rho, "gait rate")],
                title="Walk transition schedules", xlabel="generated frame", vlines=[(jc, "crossing")])
    info = {"mode": "walk", "before_walk": [int(w0), int(ia)], "after_walk_start": int(bw), "gait_period": int(P),
            "loop": [loop[0], loop[-1]], "speed_cut": planar_speed(v0), "speed_loop": v_src, "n": n,
            "crossing_frame": jc, "y_cross": float(y_cross), "reform_from": int(jm),
            "A_cut": Gf[-1].tolist(), "B": gB.tolist()}
    return trans, ia, ib, sched, info


def reflect_index(i, lo, hi):
    """Map any integer onto [lo, hi] by ping-pong reflection (standing micro-motion can be played back and forth)."""
    if hi <= lo:
        return lo
    p = 2 * (hi - lo)
    k = (i - lo) % p
    return lo + (k if k <= hi - lo else p - k)


def fence_cells(Bm, extend=200, lines=()):
    """Partition the image into the cells of the fence lattice (regions between bars and rails). The vertical
    bars are first extended up / down by `extend` px (dilation with a 1 x (2*extend+1) line of the vertical bars
    only) so that open-ended strips (no bottom rail) are closed too. Bar pixels are given to the nearest cell.
    Returns (int32 label map 0..n-1, n, separator mask)."""
    from scipy import ndimage
    sep = Bm.copy()
    H = Bm.shape[0]
    for a_, b_, _, _, _ in lines:        # fitted bar centre lines x = a*y + b, drawn over the full height
        cv2.line(sep, (int(round(b_)), 0), (int(round(a_ * (H - 1) + b_)), H - 1), 255, 3)
    if extend > 0:
        sep |= cv2.dilate(vertical_bars(Bm), cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * extend + 1)))
    free = cv2.dilate(sep, np.ones((3, 3), np.uint8)) == 0
    n, lab = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    _, (iy, ix) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    lab = lab[iy, ix]
    return (lab - 1).astype(np.int32), n - 1, sep


def hsv_chrome(img, tint):
    """Liquid metal by a colour-space transform: BGR -> HSV, saturation x 0.12 (grey metal), value through a
    lifted gamma curve (no true blacks, bright highlights), back to BGR, slight blue tint (film look).
    A per-pixel point operation -> keeps the full resolution of the underlying frame."""
    hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= 0.12
    v = hsv[..., 2] / 255.0
    hsv[..., 2] = 255 * np.clip(0.22 + 0.95 * v ** 0.6, 0, 1)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    return np.clip(out * np.float32(tint), 0, 255)


def transition_slice(C, a):
    """Film-style pass-through (reference: T2 jail-bars shot), built from visible morphological operations:
      * the real 'before' frames keep playing (person standing behind the bars, real pixels incl. the bars),
      * CONTACT  -- the fence mask is DILATED into the body that is still behind (growing radius): the bars sink
                    into the liquid-metal body, a silver band (HSV chrome) around every bar,
      * PASSING  -- the passed region R grows by GEODESIC DILATION inside the fence cells (connected components
                    of the non-fence area): R <- dilate(R, disk) AND (cells already reached), seeded at the
                    front-most point of every cell (distance-transform frontness). Inside R the real 'after'
                    person is shown, scaled per cell to its own depth -> offset seams on the bars / rails;
                    the molten front = inner MORPHOLOGICAL GRADIENT of R (R minus erode(R)), shown as metal;
                    creases = morphological gradient (dilate - erode) of the per-cell depth map,
      * REFORM   -- all cells converge to the real 'after' frame, the metal mask is ERODED with a growing disk
                    until it vanishes, the seams close."""
    fps, W, H = C.fps, C.W, C.H
    sdir = ensure_dir(os.path.join(C.dbg, "3_slice"))
    S = C.slides
    # ---- cuts: 'before' at the end of sustained walking, 'after' --hold-sec before walking away
    Gp = np.array([mask_geometry(m > 127) for m in C.pri_pre])
    Gq = np.array([mask_geometry(m > 127) for m in C.pri_post])
    Gps, Gqs = smooth_series(Gp), smooth_series(Gq)
    sp_p, sp_q = speed(Gps, ~np.isnan(Gp[:, 0])), speed(Gqs, ~np.isnan(Gq[:, 0]))
    ia, thr_p = find_before_cut(sp_p)
    bw, thr_q = find_walk_start(sp_q)
    if a.before_end is not None:
        ia = a.before_end % len(C.pre)
    ib = max(0, bw - int(round(a.hold_sec * fps)))
    if a.after_start is not None:
        ib = a.after_start % len(C.post)
    n = int(round((a.trans_sec or 3.5) * fps))
    a_src = [reflect_index(ia + 1 + j, min(ia + 1, len(C.pre) - 1), len(C.pre) - 1) for j in range(n)]
    b_src = [reflect_index(ib - n + j, 0, max(ib - 1, 0)) for j in range(n)]
    print(f"[slice] before cut {ia} (A source frames {min(a_src)}..{max(a_src)}), after cut {ib} "
          f"(B source frames {min(b_src)}..{max(b_src)}, walk starts {bw}); {n} frames ({n / fps:.2f} s)")

    # ---- real person layers (A: behind the bars, real pixels incl. bars; B: in front)
    LA = {i: fine_person(C.pre[i], C.plate_pre, C.pri_pre[i], C.Bb, True, C.pp, C.vbar_w)[0] for i in set(a_src)}
    LB = {i: fine_person(C.post[i], C.plate_post, C.pri_post[i], C.Bb, False, C.pp, C.vbar_w)[0]
          for i in set(b_src) | {ib}}
    stA, stB = {}, {}
    fullA, visA = fine_person(C.pre[a_src[0]], C.plate_pre, C.pri_pre[a_src[0]], C.Bb, True, C.pp, C.vbar_w,
                              C.sdir, "A_before", steps=stA)
    fullB, visB = fine_person(C.post[ib], C.plate_post, C.pri_post[ib], C.Bb, False, C.pp, C.vbar_w, C.sdir,
                              "B_after", steps=stB)
    gA_all = {i: mask_geometry(m) for i, m in LA.items()}
    gB_all = {i: mask_geometry(m) for i, m in LB.items()}
    gA = np.nanmedian(np.array(list(gA_all.values())), axis=0)
    gB = gB_all[ib]
    # the two clips were not filmed with the person at the same x: passing the fence is a step straight towards
    # the camera, so the sideways offset is NOT done here -- the 'after' person is re-composited shifted onto
    # the 'before' x while standing, and the shift is absorbed into their walk-away (they leave sideways anyway)
    dx0 = float((gA[1] - gB[1]) * a.lateral_absorb)
    gBp = gB + np.array([0, dx0, 0, 0])
    G = lambda gam: gA + gam * (gBp - gA)                # in-between geometry (feet, centre, height)

    # ---- exposure: after -> before colour gain, faded out over the transition
    bgm = ~(cv2.dilate((LA[a_src[0]] | LB[ib]).astype(np.uint8), ell(41)) > 0)
    fa, fb = C.pre[a_src[0]][bgm].astype(np.float32), C.post[ib][bgm].astype(np.float32)
    gain = (fa.mean(0) + 1) / (fb.mean(0) + 1)

    # ---- fence lattice cells (CCL of the non-fence area), per-cell delay and depth
    cells, n_cells, sep = fence_cells(C.Bm, lines=C.sw.lines)
    rng = np.random.default_rng(a.seed)
    delay = rng.uniform(0, a.cell_delay, n_cells)
    Bw0 = cv2.warpAffine(LB[ib].astype(np.uint8), similarity(gB, G(a.gamma0)), (W, H)) > 0
    Bw1 = cv2.warpAffine(LB[ib].astype(np.uint8), similarity(gB, gBp), (W, H)) > 0
    U = cv2.dilate((LA[a_src[0]] | Bw1 | Bw0).astype(np.uint8), ell(21)) > 0
    # frontness on the 'before' body (distance transform -> ellipsoidal profile): the centre of the body meets
    # the fence plane first, the edges last; parts outside it pass at the end of the sweep
    fA = cv2.distanceTransform(cv2.dilate(LA[a_src[0]].astype(np.uint8), ell(7)), cv2.DIST_L2, 5)
    f = fA / max(fA.max(), 1)
    f = np.sqrt(f * (2 - f))
    theta = lambda t: 1.0 - 1.08 * smoothstep(0.02, a.pass_end, t)
    gam_of = lambda t, d: a.gamma0 + (1 - a.gamma0) * smoothstep(0.08 + d, 1.0, t)
    present = np.unique(cells[U])
    onA = U & (f > 0)
    fmean = np.bincount(cells[onA], weights=f[onA], minlength=n_cells) / \
        np.maximum(np.bincount(cells[onA], minlength=n_cells), 1)
    grid_t = np.linspace(-0.2, 1.2, 1401)
    th_grid = np.array([theta(x) for x in grid_t])
    t_start = np.full(n_cells, 2.0)
    for c in present:
        hit = np.where(th_grid < fmean[c])[0]
        t_start[c] = grid_t[hit[0]] + delay[c] if hit.size else 2.0
    # seeds of the geodesic dilation: front-most pixels of every cell (frontness on A; outside A: nearest to A)
    dA = cv2.distanceTransform((fA <= 0).astype(np.uint8), cv2.DIST_L2, 5)
    phi = np.where(fA > 0, fA, -dA).astype(np.float32)
    cmax = np.full(n_cells, -np.inf, np.float32)
    np.maximum.at(cmax, cells[U], phi[U])
    seed = U & (phi >= cmax[cells] - 2.5)
    # dilation step: every cell (90th percentile) is filled by --fill-end, counted from its own start time
    dS = cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 5)
    bodyU = cv2.dilate((LA[a_src[0]] | Bw1 | Bw0).astype(np.uint8), ell(5)) > 0      # what is actually seen
    Dc = np.zeros(n_cells, np.float32)
    np.maximum.at(Dc, cells[bodyU], dS[bodyU])
    need = [Dc[c] / max((a.fill_end - min(t_start[c], 1.0)) * n, 4.0) for c in present if Dc[c] > 0]
    step = int(max(2, np.ceil(np.percentile(need, 95)))) if need else 4
    cbox = {}                                             # per cell: bbox + mask (geodesic dilation per cell)
    for c in present:
        ys, xs = np.nonzero(U & (cells == c))
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        cbox[c] = (y0, y1, x0, x1, (U & (cells == c))[y0:y1, x0:x1], seed[y0:y1, x0:x1])
    print(f"[slice] {len(present)} fence cells on the body, geodesic dilation step {step} px / frame")

    ts = (np.arange(n) + 1) / (n + 1)
    gbase = smoothstep(0.15, 0.95, ts)
    sched = {"t": ts.tolist(), "theta": [float(theta(t)) for t in ts], "base": gbase.tolist(),
             "front_frac": [], "seam": [], "bar_dilate_r": [], "erode_r": [], "metal_px": []}
    cell_col = colorize_labels(cells + 1)
    cv2.imwrite(os.path.join(sdir, "cells.png"), cell_col)
    cv2.imwrite(os.path.join(sdir, "frontness.png"), (f * 255).astype(np.uint8))

    # ---- slides: person masks, cells / ordering
    crop = sl.bbox(U, 30, (H, W), aspect=0.5)
    rowA = sl.fig_person(S, "A", C.pre[a_src[0]], stA, fullA, visA, True, C.pp.diff_thresh, crop)
    rowB = sl.fig_person(S, "B", C.post[ib], stB, fullB, visB, False, C.pp.diff_thresh, crop)
    S.save("S08_person_mask.png", sl.titled(sl.grid([sl.titled(rowA, "A: before (behind the bars)", 0.7),
                                                     sl.titled(rowB, "B: after (in front)", 0.7)], 1),
                                            "Person mask: background subtraction + morphology + CCL"),
           "人体掩膜：Mask R-CNN 粗先验限定范围；与 clean plate 在 Lab 空间求距离并阈值化（HSV 亮度比 + 色调/饱和度差判定阴影并去除）；"
           "开运算去噪；（栏杆后的人）减去栏杆和 black-hat 检出的横杆遮挡；用横/竖矩形结构元闭运算桥接被栏杆切开的身体；"
           "取最大连通域并填洞。")
    st_map = np.where(U, np.clip(t_start[cells], 0, 1), np.nan)
    t1 = [sl.tile(C.Bm, "fence mask B", 200, crop=crop),
          sl.tile(sl._ov(cv2.cvtColor(C.Bm, cv2.COLOR_GRAY2BGR), (sep > 0) & (C.Bm == 0), (0, 200, 255), 1.0),
                  "bars extended", 200, "dilate 1x401 + fitted lines", crop=crop),
          sl.tile(cv2.dilate(sep, np.ones((3, 3), np.uint8)) == 0, "complement", 200, crop=crop),
          sl.tile(cell_col, f"CCL -> {len(present)} cells", 200, "4-connectivity", crop=crop),
          sl.tile(sl.heat(f, 0, 1, cv2.COLORMAP_JET, U), "distance transform", 200, "frontness of the body",
                  crop=crop),
          sl.tile(sl._ov(cell_col // 3, seed, (0, 255, 0), 1.0), "seeds: front-most px / cell", 200, crop=crop),
          sl.tile(sl.heat(st_map, 0, 1, cv2.COLORMAP_TURBO, U), "start time per cell", 200,
                  "blue early -> red late", crop=crop)]
    S.save("S09_cells_and_order.png", sl.titled(sl.arrow_row(t1), "Fence cells (connected components) and pass order"),
           "分格与穿越顺序：竖杆用 1x401 竖直线结构元膨胀并沿拟合中心线延长到整幅高度（封闭底部没有横杆的开口），取补集后做连通域标记（CCL），每个格子是一个独立区域；对 before 人体做距离变换得到"
           "\"前凸程度\"（身体中线最靠前、先穿过），每格取最靠前的像素作为种子，并换算成每格开始穿越的时刻（加随机延迟）。")

    def soft(m, s=0.8):
        return cv2.GaussianBlur(m.astype(np.float32), (0, 0), s)

    bar_band = cv2.dilate(C.Bm, ell(2 * int(round(a.r_max)) + 1)) > 0       # fence dilated by r_max
    er_max = int(round(a.r_max + C.vbar_w / 2 + 1))                          # erodes the whole band away
    key_t = [0.1, 0.22, 0.34, 0.46, 0.58, 0.7, 0.82, 0.94]
    key_j = sorted({int(np.argmin(np.abs(ts - k))) for k in key_t})
    matrix = {k: [] for k in ("R", "K", "E", "M", "CH", "res")}
    trans, tiles = [], []
    R = np.zeros((H, W), bool)
    gw = 230
    vw = None
    for j, t in enumerate(ts):
        fa_i, fb_i = a_src[j], b_src[j]
        frA, frB = C.pre[fa_i], C.post[fb_i]
        mA, mB = LA[fa_i], LB[fb_i]
        # base: real frames (background + fence) with the person replaced by the plate, cross-faded
        hA = soft(cv2.dilate(mA.astype(np.uint8), ell(9)), 2)[..., None]
        hB = soft(cv2.dilate(mB.astype(np.uint8), ell(9)), 2)[..., None]
        bgA = frA * (1 - hA) + C.plate_pre * hA
        bgB = frB * (1 - hB) + C.plate_post * hB
        g = gbase[j]
        ex_a, ex_b = gain ** (-g), gain ** (1 - g)          # exposure: A's look -> B's look
        out = (1 - g) * bgA * ex_a + g * bgB * ex_b
        # ---- PASSING: geodesic dilation of the passed region inside the cells already reached
        started = t >= t_start
        R_prev = R
        sj = int(round(step * (1 + 3 * smoothstep(0.84, 0.95, t))))     # catch-up: everything passed by ~0.95
        kern = ell(2 * sj + 1)
        R = np.zeros((H, W), bool)
        for c in present:                 # geodesic dilation inside each cell: R_c <- (dilate(R_c) | seed_c) & cell_c
            if not started[c]:
                continue
            y0, y1, x0, x1, cm, sd = cbox[c]
            r = R_prev[y0:y1, x0:x1] & cm
            r = ((cv2.dilate(r.astype(np.uint8), kern) > 0) | sd) & cm
            R[y0:y1, x0:x1] |= r
        if j == n - 1:
            R = U.copy()
        new = R & ~R_prev
        # front content: B warped to each cell's in-between depth (one resample, cubic)
        front = np.zeros((H, W, 3), np.float32)
        fal = np.zeros((H, W), np.float32)
        gams = []
        Gam = np.zeros((H, W), np.float32)
        for c in present:
            Rc = R & (cells == c)
            if not Rc.any():
                continue
            gam = gam_of(t, delay[c])
            gams.append(gam)
            ys, xs = np.nonzero(Rc)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            tgt = G(gam) + gam * (gB_all[fb_i] - gB)       # -> the (shifted) real frame when gam = 1
            M = similarity(gB_all[fb_i], tgt)
            M[:, 2] -= (x0, y0)
            sub = Rc[y0:y1, x0:x1]
            img = cv2.warpAffine(frB, M, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            al = cv2.warpAffine(soft(mB), M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
            front[y0:y1, x0:x1][sub] = img[sub]
            fal[y0:y1, x0:x1][sub] = al[sub]
            Gam[Rc] = gam
        Rf = R.astype(np.float32)
        # behind content: the real 'before' pixels (with the bars in front), where not yet passed
        aal = soft(mA) * (1 - Rf)
        d_out = cv2.distanceTransform((~R).astype(np.uint8), cv2.DIST_L2, 3)
        ao = 1 - a.seam_shade * 0.5 * np.exp(-d_out / 6.0) * (R.any())       # occlusion next to the passed part
        out = out * (1 - aal[..., None]) + frA * ex_a * (aal * ao)[..., None]
        # ---- CONTACT: fence dilated into the body that is still behind (radius grows, then the body has passed)
        rc = int(round(a.r_max * smoothstep(0.0, 0.2, t)))
        K = np.zeros((H, W), bool)
        if rc >= 1:
            K = (cv2.dilate(C.Bm, ell(2 * rc + 1)) > 0) & ~C.Bb & mA & ~R
        # creases: morphological gradient (dilate - erode) of the per-cell depth map inside R
        d_in = cv2.distanceTransform(R.astype(np.uint8), cv2.DIST_L2, 3)
        seam = float(np.mean([1 - x for x in gams])) if gams else 0.0
        Gm = np.where(R, Gam, np.nan)
        gmax = cv2.dilate(np.nan_to_num(Gm, nan=-1), np.ones((9, 9), np.uint8))
        gmin = -cv2.dilate(np.nan_to_num(-Gm, nan=-2), np.ones((9, 9), np.uint8))
        dgam = np.where(R & (gmin > -0.5) & (gmax > -0.5), gmax - gmin, 0)
        crease = cv2.GaussianBlur(np.clip(dgam * 6, 0, 1).astype(np.float32), (0, 0), 1.5)
        rim = np.exp(-d_in / 3.0)
        shade = 1 - a.seam_shade * (0.45 * rim + 0.45 * crease)
        fcol = front * ex_b * shade[..., None]
        out = out * (1 - fal[..., None]) + fcol * fal[..., None]
        # ---- molten front: inner morphological gradient of R against the body not yet passed
        E = R & ~(cv2.erode((R | ~U).astype(np.uint8), ell(2 * a.edge_w + 1)) > 0) & (fal > 0.5)
        # ---- bar imprint on the passed body: the dilated fence band where the bars went through the body
        Q = bar_band & R & (fal > 0.5)
        # ---- metal mask; REFORM: eroded with a growing disk until it vanishes (the imprints heal)
        Mm = K | E | Q | ((crease > 0.3) & (fal > 0.5))
        er = int(round(er_max * smoothstep(0.62, 0.97, t)))
        Me = (cv2.erode(Mm.astype(np.uint8), ell(2 * er + 1)) > 0) if er > 0 else Mm
        # ---- HSV liquid metal on the metal mask (+ a light sheen on the freshly passed body near its edges)
        CH = hsv_chrome(out, C.ep.tint)
        bump = smoothstep(0.05, 0.3, t) * (1 - smoothstep(0.6, 0.95, t))
        w = a.seam_metal * soft(Me, 1.0) * np.where(Q & ~E & ~K, 0.75, 1.0) + a.body_chrome * bump * Rf * np.clip(fal, 0, 1) * np.exp(-d_in / 18.0)
        w = np.clip(w, 0, 1)
        out = out * (1 - w[..., None]) + CH * w[..., None]
        res = np.clip(out, 0, 255).astype(np.uint8)
        trans.append(res)
        sched["front_frac"].append(float(R[U].mean()))
        sched["seam"].append(seam)
        sched["bar_dilate_r"].append(rc if K.any() else 0)
        sched["erode_r"].append(er)
        sched["metal_px"].append(int(Me.sum()))

        # ---- intermediate products of this frame (process video + slides)
        vR = np.zeros((H, W, 3), np.uint8)
        vR[R] = (255, 255, 255)
        vR[new] = (0, 0, 255)
        vR[seed & started[cells]] = (0, 255, 0)
        vR[C.Bb] = np.maximum(vR[C.Bb], 70)
        vK = (frA * 0.35).astype(np.uint8)
        vK[C.Bb] = (150, 150, 150)
        vK[K] = (255, 255, 0)
        vG = sl.heat(Gm, 0, 1, cv2.COLORMAP_VIRIDIS, R)
        vG[crease > 0.3] = (255, 255, 255)
        vM = np.zeros((H, W, 3), np.uint8)
        vM[Mm] = (90, 90, 90)
        vM[Me] = (255, 255, 255)
        vCH = np.clip(CH * w[..., None], 0, 255).astype(np.uint8)
        vC = (cell_col * np.where(started[cells] & U, 1.0, 0.25)[..., None]).astype(np.uint8)
        vB = np.clip(front * fal[..., None], 0, 255).astype(np.uint8)
        tl = [sl.tile(frA, "A: real 'before' frame", gw, f"src frame {fa_i}", crop=crop),
              sl.tile(vB, "B: similarity warp per cell", gw, f"depth gamma {np.mean(gams) if gams else 0:.2f}",
                      crop=crop),
              sl.tile(vC, "fence cells (CCL)", gw, f"reached: {int((started[present]).sum())}/{len(present)}",
                      crop=crop),
              sl.tile(vR, "R = dilate(R, disk) & cell", gw, f"geodesic dilation r={sj}px, red=new", crop=crop),
              sl.tile(vK, "K = dilate(fence, disk r) & A", gw, f"bars sink into body, r={rc if K.any() else 0}px",
                      crop=crop),
              sl.tile(vG, "depth map + morph. gradient", gw, "white: crease = dilate-erode", crop=crop),
              sl.tile(vM, "metal = K|edge|imprint|crease", gw, f"edge = R - erode(R); erode r={er}", crop=crop),
              sl.tile(vCH, "HSV chrome layer", gw, "S x0.12, V gamma, weighted", crop=crop),
              sl.tile(res, f"result  t={t:.2f}", gw, f"generated {j + 1}/{n}", crop=crop)]
        gimg = sl.grid(tl, 3)
        gimg = cv2.copyMakeBorder(gimg, 0, gimg.shape[0] % 2, 0, gimg.shape[1] % 2, cv2.BORDER_CONSTANT,
                                  value=(255, 255, 255))
        if vw is None:
            vw = VideoWriter(os.path.join(S.dir, "process_grid.mp4"), 10, (gimg.shape[1], gimg.shape[0]))
        vw.write(gimg)
        if j in key_j:
            S.save(f"S12_step_{j:03d}.png", gimg,
                   f"生成第 {j + 1}/{n} 帧（t={t:.2f}）的全部中间结果：before 原帧、按格相似变换后的 after 人、已到达的格子、"
                   "测地膨胀得到的已穿越区域 R、栏杆膨胀进身体的接触带 K、深度图及其形态学梯度（褶皱）、金属掩膜（边缘 = R − 腐蚀(R)，"
                   "加上已穿过身体上的栏杆压痕 = 膨胀后的栏杆带 ∩ R；收尾阶段整体被逐步腐蚀，压痕\"愈合\"）、HSV 金属层、最终合成。")
            tw = 150
            matrix["R"].append(sl.tile(vR, f"t={t:.2f}", tw, crop=crop))
            matrix["K"].append(sl.tile(vK, f"r={rc if K.any() else 0}", tw, crop=crop))
            matrix["M"].append(sl.tile(vM, f"erode {er}", tw, crop=crop))
            matrix["CH"].append(sl.tile(vCH, "", tw, crop=crop))
            matrix["res"].append(sl.tile(res, f"frame {j + 1}", tw, crop=crop))
        if a.debug_every and j % a.debug_every == 0:
            cv2.imwrite(os.path.join(C.tdir, f"frame_{j:03d}.png"), gimg)
        if j % max(1, n // 8) == 0:
            tiles.append(label(cv2.resize(res, (W // 3, H // 3)), f"{j}"))
    vw.close()
    S.note("process_grid.mp4", "过程视频（10 fps）：生成段每一帧的 9 宫格中间结果，与 S12 相同布局，适合放在 slides 中播放。")
    rows = []
    for key, name in (("R", "geodesic dilation R"), ("K", "fence dilated into body K"),
                      ("M", "metal mask grey->white: eroded"), ("CH", "HSV chrome layer"), ("res", "result")):
        r = sl.arrow_row(matrix[key], gap=18)
        lab_ = np.full((r.shape[0], 190, 3), 255, np.uint8)
        y = r.shape[0] // 2
        for k_, part in enumerate(name.split(" ", 1)):
            cv2.putText(lab_, part, (4, y + 18 * k_), sl.FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.hstack([lab_, r]))
    S.save("S11_transition_ops_over_time.png",
           sl.titled(sl.grid(rows, 1), "Transition: morphological operators over time (columns = time)"),
           "穿栏过程中各形态学算子随时间的演化（每列一个时刻）：第一行已穿越区域 R 的测地膨胀（红 = 本帧新增，绿 = 种子）；"
           "第二行栏杆掩膜膨胀进身体的接触带 K（半径逐渐增大）；第三行金属掩膜（灰 = 腐蚀前，白 = 腐蚀后；包括液态前沿、"
           "已穿过身体上的栏杆压痕和褶皱，收尾时用逐渐增大的圆盘结构元腐蚀直至消失）；"
           "第四行 HSV 金属层；第五行最终结果。")
    cv2.imwrite(os.path.join(C.dbg, "transition_contact_sheet.png"), np.hstack(tiles))
    plot_curves(os.path.join(C.tdir, "schedules.png"), np.arange(n),
                [(np.clip(sched["theta"], 0, 1), "fence plane depth theta"), (sched["front_frac"], "passed fraction"),
                 (sched["seam"], "seam strength"), (gbase, "background A->B")],
                title="Slice transition schedules", xlabel="generated frame")
    mp = np.array(sched["metal_px"], float)
    plot_curves(os.path.join(S.dir, "S10_schedules.png"), np.arange(n) + 1,
                [(sched["front_frac"], "passed fraction |R| / |U| (geodesic dilation)"),
                 (np.array(sched["bar_dilate_r"]) / max(a.r_max, 1), "fence dilation radius / r_max"),
                 (np.array(sched["erode_r"]) / (a.edge_w + 1), "metal erosion radius / max"),
                 (mp / max(mp.max(), 1), "metal mask area (normalised)"),
                 (sched["seam"], "depth offset between cells (seams)")],
                title="Transition schedules", xlabel="generated frame")
    S.note("S10_schedules.png", "时间曲线：已穿越比例（测地膨胀）、栏杆膨胀半径、金属腐蚀半径、金属掩膜面积、格间深度差（接缝强度）"
                                "随生成帧的变化。")
    # ---- re-composite the start of the 'after' clip: person shifted by dx(k), decaying while walking away
    k_end = min(len(C.post) - 1, bw + int(round(a.absorb_sec * fps)))
    override = {}
    if abs(dx0) >= 1:
        for k in range(ib, k_end + 1):
            dx = dx0 * (1 - smoothstep(bw, k_end, k))
            if abs(dx) < 0.5:
                continue
            m = LB[k] if k in LB else fine_person(C.post[k], C.plate_post, C.pri_post[k], C.Bb, False, C.pp,
                                                 C.vbar_w)[0]
            h = soft(cv2.dilate(m.astype(np.uint8), ell(9)), 2)[..., None]
            bg = C.post[k] * (1 - h) + C.plate_post * h
            M = np.float32([[1, 0, dx], [0, 1, 0]])
            img = cv2.warpAffine(C.post[k], M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            al = cv2.warpAffine(soft(m), M, (W, H))[..., None]
            override[k] = np.clip(bg * (1 - al) + img * al, 0, 255).astype(np.uint8)
    print(f"[slice] sideways offset between the clips {gB[1] - gA[1]:+.0f} px -> 'after' person shifted by "
          f"{dx0:+.0f} px, absorbed into the walk-away (after frames {ib}..{k_end})")
    C.thumbs["cells"] = (cell_col, "fence cells (CCL)")
    C.thumbs["person"] = (sl._ov(C.pre[a_src[0]], fullA, (0, 255, 0)), "person mask")
    C.thumbs["trans"] = (trans[key_j[len(key_j) // 2]], "transition (generated)")
    C.crop = crop
    info = {"mode": "slice", "dx0": dx0, "after_override": override, "A_sources": [int(min(a_src)), int(max(a_src))],
            "B_sources": [int(min(b_src)), int(max(b_src))], "after_walk_start": int(bw), "n": n,
            "n_cells": int(n_cells), "dilation_step_px": step,
            "gain_after_to_before": gain.tolist(), "A": gA.tolist(), "B": gB.tolist()}
    return trans, ia, ib, sched, info


def transition_morph(C, a):
    """v1: freeze the last 'before' frame (A, behind the bars) and the first 'after' frame (B, in front) and
    morph between them:
      * A layer: person mask, strips hidden by the bars filled from visible person pixels, similarity-aligned
        to B (scale + position from the silhouettes),
      * silhouette: signed-distance-function interpolation (always solid); colour: cross-dissolve along a
        regularised DIS optical flow A -> B; the layer moves from A's place to B's place (similarity),
      * body squeezed away from the vertical bars (split warp), whole body turns partly to liquid metal,
      * fence over the body: signed morphology r(t) -- DILATE the bars into the body (liquid-metal ring), then
        ERODE them until they vanish inside the body (person now in front)."""
    fps, W, H = C.fps, C.W, C.H
    S_ = C.slides
    ia = -1 if a.before_end is None else a.before_end
    ib = 0 if a.after_start is None else a.after_start
    ia, ib = ia % len(C.pre), ib % len(C.post)
    frA, frB = C.pre[ia], C.post[ib]
    stA, stB = {}, {}
    fullA, visA = fine_person(frA, C.plate_pre, C.pri_pre[ia], C.Bb, True, C.pp, C.vbar_w, C.sdir, "A_before",
                              steps=stA)
    fullB, visB = fine_person(frB, C.plate_post, C.pri_post[ib], C.Bb, False, C.pp, C.vbar_w, C.sdir, "B_after",
                              steps=stB)
    A_ext, _ = person_layer(C, ia, True)
    B_ext, _ = person_layer(C, ib, False)
    gA, gB = person_geometry(fullA), person_geometry(fullB)
    S, s = similarity_A_to_B(gA, gB)
    aA = cv2.warpAffine(fullA.astype(np.uint8) * 255, S, (W, H)) > 127
    A_al = cv2.warpAffine(A_ext, S, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    n_tr = max(8, int(round((a.trans_sec or 1.4) * fps)))
    ts = (np.arange(n_tr) + 1) / (n_tr + 1)
    u_of = lambda t: np.clip((t - 0.06) / 0.88, 0, 1)
    sched = {"t": ts.tolist(),
             "r": [float(radius_at(u_of(t), C.ep, C.comp.r_neg)) for t in ts],
             "geom": [float(smoothstep(0.15, 0.85, t)) for t in ts],
             "appear": [float(smoothstep(0.38, 0.62, t)) for t in ts],
             "split": [0.0 if a.no_split else float(split_amount(radius_at(u_of(t), C.ep, C.comp.r_neg), a.r_max,
                                                                 C.sw.half_w, u_of(t) < 0.5)) for t in ts],
             "chrome": [float(a.body_chrome * np.sin(np.pi * smoothstep(0.05, 0.95, t)) ** 2) for t in ts],
             "anchorA": [float(1 - smoothstep(0.0, 0.14, t)) for t in ts],
             "anchorB": [float(smoothstep(0.86, 1.0, t)) for t in ts]}
    Sinv = cv2.invertAffineTransform(S)

    # ---- slides: person masks, morph inputs (layers, alignment, flow, signed distance)
    crop = sl.bbox(cv2.dilate((fullA | fullB | aA).astype(np.uint8), ell(41)) > 0, 20, (H, W), aspect=0.5)
    rowA = sl.fig_person(S_, "A", frA, stA, fullA, visA, True, C.pp.diff_thresh, crop)
    rowB = sl.fig_person(S_, "B", frB, stB, fullB, visB, False, C.pp.diff_thresh, crop)
    S_.save("S08_person_mask.png", sl.titled(sl.grid([sl.titled(rowA, "A: last 'before' frame (behind the bars)", 0.7),
                                                      sl.titled(rowB, "B: first 'after' frame (in front)", 0.7)], 1),
                                             "Person mask: background subtraction + morphology + CCL"),
            "人体掩膜：Mask R-CNN 粗先验限定范围；与 clean plate 在 Lab 空间求距离并阈值化（HSV 亮度比 + 色调/饱和度差判定阴影并去除）；"
            "开运算去噪；（栏杆后的人）减去栏杆和 black-hat 检出的横杆遮挡；用横/竖矩形结构元闭运算桥接被栏杆切开的身体；"
            "取最大连通域并填洞。")
    F0 = dis_flow(A_al, B_ext, aA | fullB)
    sdA, sdB = sdf(aA), sdf(fullB)
    hidden = fullA & ~visA
    t9 = [sl.tile(sl._ov(frA, hidden, (0, 0, 255), 0.7), "A: hidden strips (red)", 190, "full mask - visible",
                  crop=crop),
          sl.tile(np.where(fullA[..., None], A_ext, 0), "A layer: strips filled", 190, "from visible person px",
                  crop=crop),
          sl.tile(np.where(aA[..., None], A_al, 0), f"A similarity -> B, s={s:.2f}", 190, "height, top, x-centre",
                  crop=crop),
          sl.tile(np.where(fullB[..., None], B_ext, 0), "B layer", 190, crop=crop),
          sl.tile(flow_viz(F0), "DIS optical flow A->B", 190, "HSV: hue=direction, V=magnitude", crop=crop),
          sl.tile(sl.heat(sdA, -40, 40, cv2.COLORMAP_JET), "signed distance A", 190, ">0 inside, <0 outside",
                  crop=crop),
          sl.tile(sl.heat(sdB, -40, 40, cv2.COLORMAP_JET), "signed distance B", 190, crop=crop),
          sl.tile(sl.heat(0.5 * sdA + 0.5 * sdB, -40, 40, cv2.COLORMAP_JET), "0.5 sdA + 0.5 sdB", 190,
                  "zero level = in-between silhouette", crop=crop)]
    S_.save("S09_morph_layers.png", sl.titled(sl.grid([sl.arrow_row(t9[:4]), sl.arrow_row(t9[4:])], 1),
                                              "Morph inputs: person layers, similarity alignment, optical flow, SDF"),
            "Morph 的输入：A（before 最后一帧，栏杆后）被栏杆挡住的竖条只用可见的人体像素最近邻填充；用剪影的高度、顶部、"
            "水平中心求相似变换把 A 对齐到 B；对齐后的 A 与 B 之间求 DIS 稠密光流（高斯平滑、幅值截断，HSV 可视化：色相 = 方向，"
            "亮度 = 大小）；两者剪影的有符号距离场（距离变换：内正外负），线性插值后的零等值线就是中间形状。")

    trans = []
    key_t = [0.1, 0.22, 0.34, 0.46, 0.58, 0.7, 0.82, 0.94]
    key_j = sorted({int(np.argmin(np.abs(ts - k))) for k in key_t})
    matrix = {k: [] for k in ("al", "M", "split", "metal", "res")}
    vw, gw = None, 230
    Bb = C.Bb
    for k, t in enumerate(ts):
        g = sched["geom"][k]
        col, al = morph_layers(A_al, aA, B_ext, fullB, sched["appear"][k], flow=not a.no_flow)
        Mt = interp_sim(Sinv, g)
        col = cv2.warpAffine(col, Mt, (W, H), borderMode=cv2.BORDER_REPLICATE)
        al = cv2.warpAffine(al, Mt, (W, H))
        res, comp_in, Pm, d = render_frame(C, col, al, sched["r"][k], sched["split"][k], sched["chrome"][k], g)
        wA, wB = sched["anchorA"][k], sched["anchorB"][k]
        res = np.clip(res.astype(np.float32) * (1 - wA - wB) + frA.astype(np.float32) * wA +
                      frB.astype(np.float32) * wB, 0, 255).astype(np.uint8)
        trans.append(res)

        # ---- intermediate products of this frame (process video + slides)
        r, q = sched["r"][k], sched["split"][k]
        P = Pm > 0
        alv = (al * 255).astype(np.uint8)
        vS = cv2.cvtColor(alv, cv2.COLOR_GRAY2BGR)
        cnts, _ = cv2.findContours((al > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vS, cnts, -1, (0, 200, 255), 2)
        vCol = np.where((al > 0.5)[..., None], col, 0)
        vSplit = C.sw(np.where((al > 0.5)[..., None], col, 0), q) if q > 0 else vCol.copy()
        if q > 0:
            for a_, b_, y0, y1, _ in C.sw.lines:
                cv2.line(vSplit, (int(a_ * y0 + b_), int(y0)), (int(a_ * y1 + b_), int(y1)), (0, 255, 255), 1)
        vM = np.zeros((H, W, 3), np.uint8)
        vM[Bb] = (110, 110, 110)
        vM[d["core"]] = (200, 200, 200)
        vM[d["ring"]] = (255, 255, 0)
        vM[d["eroded"]] = (0, 0, 255)
        cv2.drawContours(vM, cv2.findContours(P.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
                         -1, (0, 255, 0), 1)
        op = "dilate" if r > 0.5 else ("erode" if r < -0.5 else "none")
        vRing = np.zeros((H, W, 3), np.uint8)
        if d["ring"].any() and "fill" in d:
            vRing = np.where(d["ring"][..., None], np.clip(d["fill"], 0, 255), 0).astype(np.uint8)
        tl = [sl.tile(frA, "A: frozen 'before' frame", gw, f"frame {ia}", crop=crop),
              sl.tile(frB, "B: frozen 'after' frame", gw, f"frame {ib}", crop=crop),
              sl.tile(vS, "SDF-interpolated silhouette", gw, f"beta={sched['appear'][k]:.2f}", crop=crop),
              sl.tile(vCol, "flow-aligned colour morph", gw, f"similarity g={g:.2f}", crop=crop),
              sl.tile(vSplit, "split warp: body around bars", gw, f"q={q:.1f}px", crop=crop),
              sl.tile(comp_in, "liquid metal (chrome)", gw, f"amount {sched['chrome'][k]:.2f}", crop=crop),
              sl.tile(vM, f"fence: {op} r={r:+.1f}px", gw, "cyan=grown ring, red=eroded", crop=crop),
              sl.tile(vRing, "chrome fill of the ring", gw, "DT height -> Sobel normals", crop=crop),
              sl.tile(res, f"result  t={t:.2f}", gw, f"generated {k + 1}/{n_tr}", crop=crop)]
        gimg = sl.grid(tl, 3)
        gimg = cv2.copyMakeBorder(gimg, 0, gimg.shape[0] % 2, 0, gimg.shape[1] % 2, cv2.BORDER_CONSTANT,
                                  value=(255, 255, 255))
        if vw is None:
            vw = VideoWriter(os.path.join(S_.dir, "process_grid.mp4"), 10, (gimg.shape[1], gimg.shape[0]))
        vw.write(gimg)
        if k in key_j:
            S_.save(f"S12_step_{k:03d}.png", gimg,
                    f"生成第 {k + 1}/{n_tr} 帧（t={t:.2f}）的全部中间结果：冻结的 before / after 帧、SDF 插值剪影、沿光流对齐的颜色 morph、"
                    "split warp（身体被栏杆挤开）、液态金属化、栏杆有符号形态学（r>0 膨胀 / r<0 腐蚀；青 = 长出的环，红 = 被腐蚀掉的栏杆）、"
                    "环的金属填充、最终合成。")
            tw = 150
            matrix["al"].append(sl.tile(vS, f"t={t:.2f}", tw, crop=crop))
            matrix["M"].append(sl.tile(vM, f"{op} {r:+.1f}", tw, crop=crop))
            matrix["split"].append(sl.tile(vSplit, f"q={q:.1f}", tw, crop=crop))
            matrix["metal"].append(sl.tile(comp_in, f"chrome {sched['chrome'][k]:.2f}", tw, crop=crop))
            matrix["res"].append(sl.tile(res, f"frame {k + 1}", tw, crop=crop))
        if a.debug_every and k % a.debug_every == 0:
            cv2.imwrite(os.path.join(C.tdir, f"frame_{k:03d}.png"), gimg)
    vw.close()
    S_.note("process_grid.mp4", "过程视频（10 fps）：生成段每一帧的 9 宫格中间结果，与 S12 相同布局，适合放在 slides 中播放。")
    rows = []
    for key, name in (("al", "SDF silhouette"), ("M", "fence signed morphology"), ("split", "split warp"),
                      ("metal", "liquid metal layer"), ("res", "result")):
        r_ = sl.arrow_row(matrix[key], gap=18)
        lab_ = np.full((r_.shape[0], 190, 3), 255, np.uint8)
        y = r_.shape[0] // 2
        for k_, part in enumerate(name.split(" ", 1)):
            cv2.putText(lab_, part, (4, y + 18 * k_), sl.FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.hstack([lab_, r_]))
    S_.save("S11_transition_ops_over_time.png",
            sl.titled(sl.grid(rows, 1), "Morph transition: operators over time (columns = time)"),
            "Morph 过程中各步骤随时间的演化（每列一个时刻）：第一行 SDF 插值的剪影（A 的形状逐渐变成 B）；第二行栏杆的有符号形态学"
            "（前半段水平线结构元膨胀，栏杆\"长进\"身体，青色为长出的环；后半段椭圆结构元腐蚀，红色为被腐蚀掉、人已在前面的部分）；"
            "第三行 split warp（身体被竖杆挤开）；第四行液态金属化；第五行最终结果。")
    plot_curves(os.path.join(S_.dir, "S10_schedules.png"), np.arange(n_tr) + 1,
                [(np.array(sched["r"]) / max(a.r_max, 1), "fence radius r / r_max (>0 dilate, <0 erode)"),
                 (sched["geom"], "similarity A->B (position, scale)"), (sched["appear"], "SDF / colour blend beta"),
                 (np.array(sched["split"]) / max(max(sched["split"]), 1e-6), "split warp q (normalised)"),
                 (np.array(sched["chrome"]) / max(a.body_chrome, 1e-6), "liquid metal amount (normalised)")],
                title="Morph transition schedules", xlabel="generated frame")
    S_.note("S10_schedules.png", "时间曲线：栏杆半径 r（>0 膨胀，<0 腐蚀）、相似变换进度、SDF/颜色混合系数 β、split warp 宽度、"
                                 "金属化程度随生成帧的变化。")
    plot_curves(os.path.join(C.tdir, "schedules.png"), np.arange(n_tr),
                [(np.array(sched["r"]) / max(a.r_max, 1), "r / r_max"), (sched["geom"], "geometry"),
                 (sched["appear"], "appearance"), (sched["chrome"], "chrome")],
                title="Morph schedules", xlabel="generated frame")
    C.thumbs["cells"] = (flow_viz(F0), "optical flow A->B")
    C.thumbs["person"] = (sl._ov(frA, fullA, (0, 255, 0)), "person mask")
    C.thumbs["trans"] = (trans[key_j[len(key_j) // 2]], "transition (generated)")
    C.crop = crop
    info = {"mode": "morph", "A": gA, "B": gB, "scale": s}
    return trans, ia, ib, sched, info


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description="T-1000 fence pass-through: join a before/after clip pair.")
    ap.add_argument("--before", required=True, help="clip: person walks up to the fence (far side)")
    ap.add_argument("--after", required=True, help="clip: person in front of the fence, walks away")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--resize-width", type=int, default=None, help="process at this width (default: native)")
    ap.add_argument("--mode", choices=["slice", "walk", "morph"], default="morph",
                    help="morph (default, v1): freeze the last 'before' / first 'after' frame and morph, bars "
                         "dilate into the body then erode; walk (v2): gait loop along a planned path + liquid metal; "
                         "slice (v4): real frames keep playing, the 'after' person emerges cell by cell")
    ap.add_argument("--cell-delay", type=float, default=0.12, help="slice: max random delay per fence cell "
                                                                   "(fraction of the transition)")
    ap.add_argument("--pass-end", type=float, default=0.6, help="slice: fraction of the transition after which "
                                                                  "the whole body is in front of the fence")
    ap.add_argument("--lateral-absorb", type=float, default=1.0, help="slice: fraction of the sideways offset "
                    "between the clips moved out of the pass-through into the walk-away (0 = off)")
    ap.add_argument("--absorb-sec", type=float, default=1.0, help="slice: walk-away time over which that "
                                                                    "offset decays")
    ap.add_argument("--edge-w", type=int, default=4, help="slice: width of the molten front (inner morphological "
                    "gradient of the passed region, px)")
    ap.add_argument("--fill-end", type=float, default=0.88, help="slice: time (fraction of the transition) by which "
                    "the geodesic dilation has filled the cells; sets the dilation step per frame")
    ap.add_argument("--gamma0", type=float, default=0.12, help="slice: depth (0 = 'before' pose, 1 = 'after' "
                                                              "pose) at which a part emerges in front of the fence")
    ap.add_argument("--seam-shade", type=float, default=1.0, help="slice: strength of the seam / crease shading")
    ap.add_argument("--seam-metal", type=float, default=0.8, help="slice: silver highlight on the seams")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--before-end", type=int, default=None, help="last frame of 'before' to use (default: auto)")
    ap.add_argument("--after-start", type=int, default=None, help="first frame of 'after' to use (default: auto)")
    ap.add_argument("--trans-sec", type=float, default=0, help="length of the generated segment in s "
                                                                 "(0 = auto: morph 1.4 s, slice 3.5 s, walk from distance and walking speed)")
    ap.add_argument("--hold-sec", type=float, default=0.4, help="walk: standing time kept before the person "
                                                                 "walks away in the 'after' clip")
    ap.add_argument("--effect-sec", type=float, default=0.8, help="walk: duration of the bar dilate/erode effect "
                                                                   "around the fence crossing")
    ap.add_argument("--reform-sec", type=float, default=1.0, help="walk: duration of the final morph into the "
                                                                   "standing person of the 'after' clip")
    ap.add_argument("--gait-min", type=int, default=14, help="walk: shortest gait period searched (frames)")
    ap.add_argument("--gait-max", type=int, default=42, help="walk: longest gait period searched (frames)")
    ap.add_argument("--plate-step", type=int, default=2, help="use every N-th frame for the clean plate")
    ap.add_argument("--no-flow", action="store_true", help="morph with the similarity transform only")
    ap.add_argument("--body-chrome", type=float, default=0.4, help="peak liquid-metal amount of the whole body")
    ap.add_argument("--r-max", type=float, default=6, help="max dilation radius of the bars into the body (px)")
    ap.add_argument("--no-split", action="store_true", help="disable the split warp (body squeezed between bars)")
    ap.add_argument("--kernel", choices=["ellipse", "hline", "vline"], default="hline")
    ap.add_argument("--fill", choices=["chrome", "extrude", "flat"], default="chrome")
    ap.add_argument("--feather", type=float, default=1.2)
    ap.add_argument("--diff-thresh", type=float, default=18.0, help="background subtraction threshold (Lab)")
    ap.add_argument("--bh-thresh", type=int, default=40, help="fence black-hat threshold")
    ap.add_argument("--bh-vmax", type=int, default=110)
    ap.add_argument("--debug-every", type=int, default=3, help="debug panel every N transition frames (0 = off)")
    a = ap.parse_args()

    t0 = time.time()
    out = ensure_dir(a.out)
    dbg = ensure_dir(os.path.join(out, "debug"))
    cache = ensure_dir(os.path.join(out, "cache"))
    S = sl.Slides(os.path.join(out, "slides"))
    thumbs = {}

    # ------------------------------------------------------------------ 0. read
    pre, fps = read_video(a.before, a.resize_width)
    post, fps2 = read_video(a.after, a.resize_width)
    ref = len(pre) - 1                  # registration reference: last 'before' frame (independent of the cut)
    H, W = pre[0].shape[:2]
    print(f"[t1000] before: {len(pre)} frames, after: {len(post)} frames, {W}x{H} @ {fps:.2f} fps, mode {a.mode}")

    # ------------------------------------------------------------------ 1. person prior (raw frames)
    pri_pre = person_priors(pre, a.before, a.resize_width, cache)
    pri_post = person_priors(post, a.after, a.resize_width, cache)
    print(f"[t1000] person prior done ({time.time() - t0:.0f} s)")

    # ------------------------------------------------------------------ 2. registration to before[-1]
    reg_f = os.path.join(cache, f"reg_{cache_key(a.before, a.after, a.resize_width, ref)}.npz")
    if os.path.exists(reg_f):
        z = np.load(reg_f)
        Hs_pre, Hs_post, errs = list(z["pre"]), list(z["post"]), z["err"]
    else:
        reg = Registrar(pre[ref])
        excl = lambda m: cv2.dilate((m > 64).astype(np.uint8), ell(31))
        Hs_pre, Hs_post, errs = [], [], []
        for frames, pri, Hs in ((pre, pri_pre, Hs_pre), (post, pri_post, Hs_post)):
            for f, m in zip(frames, pri):
                Hm, info = reg.estimate(f, excl(m))
                Hs.append(Hm)
                errs.append([info["inliers"], info["err"]])
        errs = np.array(errs)
        np.savez(reg_f, pre=np.stack(Hs_pre), post=np.stack(Hs_post), err=errs)
    shift = lambda Hm: float(np.linalg.norm(cv2.perspectiveTransform(np.float32([[[W / 2, H / 2]]]), Hm) - [W / 2, H / 2]))
    print(f"[t1000] registration: median reproj err {np.nanmedian(errs[:, 1]):.2f} px, min inliers "
          f"{int(errs[:, 0].min())}; shift of after-clip vs before-clip {shift(Hs_post[0]):.1f} px "
          f"({time.time() - t0:.0f} s)")

    def register(frames, pri, Hs):
        R, P, V = [], [], []
        for f, m, Hm in zip(frames, pri, Hs):
            R.append(warp(f, Hm, (W, H)))
            P.append(warp(m, Hm, (W, H), border=cv2.BORDER_CONSTANT))
            V.append(valid_mask(Hm, (W, H), (W, H)))
        return R, P, V

    raw_post0, raw_excl = post[0].copy(), cv2.dilate((pri_post[0] > 64).astype(np.uint8), ell(31))
    pre, pri_pre, val_pre = register(pre, pri_pre, Hs_pre)
    post, pri_post, val_post = register(post, pri_post, Hs_post)
    sl.fig_registration(S, pre[ref], raw_post0, post[0], raw_excl)
    thumbs["reg"] = (sl.heat(cv2.absdiff(cv2.cvtColor(post[0], cv2.COLOR_BGR2GRAY),
                                         cv2.cvtColor(pre[ref], cv2.COLOR_BGR2GRAY)), 0, 60), "registration |diff|")

    # ------------------------------------------------------------------ 3. clean plates
    excl_k = ell(41)
    ex_pre = [cv2.dilate((m > 40).astype(np.uint8), excl_k) > 0 for m in pri_pre]
    ex_post = [cv2.dilate((m > 40).astype(np.uint8), excl_k) > 0 for m in pri_post]
    p_pre, c_pre = masked_median(pre, ex_pre, val_pre, a.plate_step)
    p_post, c_post = masked_median(post, ex_post, val_post, a.plate_step)
    sl.fig_plate(S, [(i, pre[i], ex_pre[i]) for i in (0, len(pre) // 2, len(pre) - 1)], c_pre, p_pre)
    plate_pre, plate_post, gain, hole = cross_fill_plates(p_pre, c_pre, p_post, c_post)
    del ex_pre, ex_post
    pdir = ensure_dir(os.path.join(dbg, "1_plates"))
    cv2.imwrite(os.path.join(pdir, "plate_before_raw.png"), p_pre)
    cv2.imwrite(os.path.join(pdir, "plate_after_raw.png"), p_post)
    cv2.imwrite(os.path.join(pdir, "count_before.png"), np.clip(c_pre * 255 / max(c_pre.max(), 1), 0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(pdir, "count_after.png"), np.clip(c_post * 255 / max(c_post.max(), 1), 0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(pdir, "plate_before.png"), plate_pre)
    cv2.imwrite(os.path.join(pdir, "plate_after.png"), plate_post)
    print(f"[t1000] plates: before-only holes {(c_pre == 0).sum()} px, after-only holes {(c_post == 0).sum()} px, "
          f"both {int((hole > 0).sum())} px; colour gain after->before {np.round(gain, 3).tolist()} "
          f"({time.time() - t0:.0f} s)")

    # ------------------------------------------------------------------ 4. fence
    bp = BarParams(color="blackhat", mask_mode="lattice", bh_thresh=a.bh_thresh, bh_vmax=a.bh_vmax,
                   open_k=3, close_k=3, max_width=25, min_len_frac=0.05, hough_frac=0.12)
    Bm, bars = detect_bars(plate_pre, bp, os.path.join(dbg, "2_fence"))
    bar_alpha = soft_bar_alpha(plate_pre, Bm, bp)
    Bb = Bm > 0
    # fence of the other plate -> how well the two clips are registered on the fence itself
    Bm2, _ = detect_bars(plate_post, bp)
    iou = float((Bb & (Bm2 > 0)).sum() / max((Bb | (Bm2 > 0)).sum(), 1))
    dist_in = cv2.distanceTransform(Bm, cv2.DIST_L2, 5)
    vbar_w = float(2 * np.percentile(dist_in[dist_in > 0], 95))
    cv2.imwrite(os.path.join(dbg, "2_fence", "10_bar_alpha.png"), (bar_alpha * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(dbg, "2_fence", "11_fence_before_vs_after.png"),
                np.dstack([np.zeros_like(Bm), Bm2, Bm]))
    print(f"[t1000] fence: bar width ~{vbar_w:.1f} px, fence IoU before/after plates {iou:.3f}")

    # ------------------------------------------------------------------ 5./6. person + transition
    ep = EffectParams(r_max=a.r_max, schedule="pass", kernel=a.kernel, fill=a.fill, feather=a.feather)
    comp = Compositor(Bm, ep, plate=plate_pre, bar_alpha=bar_alpha)
    Bv = vertical_bars(Bm)
    sw = SplitWarp(Bv)
    cv2.imwrite(os.path.join(dbg, "2_fence", "12_vertical_bars.png"), Bv)
    cv2.imwrite(os.path.join(dbg, "2_fence", "13_bar_centre_lines.png"), sw.draw(plate_pre))
    # slides: HSV, black-hat, fence morphology (same operators as detect_bars, every stage kept)
    sl.fig_hsv(S, plate_pre)
    sl.fig_blackhat(S, plate_pre, bp.bh_k, bp.bh_thresh, bp.bh_vmax)
    raw_b = blackhat_threshold(plate_pre, bp)
    clean_b = clean_mask(raw_b, bp.open_k, bp.close_k)
    sl.fig_fence(S, plate_pre, raw_b, clean_b, vertical_bars(clean_b, bp.marker_len), Bm, bp.open_k, bp.close_k,
                 bp.marker_len, os.path.join(dbg, "2_fence"))
    thumbs["plate"] = (plate_pre, "clean plate (median)")
    thumbs["v"] = (cv2.cvtColor(plate_pre, cv2.COLOR_BGR2HSV)[..., 2], "HSV: V channel")
    thumbs["bh"] = (sl.heat(blackhat_response(plate_pre, bp.bh_k)[0], 0, 120), "black-hat (V)")
    thumbs["fence"] = (overlay(plate_pre, Bb, (0, 0, 255), 0.6), "fence mask")
    print(f"[t1000] split warp: {len(sw.lines)} bar centre lines, half-width {sw.half_w:.1f} px")
    C = SimpleNamespace(pre=pre, post=post, pri_pre=pri_pre, pri_post=pri_post, plate_pre=plate_pre,
                        plate_post=plate_post, Bb=Bb, Bm=Bm, vbar_w=2 * sw.half_w, ep=ep, comp=comp, sw=sw, W=W, H=H, fps=fps,
                        pp=PersonParams(diff_thresh=a.diff_thresh, open_k=3, close_k=9),
                        sdir=ensure_dir(os.path.join(dbg, "3_person")),
                        tdir=ensure_dir(os.path.join(dbg, "4_transition")), dbg=dbg, slides=S, thumbs=thumbs,
                        crop=None)
    for fn in os.listdir(C.tdir):            # no stale panels from earlier runs / modes
        os.remove(os.path.join(C.tdir, fn))
    if a.mode == "slice":
        trans, ia, ib, sched, info = transition_slice(C, a)
    elif a.mode == "walk":
        trans, ia, ib, sched, info = transition_walk(C, a)
    else:
        trans, ia, ib, sched, info = transition_morph(C, a)
    n_tr = len(trans)
    override = info.pop("after_override", {})
    for k, fr in override.items():           # re-composited 'after' frames (slice mode)
        post[k] = fr
    print(f"[t1000] transition: {n_tr} frames, cut before[{ia}] -> after[{ib}] ({time.time() - t0:.0f} s)")

    # ------------------------------------------------------------------ 7. output
    def fill_border(f, v, plate):
        if v.all():
            return f
        return np.where(v[..., None], f, plate)

    seq = [fill_border(f, v, plate_pre) for f, v in zip(pre[:ia + 1], val_pre[:ia + 1])] + trans + \
          [fill_border(f, v, plate_post) for f, v in zip(post[ib:], val_post[ib:])]
    tags = ["before"] * (ia + 1) + ["generated"] * n_tr + ["after"] * (len(post) - ib)
    res_path = os.path.join(out, "result.mp4")
    with VideoWriter(res_path, fps, (W, H)) as vw:
        for f in seq:
            vw.write(f)
    # debug video: tag + frame index
    with VideoWriter(os.path.join(out, "result_annotated.mp4"), fps, (W, H)) as vw:
        for i, (f, tg) in enumerate(zip(seq, tags)):
            g = f.copy()
            col = (0, 0, 255) if tg == "generated" else (255, 255, 255)
            cv2.putText(g, f"{tg} {i}", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(g, f"{tg} {i}", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 2, cv2.LINE_AA)
            vw.write(g)
    # slow-motion close-up of the join (+-0.5 s around the generated part)
    i0, i1 = max(0, ia + 1 - int(fps * 0.5)), min(len(seq), ia + 1 + n_tr + int(fps * 0.5))
    with VideoWriter(os.path.join(out, "join_slowmo.mp4"), fps / 3, (W, H)) as vw:
        for f in seq[i0:i1]:
            vw.write(f)

    # slides: inputs, output film strip, overview, index
    sl.fig_inputs(S, pre[0], pre[ia], post[ib], post[-1], ia, ib, len(pre), len(post))
    crop = C.crop or (0, 0, W, H)
    sl.fig_filmstrip(S, seq[max(0, ia - 20):ia + 1 + n_tr + 40], tags[max(0, ia - 20):ia + 1 + n_tr + 40],
                     max(1, (n_tr + 60) // 36), crop)
    order = [("in", (pre[ia], "input: before cut")), ("reg", thumbs.get("reg")), ("plate", thumbs.get("plate")),
             ("v", thumbs.get("v")), ("bh", thumbs.get("bh")), ("fence", thumbs.get("fence")),
             ("person", thumbs.get("person")), ("cells", thumbs.get("cells")), ("trans", thumbs.get("trans")),
             ("out", (post[min(len(post) - 1, ib + int(fps))], "output: after"))]
    sl.fig_overview(S, [v for _, v in order if v is not None])
    S.write_index(f"pair: `{os.path.basename(a.before)}` + `{os.path.basename(a.after)}`; before cut {ia}, "
                  f"after cut {ib}, {n_tr} generated frames ({n_tr / fps:.1f} s).")

    run = {"before": a.before, "after": a.after, "fps": fps, "size": [W, H], "cut": [ia, ib],
           "n_before": ia + 1, "n_generated": n_tr, "n_after": len(post) - ib,
           "registration": {"median_err_px": float(np.nanmedian(errs[:, 1])), "min_inliers": int(errs[:, 0].min()),
                            "after_shift_px": shift(Hs_post[0])},
           "plate": {"gain_after_to_before": gain.tolist(), "holes_both": int((hole > 0).sum())},
           "fence": {"bar_width_px": vbar_w, "iou_plates": iou, "n_hough_bars": len(bars)},
           "transition": info,
           "schedules": sched, "args": vars(a), "bar_params": asdict(bp), "effect_params": asdict(ep),
           "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(dbg, "run.json"), "w") as fj:
        json.dump(run, fj, indent=2, default=str)
    print(f"[t1000] {len(seq)} frames -> {res_path}  (+ result_annotated.mp4, join_slowmo.mp4; debug -> {dbg}) "
          f"[{run['seconds']} s]")


if __name__ == "__main__":
    main()
